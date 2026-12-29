// SPDX-License-Identifier: MIT
/*
 * Module Name: Batch CPython parameter graph recovery
 * Abstract: Recover named PyTorch parameters from live CPython dictionaries.
 * Author: Matt Suiche (@msuiche), 2026-12-28
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "dumpit_gpu_uapi.h"
#include "format.h"
#include "hostram_metadata.h"
#include "hostram_scan.h"
#include "nvml_info.h"
#include "progress.h"

#define CHUNK_SIZE (1024 * 1024)
#define PY_DICT_TYPE 0xa1f440ULL

struct process { int fd; pid_t pid; };
struct dict_rec { uint64_t address, keys, values, used; };
struct link { uint64_t value, dict, keys, entry; char key[256]; int module; };
struct parameter {
	struct hostram_tensor tensor;
	uint64_t pyobj, gpu_va, dict, parent_dict, keys, entry, root;
	char key[256], name[2048];
	int module;
};
struct module_rec {
	uint64_t address, dict, modules_dict, parent_dict, parent;
	char class_name[128], child_name[256];
};
struct hash_slot { uint64_t key; int32_t value; };
struct hash { struct hash_slot *slots; size_t capacity, count; };
struct dict_index { struct dict_rec *items; size_t count, capacity; struct hash by_keys; };
struct link_list { struct link *items; size_t count, capacity; };
struct module_list { struct module_rec *items; size_t count, capacity; };
struct value_set { uint64_t *values; size_t count; struct hash hash; };

static int read_memory(struct process *p, uint64_t address, void *buffer, size_t size)
{
	return pread(p->fd, buffer, size, (off_t)address) == (ssize_t)size ? 0 : -1;
}
static int read_u64(struct process *p, uint64_t address, uint64_t *value)
{
	return read_memory(p, address, value, sizeof(*value));
}
static uint64_t hash_u64(uint64_t value)
{
	value ^= value >> 33; value *= 0xff51afd7ed558ccdULL;
	value ^= value >> 33; value *= 0xc4ceb9fe1a85ec53ULL;
	return value ^ (value >> 33);
}
static int hash_init(struct hash *hash, size_t expected)
{
	size_t capacity = 16;
	while (capacity < expected * 2 + 2) capacity <<= 1;
	hash->slots = calloc(capacity, sizeof(*hash->slots));
	if (!hash->slots) return -1;
	hash->capacity = capacity; hash->count = 0;
	for (size_t i = 0; i < capacity; ++i) hash->slots[i].value = -1;
	return 0;
}
static void hash_free(struct hash *hash) { free(hash->slots); memset(hash, 0, sizeof(*hash)); }
static int hash_find(const struct hash *hash, uint64_t key)
{
	if (!hash->capacity) return -1;
	size_t i = hash_u64(key) & (hash->capacity - 1);
	while (hash->slots[i].value >= 0) {
		if (hash->slots[i].key == key) return hash->slots[i].value;
		i = (i + 1) & (hash->capacity - 1);
	}
	return -1;
}
static int hash_insert(struct hash *hash, uint64_t key, int value)
{
	if ((hash->count + 1) * 10 >= hash->capacity * 7) return -1;
	size_t i = hash_u64(key) & (hash->capacity - 1);
	while (hash->slots[i].value >= 0) {
		if (hash->slots[i].key == key) return -1;
		i = (i + 1) & (hash->capacity - 1);
	}
	hash->slots[i].key = key; hash->slots[i].value = value; ++hash->count;
	return 0;
}
static int set_init(struct value_set *set, uint64_t *values, size_t count)
{
	set->values = values; set->count = count;
	if (hash_init(&set->hash, count)) return -1;
	for (size_t i = 0; i < count; ++i) hash_insert(&set->hash, values[i], (int)i);
	return 0;
}
static void set_free(struct value_set *set) { hash_free(&set->hash); }
static int unicode_string(struct process *p, uint64_t object, char *output, size_t size)
{
	uint64_t length;
	if (read_u64(p, object + 16, &length) || !length || length >= size ||
	    read_memory(p, object + 40, output, length)) return -1;
	for (size_t i = 0; i < length; ++i)
		if ((unsigned char)output[i] < 0x20 || (unsigned char)output[i] > 0x7e) return -1;
	output[length] = '\0'; return 0;
}
static int type_name(struct process *p, uint64_t object, char *output, size_t size)
{
	uint64_t type, name, meta, meta_name, basic_size;
	char meta_string[64];
	if (read_u64(p, object + 8, &type) || read_u64(p, type + 24, &name) ||
	    read_u64(p, type + 8, &meta) || read_u64(p, meta + 24, &meta_name) ||
	    read_u64(p, type + 32, &basic_size) || basic_size < 16 || basic_size > 4096 ||
	    read_memory(p, meta_name, meta_string, sizeof(meta_string)) ||
	    read_memory(p, name, output, size)) return -1;
	meta_string[sizeof(meta_string) - 1] = '\0';
	output[size - 1] = '\0';
	if (strlen(output) < 3 ||
	    (!isalpha((unsigned char)output[0]) && output[0] != '_') ||
	    (!isalpha((unsigned char)meta_string[0]) && meta_string[0] != '_')) return -1;
	for (size_t i = 1; output[i]; ++i)
		if (!isalnum((unsigned char)output[i]) && output[i] != '_' && output[i] != '.') return -1;
	for (size_t i = 1; meta_string[i]; ++i)
		if (!isalnum((unsigned char)meta_string[i]) && meta_string[i] != '_' &&
		    meta_string[i] != '.') return -1;
	return 0;
}
static int entry_at(struct process *p, uint64_t occurrence, struct link *link)
{
	uint64_t key_object;
	link->dict = 0;
	link->value = 0;
	link->keys = 0;
	link->key[0] = '\0';
	link->module = -1;
	if (occurrence < 8) return -1;
	link->value = occurrence;
	link->entry = occurrence - 8;
	link->dict = link->entry; /* temporarily entry address */
	if (read_u64(p, link->dict, &key_object) ||
	    unicode_string(p, key_object, link->key, sizeof(link->key))) return -1;
	return 0;
}
static int dict_add(struct dict_index *index, uint64_t address, uint64_t keys,
		    uint64_t values, uint64_t used)
{
	if (index->count == index->capacity) {
		size_t capacity = index->capacity ? index->capacity * 2 : 65536;
		struct dict_rec *items = realloc(index->items, capacity * sizeof(*items));
		if (!items) return -1;
		index->items = items; index->capacity = capacity;
	}
	index->items[index->count++] = (struct dict_rec){address, keys, values, used};
	return 0;
}
static int link_add(struct link_list *list, const struct link *link)
{
	if (list->count == list->capacity) {
		size_t capacity = list->capacity ? list->capacity * 2 : 1024;
		struct link *items = realloc(list->items, capacity * sizeof(*items));
		if (!items) return -1;
		list->items = items; list->capacity = capacity;
	}
	list->items[list->count++] = *link; return 0;
}
static int module_add(struct module_list *list, uint64_t address, uint64_t dict, const char *name)
{
	for (size_t i = 0; i < list->count; ++i) if (list->items[i].address == address) return (int)i;
	if (list->count == list->capacity) {
		size_t capacity = list->capacity ? list->capacity * 2 : 512;
		struct module_rec *items = realloc(list->items, capacity * sizeof(*items));
		if (!items) return -1;
		list->items = items; list->capacity = capacity;
	}
	struct module_rec *m = &list->items[list->count];
	memset(m, 0, sizeof(*m)); m->address = address; m->dict = dict; m->parent = UINT64_MAX;
	snprintf(m->class_name, sizeof(m->class_name), "%s", name);
	return (int)list->count++;
}
static int dict_index_build(struct process *p, struct dict_index *index,
			    struct parameter *parameters, size_t parameter_count,
			    struct link_list *candidates)
{
	char line[4096], permissions[8], path[1024], maps_path[64];
	FILE *maps; uint64_t start, end, inode;
	uint64_t *parameter_values = malloc(parameter_count * sizeof(*parameter_values));
	struct value_set parameter_set;
	for (size_t i = 0; i < parameter_count; ++i) parameter_values[i] = parameters[i].pyobj;
	if (set_init(&parameter_set, parameter_values, parameter_count)) return -1;
	snprintf(maps_path, sizeof(maps_path), "/proc/%d/maps", p->pid);
	maps = fopen(maps_path, "r"); if (!maps) return -1;
	while (fgets(line, sizeof(line), maps)) {
		path[0] = '\0';
		if (sscanf(line, "%" SCNx64 "-%" SCNx64 " %7s %*s %*s %" SCNu64 " %s",
			   &start, &end, permissions, &inode, path) < 4 || strcmp(permissions, "rw-p")) continue;
		unsigned char *buffer = malloc(CHUNK_SIZE); if (!buffer) break;
		for (uint64_t offset = start; offset < end;) {
			size_t size = end - offset > CHUNK_SIZE ? CHUNK_SIZE : (size_t)(end - offset);
			if (read_memory(p, offset, buffer, size)) { offset += size; continue; }
			for (size_t i = 0; i + 48 <= size; i += 8) {
				uint64_t type, used, keys, values, value;
				memcpy(&type, buffer + i + 8, 8);
				if (type == PY_DICT_TYPE) {
					memcpy(&used, buffer + i + 16, 8); memcpy(&keys, buffer + i + 32, 8);
					memcpy(&values, buffer + i + 40, 8);
					if (used <= 1000000 && keys > 4096)
						dict_add(index, offset + i, keys, values, used);
				}
				memcpy(&value, buffer + i, 8);
				int n = hash_find(&parameter_set.hash, value);
				if (n >= 0) {
					struct link link;
					if (!entry_at(p, offset + i, &link)) {
						link.value = parameters[n].pyobj;
						link.module = n;
						link_add(candidates, &link);
					}
				}
			}
			offset += size;
		}
		free(buffer);
	}
	fclose(maps); set_free(&parameter_set); free(parameter_values);
	if (hash_init(&index->by_keys, index->count)) return -1;
	for (size_t i = 0; i < index->count; ++i) hash_insert(&index->by_keys, index->items[i].keys, (int)i);
	return 0;
}
static int scan_split_links(struct process *p, struct dict_index *index,
			    struct value_set *set, const char *expected, struct link_list *links)
{
	for (size_t i = 0; i < index->count; ++i) {
		struct dict_rec *dict = &index->items[i];
		unsigned char keys_header[40], values_header[8];
		uint64_t nentries, entries;
		if (!dict->values || read_memory(p, dict->values, values_header, 8) ||
		    values_header[3] != 1 || read_memory(p, dict->keys, keys_header, 40)) continue;
		memcpy(&nentries, keys_header + 24, 8);
		if (!nentries || nentries > 1000000 || keys_header[9] > 31) continue;
		entries = dict->keys + 32 + (1ULL << keys_header[9]);
		for (uint64_t n = 0; n < nentries; ++n) {
			uint64_t entry = entries + n * (keys_header[10] == 0 ? 24 : 16);
			uint64_t key_object, value;
			char key[256];
			if (keys_header[10] == 0) entry += 8;
			if (read_u64(p, entry, &key_object) || !key_object ||
			    unicode_string(p, key_object, key, sizeof(key)) || strcmp(key, expected)) continue;
			if (read_u64(p, dict->values + 8 + n * 8, &value)) continue;
			int target = hash_find(&set->hash, value); if (target < 0) continue;
			struct link link = {0};
			link.value = value; link.dict = dict->address; link.module = target;
			snprintf(link.key, sizeof(link.key), "%s", key);
			link_add(links, &link);
		}
	}
	return 0;
}
static uint64_t dict_for_keys(struct dict_index *index, uint64_t keys)
{
	int i = hash_find(&index->by_keys, keys); return i < 0 ? 0 : index->items[i].address;
}
static uint64_t dict_for_entry(struct process *p, struct dict_index *index,
			       uint64_t entry, uint64_t *keys_out)
{
	for (uint64_t keys = entry; keys + 4096 > entry && keys >= 4096; keys -= 8) {
		unsigned char h[40]; uint64_t usable, nentries, start, dict;
		uint8_t log_size, index_bytes, kind;
		if (read_memory(p, keys, h, sizeof(h))) continue;
		log_size = h[8]; index_bytes = h[9]; kind = h[10];
		memcpy(&usable, h + 16, 8); memcpy(&nentries, h + 24, 8);
		if (log_size < 3 || log_size > 31 || index_bytes > 31 || kind > 7 ||
		    usable > 1000000 || !nentries || nentries > 1000000) continue;
		start = keys + 32 + (1ULL << index_bytes);
		if (kind == 0) {
			if (entry < start + 8 || entry - start - 8 >= nentries * 24) continue;
		} else if (entry < start || entry - start >= nentries * 16) {
			continue;
		}
		dict = dict_for_keys(index, keys);
		if (dict) { *keys_out = keys; return dict; }
	}
	return 0;
}
static int scan_links(struct process *p, struct dict_index *index, struct value_set *set,
		      const char *expected, struct link_list *links)
{
	char line[4096], permissions[8], path[1024], maps_path[64];
	FILE *maps; uint64_t start, end, inode;
	snprintf(maps_path, sizeof(maps_path), "/proc/%d/maps", p->pid);
	maps = fopen(maps_path, "r"); if (!maps) return -1;
	while (fgets(line, sizeof(line), maps)) {
		path[0] = '\0';
		if (sscanf(line, "%" SCNx64 "-%" SCNx64 " %7s %*s %*s %" SCNu64 " %s",
			   &start, &end, permissions, &inode, path) < 4 || strcmp(permissions, "rw-p")) continue;
		unsigned char *buffer = malloc(CHUNK_SIZE); if (!buffer) break;
		for (uint64_t offset = start; offset < end;) {
			size_t size = end - offset > CHUNK_SIZE ? CHUNK_SIZE : (size_t)(end - offset);
			if (read_memory(p, offset, buffer, size)) { offset += size; continue; }
			for (size_t i = 0; i + 8 <= size; i += 8) {
				uint64_t value; memcpy(&value, buffer + i, 8);
				int target = hash_find(&set->hash, value); if (target < 0) continue;
				struct link link;
				int entry_status = entry_at(p, offset + i, &link);
				if (entry_status) continue;
				uint64_t dict = dict_for_entry(p, index, link.entry, &link.keys);
				if (!dict) continue;
				if (expected && strcmp(expected, link.key)) continue;
				link.value = set->values[target]; link.dict = dict; link.module = target;
				link_add(links, &link);
			}
			offset += size;
		}
		free(buffer);
	}
	fclose(maps); return 0;
}
static int scan_modules(struct process *p, struct value_set *set, struct module_list *modules)
{
	char line[4096], permissions[8], path[1024], maps_path[64];
	FILE *maps; uint64_t start, end, inode;
	snprintf(maps_path, sizeof(maps_path), "/proc/%d/maps", p->pid);
	maps = fopen(maps_path, "r"); if (!maps) return -1;
	while (fgets(line, sizeof(line), maps)) {
		path[0] = '\0';
		if (sscanf(line, "%" SCNx64 "-%" SCNx64 " %7s %*s %*s %" SCNu64 " %s",
			   &start, &end, permissions, &inode, path) < 4 || strcmp(permissions, "rw-p")) continue;
		unsigned char *buffer = malloc(CHUNK_SIZE); if (!buffer) break;
		for (uint64_t offset = start; offset < end;) {
			size_t size = end - offset > CHUNK_SIZE ? CHUNK_SIZE : (size_t)(end - offset);
			if (read_memory(p, offset, buffer, size)) { offset += size; continue; }
			for (size_t i = 0; i + 8 <= size; i += 8) {
				uint64_t value; memcpy(&value, buffer + i, 8);
				int target = hash_find(&set->hash, value); if (target < 0) continue;
				for (size_t pre = 8; pre <= 24; pre += 16) {
					char name[128];
					if (type_name(p, offset + i + pre, name, sizeof(name))) continue;
					int m = module_add(modules, offset + i + pre, set->values[target], name);
					if (m >= 0) break;
				}
			}
			offset += size;
		}
		free(buffer);
	}
	fclose(maps); return 0;
}
static int inline_key_at(struct process *p, uint64_t type, uint64_t index,
			 char *name, size_t name_size)
{
	uint64_t keys, nentries, entry, key_object;
	unsigned char header[40];
	if (read_u64(p, type + 880, &keys) || !keys ||
	    read_memory(p, keys, header, sizeof(header))) return -1;
	memcpy(&nentries, header + 24, 8);
	if (index >= nentries || header[9] > 31) return -1;
	entry = keys + 32 + (1ULL << header[9]);
	if (header[10] == 0) entry += index * 24 + 8;
	else entry += index * 16;
	if (read_u64(p, entry, &key_object)) return -1;
	return unicode_string(p, key_object, name, name_size);
}
static int scan_inline_modules(struct process *p, struct value_set *set,
			       struct module_list *modules, struct link_list *links,
			       const char *expected)
{
	char line[4096], permissions[8], path[1024], maps_path[64];
	FILE *maps; uint64_t start, end, inode;
	snprintf(maps_path, sizeof(maps_path), "/proc/%d/maps", p->pid);
	maps = fopen(maps_path, "r"); if (!maps) return -1;
	while (fgets(line, sizeof(line), maps)) {
		path[0] = '\0';
		if (sscanf(line, "%" SCNx64 "-%" SCNx64 " %7s %*s %*s %" SCNu64 " %s",
			   &start, &end, permissions, &inode, path) < 4 || strcmp(permissions, "rw-p")) continue;
		unsigned char *buffer = malloc(CHUNK_SIZE); if (!buffer) break;
		for (uint64_t offset = start; offset < end;) {
			size_t size = end - offset > CHUNK_SIZE ? CHUNK_SIZE : (size_t)(end - offset);
			if (read_memory(p, offset, buffer, size)) { offset += size; continue; }
			for (size_t i = 0; i + 8 <= size; i += 8) {
				uint64_t value; memcpy(&value, buffer + i, 8);
				int target = hash_find(&set->hash, value); if (target < 0) continue;
				uint64_t occurrence = offset + i;
				for (size_t back = 8; back <= 2048 && occurrence >= back; back += 8) {
					uint64_t object = occurrence - back, type, basic_size;
					unsigned char values_header[4];
					if (read_u64(p, object + 8, &type) || type < 4096 ||
					    read_u64(p, type + 32, &basic_size) || basic_size < 16 ||
					    basic_size > 2048 || basic_size % 8 || back < basic_size + 8 ||
					    read_memory(p, object + basic_size, values_header, 4)) continue;
					uint64_t value_start = object + basic_size + 8;
					uint8_t capacity = values_header[0], used = values_header[1];
					uint8_t embedded = values_header[2], valid = values_header[3];
					if (embedded != 1 || valid != 1 || used > capacity || !capacity ||
					    occurrence < value_start || (occurrence - value_start) % 8 ||
					    (occurrence - value_start) / 8 >= capacity) continue;
					char name[128], inline_key[256];
					uint64_t value_index = (occurrence - value_start) / 8;
					if (inline_key_at(p, type, value_index, inline_key, sizeof(inline_key)) ||
					    strcmp(inline_key, expected) || type_name(p, object, name, sizeof(name))) continue;
					int module = module_add(modules, object, 0, name);
					struct link link = {0};
					link.value = set->values[target]; link.module = module;
					link_add(links, &link);
					break;
				}
			}
			offset += size;
		}
		free(buffer);
	}
	fclose(maps); return 0;
}
static int module_for_dict(struct module_list *modules, uint64_t dict)
{
	for (size_t i = 0; i < modules->count; ++i) if (modules->items[i].dict == dict) return (int)i;
	return -1;
}
static uint64_t *unique_values(uint64_t *values, size_t *count)
{
	struct value_set set; if (set_init(&set, values, *count)) return NULL;
	size_t out = 0;
	for (size_t i = 0; i < *count; ++i) if (hash_find(&set.hash, values[i]) == (int)i) values[out++] = values[i];
	*count = out; set_free(&set); return values;
}
static const char *dtype_name(uint32_t id)
{
	switch (id) {
	case 0: return "torch.uint8";
	case 1: return "torch.int8";
	case 2: return "torch.int16";
	case 3: return "torch.int32";
	case 4: return "torch.int64";
	case 5: return "torch.float16";
	case 6: return "torch.float32";
	case 7: return "torch.float64";
	case 11: return "torch.bool";
	case 15: return "torch.bfloat16";
	case 23: return "torch.float8_e5m2";
	case 24: return "torch.float8_e4m3fn";
	case 27: return "torch.float8_e8m0fnu";
	default: return "torch.unknown";
	}
}

static int parse_uuid(const char *text, uint8_t uuid[DUMPIT_GPU_UUID_SIZE])
{
	unsigned int digits = 0;
	int high = -1;
	if (!strncmp(text, "GPU-", 4)) text += 4;
	for (; *text; ++text) {
		int value;
		if (*text == '-') continue;
		if (*text >= '0' && *text <= '9') value = *text - '0';
		else if (*text >= 'a' && *text <= 'f') value = *text - 'a' + 10;
		else if (*text >= 'A' && *text <= 'F') value = *text - 'A' + 10;
		else return -1;
		if (high < 0) high = value;
		else {
			if (digits / 2 >= DUMPIT_GPU_UUID_SIZE) return -1;
			uuid[digits / 2] = (uint8_t)((high << 4) | value);
			high = -1;
		}
		++digits;
	}
	return digits == DUMPIT_GPU_UUID_SIZE * 2 && high < 0 ? 0 : -1;
}

static uint64_t process_start_time(pid_t pid)
{
	char path[64], buffer[4096], *cursor, *end;
	int fd;
	ssize_t size;
	unsigned long long start = 0;
	snprintf(path, sizeof(path), "/proc/%d/stat", pid);
	fd = open(path, O_RDONLY | O_CLOEXEC);
	if (fd < 0) return 0;
	size = read(fd, buffer, sizeof(buffer) - 1);
	close(fd);
	if (size <= 0) return 0;
	buffer[size] = '\0';
	end = strrchr(buffer, ')');
	if (!end || end[1] != ' ') return 0;
	cursor = end + 2;
	for (unsigned int field = 3; field < 22; ++field) {
		cursor = strchr(cursor, ' ');
		if (!cursor) return 0;
		++cursor;
	}
	return sscanf(cursor, "%llu", &start) == 1 ? start : 0;
}

static uint64_t process_namespace_pid(pid_t pid)
{
	char path[64], buffer[4096], *nspid, *last = NULL;
	int fd;
	ssize_t size;
	snprintf(path, sizeof(path), "/proc/%d/status", pid);
	fd = open(path, O_RDONLY | O_CLOEXEC);
	if (fd < 0) return 0;
	size = read(fd, buffer, sizeof(buffer) - 1);
	close(fd);
	if (size <= 0) return 0;
	buffer[size] = '\0';
	nspid = strstr(buffer, "\nNSpid:");
	if (!nspid) return (uint64_t)pid;
	nspid += 7;
	while (*nspid && *nspid != '\n') {
		while (isspace((unsigned char)*nspid)) ++nspid;
		last = nspid;
		while (isdigit((unsigned char)*nspid)) ++nspid;
	}
	return last ? strtoull(last, NULL, 10) : 0;
}

static int write_all(int fd, const unsigned char *data, size_t size)
{
	size_t done = 0;
	while (done < size) {
		ssize_t written = write(fd, data + done, size - done);
		if (written <= 0) return -1;
		done += (size_t)written;
	}
	return 0;
}

static int capture_payload(int device, const struct dumpit_gpu_select *selection,
			   pid_t pid, const struct hostram_tensor *tensor,
			   const char *path, unsigned char *buffer, size_t buffer_size,
			   struct dumpit_gpu_physical_extent **extents_out,
			   uint32_t *extent_count_out)
{
	struct dumpit_gpu_translate request = {0};
	struct dumpit_gpu_physical_extent *extents = NULL;
	uint64_t max_extents = tensor->bytes / 4096 + 2;
	int fd = -1, ret = -1;
	*extents_out = NULL;
	*extent_count_out = 0;
	if (!tensor->bytes || max_extents > UINT32_MAX) return -1;
	if (max_extents > 65536) max_extents = 65536;
	extents = calloc((size_t)max_extents, sizeof(*extents));
	if (!extents) return -1;
	request.gpu_va = tensor->gpu_va;
	request.length = tensor->bytes;
	request.pid = (uint32_t)pid;
	request.max_extents = (uint32_t)max_extents;
	request.extents = (uint64_t)(uintptr_t)extents;
	if (ioctl(device, DUMPIT_GPU_IOC_TRANSLATE, &request) || !request.extent_count)
		goto out;
	fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
	if (fd < 0) goto out;
	for (uint32_t i = 0; i < request.extent_count; ++i) {
		uint64_t done = 0;
		while (done < extents[i].length) {
			uint64_t physical = extents[i].physical_offset + done;
			uint64_t aligned = physical & ~UINT64_C(4095);
			size_t skip = (size_t)(physical - aligned);
			size_t wanted = extents[i].length - done < buffer_size - skip ?
				(size_t)(extents[i].length - done) : buffer_size - skip;
			size_t bytes = (skip + wanted + 4095) & ~(size_t)4095;
			ssize_t got;
			if (aligned > selection->readable_size ||
			    bytes > selection->readable_size - aligned) goto out;
			got = pread(device, buffer, bytes, (off_t)aligned);
			if (got != (ssize_t)bytes || write_all(fd, buffer + skip, wanted)) goto out;
			done += wanted;
		}
	}
	if (close(fd)) { fd = -1; goto out; }
	fd = -1;
	*extents_out = extents;
	*extent_count_out = request.extent_count;
	extents = NULL;
	ret = 0;
out:
	if (fd >= 0) { close(fd); unlink(path); }
	free(extents);
	return ret;
}

static void json_string(FILE *stream, const char *value)
{
	fputc('"', stream);
	for (const unsigned char *p = (const unsigned char *)value; *p; ++p) {
		if (*p == '"' || *p == '\\') fputc('\\', stream);
		fputc(*p, stream);
	}
	fputc('"', stream);
}

static int acquire_parameters(struct parameter *parameters, size_t count,
			      const char *directory, const char *uuid,
			      pid_t pid, const char *model_class,
			      bool have_load_evidence)
{
	struct gpu_metadata gpu;
	struct dumpit_gpu_select selection = {0};
	char nvidia_path[64], manifest_path[4096], payload_path[4096];
	unsigned char *buffer = NULL;
	size_t captured = 0, unmapped = 0, total_named = 0;
	uint64_t captured_bytes = 0, extent_total = 0;
	double started;
	int nvidia = -1, device = -1, ret = 1;
	FILE *manifest = NULL;
	if (gpu_metadata_select(uuid, 0, &gpu) || parse_uuid(gpu.uuid, selection.uuid)) {
		fprintf(stderr, "GPU selection failed\n");
		goto out;
	}
	snprintf(nvidia_path, sizeof(nvidia_path), "/dev/nvidia%u", gpu.minor_number);
	nvidia = open(nvidia_path, O_RDWR | O_CLOEXEC);
	device = open("/dev/" DUMPIT_GPU_DEVICE_NAME, O_RDONLY | O_CLOEXEC);
	if (nvidia < 0 || device < 0 ||
	    ioctl(device, DUMPIT_GPU_IOC_SELECT, &selection)) {
		perror("GPU device selection");
		goto out;
	}
	if (mkdir(directory, 0700)) {
		perror("create output directory");
		goto out;
	}
	if (snprintf(manifest_path, sizeof(manifest_path), "%s/runtime.jsonl", directory) >=
	    (int)sizeof(manifest_path)) goto out;
	{
		int fd = open(manifest_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
		if (fd < 0) { perror("create runtime manifest"); goto out; }
		manifest = fdopen(fd, "we");
		if (!manifest) { close(fd); goto out; }
	}
	buffer = malloc(16 * 1024 * 1024 + 4095);
	if (!buffer) goto out;
	for (size_t i = 0; i < count; ++i) {
		int duplicate = 0;
		if (parameters[i].module < 0 || !parameters[i].name[0]) continue;
		for (size_t j = 0; j < i; ++j)
			if (parameters[j].module >= 0 &&
			    !strcmp(parameters[j].name, parameters[i].name)) {
				duplicate = 1;
				break;
			}
		if (!duplicate) ++total_named;
	}
	{
		char total_text[32];
		dumpit_format_count(total_named, total_text, sizeof(total_text));
		dumpit_progress_row("UVM translation", "INFO",
			"GPU VA -> external allocation -> Blackwell PTE -> physical extents");
		dumpit_progress_row("Physical capture", "RUN", "0 / %s tensors", total_text);
	}
	started = dumpit_progress_now();
	fprintf(manifest,
		"{\"format\":\"dumpit-gpu-runtime-v1\",\"pid\":%" PRIu64
		",\"host_pid\":%d,\"start_time\":%" PRIu64
		",\"generation\":%" PRIu64 ",\"model_class\":",
		process_namespace_pid(pid), pid, process_start_time(pid), (uint64_t)time(NULL));
	json_string(manifest, model_class);
	fputs(",\"source_model\":null,\"recovery\":\"host-ram-cpython-uvm\""
		",\"evidence_origins\":{"
		"\"tensor_metadata\":{\"origin\":\"host_ram\",\"access\":\"/proc/PID/mem\""
		",\"objects\":[\"TensorImpl\",\"StorageImpl\",\"PyObject\"]},"
		"\"tensor_payloads\":{\"origin\":\"gpu_vram\",\"access\":\"dumpit_gpu\""
		",\"translation\":\"NVIDIA UVM PTE\",\"extent_field\":\"physical_extents\"},"
		"\"safetensors_container\":{\"origin\":\"regenerated\"", manifest);
	if (have_load_evidence)
		fputs(",\"original_header\":\"acquired_file_backed_ram\""
			",\"evidence_directory\":\"load-evidence\"}}}\n", manifest);
	else
		fputs(",\"original_header\":\"not_acquired\"}}}\n", manifest);
	for (size_t i = 0; i < count; ++i) {
		struct parameter *parameter = &parameters[i];
		const struct hostram_tensor *tensor = &parameter->tensor;
		char payload[32];
		struct dumpit_gpu_physical_extent *extents = NULL;
		uint32_t extent_count = 0;
		int duplicate = 0, mapped;
		if (parameter->module < 0 || !parameter->name[0]) continue;
		for (size_t j = 0; j < i; ++j)
			if (parameters[j].module >= 0 && !strcmp(parameters[j].name, parameter->name)) {
				duplicate = 1; break;
			}
		if (duplicate) continue;
		snprintf(payload, sizeof(payload), "%05zu.bin", captured + unmapped);
		snprintf(payload_path, sizeof(payload_path), "%s/%s", directory, payload);
		mapped = capture_payload(device, &selection, pid, tensor, payload_path,
					 buffer, 16 * 1024 * 1024, &extents, &extent_count) == 0;
		fprintf(manifest, "{\"tensor\":{\"name\":");
		json_string(manifest, parameter->name);
		fprintf(manifest,
			",\"kind\":\"parameter\",\"metadata_origin\":\"host_ram\""
			",\"payload_origin\":\"%s\",\"bytes\":%" PRIu64 ",\"shape\":[",
			mapped ? "gpu_vram" : "unavailable", tensor->bytes);
		for (uint32_t d = 0; d < tensor->ndim; ++d)
			fprintf(manifest, "%s%" PRIu64, d ? "," : "", tensor->dimensions[d]);
		fputs("],\"dtype\":", manifest);
		json_string(manifest, dtype_name(tensor->dtype_id));
		fputs(",\"stride\":[", manifest);
		for (uint32_t d = 0; d < tensor->ndim; ++d)
			fprintf(manifest, "%s%" PRIu64, d ? "," : "", tensor->strides[d]);
		fprintf(manifest,
			"],\"device\":\"cuda:0\",\"supported\":%s,",
			mapped ? "true" : "false");
		if (mapped) {
			fprintf(manifest, "\"payload\":\"%s\",\"gpu_va\":%" PRIu64
				",\"storage_va\":%" PRIu64 ",\"storage_offset\":%" PRIu64
				",\"storage_bytes\":%" PRIu64 ",\"gpu_uuid\":\"%s\",",
				payload, tensor->gpu_va, tensor->storage_va,
				tensor->gpu_va - tensor->storage_va, tensor->storage_bytes, gpu.uuid);
			++captured;
			captured_bytes += tensor->bytes;
			extent_total += extent_count;
		} else {
			fputs("\"reason\":\"UVM translation or physical read failed\",", manifest);
			++unmapped;
		}
		fprintf(manifest, "\"tensor_impl\":\"0x%" PRIx64
			"\",\"storage_impl\":\"0x%" PRIx64 "\",\"pyobj\":\"0x%" PRIx64 "\"",
			tensor->tensor_impl, tensor->storage_impl, tensor->pyobj);
		if (mapped) {
			fputs(",\"physical_extents\":[", manifest);
			for (uint32_t j = 0; j < extent_count; ++j)
				fprintf(manifest,
					"%s{\"gpu_va\":%" PRIu64 ",\"physical_offset\":%" PRIu64
					",\"length\":%" PRIu64 "}", j ? "," : "",
					(uint64_t)extents[j].gpu_va,
					(uint64_t)extents[j].physical_offset,
					(uint64_t)extents[j].length);
			fputs("]", manifest);
		}
		fputs("}}\n", manifest);
		free(extents);
		if ((captured + unmapped) % 128 == 0 || captured + unmapped == total_named) {
			char done_text[32], total_text[32], bytes_text[32], extents_text[32];
			dumpit_format_count(captured + unmapped, done_text, sizeof(done_text));
			dumpit_format_count(total_named, total_text, sizeof(total_text));
			dumpit_format_bytes(captured_bytes, bytes_text, sizeof(bytes_text));
			dumpit_format_count(extent_total, extents_text, sizeof(extents_text));
			dumpit_progress_row("Physical capture", "RUN",
				"%s / %s tensors | %s | %s extents | %.2fs",
				done_text, total_text, bytes_text, extents_text,
				dumpit_progress_now() - started);
		}
	}
	if (fclose(manifest)) { manifest = NULL; goto out; }
	manifest = NULL;
	{
		char captured_text[32], unmapped_text[32], bytes_text[32], extents_text[32];
		dumpit_format_count(captured, captured_text, sizeof(captured_text));
		dumpit_format_count(unmapped, unmapped_text, sizeof(unmapped_text));
		dumpit_format_bytes(captured_bytes, bytes_text, sizeof(bytes_text));
		dumpit_format_count(extent_total, extents_text, sizeof(extents_text));
		dumpit_progress_row("Physical capture", unmapped ? "FAIL" : "OK",
			"%s captured | %s unmapped | %s | %s extents | %.2fs",
			captured_text, unmapped_text, bytes_text, extents_text,
			dumpit_progress_now() - started);
	}
	ret = captured && !unmapped ? 0 : 1;
out:
	if (manifest) fclose(manifest);
	free(buffer);
	if (nvidia >= 0) close(nvidia);
	if (device >= 0) close(device);
	gpu_metadata_shutdown();
	return ret;
}

static int supported_python_abi(pid_t pid)
{
	char path[64], executable[4096];
	ssize_t length;
	snprintf(path, sizeof(path), "/proc/%d/exe", pid);
	length = readlink(path, executable, sizeof(executable) - 1);
	if (length <= 0) return 0;
	executable[length] = '\0';
	if (!strstr(executable, "python3.14")) {
		fprintf(stderr, "Unsupported CPython ABI: %s (expected python3.14)\n", executable);
		return 0;
	}
	return 1;
}

int dumpit_gpu_hostram_select_process(const struct dumpit_engine_list *engines,
				      pid_t requested_pid, bool have_requested_pid,
				      pid_t *pid)
{
	pid_t found = 0;
	size_t matches = 0;

	if (have_requested_pid) {
		*pid = requested_pid;
		return 0;
	}
	for (size_t i = 0; i < engines->count; ++i) {
		const struct dumpit_engine_info *engine = &engines->items[i];
		if (strcmp(engine->name, "vLLM") ||
		    !strstr(engine->command, "VLLM::EngineCore"))
			continue;
		found = (pid_t)engine->pid;
		++matches;
	}
	if (matches != 1) {
		if (!matches)
			fprintf(stderr, "No running vLLM EngineCore process found\n");
		else
			fprintf(stderr, "Found %zu vLLM EngineCore processes; use --pid to select one\n",
				matches);
		return -1;
	}
	*pid = found;
	return 0;
}

struct root_choice {
	uint64_t address;
	size_t count;
};

static int compare_roots(const void *left, const void *right)
{
	const struct root_choice *a = left, *b = right;
	if (a->count != b->count) return a->count < b->count ? 1 : -1;
	return a->address < b->address ? -1 : a->address != b->address;
}

int dumpit_gpu_hostram_acquire(pid_t pid, const char *output_directory,
			       const char *gpu_uuid, size_t model_index,
			       bool have_load_evidence)
{
	struct process p; struct dict_index index = {0}; struct module_list modules = {0};
	struct link_list candidates = {0};
	struct parameter *parameters;
	struct hostram_tensor *tensors;
	size_t count = 0;
	uint64_t host_bytes = 0;
	double started;
	char path[64];
	p.pid = pid;
	snprintf(path, sizeof(path), "/proc/%d/mem", p.pid);
	p.fd = open(path, O_RDONLY | O_CLOEXEC);
	if (p.fd < 0) { perror("open mem"); return 1; }
	if (!supported_python_abi(p.pid)) return 1;
	dumpit_progress_row("ABI validation", "OK", "CPython 3.14 | measured PyTorch layout");
	dumpit_progress_row("Tensor scan", "RUN", "Reading writable host mappings");
	started = dumpit_progress_now();
	if (hostram_scan_tensors(p.pid, &tensors, &count, &host_bytes) || !count) return 1;
	{
		char count_text[32], bytes_text[32], host_text[32];
		dumpit_format_count(count, count_text, sizeof(count_text));
		dumpit_format_bytes(host_bytes, bytes_text, sizeof(bytes_text));
		dumpit_format_count(host_bytes, host_text, sizeof(host_text));
		dumpit_progress_row("Tensor scan", "OK", "%s candidates | %s (%s bytes) | %.2fs",
			count_text, bytes_text, host_text, dumpit_progress_now() - started);
	}
	parameters = calloc(count, sizeof(*parameters));
	if (!parameters) return 1;
	for (size_t i = 0; i < count; ++i) {
		parameters[i].tensor = tensors[i];
		parameters[i].gpu_va = tensors[i].gpu_va;
		parameters[i].pyobj = tensors[i].pyobj;
		parameters[i].module = -1;
	}
	free(tensors);
	dumpit_progress_row("Dictionary index", "RUN", "Indexing parameter references");
	if (dict_index_build(&p, &index, parameters, count, &candidates)) return 1;
	{
		char dictionaries[32], references[32];
		dumpit_format_count(index.count, dictionaries, sizeof(dictionaries));
		dumpit_format_count(candidates.count, references, sizeof(references));
		dumpit_progress_row("Dictionary index", "OK", "%s dictionaries | %s parameter references",
			dictionaries, references);
	}
	size_t dict_count = 0; uint64_t *dicts = malloc((candidates.count + 1) * sizeof(*dicts));
	for (size_t i = 0; i < candidates.count; ++i) {
		candidates.items[i].dict = dict_for_entry(&p, &index,
			candidates.items[i].entry, &candidates.items[i].keys);
		if (candidates.items[i].dict) dicts[dict_count++] = candidates.items[i].dict;
	}
	unique_values(dicts, &dict_count);
	struct value_set dict_set; set_init(&dict_set, dicts, dict_count);
	struct link_list parent_links = {0};
	dumpit_progress_row("Parameter edges", "RUN", "Resolving _parameters dictionaries");
	scan_links(&p, &index, &dict_set, "_parameters", &parent_links);
	scan_split_links(&p, &index, &dict_set, "_parameters", &parent_links); set_free(&dict_set);
	{
		char dictionaries[32], links[32];
		dumpit_format_count(dict_count, dictionaries, sizeof(dictionaries));
		dumpit_format_count(parent_links.count, links, sizeof(links));
		dumpit_progress_row("Parameter edges", "OK", "%s candidate dictionaries | %s ownership links",
			dictionaries, links);
	}
	for (size_t i = 0; i < candidates.count; ++i) for (size_t j = 0; j < parent_links.count; ++j)
		if (parent_links.items[j].value == candidates.items[i].dict) {
			struct parameter *parameter = &parameters[candidates.items[i].module];
			if (parameter->key[0] && parameter->entry <= candidates.items[i].entry) continue;
			parameter->dict = candidates.items[i].dict;
			parameter->entry = candidates.items[i].entry;
			parameter->parent_dict = parent_links.items[j].dict;
			snprintf(parameter->key, sizeof(parameter->key), "%s", candidates.items[i].key);
		}
	size_t parent_count = parent_links.count; uint64_t *parents = malloc((parent_count + 1) * sizeof(*parents));
	for (size_t i = 0; i < parent_count; ++i) parents[i] = parent_links.items[i].dict;
	unique_values(parents, &parent_count);
	struct value_set parent_set; set_init(&parent_set, parents, parent_count);
	scan_modules(&p, &parent_set, &modules); set_free(&parent_set);
	struct link_list inline_parameters = {0};
	struct value_set inline_dict_set; set_init(&inline_dict_set, dicts, dict_count);
	scan_inline_modules(&p, &inline_dict_set, &modules, &inline_parameters, "_parameters"); set_free(&inline_dict_set);
	for (size_t i = 0; i < count; ++i) parameters[i].module = module_for_dict(&modules, parameters[i].parent_dict);
	for (size_t i = 0; i < candidates.count; ++i) if (parameters[candidates.items[i].module].module < 0)
		for (size_t j = 0; j < inline_parameters.count; ++j)
			if (inline_parameters.items[j].value == candidates.items[i].dict) {
				struct parameter *parameter = &parameters[candidates.items[i].module];
				parameter->dict = candidates.items[i].dict;
				parameter->entry = candidates.items[i].entry;
				parameter->module = inline_parameters.items[j].module;
				snprintf(parameter->key, sizeof(parameter->key), "%s", candidates.items[i].key);
				break;
			}
	{
		char module_text[32], inline_text[32];
		dumpit_format_count(modules.count, module_text, sizeof(module_text));
		dumpit_format_count(inline_parameters.count, inline_text, sizeof(inline_text));
		dumpit_progress_row("Parameter modules", "OK", "%s modules | %s inline owners",
			module_text, inline_text);
	}
	dumpit_progress_row("Module graph", "RUN", "Recovering parent paths");
	for (unsigned int depth = 0; depth < 16; ++depth) {
		struct link_list child_links = {0}, module_links = {0};
		size_t active_count = 0; uint64_t *active = malloc((modules.count + 1) * sizeof(*active));
		for (size_t i = 0; i < modules.count; ++i) if (modules.items[i].parent == UINT64_MAX && !modules.items[i].modules_dict)
			active[active_count++] = modules.items[i].address;
		if (!active_count) { free(active); break; }
		unique_values(active, &active_count); struct value_set active_set; set_init(&active_set, active, active_count);
		scan_links(&p, &index, &active_set, NULL, &child_links); set_free(&active_set);
		size_t md_count = child_links.count; uint64_t *md = malloc((md_count + 1) * sizeof(*md));
		for (size_t i = 0; i < md_count; ++i) md[i] = child_links.items[i].dict;
		unique_values(md, &md_count); struct value_set md_set; set_init(&md_set, md, md_count);
		scan_links(&p, &index, &md_set, "_modules", &module_links);
		scan_split_links(&p, &index, &md_set, "_modules", &module_links); set_free(&md_set);
		size_t pd_count = module_links.count; uint64_t *pd = malloc((pd_count + 1) * sizeof(*pd));
		for (size_t i = 0; i < pd_count; ++i) pd[i] = module_links.items[i].dict;
		unique_values(pd, &pd_count); struct value_set pd_set; set_init(&pd_set, pd, pd_count);
		size_t before = modules.count; scan_modules(&p, &pd_set, &modules); set_free(&pd_set);
		struct link_list inline_parents = {0};
		struct value_set inline_md_set; set_init(&inline_md_set, md, md_count);
		scan_inline_modules(&p, &inline_md_set, &modules, &inline_parents, "_modules"); set_free(&inline_md_set);
		unsigned int resolved = 0;
		for (size_t i = 0; i < child_links.count; ++i) {
			int child = child_links.items[i].module;
			uint64_t actual_child = active[child];
			int child_module = -1;
			for (size_t j = 0; j < modules.count; ++j) if (modules.items[j].address == actual_child) child_module = (int)j;
			if (child_module < 0) continue;
			for (size_t j = 0; j < module_links.count; ++j) if (module_links.items[j].value == child_links.items[i].dict) {
				int parent = module_for_dict(&modules, module_links.items[j].dict); if (parent < 0 || parent == child_module) continue;
				modules.items[child_module].modules_dict = child_links.items[i].dict;
				modules.items[child_module].parent_dict = module_links.items[j].dict;
				modules.items[child_module].parent = modules.items[parent].address;
				snprintf(modules.items[child_module].child_name,
					 sizeof(modules.items[child_module].child_name), "%s", child_links.items[i].key);
				++resolved;
				break;
			}
			if (modules.items[child_module].parent == UINT64_MAX)
				for (size_t j = 0; j < inline_parents.count; ++j)
					if (inline_parents.items[j].value == child_links.items[i].dict) {
						int parent = inline_parents.items[j].module; if (parent < 0 || parent == child_module) continue;
						modules.items[child_module].modules_dict = child_links.items[i].dict;
						modules.items[child_module].parent = modules.items[parent].address;
						snprintf(modules.items[child_module].child_name,
							 sizeof(modules.items[child_module].child_name), "%s", child_links.items[i].key);
						++resolved; break;
					}
		}
		{
			char label[40];
			snprintf(label, sizeof(label), "Module graph depth %u", depth);
			dumpit_progress_row(label, "OK", "%zu active | +%zu modules | %u resolved parents",
				active_count, modules.count - before, resolved);
		}
		free(active); free(md); free(pd); free(child_links.items); free(module_links.items); free(inline_parents.items);
		if (!resolved && modules.count == before) break;
	}
	size_t named = 0;
	const char *model_class = "unknown";
	for (size_t i = 0; i < count; ++i) {
		char name[2048]; snprintf(name, sizeof(name), "%s", parameters[i].key);
		int m = parameters[i].module; unsigned int steps = 0;
		while (m >= 0 && steps++ < 32) {
			struct module_rec *module = &modules.items[m];
			if (!module->child_name[0]) break;
			size_t child_length = strlen(module->child_name), name_length = strlen(name);
			if (child_length + 1 + name_length < sizeof(name)) {
				memmove(name + child_length + 1, name, name_length + 1);
				memcpy(name, module->child_name, child_length);
				name[child_length] = '.';
			}
			if (module->parent == UINT64_MAX) break;
			m = -1; for (size_t j = 0; j < modules.count; ++j) if (modules.items[j].address == module->parent) m = (int)j;
		}
		if (parameters[i].module >= 0 && name[0]) {
			int root = parameters[i].module;
			snprintf(parameters[i].name, sizeof(parameters[i].name), "%s", name);
			++named;
			while (root >= 0 && modules.items[root].parent != UINT64_MAX) {
				int parent = -1;
				for (size_t j = 0; j < modules.count; ++j)
					if (modules.items[j].address == modules.items[root].parent) parent = (int)j;
				if (parent < 0) break;
				root = parent;
			}
			parameters[i].root = root >= 0 ? modules.items[root].address : 0;
		}
	}
	{
		char named_text[32], total_text[32];
		dumpit_format_count(named, named_text, sizeof(named_text));
		dumpit_format_count(count, total_text, sizeof(total_text));
		{
			char module_text[32];
			dumpit_format_count(modules.count, module_text, sizeof(module_text));
			dumpit_progress_row("Parameter names", "OK", "%s / %s named | %s modules",
				named_text, total_text, module_text);
		}
	}
	if (!named) return 1;
	{
		struct root_choice *roots = calloc(named, sizeof(*roots));
		size_t root_count = 0;
		if (!roots) return 1;
		for (size_t i = 0; i < count; ++i) if (parameters[i].name[0]) {
			size_t root = 0;
			while (root < root_count && roots[root].address != parameters[i].root) ++root;
			if (root == root_count) roots[root_count++].address = parameters[i].root;
			++roots[root].count;
		}
		qsort(roots, root_count, sizeof(*roots), compare_roots);
		if (model_index >= root_count) {
			fprintf(stderr, "Model index %zu is unavailable; discovered %zu model roots\n",
				model_index, root_count);
			free(roots);
			return 1;
		}
		uint64_t selected_root = roots[model_index].address;
		free(roots);
		named = 0;
		for (size_t i = 0; i < count; ++i) if (parameters[i].name[0]) {
			if (parameters[i].root != selected_root) {
				parameters[i].name[0] = '\0';
				continue;
			}
			++named;
			if (!strcmp(model_class, "unknown")) {
				for (size_t j = 0; j < modules.count; ++j)
					if (modules.items[j].address == selected_root)
						model_class = modules.items[j].class_name;
			}
		}
		{
			char records[32];
			dumpit_format_count(named, records, sizeof(records));
			dumpit_progress_row("Model selection", "OK", "index %zu | %s records | root 0x%" PRIx64 " | %s",
				model_index, records, selected_root, model_class);
		}
	}
	return acquire_parameters(parameters, count, output_directory, gpu_uuid,
				  p.pid, model_class, have_load_evidence);
}
