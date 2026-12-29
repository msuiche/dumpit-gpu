// SPDX-License-Identifier: MIT
/*
 * Module Name: dumpit-gpu runtime metadata mapping
 * Abstract: Exact GPU-VA physical mapping and complete transformed-payload verification.
 * Author: Matt Suiche (@msuiche), 2026-12-28
 */
#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "format.h"
#include "progress.h"
#include "runtime_map.h"

#define RUNTIME_MAX_RECORDS 1000000U
#define RUNTIME_MAX_LINE (1024U * 1024U)
#define RUNTIME_MAX_EXTENTS 65536U
#define RUNTIME_MAX_TENSOR_BYTES (1ULL << 30)

static int read_at(int fd, uint64_t offset, void *data, size_t size,
		   uint64_t limit)
{
	size_t done = 0;

	if (offset > limit || size > limit - offset)
		return -1;
	while (done < size) {
		ssize_t got = pread(fd, (unsigned char *)data + done, size - done,
				    (off_t)(offset + done));
		if (got < 0 && errno == EINTR)
			continue;
		if (got <= 0)
			return -1;
		done += (size_t)got;
	}
	return 0;
}

static const char *json_value(const char *line, const char *key)
{
	char needle[96];
	const char *p = line;

	if (snprintf(needle, sizeof(needle), "\"%s\"", key) >= (int)sizeof(needle))
		return NULL;
	while ((p = strstr(p, needle)) != NULL) {
		const char *before = p;
		while (before > line && isspace((unsigned char)before[-1]))
			--before;
		if (before == line || before[-1] == '{' || before[-1] == ',') {
			p += strlen(needle);
			while (isspace((unsigned char)*p))
				++p;
			if (*p++ != ':')
				return NULL;
			while (isspace((unsigned char)*p))
				++p;
			return p;
		}
		p += strlen(needle);
	}
	return NULL;
}

static char *json_string(const char *line, const char *key, bool required)
{
	const char *p = json_value(line, key);
	char *out;
	size_t count = 0;

	if (!p) {
		if (required)
			fprintf(stderr, "Runtime metadata is missing string field %s\n", key);
		return NULL;
	}
	if (!strncmp(p, "null", 4) && !required)
		return NULL;
	if (*p++ != '"') {
		fprintf(stderr, "Runtime metadata field %s is not a string\n", key);
		return NULL;
	}
	out = malloc(strlen(p) + 1);
	if (!out)
		return NULL;
	while (*p && *p != '"') {
		unsigned char value = (unsigned char)*p++;
		if (value == '\\') {
			char escape = *p++;
			switch (escape) {
			case '"': case '\\': case '/': value = (unsigned char)escape; break;
			case 'b': value = '\b'; break;
			case 'f': value = '\f'; break;
			case 'n': value = '\n'; break;
			case 'r': value = '\r'; break;
			case 't': value = '\t'; break;
			default:
				free(out);
				return NULL;
			}
		}
		if (value < 0x20) {
			free(out);
			return NULL;
		}
		out[count++] = (char)value;
	}
	if (*p != '"') {
		free(out);
		return NULL;
	}
	out[count] = '\0';
	return out;
}

static int json_u64(const char *line, const char *key, uint64_t *value,
		    bool required)
{
	const char *p = json_value(line, key);
	char *end;
	unsigned long long parsed;

	if (!p) {
		if (required)
			fprintf(stderr, "Runtime metadata is missing integer field %s\n", key);
		return required ? -1 : 0;
	}
	errno = 0;
	parsed = strtoull(p, &end, 0);
	if (errno || end == p || (*end && *end != ',' && *end != '}' &&
	    !isspace((unsigned char)*end))) {
		fprintf(stderr, "Runtime metadata field %s is not an unsigned integer\n", key);
		return -1;
	}
	*value = parsed;
	return 0;
}

static int json_bool(const char *line, const char *key, bool *value)
{
	const char *p = json_value(line, key);

	if (!p)
		return -1;
	if (!strncmp(p, "true", 4)) {
		*value = true;
		return 0;
	}
	if (!strncmp(p, "false", 4)) {
		*value = false;
		return 0;
	}
	return -1;
}

static bool safe_payload_name(const char *name)
{
	const char *p;

	if (!name || !*name || *name == '.' || *name == '/')
		return false;
	for (p = name; *p; ++p)
		if (!isalnum((unsigned char)*p) && *p != '.' && *p != '_' && *p != '-')
			return false;
	return true;
}

static char *path_dirname(const char *path)
{
	const char *slash = strrchr(path, '/');

	if (!slash)
		return strdup(".");
	if (slash == path)
		return strdup("/");
	return strndup(path, (size_t)(slash - path));
}

static void free_manifest(struct runtime_manifest *manifest)
{
	for (size_t i = 0; i < manifest->count; ++i) {
		free(manifest->records[i].name);
		free(manifest->records[i].kind);
		free(manifest->records[i].payload);
		free(manifest->records[i].gpu_uuid);
		free(manifest->records[i].dtype);
		free(manifest->records[i].extents);
	}
	free(manifest->records);
	free(manifest->directory);
	free(manifest->source_model);
	free(manifest->model_class);
	memset(manifest, 0, sizeof(*manifest));
}

static int json_u64_array(const char *line, const char *key, uint64_t *values,
			  uint32_t *count)
{
	const char *p = json_value(line, key);
	uint32_t used = 0;

	if (!p || *p++ != '[')
		return -1;
	while (isspace((unsigned char)*p))
		++p;
	if (*p == ']') {
		*count = 0;
		return 0;
	}
	for (;;) {
		char *end;
		unsigned long long value;
		if (used >= DUMPIT_RUNTIME_MAX_DIMENSIONS)
			return -1;
		errno = 0;
		value = strtoull(p, &end, 0);
		if (errno || end == p)
			return -1;
		values[used++] = value;
		p = end;
		while (isspace((unsigned char)*p))
			++p;
		if (*p == ']') {
			*count = used;
			return 0;
		}
		if (*p++ != ',')
			return -1;
		while (isspace((unsigned char)*p))
			++p;
	}
}

static int parse_manifest(const char *path, struct runtime_manifest *manifest)
{
	FILE *file = NULL;
	char *line = NULL;
	size_t capacity = 0, count = 0, allocated = 0;
	ssize_t length;
	int ret = -1;

	file = fopen(path, "re");
	if (!file) {
		fprintf(stderr, "Open runtime metadata %s: %s\n", path, strerror(errno));
		goto out;
	}
	manifest->directory = path_dirname(path);
	if (!manifest->directory)
		goto out;
	length = getline(&line, &capacity, file);
	if (length <= 0 || (size_t)length > RUNTIME_MAX_LINE)
		goto out;
	{
		char *format = json_string(line, "format", true);
		bool valid = format && !strcmp(format, "dumpit-gpu-runtime-v1");
		free(format);
		if (!valid) {
			fprintf(stderr, "%s: unsupported runtime metadata format\n", path);
			goto out;
		}
	}
	manifest->source_model = json_string(line, "source_model", false);
	manifest->model_class = json_string(line, "model_class", false);
	if (json_u64(line, "pid", &manifest->pid, true) ||
	    json_u64(line, "start_time", &manifest->start_time, false) ||
	    json_u64(line, "generation", &manifest->generation, true))
		goto out;
	while ((length = getline(&line, &capacity, file)) > 0) {
		struct runtime_record *record;
		const char *object;

		if ((size_t)length > RUNTIME_MAX_LINE || count >= RUNTIME_MAX_RECORDS)
			goto out;
		object = strstr(line, "\"tensor\"");
		if (!object)
			continue;
		if (count == allocated) {
			size_t new_allocated = allocated ? allocated * 2 : 256;
			struct runtime_record *records = realloc(manifest->records,
				new_allocated * sizeof(*records));
			if (!records)
				goto out;
			memset(records + allocated, 0,
			       (new_allocated - allocated) * sizeof(*records));
			manifest->records = records;
			allocated = new_allocated;
		}
		record = &manifest->records[count];
		manifest->count = count + 1;
		record->name = json_string(object, "name", true);
		record->kind = json_string(object, "kind", true);
		if (!record->name || !record->kind || strcmp(record->kind, "parameter")) {
			record->supported = false;
			++count;
			continue;
		}
		if (json_bool(object, "supported", &record->supported) ||
		    json_u64(object, "bytes", &record->bytes, true))
			goto out;
		record->dtype = json_string(object, "dtype", false);
		if (json_u64_array(object, "shape", record->dimensions, &record->ndim))
			goto out;
		if (!record->supported) {
			++count;
			continue;
		}
		record->payload = json_string(object, "payload", true);
		record->gpu_uuid = json_string(object, "gpu_uuid", true);
		if (!safe_payload_name(record->payload) || !record->gpu_uuid ||
		    json_u64(object, "gpu_va", &record->gpu_va, true) ||
		    json_u64(object, "storage_va", &record->storage_va, true) ||
		    json_u64(object, "storage_bytes", &record->storage_bytes, true)) {
			fprintf(stderr, "%s: invalid tensor record %s\n", path, record->name);
			goto out;
		}
		if (record->bytes > record->storage_bytes ||
		    record->bytes > RUNTIME_MAX_TENSOR_BYTES)
			record->supported = false;
		++count;
	}
	if (ferror(file) || !count)
		goto out;
	ret = 0;
out:
	free(line);
	if (file)
		fclose(file);
	if (ret)
		free_manifest(manifest);
	return ret;
}

int dumpit_gpu_runtime_load(const char *path, struct runtime_manifest *manifest)
{
	return parse_manifest(path, manifest);
}

void dumpit_gpu_runtime_free(struct runtime_manifest *manifest)
{
	free_manifest(manifest);
}

static int selection_uuid(const struct dumpit_gpu_select *selection,
			  char output[64])
{
	return snprintf(output, 64,
		"GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-"
		"%02x%02x%02x%02x%02x%02x",
		selection->uuid[0], selection->uuid[1], selection->uuid[2], selection->uuid[3],
		selection->uuid[4], selection->uuid[5], selection->uuid[6], selection->uuid[7],
		selection->uuid[8], selection->uuid[9], selection->uuid[10], selection->uuid[11],
		selection->uuid[12], selection->uuid[13], selection->uuid[14], selection->uuid[15]);
}

static int proc_start_time(pid_t pid, uint64_t *start_time, uint64_t *namespace_pid)
{
	char path[64], buffer[4096];
	ssize_t bytes;
	int fd;

	snprintf(path, sizeof(path), "/proc/%d/stat", pid);
	fd = open(path, O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return -1;
	bytes = read(fd, buffer, sizeof(buffer) - 1);
	close(fd);
	if (bytes <= 0)
		return -1;
	buffer[bytes] = '\0';
	{
		char *end = strrchr(buffer, ')');
		char *cursor;
		unsigned long long start;

		if (!end || end[1] != ' ')
			return -1;
		cursor = end + 2;
		for (unsigned int field = 3; field < 22; ++field) {
			cursor = strchr(cursor, ' ');
			if (!cursor)
				return -1;
			++cursor;
		}
		if (sscanf(cursor, "%llu", &start) != 1)
			return -1;
		*start_time = start;
	}
	snprintf(path, sizeof(path), "/proc/%d/status", pid);
	fd = open(path, O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return -1;
	bytes = read(fd, buffer, sizeof(buffer) - 1);
	close(fd);
	if (bytes <= 0)
		return -1;
	buffer[bytes] = '\0';
	{
		char *nspid = strstr(buffer, "\nNSpid:");
		char *last = NULL;
		if (!nspid)
			return -1;
		nspid += 7;
		while (*nspid && *nspid != '\n') {
			while (isspace((unsigned char)*nspid))
				++nspid;
			last = nspid;
			while (isdigit((unsigned char)*nspid))
				++nspid;
		}
		if (!last || sscanf(last, "%llu", (unsigned long long *)namespace_pid) != 1)
			return -1;
	}
	return 0;
}

static int resolve_manifest_pid(struct runtime_manifest *manifest)
{
	uint64_t start, namespace_pid;

	manifest->host_pid = manifest->pid;
	if (!manifest->start_time)
		return 0;
	if (!proc_start_time((pid_t)manifest->pid, &start, &namespace_pid) &&
	    start == manifest->start_time && namespace_pid == manifest->pid)
		return 0;
	{
		DIR *proc = opendir("/proc");
		struct dirent *entry;
		uint64_t found = 0;

		if (!proc)
			return -1;
		while ((entry = readdir(proc)) != NULL) {
			uint64_t candidate;
			if (!isdigit((unsigned char)entry->d_name[0]))
				continue;
			candidate = strtoull(entry->d_name, NULL, 10);
			if (proc_start_time((pid_t)candidate, &start, &namespace_pid))
				continue;
			if (start == manifest->start_time && namespace_pid == manifest->pid) {
				if (found) {
					closedir(proc);
					fprintf(stderr, "Runtime metadata PID identity is ambiguous\n");
					return -1;
				}
				found = candidate;
			}
		}
		closedir(proc);
		if (!found) {
			fprintf(stderr, "Runtime metadata process is not running or identity changed\n");
			return -1;
		}
		manifest->host_pid = found;
	}
	return 0;
}

static int translate_records(int device, const struct dumpit_gpu_select *selection,
			     struct runtime_manifest *manifest)
{
	char uuid[64];

	selection_uuid(selection, uuid);
	for (size_t i = 0; i < manifest->count; ++i) {
		struct runtime_record *record = &manifest->records[i];
		struct dumpit_gpu_translate request = {0};

		if (!record->supported)
			continue;
		if (strcmp(record->gpu_uuid, uuid)) {
			fprintf(stderr, "%s: tensor GPU UUID does not match selected GPU\n",
				record->name);
			return -1;
		}
		request.pid = (uint32_t)manifest->host_pid;
		request.gpu_va = record->gpu_va;
		request.length = record->bytes;
		request.max_extents = record->bytes / 4096 + 1;
		if (request.max_extents > RUNTIME_MAX_EXTENTS)
			request.max_extents = RUNTIME_MAX_EXTENTS;
		request.extents = (uint64_t)(uintptr_t)NULL;
		record->extents = calloc(request.max_extents, sizeof(*record->extents));
		if (!record->extents)
			return -1;
		request.extents = (uint64_t)(uintptr_t)record->extents;
		if (ioctl(device, DUMPIT_GPU_IOC_TRANSLATE, &request)) {
			free(record->extents);
			record->extents = NULL;
			continue;
		}
		record->extent_count = request.extent_count;
		record->page_size = request.page_size;
		{
			struct dumpit_gpu_physical_extent *compact = realloc(
				record->extents, record->extent_count * sizeof(*record->extents));
			if (compact)
				record->extents = compact;
		}
	}
	return 0;
}

static int open_payload(const struct runtime_manifest *manifest,
			const struct runtime_record *record)
{
	char path[PATH_MAX];
	struct stat st;
	int fd;

	if (snprintf(path, sizeof(path), "%s/%s", manifest->directory,
		     record->payload) >= (int)sizeof(path))
		return -1;
	fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
	if (fd < 0)
		return -1;
	if (fstat(fd, &st) || !S_ISREG(st.st_mode) ||
	    (uint64_t)st.st_size != record->bytes) {
		close(fd);
		return -1;
	}
	return fd;
}

static int compare_record(int device, const struct dumpit_gpu_select *selection,
			  const struct runtime_manifest *expected_manifest,
			  const struct runtime_record *expected,
			  const struct runtime_record *mapped,
			  unsigned char *expected_data, unsigned char *actual,
			  size_t buffer_size, uint64_t *different)
{
	uint64_t expected_offset = 0;
	int fd = -1, ret = -1;

	*different = 0;
	fd = open_payload(expected_manifest, expected);
	if (fd < 0)
		return -1;
	for (uint32_t i = 0; i < mapped->extent_count; ++i) {
		const struct dumpit_gpu_physical_extent *extent = &mapped->extents[i];
		uint64_t done = 0;

		while (done < extent->length) {
			uint64_t physical = extent->physical_offset + done;
			uint64_t aligned = physical & ~UINT64_C(4095);
			size_t skip = (size_t)(physical - aligned);
			size_t wanted = extent->length - done < buffer_size - skip ?
				(size_t)(extent->length - done) : buffer_size - skip;
			size_t bytes = (skip + wanted + 4095) & ~((size_t)4095);

			if (read_at(fd, expected_offset, expected_data, wanted,
				    expected->bytes) ||
			    read_at(device, aligned, actual, bytes,
				    selection->readable_size))
				goto out;
			for (size_t j = 0; j < wanted; ++j)
				*different += expected_data[j] != actual[skip + j];
			expected_offset += wanted;
			done += wanted;
		}
	}
	if (expected_offset != expected->bytes)
		goto out;
	ret = 0;
out:
	close(fd);
	return ret;
}

static int allocate_buffers(unsigned char **expected, unsigned char **actual,
			    uint64_t read_size, size_t *buffer_size)
{
	*buffer_size = (size_t)read_size;
	*expected = malloc(*buffer_size);
	*actual = malloc(*buffer_size + 4095);
	return !*expected || !*actual ? -1 : 0;
}

bool dumpit_gpu_is_runtime_metadata(const char *path)
{
	size_t length = strlen(path);
	return length >= 6 && !strcmp(path + length - 6, ".jsonl");
}

int dumpit_gpu_runtime_verify(int device,
	const struct dumpit_gpu_select *selection, const char *manifest_path,
	uint64_t read_size)
{
	struct runtime_manifest manifest = {0};
	unsigned char *expected = NULL, *actual = NULL;
	size_t buffer_size;
	uint64_t matched = 0, mismatched = 0, unmapped = 0, compared = 0;
	int ret = 1;

	if (read_size < 8192 || parse_manifest(manifest_path, &manifest))
		goto out;
	{
		char tensors[32], generation[32];
		dumpit_format_count(manifest.count, tensors, sizeof(tensors));
		dumpit_format_count(manifest.generation, generation, sizeof(generation));
		dumpit_progress_row("Verification setup", "INFO",
			"%s tensors | namespace PID %" PRIu64 " | generation %s",
			tensors, manifest.pid, generation);
		dumpit_progress_row("Verification manifest", "INFO", "%s", manifest_path);
	}
	if (resolve_manifest_pid(&manifest) ||
	    translate_records(device, selection, &manifest) ||
	    allocate_buffers(&expected, &actual, read_size, &buffer_size))
		goto out;
	{
		uint64_t extents = 0;
		char extents_text[32];
		for (size_t i = 0; i < manifest.count; ++i)
			extents += manifest.records[i].extent_count;
		dumpit_format_count(extents, extents_text, sizeof(extents_text));
		dumpit_progress_row("UVM extent map", "OK", "%s physical extents resolved", extents_text);
	}
	for (size_t i = 0; i < manifest.count; ++i) {
		struct runtime_record *record = &manifest.records[i];
		uint64_t different = 0;
		char bytes[32];

		if (!record->supported || !record->extent_count) {
			++unmapped;
			continue;
		}
		if (compare_record(device, selection, &manifest, record, record,
				   expected, actual, buffer_size, &different))
			goto out;
		dumpit_format_bytes(record->bytes, bytes, sizeof(bytes));
		if (different) {
			++mismatched;
			fprintf(stderr, "MISMATCH  %-64s %10s  %12" PRIu64 " B\n",
			       record->name, bytes, different);
		} else {
			++matched;
		}
		compared += record->bytes;
		if ((matched + mismatched + unmapped) % 256 == 0) {
			char done[32], bytes[32];
			dumpit_format_count(matched + mismatched + unmapped, done, sizeof(done));
			dumpit_format_bytes(compared, bytes, sizeof(bytes));
			dumpit_progress_row("Verify payloads", "RUN", "%s tensors | %s compared", done, bytes);
		}
	}
	{
		char bytes[32], matched_text[32], mismatched_text[32], unmapped_text[32];
		dumpit_format_bytes(compared, bytes, sizeof(bytes));
		dumpit_format_count(matched, matched_text, sizeof(matched_text));
		dumpit_format_count(mismatched, mismatched_text, sizeof(mismatched_text));
		dumpit_format_count(unmapped, unmapped_text, sizeof(unmapped_text));
		dumpit_progress_row("Self-integrity", mismatched || unmapped ? "FAIL" : "OK",
			"%s matched | %s mismatched | %s unmapped | %s compared",
			matched_text, mismatched_text, unmapped_text, bytes);
	}
	if (mismatched) {
		fprintf(stderr, "VERIFY MISMATCH\n");
		ret = 3;
	} else if (unmapped || !matched) {
		fprintf(stderr, "VERIFY INCOMPLETE\n");
		ret = 1;
	} else {
		fprintf(stderr, "VERIFY OK\n");
		ret = 0;
	}
out:
	free(expected);
	free(actual);
	free_manifest(&manifest);
	return ret;
}

struct runtime_layer {
	uint64_t id;
	uint64_t changed;
	uint64_t compared;
};

static bool runtime_layer_id(const char *name, uint64_t *id)
{
	const char *prefix = !strncmp(name, "model.layers.", 13) ?
		name + 13 : !strncmp(name, "blk.", 4) ? name + 4 : NULL;
	char *end;
	unsigned long long value;

	if (!prefix)
		return false;
	value = strtoull(prefix, &end, 10);
	if (end == prefix || *end != '.')
		return false;
	*id = value;
	return true;
}

static struct runtime_layer *runtime_layer_get(struct runtime_layer **layers,
	size_t *count, size_t *capacity, uint64_t id)
{
	for (size_t i = 0; i < *count; ++i)
		if ((*layers)[i].id == id)
			return &(*layers)[i];
	if (*count == *capacity) {
		size_t new_capacity = *capacity ? *capacity * 2 : 64;
		struct runtime_layer *new_layers = realloc(*layers,
			new_capacity * sizeof(**layers));
		if (!new_layers)
			return NULL;
		*layers = new_layers;
		*capacity = new_capacity;
	}
	(*layers)[*count] = (struct runtime_layer){ .id = id };
	return &(*layers)[(*count)++];
}

static struct runtime_record *find_record(struct runtime_manifest *manifest,
					  const struct runtime_record *needle)
{
	for (size_t i = 0; i < manifest->count; ++i)
		if (!strcmp(manifest->records[i].name, needle->name) &&
		    !strcmp(manifest->records[i].kind, needle->kind))
			return &manifest->records[i];
	return NULL;
}

static void report_json_string(FILE *report, const char *string)
{
	fputc('"', report);
	for (const unsigned char *p = (const unsigned char *)string; *p; ++p) {
		if (*p == '"' || *p == '\\')
			fputc('\\', report);
		fputc(*p, report);
	}
	fputc('"', report);
}

int dumpit_gpu_runtime_diff(int device,
	const struct dumpit_gpu_select *selection, const char *target_manifest,
	const char *reference_manifest, const char *report_path, bool verbose,
	uint64_t read_size)
{
	struct runtime_manifest target = {0}, reference = {0};
	unsigned char *expected = NULL, *actual = NULL;
	size_t buffer_size;
	FILE *report = NULL;
	struct runtime_layer *layers = NULL;
	size_t layer_count = 0, layer_capacity = 0;
	uint64_t changed = 0, unchanged = 0, unmapped = 0, compared_bytes = 0;
	int ret = 1;

	if (read_size < 8192 || parse_manifest(target_manifest, &target) ||
	    parse_manifest(reference_manifest, &reference))
		goto out;
	printf("Runtime metadata provenance\n"
	       "  Target: %s\n  Base reference: %s\n"
	       "  Mapping: GPU VA -> external allocation -> Blackwell PTE -> physical extents\n"
	       "  Scope: mapped weight-payload provenance; activation/steering execution is not assessed.\n",
	       target_manifest, reference_manifest);
	if (resolve_manifest_pid(&target) ||
	    translate_records(device, selection, &target) ||
	    allocate_buffers(&expected, &actual, read_size, &buffer_size))
		goto out;
	if (report_path) {
		report = fopen(report_path, "we");
		if (!report)
			goto out;
		fputs("{\"mode\":\"base-reference-provenance\",\"representation\":\"runtime-metadata-v1\",\"tensors\":[\n", report);
	}
	{
		bool first = true;
		for (size_t i = 0; i < target.count; ++i) {
			struct runtime_record *record = &target.records[i];
			struct runtime_record *base = find_record(&reference, record);
			uint64_t different = 0;
			const char *status;
			char bytes[32], difference[32];

			if (!record->supported || !record->extent_count || !base ||
			    !base->supported || base->bytes != record->bytes) {
				++unmapped;
				continue;
			}
			if (compare_record(device, selection, &reference, base, record,
					   expected, actual, buffer_size, &different))
				goto out;
			status = different ? "changed" : "unchanged";
			if (different)
				++changed;
			else
				++unchanged;
			compared_bytes += record->bytes;
			{
				uint64_t layer_id;
				if (runtime_layer_id(record->name, &layer_id)) {
					struct runtime_layer *layer = runtime_layer_get(
						&layers, &layer_count, &layer_capacity, layer_id);
					if (!layer)
						goto out;
					++layer->compared;
					layer->changed += different != 0;
				}
			}
			dumpit_format_bytes(record->bytes, bytes, sizeof(bytes));
			dumpit_format_bytes(different, difference, sizeof(difference));
			if (verbose || different)
				printf("%-8s  %-64s %10s  %12s\n", status, record->name,
				       bytes, difference);
			if (report) {
				fprintf(report, "%s\n  {\"name\":", first ? "" : ",");
				report_json_string(report, record->name);
				fprintf(report, ",\"kind\":\"%s\",\"status\":\"%s\","
					"\"physical_offset\":%" PRIu64 ",\"payload_bytes\":%" PRIu64
					",\"different_bytes\":%" PRIu64,
					record->kind, status,
					(uint64_t)record->extents[0].physical_offset,
					record->bytes, different);
				fputs(",\"physical_extents\":[", report);
				for (uint32_t extent = 0; extent < record->extent_count; ++extent) {
					fprintf(report, "%s{\"gpu_va\":%" PRIu64
						",\"physical_offset\":%" PRIu64 ",\"length\":%" PRIu64 "}",
						extent ? "," : "",
						(uint64_t)record->extents[extent].gpu_va,
						(uint64_t)record->extents[extent].physical_offset,
						(uint64_t)record->extents[extent].length);
				}
				fputs("]}", report);
				first = false;
			}
		}
	}
	if (report) {
		fputs("\n],\"layers\":[", report);
		for (size_t i = 0; i < layer_count; ++i) {
			fprintf(report, "%s{\"layer\":%" PRIu64 ",\"changed\":%" PRIu64
				",\"compared\":%" PRIu64 "}", i ? "," : "",
				layers[i].id, layers[i].changed, layers[i].compared);
			if (layers[i].changed)
				printf("DIFF LAYER %" PRIu64 ": %" PRIu64 "/%" PRIu64
				       " compared tensors changed\n", layers[i].id,
				       layers[i].changed, layers[i].compared);
		}
		fprintf(report, "],\"summary\":{\"changed\":%" PRIu64
			",\"unchanged\":%" PRIu64 ",\"unmapped\":%" PRIu64
			",\"bytes_compared\":%" PRIu64 "}}\n",
			changed, unchanged, unmapped, compared_bytes);
		if (fclose(report)) {
			report = NULL;
			goto out;
		}
		report = NULL;
	}
	{
		char bytes[32];
		dumpit_format_bytes(compared_bytes, bytes, sizeof(bytes));
		printf("DIFF SUMMARY: %" PRIu64 " changed, %" PRIu64 " unchanged, %"
		       PRIu64 " unmapped; %s compared.\n", changed, unchanged, unmapped, bytes);
	}
	ret = 0;
out:
	if (report)
		fclose(report);
	free(expected);
	free(actual);
	free(layers);
	free_manifest(&target);
	free_manifest(&reference);
	return ret;
}
