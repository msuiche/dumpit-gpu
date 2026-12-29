// SPDX-License-Identifier: MIT
/*
 * Module Name: dumpit-gpu forensics
 * Abstract: GGUF parsing, automatic tensor mapping, integrity verification, and provenance diffs.
 * Author: Matt Suiche (@msuiche), 2026-12-27
 */
#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include "forensics.h"
#include "format.h"
#include "q8.h"
#include "runtime_map.h"

#define VRAM_PAGE_SIZE 4096ULL
#define GGUF_HEADER_LIMIT (16ULL * 1024 * 1024)
#define GGUF_INITIAL_READ 4096ULL
#define GGUF_DEFAULT_ALIGNMENT 32U
#define GGUF_MAX_TENSORS 1000000ULL
#define GGUF_MAX_METADATA 1000000ULL
#define GGUF_MAX_ARRAY_ITEMS 16777216ULL
#define GGUF_MAX_DIMENSIONS 64U
#define GGUF_DISPLAY_STRING_LIMIT 1024U
#define SAFETENSORS_HEADER_LIMIT (256ULL * 1024 * 1024)
#define LOCATE_PATTERN_LIMIT 4096U
#define LOCATE_PATTERN_MIN 16U
#define MAX_REPORTED_MISMATCHES 10U

enum gguf_result {
	GGUF_IO_ERROR = -1,
	GGUF_INVALID = 0,
	GGUF_VALID = 1,
	GGUF_INCOMPLETE = 2,
};

enum gguf_type {
	GGUF_TYPE_UINT8 = 0,
	GGUF_TYPE_INT8 = 1,
	GGUF_TYPE_UINT16 = 2,
	GGUF_TYPE_INT16 = 3,
	GGUF_TYPE_UINT32 = 4,
	GGUF_TYPE_INT32 = 5,
	GGUF_TYPE_FLOAT32 = 6,
	GGUF_TYPE_BOOL = 7,
	GGUF_TYPE_STRING = 8,
	GGUF_TYPE_ARRAY = 9,
	GGUF_TYPE_UINT64 = 10,
	GGUF_TYPE_INT64 = 11,
	GGUF_TYPE_FLOAT64 = 12,
};

struct gguf_string {
	const unsigned char *data;
	uint64_t length;
	bool present;
};

struct gguf_info {
	uint32_t version;
	uint64_t tensor_count;
	uint64_t data_offset;
	struct gguf_string architecture;
	struct gguf_string name;
	struct gguf_string basename;
	uint32_t alignment;
	bool alignment_present;
};

struct gguf_tensor {
	char *name;
	uint32_t dimensions_count;
	uint32_t type;
	uint64_t *dimensions;
	uint64_t elements;
	uint64_t offset;
	uint64_t file_offset;
	uint64_t payload_size;
};

struct gguf_cursor {
	const unsigned char *data;
	size_t size;
	size_t position;
};

struct extent {
	uint64_t file_offset;
	uint64_t vram_offset;
	uint64_t length;
};

static int read_file_at(int fd, const char *path, uint64_t offset,
			void *data, size_t size)
{
	size_t done = 0;

	while (done < size) {
		ssize_t got = pread(fd, (unsigned char *)data + done, size - done,
				    (off_t)(offset + done));
		if (got < 0) {
			if (errno == EINTR)
				continue;
			fprintf(stderr, "Read %s at disk offset 0x%" PRIx64
				": %s\n", path, offset + done, strerror(errno));
			return -1;
		}
		if (!got) {
			fprintf(stderr, "Short read from %s at disk offset 0x%"
				PRIx64 ": expected %zu more bytes\n",
				path, offset + done, size - done);
			return -1;
		}
		done += (size_t)got;
	}
	return 0;
}

static int read_vram(int device, const struct dumpit_gpu_select *selection,
		     uint64_t offset, void *data, size_t size, uint64_t read_size)
{
	size_t done = 0;

	if ((offset % VRAM_PAGE_SIZE) || (size % VRAM_PAGE_SIZE)) {
		fprintf(stderr, "Internal error: unaligned VRAM read\n");
		return -1;
	}
	if (offset > selection->readable_size ||
	    (uint64_t)size > selection->readable_size - offset) {
		fprintf(stderr, "VRAM read [0x%" PRIx64 ", 0x%" PRIx64
			") exceeds CE-readable VRAM size 0x%" PRIx64 "\n",
			offset, offset + (uint64_t)size,
			(uint64_t)selection->readable_size);
		return -1;
	}
	if (offset > INT64_MAX || (uint64_t)size > (uint64_t)INT64_MAX - offset) {
		fprintf(stderr, "VRAM read offset exceeds the lseek range\n");
		return -1;
	}
	if (lseek(device, (off_t)offset, SEEK_SET) < 0) {
		fprintf(stderr, "Seek VRAM to physical offset 0x%" PRIx64
			": %s\n", offset, strerror(errno));
		return -1;
	}

	while (done < size) {
		size_t wanted = size - done;
		size_t have = 0;

		if ((uint64_t)wanted > read_size)
			wanted = (size_t)read_size;
		while (have < wanted) {
			ssize_t got = read(device, (unsigned char *)data + done + have,
					   wanted - have);
			if (got < 0) {
				if (errno == EINTR)
					continue;
				fprintf(stderr, "Read VRAM at physical offset 0x%"
					PRIx64 ": %s\n", offset + done + have,
					strerror(errno));
				return -1;
			}
			if (!got) {
				fprintf(stderr, "Short VRAM read at physical offset 0x%"
					PRIx64 ": expected %zu more bytes\n",
					offset + done + have, wanted - have);
				return -1;
			}
			have += (size_t)got;
		}
		done += wanted;
	}
	return 0;
}

static int read_vram_payload(int device, const struct dumpit_gpu_select *selection,
			     uint64_t offset, void *data, size_t size,
			     uint64_t read_size)
{
	uint64_t aligned = offset & ~(VRAM_PAGE_SIZE - 1);
	size_t prefix = (size_t)(offset - aligned);
	size_t padded;
	unsigned char *buffer;
	int ret;

	if (!(offset % VRAM_PAGE_SIZE) && !(size % VRAM_PAGE_SIZE))
		return read_vram(device, selection, offset, data, size, read_size);
	if (!size || prefix > SIZE_MAX - size)
		return -1;
	padded = prefix + size;
	if (padded > SIZE_MAX - (VRAM_PAGE_SIZE - 1))
		return -1;
	padded = (padded + VRAM_PAGE_SIZE - 1) & ~(VRAM_PAGE_SIZE - 1);
	buffer = malloc(padded);
	if (!buffer) {
		perror("malloc unaligned VRAM read");
		return -1;
	}
	ret = read_vram(device, selection, aligned, buffer, padded, read_size);
	if (!ret)
		memcpy(data, buffer + prefix, size);
	free(buffer);
	return ret;
}

static enum gguf_result cursor_take(struct gguf_cursor *cursor, size_t size,
				    const unsigned char **data)
{
	if (size > cursor->size - cursor->position)
		return GGUF_INCOMPLETE;
	if (data)
		*data = cursor->data + cursor->position;
	cursor->position += size;
	return GGUF_VALID;
}

static enum gguf_result cursor_u32(struct gguf_cursor *cursor, uint32_t *value)
{
	const unsigned char *p;
	enum gguf_result result = cursor_take(cursor, 4, &p);

	if (result != GGUF_VALID)
		return result;
	*value = (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
		 ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
	return GGUF_VALID;
}

static enum gguf_result cursor_u64(struct gguf_cursor *cursor, uint64_t *value)
{
	const unsigned char *p;
	uint64_t low, high;
	enum gguf_result result = cursor_take(cursor, 8, &p);

	if (result != GGUF_VALID)
		return result;
	low = (uint64_t)p[0] | ((uint64_t)p[1] << 8) |
	      ((uint64_t)p[2] << 16) | ((uint64_t)p[3] << 24);
	high = (uint64_t)p[4] | ((uint64_t)p[5] << 8) |
	       ((uint64_t)p[6] << 16) | ((uint64_t)p[7] << 24);
	*value = low | (high << 32);
	return GGUF_VALID;
}

static enum gguf_result cursor_string(struct gguf_cursor *cursor,
				      struct gguf_string *string)
{
	uint64_t length;
	enum gguf_result result = cursor_u64(cursor, &length);

	if (result != GGUF_VALID)
		return result;
	if (length > GGUF_HEADER_LIMIT || length > SIZE_MAX)
		return GGUF_INVALID;
	string->length = length;
	result = cursor_take(cursor, (size_t)length, &string->data);
	if (result == GGUF_VALID)
		string->present = true;
	return result;
}

static bool gguf_key_is(const struct gguf_string *key, const char *name)
{
	size_t length = strlen(name);

	return key->length == length && !memcmp(key->data, name, length);
}

static int gguf_fixed_type_size(uint32_t type, size_t *size)
{
	switch (type) {
	case GGUF_TYPE_UINT8:
	case GGUF_TYPE_INT8:
	case GGUF_TYPE_BOOL:
		*size = 1;
		return 0;
	case GGUF_TYPE_UINT16:
	case GGUF_TYPE_INT16:
		*size = 2;
		return 0;
	case GGUF_TYPE_UINT32:
	case GGUF_TYPE_INT32:
	case GGUF_TYPE_FLOAT32:
		*size = 4;
		return 0;
	case GGUF_TYPE_UINT64:
	case GGUF_TYPE_INT64:
	case GGUF_TYPE_FLOAT64:
		*size = 8;
		return 0;
	default:
		return -1;
	}
}

static enum gguf_result gguf_skip_value(struct gguf_cursor *cursor, uint32_t type)
{
	struct gguf_string string;
	uint64_t count, i;
	uint32_t element_type;
	size_t element_size;
	enum gguf_result result;

	if (type == GGUF_TYPE_STRING) {
		memset(&string, 0, sizeof(string));
		return cursor_string(cursor, &string);
	}
	if (type != GGUF_TYPE_ARRAY) {
		if (gguf_fixed_type_size(type, &element_size))
			return GGUF_INVALID;
		return cursor_take(cursor, element_size, NULL);
	}

	result = cursor_u32(cursor, &element_type);
	if (result != GGUF_VALID)
		return result;
	result = cursor_u64(cursor, &count);
	if (result != GGUF_VALID)
		return result;
	if (count > GGUF_MAX_ARRAY_ITEMS || element_type == GGUF_TYPE_ARRAY)
		return GGUF_INVALID;
	if (element_type == GGUF_TYPE_STRING) {
		for (i = 0; i < count; ++i) {
			memset(&string, 0, sizeof(string));
			result = cursor_string(cursor, &string);
			if (result != GGUF_VALID)
				return result;
		}
		return GGUF_VALID;
	}
	if (gguf_fixed_type_size(element_type, &element_size))
		return GGUF_INVALID;
	if (count > SIZE_MAX / element_size)
		return GGUF_INVALID;
	return cursor_take(cursor, (size_t)count * element_size, NULL);
}

static enum gguf_result parse_gguf(const unsigned char *data, size_t size,
				   struct gguf_info *info)
{
	struct gguf_cursor cursor = { .data = data, .size = size };
	struct gguf_string key, value;
	uint64_t metadata_count, i, j;
	uint32_t magic, type;
	enum gguf_result result;
	size_t data_offset;

	memset(info, 0, sizeof(*info));
	result = cursor_u32(&cursor, &magic);
	if (result != GGUF_VALID)
		return result;
	if (magic != UINT32_C(0x46554747))
		return GGUF_INVALID;
	result = cursor_u32(&cursor, &info->version);
	if (result != GGUF_VALID)
		return result;
	if (info->version < 1 || info->version > 3)
		return GGUF_INVALID;
	if (info->version == 1) {
		uint32_t count;

		result = cursor_u32(&cursor, &count);
		if (result != GGUF_VALID)
			return result;
		info->tensor_count = count;
		result = cursor_u32(&cursor, &count);
		if (result != GGUF_VALID)
			return result;
		metadata_count = count;
	} else {
		result = cursor_u64(&cursor, &info->tensor_count);
		if (result != GGUF_VALID)
			return result;
		result = cursor_u64(&cursor, &metadata_count);
		if (result != GGUF_VALID)
			return result;
	}
	if (info->tensor_count > GGUF_MAX_TENSORS ||
	    metadata_count > GGUF_MAX_METADATA)
		return GGUF_INVALID;

	for (i = 0; i < metadata_count; ++i) {
		memset(&key, 0, sizeof(key));
		memset(&value, 0, sizeof(value));
		result = cursor_string(&cursor, &key);
		if (result != GGUF_VALID)
			return result;
		result = cursor_u32(&cursor, &type);
		if (result != GGUF_VALID)
			return result;
		if (type == GGUF_TYPE_STRING) {
			result = cursor_string(&cursor, &value);
			if (result != GGUF_VALID)
				return result;
			if (gguf_key_is(&key, "general.architecture"))
				info->architecture = value;
			else if (gguf_key_is(&key, "general.name"))
				info->name = value;
			else if (gguf_key_is(&key, "general.basename"))
				info->basename = value;
		} else if (!info->alignment_present &&
			   gguf_key_is(&key, "general.alignment") &&
			   type == GGUF_TYPE_UINT32) {
			result = cursor_u32(&cursor, &info->alignment);
			if (result != GGUF_VALID)
				return result;
			info->alignment_present = true;
		} else {
			result = gguf_skip_value(&cursor, type);
			if (result != GGUF_VALID)
				return result;
		}
	}

	if (!info->alignment_present)
		info->alignment = GGUF_DEFAULT_ALIGNMENT;
	if (!info->alignment || (info->alignment & (info->alignment - 1)))
		return GGUF_INVALID;
	for (i = 0; i < info->tensor_count; ++i) {
		struct gguf_string tensor_name;
		uint32_t dimensions, tensor_type;
		uint64_t dimension, tensor_offset;

		memset(&tensor_name, 0, sizeof(tensor_name));
		result = cursor_string(&cursor, &tensor_name);
		if (result != GGUF_VALID)
			return result;
		result = cursor_u32(&cursor, &dimensions);
		if (result != GGUF_VALID)
			return result;
		if (dimensions > GGUF_MAX_DIMENSIONS)
			return GGUF_INVALID;
		for (j = 0; j < dimensions; ++j) {
			result = cursor_u64(&cursor, &dimension);
			if (result != GGUF_VALID)
				return result;
		}
		result = cursor_u32(&cursor, &tensor_type);
		if (result != GGUF_VALID)
			return result;
		if (!(tensor_type <= 3 ||
		      (tensor_type >= 6 && tensor_type <= 30) ||
		      tensor_type == 34 || tensor_type == 35 ||
		      (tensor_type >= 39 && tensor_type <= 43) ||
		      tensor_type == 143))
			return GGUF_INVALID;
		result = cursor_u64(&cursor, &tensor_offset);
		if (result != GGUF_VALID)
			return result;
		if (tensor_offset % info->alignment)
			return GGUF_INVALID;
	}
	if (cursor.position > SIZE_MAX - ((size_t)info->alignment - 1))
		return GGUF_INVALID;
	data_offset = (cursor.position + info->alignment - 1) &
		      ~((size_t)info->alignment - 1);
	if (data_offset > cursor.size)
		return GGUF_INCOMPLETE;
	info->data_offset = data_offset;
	return GGUF_VALID;
}

static void free_gguf_tensors(struct gguf_tensor *tensors, uint64_t count)
{
	uint64_t i;

	if (!tensors)
		return;
	for (i = 0; i < count; ++i) {
		free(tensors[i].name);
		free(tensors[i].dimensions);
	}
	free(tensors);
}

static enum gguf_result parse_gguf_directory(const unsigned char *data, size_t size,
					     struct gguf_info *info,
					     struct gguf_tensor **tensors_out)
{
	struct gguf_cursor cursor = { .data = data, .size = size };
	struct gguf_tensor *tensors = NULL;
	uint64_t metadata_count, i, j;
	uint32_t magic, type;
	enum gguf_result result;

	*tensors_out = NULL;
	result = parse_gguf(data, size, info);
	if (result != GGUF_VALID)
		return result;
	result = cursor_u32(&cursor, &magic);
	if (result != GGUF_VALID)
		return result;
	result = cursor_u32(&cursor, &magic);
	if (result != GGUF_VALID)
		return result;
	if (info->version == 1) {
		uint32_t count;

		result = cursor_u32(&cursor, &count);
		if (result != GGUF_VALID)
			return result;
		result = cursor_u32(&cursor, &count);
		if (result != GGUF_VALID)
			return result;
		metadata_count = count;
	} else {
		uint64_t count;

		result = cursor_u64(&cursor, &count);
		if (result != GGUF_VALID)
			return result;
		result = cursor_u64(&cursor, &metadata_count);
		if (result != GGUF_VALID)
			return result;
	}
	for (i = 0; i < metadata_count; ++i) {
		struct gguf_string key;

		memset(&key, 0, sizeof(key));
		result = cursor_string(&cursor, &key);
		if (result != GGUF_VALID)
			return result;
		result = cursor_u32(&cursor, &type);
		if (result != GGUF_VALID)
			return result;
		result = gguf_skip_value(&cursor, type);
		if (result != GGUF_VALID)
			return result;
	}
	if (info->tensor_count > SIZE_MAX / sizeof(*tensors))
		return GGUF_INVALID;
	tensors = calloc((size_t)info->tensor_count, sizeof(*tensors));
	if (!tensors)
		return GGUF_IO_ERROR;
	for (i = 0; i < info->tensor_count; ++i) {
		struct gguf_string name;
		uint64_t elements = 1;

		memset(&name, 0, sizeof(name));
		result = cursor_string(&cursor, &name);
		if (result != GGUF_VALID)
			goto invalid;
		tensors[i].name = malloc((size_t)name.length + 1);
		if (!tensors[i].name)
			goto io_error;
		memcpy(tensors[i].name, name.data, (size_t)name.length);
		tensors[i].name[name.length] = '\0';
		result = cursor_u32(&cursor, &tensors[i].dimensions_count);
		if (result != GGUF_VALID)
			goto invalid;
		tensors[i].dimensions = calloc(tensors[i].dimensions_count,
					       sizeof(*tensors[i].dimensions));
		if (tensors[i].dimensions_count && !tensors[i].dimensions)
			goto io_error;
		for (j = 0; j < tensors[i].dimensions_count; ++j) {
			result = cursor_u64(&cursor, &tensors[i].dimensions[j]);
			if (result != GGUF_VALID)
				goto invalid;
			if (tensors[i].dimensions[j] &&
			    elements > UINT64_MAX / tensors[i].dimensions[j])
				goto invalid;
			elements *= tensors[i].dimensions[j];
		}
		tensors[i].elements = elements;
		result = cursor_u32(&cursor, &tensors[i].type);
		if (result != GGUF_VALID)
			goto invalid;
		result = cursor_u64(&cursor, &tensors[i].offset);
		if (result != GGUF_VALID)
			goto invalid;
		if (tensors[i].offset > UINT64_MAX - info->data_offset)
			goto invalid;
		tensors[i].file_offset = info->data_offset + tensors[i].offset;
	}
	*tensors_out = tensors;
	return GGUF_VALID;

io_error:
	free_gguf_tensors(tensors, info->tensor_count);
	return GGUF_IO_ERROR;
invalid:
	free_gguf_tensors(tensors, info->tensor_count);
	return GGUF_INVALID;
}

static enum gguf_result read_safetensors_file(int fd, const char *path,
					      uint64_t file_size,
					      uint64_t *data_offset,
					      uint64_t *header_size_out)
{
	unsigned char raw_size[8], *json = NULL;
	uint64_t header_size;
	size_t first = 0, last;
	enum gguf_result result = GGUF_INVALID;

	if (file_size < 16 || read_file_at(fd, path, 0, raw_size, sizeof(raw_size)))
		return GGUF_INVALID;
	header_size = 0;
	for (size_t i = 0; i < sizeof(raw_size); ++i)
		header_size |= (uint64_t)raw_size[i] << (i * 8);
	if (!header_size || header_size > SAFETENSORS_HEADER_LIMIT ||
	    header_size > file_size - sizeof(raw_size))
		return GGUF_INVALID;
	json = malloc((size_t)header_size + 1);
	if (!json)
		return GGUF_IO_ERROR;
	if (read_file_at(fd, path, sizeof(raw_size), json, (size_t)header_size))
		goto out;
	json[header_size] = '\0';
	while (first < header_size && isspace(json[first]))
		++first;
	last = (size_t)header_size;
	while (last > first && isspace(json[last - 1]))
		--last;
	if (last <= first || json[first] != '{' || json[last - 1] != '}' ||
	    !strstr((char *)json + first, "\"data_offsets\""))
		goto out;
	*data_offset = sizeof(raw_size) + header_size;
	*header_size_out = header_size;
	result = GGUF_VALID;
out:
	free(json);
	return result;
}

static enum gguf_result read_gguf_file(int fd, const char *path,
				       uint64_t file_size,
				       unsigned char *buffer,
				       struct gguf_info *info,
				       struct gguf_tensor **tensors_out)
{
	size_t wanted = GGUF_INITIAL_READ, have = 0;

	for (;;) {
		enum gguf_result result;

		if ((uint64_t)wanted > file_size)
			wanted = (size_t)file_size;
		if (wanted > have) {
			if (read_file_at(fd, path, have, buffer + have, wanted - have))
				return GGUF_IO_ERROR;
			have = wanted;
		}
		result = tensors_out ? parse_gguf_directory(buffer, wanted, info, tensors_out) :
			parse_gguf(buffer, wanted, info);
		if (result != GGUF_INCOMPLETE) {
			if (result == GGUF_VALID && tensors_out) {
				uint64_t i;

				for (i = 0; i < info->tensor_count; ++i) {
					if (i + 1 < info->tensor_count) {
						if ((*tensors_out)[i + 1].offset < (*tensors_out)[i].offset)
							return GGUF_INVALID;
						(*tensors_out)[i].payload_size =
							(*tensors_out)[i + 1].offset - (*tensors_out)[i].offset;
					} else {
						if ((*tensors_out)[i].file_offset > file_size)
							return GGUF_INVALID;
						(*tensors_out)[i].payload_size =
							file_size - (*tensors_out)[i].file_offset;
					}
				}
			}
			return result;
		}
		if ((uint64_t)wanted == file_size || wanted == GGUF_HEADER_LIMIT)
			return GGUF_INVALID;
		if (wanted > GGUF_HEADER_LIMIT / 2)
			wanted = GGUF_HEADER_LIMIT;
		else
			wanted *= 2;
	}
}

static enum gguf_result read_gguf_vram(int device,
				       const struct dumpit_gpu_select *selection,
				       uint64_t candidate, uint64_t available,
				       uint64_t read_size, unsigned char *buffer,
				       size_t capacity, struct gguf_info *info)
{
	uint64_t aligned_start = candidate & ~(VRAM_PAGE_SIZE - 1);
	size_t prefix = (size_t)(candidate - aligned_start);
	size_t wanted = GGUF_INITIAL_READ, padded_have = 0;

	if ((uint64_t)wanted > available)
		wanted = (size_t)available;
	for (;;) {
		size_t padded;
		enum gguf_result result;

		if (prefix > SIZE_MAX - wanted)
			return GGUF_INVALID;
		padded = prefix + wanted;
		if (padded > SIZE_MAX - (VRAM_PAGE_SIZE - 1))
			return GGUF_INVALID;
		padded = (padded + VRAM_PAGE_SIZE - 1) & ~(VRAM_PAGE_SIZE - 1);
		if (padded > capacity)
			return GGUF_INVALID;
		if (padded > padded_have) {
			if (read_vram(device, selection, aligned_start + padded_have,
				      buffer + padded_have, padded - padded_have,
				      read_size))
				return GGUF_IO_ERROR;
			padded_have = padded;
		}
		result = parse_gguf(buffer + prefix, wanted, info);
		if (result != GGUF_INCOMPLETE)
			return result;
		if ((uint64_t)wanted == available || wanted == GGUF_HEADER_LIMIT)
			return GGUF_INVALID;
		if (wanted > GGUF_HEADER_LIMIT / 2)
			wanted = GGUF_HEADER_LIMIT;
		else
			wanted *= 2;
		if ((uint64_t)wanted > available)
			wanted = (size_t)available;
	}
}

static void print_gguf_string(const char *label, const struct gguf_string *string)
{
	size_t i, displayed;

	if (!string->present)
		return;
	displayed = string->length < GGUF_DISPLAY_STRING_LIMIT ?
		(size_t)string->length : GGUF_DISPLAY_STRING_LIMIT;
	printf("  %s: \"", label);
	for (i = 0; i < displayed; ++i) {
		unsigned char c = string->data[i];

		if (c == '\\' || c == '"')
			printf("\\%c", c);
		else if (c >= 0x20 && c < 0x7f)
			putchar(c);
		else
			printf("\\x%02x", c);
	}
	printf("\"%s\n", string->length > displayed ? "..." : "");
}

int dumpit_gpu_scan(int device, const struct dumpit_gpu_select *selection,
		    uint64_t offset, uint64_t size, uint64_t read_size)
{
	static const unsigned char magic[] = { 'G', 'G', 'U', 'F' };
	unsigned char *scan_buffer = NULL, *header_buffer = NULL;
	uint64_t position, end, found = 0;
	size_t matched = 0;
	int ret = 1;

	if ((offset % VRAM_PAGE_SIZE) || (size % VRAM_PAGE_SIZE) || !size ||
	    offset > selection->readable_size ||
	    size > selection->readable_size - offset) {
		fprintf(stderr, "Invalid scan range\n");
		return 1;
	}
	scan_buffer = malloc((size_t)read_size);
	header_buffer = malloc(GGUF_HEADER_LIMIT + VRAM_PAGE_SIZE);
	if (!scan_buffer || !header_buffer) {
		perror("malloc scan buffers");
		goto out;
	}
	end = offset + size;
	for (position = offset; position < end;) {
		size_t wanted = end - position < read_size ?
			(size_t)(end - position) : (size_t)read_size;
		size_t i;

		if (read_vram(device, selection, position, scan_buffer, wanted,
			      read_size))
			goto out;
		for (i = 0; i < wanted; ++i) {
			static const size_t prefix[] = { 0, 1, 0, 0 };
			unsigned char c = scan_buffer[i];

			while (matched && c != magic[matched])
				matched = prefix[matched - 1];
			if (c == magic[matched])
				++matched;
			if (matched != sizeof(magic))
				continue;
			{
				uint64_t candidate = position + i - (sizeof(magic) - 1);
				uint64_t available = end - candidate;
				struct gguf_info info;
				enum gguf_result result;

				if (available > GGUF_HEADER_LIMIT)
					available = GGUF_HEADER_LIMIT;
				result = read_gguf_vram(device, selection, candidate,
							available, read_size, header_buffer,
							GGUF_HEADER_LIMIT + VRAM_PAGE_SIZE,
							&info);
				if (result == GGUF_IO_ERROR)
					goto out;
				if (result == GGUF_VALID) {
					++found;
					printf("GGUF header at physical VRAM offset 0x%"
					       PRIx64 "\n", candidate);
					printf("  version: %" PRIu32 "\n", info.version);
					printf("  tensor count: %" PRIu64 "\n",
					       info.tensor_count);
					print_gguf_string("architecture", &info.architecture);
					print_gguf_string("general.name", &info.name);
					print_gguf_string("general.basename", &info.basename);
					printf("  tensor data offset: 0x%" PRIx64
					       " (relative to GGUF header)\n", info.data_offset);
					printf("  tensor data physical VRAM offset: 0x%"
					       PRIx64 "\n", candidate + info.data_offset);
					if (fflush(stdout)) {
						perror("flush scan output");
						goto out;
					}
				}
			}
			matched = 0;
		}
		position += wanted;
	}
	if (!found)
		printf("No GGUF headers found in the requested VRAM range; "
		       "this does not mean no model exists.\n");
	else
		printf("Found %" PRIu64 " valid GGUF header(s).\n", found);
	ret = 0;
out:
	free(header_buffer);
	free(scan_buffer);
	return ret;
}

int dumpit_gpu_locate(int device, const struct dumpit_gpu_select *selection,
		      const char *path, uint64_t file_offset, uint64_t offset,
		      uint64_t size, uint64_t read_size)
{
	unsigned char pattern[LOCATE_PATTERN_LIMIT];
	unsigned char *buffer = NULL;
	size_t failure[LOCATE_PATTERN_LIMIT];
	size_t pattern_size, i, matched = 0;
	struct stat st;
	uint64_t position, file_size, matches = 0;
	int fd = -1, ret = 1;

	fd = open(path, O_RDONLY | O_CLOEXEC);
	if (fd < 0) {
		fprintf(stderr, "Open pattern %s: %s\n", path, strerror(errno));
		goto out;
	}
	if (fstat(fd, &st)) {
		fprintf(stderr, "Stat pattern %s: %s\n", path, strerror(errno));
		goto out;
	}
	if (!S_ISREG(st.st_mode) || st.st_size < 0) {
		fprintf(stderr, "%s: pattern input must be a regular file\n", path);
		goto out;
	}
	file_size = (uint64_t)st.st_size;
	if (file_offset > file_size || file_size - file_offset < LOCATE_PATTERN_MIN) {
		fprintf(stderr, "Pattern requires at least %u bytes at disk offset 0x%"
			PRIx64 "\n", LOCATE_PATTERN_MIN, file_offset);
		goto out;
	}
	pattern_size = file_size - file_offset < LOCATE_PATTERN_LIMIT ?
		(size_t)(file_size - file_offset) : LOCATE_PATTERN_LIMIT;
	if (read_file_at(fd, path, file_offset, pattern, pattern_size))
		goto out;
	failure[0] = 0;
	for (i = 1, matched = 0; i < pattern_size;) {
		if (pattern[i] == pattern[matched]) {
			failure[i++] = ++matched;
		} else if (matched) {
			matched = failure[matched - 1];
		} else {
			failure[i++] = 0;
		}
	}
	matched = 0;
	buffer = malloc((size_t)read_size);
	if (!buffer) {
		perror("malloc locate buffer");
		goto out;
	}
	for (position = offset; position < offset + size;) {
		size_t wanted = offset + size - position < read_size ?
			(size_t)(offset + size - position) : (size_t)read_size;

		if (read_vram(device, selection, position, buffer, wanted, read_size))
			goto out;
		for (i = 0; i < wanted; ++i) {
			while (matched && buffer[i] != pattern[matched])
				matched = failure[matched - 1];
			if (buffer[i] == pattern[matched])
				++matched;
			if (matched == pattern_size) {
				++matches;
				printf("Pattern match at physical VRAM offset 0x%" PRIx64
				       "\n", position + i + 1 - pattern_size);
				matched = failure[matched - 1];
			}
		}
		position += wanted;
	}
	printf("Pattern match count: %" PRIu64 "\n", matches);
	ret = matches ? 0 : 4;
out:
	free(buffer);
	if (fd >= 0)
		close(fd);
	return ret;
}

static int parse_map_number(char **cursor, uint64_t *value)
{
	char *start = *cursor;
	char *end;
	unsigned long long parsed;

	while (isspace((unsigned char)*start))
		++start;
	if (!*start || *start == '-')
		return -1;
	errno = 0;
	parsed = strtoull(start, &end, 0);
	if (errno || end == start)
		return -1;
	*cursor = end;
	*value = parsed;
	return 0;
}

static int load_map(const char *path, uint64_t file_size,
		    const struct dumpit_gpu_select *selection,
		    bool require_page_alignment,
		    struct extent **extents_out, size_t *count_out,
		    uint64_t *total_out)
{
	FILE *file;
	char *line = NULL;
	size_t line_capacity = 0, count = 0, capacity = 0;
	struct extent *extents = NULL;
	uint64_t total = 0;
	unsigned long line_number = 0;
	int ret = -1;

	file = fopen(path, "r");
	if (!file) {
		fprintf(stderr, "Open map %s: %s\n", path, strerror(errno));
		return -1;
	}
	for (;;) {
		char *cursor, *comment;
		struct extent extent;
		ssize_t length;

		errno = 0;
		length = getline(&line, &line_capacity, file);
		if (length < 0)
			break;
		++line_number;
		comment = strchr(line, '#');
		if (comment)
			*comment = '\0';
		cursor = line;
		while (isspace((unsigned char)*cursor))
			++cursor;
		if (!*cursor)
			continue;
		if (parse_map_number(&cursor, &extent.file_offset) ||
		    parse_map_number(&cursor, &extent.vram_offset) ||
		    parse_map_number(&cursor, &extent.length)) {
			fprintf(stderr, "%s:%lu: expected FILE_OFFSET VRAM_OFFSET LENGTH\n",
				path, line_number);
			goto out;
		}
		while (isspace((unsigned char)*cursor))
			++cursor;
		if (*cursor) {
			fprintf(stderr, "%s:%lu: unexpected trailing map data\n",
				path, line_number);
			goto out;
		}
		if (!extent.length || (require_page_alignment &&
		    ((extent.vram_offset % VRAM_PAGE_SIZE) ||
		     (extent.length % VRAM_PAGE_SIZE)))) {
			fprintf(stderr, "%s:%lu: VRAM offset and nonzero length must be "
				"4 KiB aligned for self-integrity maps\n", path, line_number);
			goto out;
		}
		if (extent.file_offset > file_size ||
		    extent.length > file_size - extent.file_offset) {
			fprintf(stderr, "%s:%lu: extent exceeds model file size\n",
				path, line_number);
			goto out;
		}
		if (extent.vram_offset > selection->readable_size ||
		    extent.length > selection->readable_size - extent.vram_offset) {
			fprintf(stderr, "%s:%lu: extent exceeds CE-readable VRAM\n",
				path, line_number);
			goto out;
		}
		if (UINT64_MAX - total < extent.length) {
			fprintf(stderr, "%s:%lu: mapped byte total overflows\n",
				path, line_number);
			goto out;
		}
		if (count == capacity) {
			size_t new_capacity = capacity ? capacity * 2 : 16;
			struct extent *new_extents;

			if (new_capacity < capacity ||
			    new_capacity > SIZE_MAX / sizeof(*extents)) {
				fprintf(stderr, "%s: too many extents\n", path);
				goto out;
			}
			new_extents = realloc(extents,
					      new_capacity * sizeof(*extents));
			if (!new_extents) {
				perror("realloc extent map");
				goto out;
			}
			extents = new_extents;
			capacity = new_capacity;
		}
		extents[count++] = extent;
		total += extent.length;
	}
	if (errno) {
		fprintf(stderr, "Read map %s: %s\n", path, strerror(errno));
		goto out;
	}
	if (!count) {
		fprintf(stderr, "%s: map contains no extents\n", path);
		goto out;
	}
	*extents_out = extents;
	*count_out = count;
	*total_out = total;
	extents = NULL;
	ret = 0;
out:
	free(extents);
	free(line);
	fclose(file);
	return ret;
}

static int compare_extents(int device,
			   const struct dumpit_gpu_select *selection,
			   int model_fd, const char *model_path,
			   const struct extent *extents, size_t extent_count,
			   uint64_t read_size)
{
	unsigned char *expected = NULL, *actual = NULL;
	uint64_t compared = 0, mismatches = 0;
	size_t i;
	int ret = 1;

	expected = malloc((size_t)read_size);
	actual = malloc((size_t)read_size);
	if (!expected || !actual) {
		perror("malloc verification buffers");
		goto out;
	}
	for (i = 0; i < extent_count; ++i) {
		const struct extent *extent = &extents[i];
		uint64_t done = 0;

		while (done < extent->length) {
			size_t wanted = extent->length - done < read_size ?
				(size_t)(extent->length - done) : (size_t)read_size;
			size_t vram_wanted = wanted;
			size_t j;

			if (vram_wanted % VRAM_PAGE_SIZE)
				vram_wanted = (vram_wanted + VRAM_PAGE_SIZE - 1) &
					      ~(VRAM_PAGE_SIZE - 1);
			if (read_file_at(model_fd, model_path,
					 extent->file_offset + done, expected, wanted) ||
		    read_vram_payload(device, selection, extent->vram_offset + done,
				      actual, vram_wanted, read_size))
				goto out;
			if (!memcmp(expected, actual, wanted))
				goto next_chunk;
			for (j = 0; j < wanted; ++j) {
				if (expected[j] == actual[j])
					continue;
				++mismatches;
				if (mismatches <= MAX_REPORTED_MISMATCHES)
					printf("Mismatch at disk offset 0x%" PRIx64
					       ", physical VRAM offset 0x%" PRIx64
					       ": expected 0x%02x, actual 0x%02x\n",
					       extent->file_offset + done + j,
					       extent->vram_offset + done + j,
					       expected[j], actual[j]);
			}
next_chunk:
			done += wanted;
			compared += wanted;
		}
	}
	{
		char compared_text[32];

		dumpit_format_bytes(compared, compared_text, sizeof(compared_text));
		printf("Weight verification: %s compared in %zu extent(s), "
		       "%" PRIu64 " mismatching byte(s).\n", compared_text,
		       extent_count, mismatches);
		printf("Scope: mapped weights only; activation/steering execution is not assessed.\n");
		if (mismatches) {
			printf("VERIFY MISMATCH\n");
			ret = 3;
		} else {
			printf("VERIFY OK: all %s mapped weight bytes match.\n", compared_text);
			ret = 0;
		}
	}
out:
	free(actual);
	free(expected);
	return ret;
}

#define GGML_TYPE_F32 0U
#define GGML_TYPE_F16 1U
#define GGML_TYPE_Q8_0 8U
#define GGML_TYPE_BF16 30U
#define GGML_Q8_0_BLOCK 32U
#define GGML_Q8_0_BYTES 34U

struct diff_layer {
	uint64_t id;
	uint64_t compared;
	uint64_t changed;
};

struct diff_context {
	int device;
	const struct dumpit_gpu_select *selection;
	const struct extent *extents;
	size_t extent_count;
	uint64_t target_data_offset;
	uint64_t vram_offset;
	uint64_t read_size;
	bool linear;
};

static int reference_type_size(uint32_t type, size_t *size)
{
	switch (type) {
	case GGML_TYPE_F32:
		*size = 4;
		return 0;
	case GGML_TYPE_F16:
	case GGML_TYPE_BF16:
		*size = 2;
		return 0;
	default:
		return -1;
	}
}

static int tensor_payload_size(const struct gguf_tensor *tensor, uint64_t *size)
{
	if (tensor->type == GGML_TYPE_Q8_0) {
		if (tensor->elements % GGML_Q8_0_BLOCK ||
		    tensor->elements / GGML_Q8_0_BLOCK > UINT64_MAX / GGML_Q8_0_BYTES)
			return -1;
		*size = tensor->elements / GGML_Q8_0_BLOCK * GGML_Q8_0_BYTES;
		return 0;
	}
	if (tensor->type == GGML_TYPE_F32) {
		if (tensor->elements > UINT64_MAX / 4)
			return -1;
		*size = tensor->elements * 4;
		return 0;
	}
	return -1;
}

static const struct gguf_tensor *find_tensor(const struct gguf_tensor *tensors,
					     uint64_t count, const char *name)
{
	uint64_t i;

	for (i = 0; i < count; ++i)
		if (!strcmp(tensors[i].name, name))
			return &tensors[i];
	return NULL;
}

static bool same_tensor_shape(const struct gguf_tensor *a,
			      const struct gguf_tensor *b)
{
	uint32_t a_count = a->dimensions_count, b_count = b->dimensions_count, i;

	while (a_count > 1 && a->dimensions[a_count - 1] == 1)
		--a_count;
	while (b_count > 1 && b->dimensions[b_count - 1] == 1)
		--b_count;
	if (a_count != b_count)
		return false;
	for (i = 0; i < a_count; ++i)
		if (a->dimensions[i] != b->dimensions[i])
			return false;
	return true;
}

static int map_coverage(const struct diff_context *context,
			const struct gguf_tensor *tensor, uint64_t payload_size)
{
	uint64_t i;

	if (context->linear)
		return 1;
	for (i = 0; i < context->extent_count; ++i) {
		const struct extent *extent = &context->extents[i];
		uint64_t start = tensor->file_offset;
		uint64_t end;

		if (start > UINT64_MAX - payload_size)
			return -1;
		end = start + payload_size;
		if (start >= extent->file_offset &&
		    start < extent->file_offset + extent->length)
			return end <= extent->file_offset + extent->length ? 1 : -1;
	}
	return 0;
}

static int read_target_payload(const struct diff_context *context,
			       uint64_t file_offset, void *data, size_t size)
{
	size_t done = 0;

	if (context->linear) {
		uint64_t relative;

		if (file_offset < context->target_data_offset)
			return -1;
		relative = file_offset - context->target_data_offset;
		if (relative > UINT64_MAX - context->vram_offset)
			return -1;
		return read_vram_payload(context->device, context->selection,
					 context->vram_offset + relative, data, size,
					 context->read_size);
	}
	while (done < size) {
		size_t i;
		bool found = false;

		for (i = 0; i < context->extent_count; ++i) {
			const struct extent *extent = &context->extents[i];
			uint64_t current = file_offset + done;
			uint64_t available, physical;
			size_t wanted;

			if (current < extent->file_offset ||
			    current >= extent->file_offset + extent->length)
				continue;
			available = extent->file_offset + extent->length - current;
			wanted = size - done;
			if ((uint64_t)wanted > available)
				wanted = (size_t)available;
			if ((uint64_t)wanted > context->read_size)
				wanted = (size_t)context->read_size;
			physical = extent->vram_offset + current - extent->file_offset;
			if (read_vram_payload(context->device, context->selection,
					      physical, (unsigned char *)data + done,
					      wanted, context->read_size))
				return -1;
			done += wanted;
			found = true;
			break;
		}
		if (!found) {
			fprintf(stderr, "Target map has a gap at file offset 0x%" PRIx64 "\n",
				file_offset + done);
			return -1;
		}
	}
	return 0;
}

static void print_json_string(FILE *file, const char *string)
{
	const unsigned char *p = (const unsigned char *)string;

	fputc('"', file);
	for (; *p; ++p) {
		switch (*p) {
		case '"':
		case '\\':
			fprintf(file, "\\%c", *p);
			break;
		case '\n':
			fputs("\\n", file);
			break;
		case '\r':
			fputs("\\r", file);
			break;
		case '\t':
			fputs("\\t", file);
			break;
		default:
			if (*p < 0x20)
				fprintf(file, "\\u%04x", *p);
			else
				fputc(*p, file);
		}
	}
	fputc('"', file);
}

static bool diff_layer_id(const char *name, uint64_t *layer)
{
	char *end;
	unsigned long long id;

	if (strncmp(name, "blk.", 4))
		return false;
	errno = 0;
	id = strtoull(name + 4, &end, 10);
	if (errno || end == name + 4 || *end != '.')
		return false;
	*layer = id;
	return true;
}

static struct diff_layer *diff_layer_get(struct diff_layer **layers,
					 size_t *count, size_t *capacity,
					 uint64_t id)
{
	size_t i;

	for (i = 0; i < *count; ++i)
		if ((*layers)[i].id == id)
			return &(*layers)[i];
	if (*count == *capacity) {
		size_t new_capacity = *capacity ? *capacity * 2 : 16;
		struct diff_layer *new_layers = realloc(*layers,
						 new_capacity * sizeof(**layers));
		if (!new_layers)
			return NULL;
		*layers = new_layers;
		*capacity = new_capacity;
	}
	(*layers)[*count] = (struct diff_layer){ .id = id };
	return &(*layers)[(*count)++];
}

static int compare_reference_tensor(const struct diff_context *context,
				    const struct gguf_tensor *target,
				    const struct gguf_tensor *reference,
				    int reference_fd, const char *reference_path,
				    unsigned char *reference_data,
				    unsigned char *expected, unsigned char *actual,
				    uint64_t *different_bytes)
{
	size_t reference_element_size, elements_per_chunk;
	uint64_t done_elements = 0, done_target_bytes = 0;

	if (reference_type_size(reference->type, &reference_element_size))
		return -1;
	elements_per_chunk = (size_t)context->read_size / 4;
	if (target->type == GGML_TYPE_Q8_0) {
		elements_per_chunk &= ~((size_t)GGML_Q8_0_BLOCK - 1);
		if (!elements_per_chunk)
			elements_per_chunk = GGML_Q8_0_BLOCK;
	}
	while (done_elements < target->elements) {
		size_t elements = target->elements - done_elements < elements_per_chunk ?
			(size_t)(target->elements - done_elements) : elements_per_chunk;
		size_t reference_bytes = elements * reference_element_size;
		size_t expected_bytes, j;

		if (target->type == GGML_TYPE_Q8_0) {
			size_t encoded_size;

			if (q8_0_encoded_size(elements, &encoded_size))
				return -1;
			expected_bytes = encoded_size;
		} else {
			expected_bytes = elements * 4;
		}
		if (read_file_at(reference_fd, reference_path,
				 reference->file_offset + done_elements * reference_element_size,
				 reference_data, reference_bytes) ||
		    read_target_payload(context,
					target->file_offset + done_target_bytes,
					actual, expected_bytes))
			return -1;
		if (target->type == GGML_TYPE_Q8_0) {
			if (q8_0_encode(reference_data, elements,
					(enum q8_type)reference->type,
					expected, expected_bytes))
				return -1;
		} else if (expected_bytes != reference_bytes) {
			return -1;
		} else {
			memcpy(expected, reference_data, expected_bytes);
		}
		for (j = 0; j < expected_bytes; ++j)
			*different_bytes += expected[j] != actual[j];
		done_elements += elements;
		done_target_bytes += expected_bytes;
	}
	return 0;
}

struct auto_pattern {
	uint64_t first;
	uint64_t physical;
	uint32_t next;
	uint32_t matches;
	uint8_t size;
	unsigned char signature[64];
};

static uint64_t auto_hash(uint64_t value, unsigned int shift)
{
	return (value * UINT64_C(11400714819323198485)) >> shift;
}

static int build_auto_map(int device, const struct dumpit_gpu_select *selection,
			  int target_fd, const char *target_path,
			  const struct gguf_info *info,
			  const struct gguf_tensor *tensors, uint64_t read_size,
			  struct extent **extents_out, size_t *count_out)
{
	struct auto_pattern *patterns = NULL;
	struct extent *extents = NULL;
	unsigned char *buffer = NULL;
	uint32_t *heads = NULL;
	uint64_t i, position, table_size = 1, unique = 0, ambiguous = 0, missing = 0;
	unsigned int shift;
	int ret = -1;

	if (info->tensor_count > UINT32_MAX || !info->alignment)
		return -1;
	while (table_size < info->tensor_count * 2) {
		if (table_size > UINT64_MAX / 2)
			goto out;
		table_size <<= 1;
	}
	if (table_size > SIZE_MAX / sizeof(*heads))
		goto out;
	shift = 0;
	while ((UINT64_C(1) << shift) < table_size)
		++shift;
	shift = 64 - shift;
	patterns = calloc((size_t)info->tensor_count, sizeof(*patterns));
	heads = malloc((size_t)table_size * sizeof(*heads));
	buffer = malloc((size_t)read_size + 63);
	extents = calloc((size_t)info->tensor_count, sizeof(*extents));
	if (!patterns || !heads || !buffer || !extents) {
		perror("malloc automatic mapping");
		goto out;
	}
	for (i = 0; i < table_size; ++i)
		heads[i] = UINT32_MAX;
	for (i = 0; i < info->tensor_count; ++i) {
		uint64_t payload_size, slot;

		payload_size = tensors[i].payload_size;
		if (payload_size < 16) {
			patterns[i].next = UINT32_MAX;
			continue;
		}
		patterns[i].size = payload_size < 64 ? (uint8_t)payload_size : 64;
		if (read_file_at(target_fd, target_path, tensors[i].file_offset,
				 patterns[i].signature, patterns[i].size))
			goto out;
		patterns[i].first = 0;
		for (size_t j = 0; j < 8; ++j)
			patterns[i].first |= (uint64_t)patterns[i].signature[j] << (j * 8);
		slot = auto_hash(patterns[i].first, shift);
		patterns[i].next = heads[slot];
		heads[slot] = (uint32_t)i;
	}
	for (position = 0; position < selection->readable_size;) {
		size_t wanted = selection->readable_size - position < read_size ?
			(size_t)(selection->readable_size - position) : (size_t)read_size;
		size_t carry = position ? 63 : 0, available, index;
		uint64_t aligned, base;

		if (carry)
			memcpy(buffer, buffer + (size_t)read_size - carry, carry);
		if (read_vram(device, selection, position, buffer + carry, wanted,
			      read_size))
			goto out;
		available = carry + wanted;
		base = position - carry;
		aligned = (position + info->alignment - 1) &
			~((uint64_t)info->alignment - 1);
		index = (size_t)(aligned - base);
		for (; index + 64 <= available; index += info->alignment) {
			uint64_t first = 0, candidate = base + index, slot;
			uint32_t pattern_index;

			for (size_t j = 0; j < 8; ++j)
				first |= (uint64_t)buffer[index + j] << (j * 8);
			slot = auto_hash(first, shift);
			pattern_index = heads[slot];
			while (pattern_index != UINT32_MAX) {
				struct auto_pattern *pattern = &patterns[pattern_index];

				if (pattern->first == first && pattern->size <= available - index &&
				    !memcmp(pattern->signature, buffer + index, pattern->size)) {
					if (!pattern->matches)
						pattern->physical = candidate;
					if (pattern->matches < 2)
						++pattern->matches;
				}
				pattern_index = pattern->next;
			}
		}
		position += wanted;
		if (position < selection->readable_size)
			memcpy(buffer + (size_t)read_size - 63,
			       buffer + available - 63, 63);
	}
	for (i = 0; i < info->tensor_count; ++i) {
		if (!patterns[i].size)
			continue;
		if (patterns[i].matches == 1) {
			extents[unique].length = tensors[i].payload_size;
			extents[unique].file_offset = tensors[i].file_offset;
			extents[unique].vram_offset = patterns[i].physical;
			++unique;
		} else if (patterns[i].matches > 1) {
			++ambiguous;
		} else {
			++missing;
		}
	}
	if (!unique) {
		fprintf(stderr, "Automatic map found no unique tensor signatures\n");
		goto out;
	}
	{
		char scanned_text[32];

		dumpit_format_bytes(selection->readable_size, scanned_text,
				    sizeof(scanned_text));
		printf("Automatic map: %" PRIu64 " unique, %" PRIu64 " ambiguous, %" PRIu64
		       " missing; scanned %s VRAM at %u-byte alignment.\n",
		       unique, ambiguous, missing, scanned_text, info->alignment);
	}
	*extents_out = extents;
	*count_out = (size_t)unique;
	extents = NULL;
	ret = 0;
out:
	free(extents);
	free(buffer);
	free(heads);
	free(patterns);
	return ret;
}

static int write_auto_map(const char *path, const struct extent *extents,
			  size_t count)
{
	FILE *file = fopen(path, "wx");
	size_t i;
	int ret = -1;

	if (!file) {
		fprintf(stderr, "Create automatic map %s: %s\n", path,
			strerror(errno));
		return -1;
	}
	fprintf(file, "# target GGUF file offset | physical VRAM offset | payload bytes\n");
	for (i = 0; i < count; ++i)
		fprintf(file, "0x%" PRIx64 " 0x%" PRIx64 " 0x%" PRIx64 "\n",
			extents[i].file_offset, extents[i].vram_offset,
			extents[i].length);
	if (!fflush(file) && !fsync(fileno(file)))
		ret = 0;
	if (fclose(file))
		ret = -1;
	if (ret)
		unlink(path);
	return ret;
}

int dumpit_gpu_diff(int device, const struct dumpit_gpu_select *selection,
		    const char *target_path, const char *reference_path,
		    const char *map_path, const char *map_out_path,
		    const char *report_path, bool auto_map, bool verbose,
		    uint64_t vram_offset, bool have_vram_offset,
		    uint64_t read_size)
{
	struct stat target_st, reference_st;
	struct gguf_info target_info = {0}, reference_info = {0};
	struct gguf_tensor *target_tensors = NULL, *reference_tensors = NULL;
	struct extent *extents = NULL;
	struct diff_layer *layers = NULL;
	struct diff_context context;
	unsigned char *target_header = NULL, *reference_header = NULL;
	unsigned char *reference_data = NULL, *expected = NULL, *actual = NULL;
	FILE *report = NULL;
	uint64_t i, compared = 0, changed = 0, unchanged = 0, unmapped = 0;
	uint64_t bytes_compared = 0, different_bytes_total = 0, total_map = 0;
	size_t extent_count = 0, layer_count = 0, layer_capacity = 0;
	int target_fd = -1, reference_fd = -1, ret = 1;
	bool report_complete = false;

	if (dumpit_gpu_is_runtime_metadata(target_path) ||
	    dumpit_gpu_is_runtime_metadata(reference_path)) {
		if (!dumpit_gpu_is_runtime_metadata(target_path) ||
		    !dumpit_gpu_is_runtime_metadata(reference_path) || !auto_map ||
		    map_path || map_out_path || have_vram_offset) {
			fprintf(stderr, "Runtime metadata diff requires two runtime.jsonl files and automatic mapping\n");
			return 1;
		}
		return dumpit_gpu_runtime_diff(device, selection, target_path,
			reference_path, report_path, verbose, read_size);
	}
	if ((!map_path && !auto_map && !have_vram_offset) || !read_size ||
	    read_size > SIZE_MAX / 2) {
		fprintf(stderr, "Invalid base-reference diff arguments\n");
		return 1;
	}
	target_fd = open(target_path, O_RDONLY | O_CLOEXEC);
	reference_fd = open(reference_path, O_RDONLY | O_CLOEXEC);
	if (target_fd < 0 || reference_fd < 0) {
		fprintf(stderr, "Open target/reference model: %s\n", strerror(errno));
		goto out;
	}
	if (fstat(target_fd, &target_st) || fstat(reference_fd, &reference_st) ||
	    !S_ISREG(target_st.st_mode) || !S_ISREG(reference_st.st_mode) ||
	    target_st.st_size < 0 || reference_st.st_size < 0) {
		fprintf(stderr, "Target and reference must be regular GGUF files\n");
		goto out;
	}
	target_header = malloc(GGUF_HEADER_LIMIT);
	reference_header = malloc(GGUF_HEADER_LIMIT);
	if (!target_header || !reference_header) {
		perror("malloc GGUF headers");
		goto out;
	}
	{
		enum gguf_result target_result = read_gguf_file(
			target_fd, target_path, (uint64_t)target_st.st_size,
			target_header, &target_info, &target_tensors);
		enum gguf_result reference_result = read_gguf_file(
			reference_fd, reference_path, (uint64_t)reference_st.st_size,
			reference_header, &reference_info, &reference_tensors);

		if (target_result != GGUF_VALID || reference_result != GGUF_VALID) {
			fprintf(stderr, "Both --target and --diff inputs must be valid GGUF models\n");
			goto out;
		}
	}
	printf("Target GGUF: version %" PRIu32 ", %" PRIu64 " tensors\n",
	       target_info.version, target_info.tensor_count);
	print_gguf_string("architecture", &target_info.architecture);
	print_gguf_string("name", &target_info.name);
	printf("Reference GGUF: version %" PRIu32 ", %" PRIu64 " tensors\n",
	       reference_info.version, reference_info.tensor_count);
	print_gguf_string("architecture", &reference_info.architecture);
	print_gguf_string("name", &reference_info.name);
	printf("Scope: mapped weight-payload provenance; activation/steering execution is not assessed.\n");
	if (auto_map) {
		if (build_auto_map(device, selection, target_fd, target_path,
				   &target_info, target_tensors, read_size,
				   &extents, &extent_count))
			goto out;
		if (map_out_path && write_auto_map(map_out_path, extents, extent_count))
			goto out;
	} else if (map_path && load_map(map_path, (uint64_t)target_st.st_size, selection,
					false, &extents, &extent_count, &total_map))
		goto out;
	context = (struct diff_context){
		.device = device,
		.selection = selection,
		.extents = extents,
		.extent_count = extent_count,
		.target_data_offset = target_info.data_offset,
		.vram_offset = vram_offset,
		.read_size = read_size,
		.linear = !map_path && !auto_map,
	};
	reference_data = malloc((size_t)read_size);
	expected = malloc((size_t)read_size * 2);
	actual = malloc((size_t)read_size * 2);
	if (!reference_data || !expected || !actual) {
		perror("malloc reference comparison buffers");
		goto out;
	}
	if (report_path) {
		report = fopen(report_path, "wx");
		if (!report) {
			fprintf(stderr, "Create report %s: %s\n", report_path,
				strerror(errno));
			goto out;
		}
		fprintf(report, "{\n  \"mode\": \"base-reference\",\n  \"target\": ");
		print_json_string(report, target_path);
		fprintf(report, ",\n  \"reference\": ");
		print_json_string(report, reference_path);
		fprintf(report, ",\n  \"common_payload\": \"Q8_0\",\n  \"tensors\": [\n");
	}
	printf("Base-reference provenance\n"
	       "  Target: %s (%" PRIu64 " tensors)\n"
	       "  Reference: %s (%" PRIu64 " tensors)\n"
	       "  Comparison: complete payloads at deterministic Q8_0\n"
	       "%-9s %-44s %16s %16s\n",
	       target_path, target_info.tensor_count,
	       reference_path, reference_info.tensor_count,
	       "STATUS", "TENSOR", "PAYLOAD_BYTES", "DIFFERENT");
	for (i = 0; i < target_info.tensor_count; ++i) {
		const struct gguf_tensor *target = &target_tensors[i];
		const struct gguf_tensor *reference;
		uint64_t payload_size, different_bytes = 0, layer_id;
		int coverage;
		bool is_changed;
		struct diff_layer *layer = NULL;

		if (tensor_payload_size(target, &payload_size)) {
			fprintf(stderr, "Unsupported target type %u for tensor %s; "
				"base-reference mode supports Q8_0 and F32 targets\n",
				target->type, target->name);
			goto out;
		}
		coverage = map_coverage(&context, target, payload_size);
		if (coverage < 0) {
			fprintf(stderr, "Target tensor %s is only partially mapped\n",
				target->name);
			goto out;
		}
		if (!coverage) {
			++unmapped;
			continue;
		}
		reference = find_tensor(reference_tensors, reference_info.tensor_count,
					target->name);
		if (!reference) {
			fprintf(stderr, "Reference has no tensor named %s\n", target->name);
			goto out;
		}
		if (!same_tensor_shape(target, reference)) {
			fprintf(stderr, "Reference shape mismatch for tensor %s\n",
				target->name);
			goto out;
		}
		if (!((target->type == GGML_TYPE_Q8_0 &&
		       (reference->type == GGML_TYPE_F32 ||
			reference->type == GGML_TYPE_F16 ||
			reference->type == GGML_TYPE_BF16)) ||
		      (target->type == GGML_TYPE_F32 &&
		       reference->type == GGML_TYPE_F32))) {
			fprintf(stderr, "Unsupported reference/target type pair %u -> %u "
				"for tensor %s\n", reference->type, target->type,
				target->name);
			goto out;
		}
		if (compare_reference_tensor(&context, target, reference, reference_fd,
					     reference_path, reference_data, expected,
					     actual, &different_bytes))
			goto out;
		is_changed = different_bytes != 0;
		++compared;
		bytes_compared += payload_size;
		different_bytes_total += different_bytes;
		if (is_changed)
			++changed;
		else
			++unchanged;
		if (diff_layer_id(target->name, &layer_id)) {
			layer = diff_layer_get(&layers, &layer_count, &layer_capacity,
					       layer_id);
			if (!layer) {
				perror("realloc layer report");
				goto out;
			}
			++layer->compared;
			layer->changed += is_changed;
		}
		{
			char payload_text[32], difference_text[32];

			dumpit_format_bytes(payload_size, payload_text, sizeof(payload_text));
			dumpit_format_bytes(different_bytes, difference_text,
					    sizeof(difference_text));
			if (is_changed || verbose)
				printf("%-9s %-44s %16s %16s\n",
				       is_changed ? "CHANGED" : "OK", target->name,
				       payload_text, difference_text);
		}
		if (report) {
			fprintf(report, "%s    {\"name\": ", compared > 1 ? ",\n" : "\n");
			print_json_string(report, target->name);
			fprintf(report, ", \"type\": %u, \"elements\": %" PRIu64
				", \"bytes\": %" PRIu64 ", \"different_bytes\": %" PRIu64
				", \"status\": \"%s\"}", target->type, target->elements,
				payload_size, different_bytes,
				is_changed ? "changed" : "unchanged");
		}
	}
	if (report) {
		size_t j;

		fprintf(report, "\n  ],\n  \"unmapped_tensors\": %" PRIu64
			",\n  \"layers\": [\n", unmapped);
		for (j = 0; j < layer_count; ++j) {
			fprintf(report, "%s    {\"layer\": %" PRIu64
				", \"compared_tensors\": %" PRIu64
				", \"changed_tensors\": %" PRIu64 "}",
				j ? ",\n" : "", layers[j].id, layers[j].compared,
				layers[j].changed);
		}
		fprintf(report, "\n  ],\n  \"summary\": {\"compared_tensors\": %" PRIu64
			", \"changed_tensors\": %" PRIu64
			", \"unchanged_tensors\": %" PRIu64
			", \"bytes_compared\": %" PRIu64
			", \"different_bytes\": %" PRIu64 "}\n}\n",
			compared, changed, unchanged, bytes_compared,
			different_bytes_total);
		if (fflush(report) || fsync(fileno(report)))
			goto out;
		report_complete = true;
	}
	for (i = 0; i < layer_count; ++i)
		if (layers[i].changed)
			printf("DIFF LAYER %" PRIu64 ": %" PRIu64 "/%" PRIu64
			       " compared tensors changed\n", layers[i].id,
			       layers[i].changed, layers[i].compared);
	{
		char bytes_text[32], different_text[32];

		dumpit_format_bytes(bytes_compared, bytes_text, sizeof(bytes_text));
		dumpit_format_bytes(different_bytes_total, different_text,
				    sizeof(different_text));
		printf("DIFF SUMMARY: %" PRIu64 " compared, %" PRIu64 " changed, %" PRIu64
		       " unchanged, %" PRIu64 " unmapped; %s compared, %s different.\n",
		       compared, changed, unchanged, unmapped, bytes_text,
		       different_text);
	}
	ret = 0;
out:
	if (report) {
		if (fclose(report))
			ret = 1;
		if (ret && !report_complete)
			unlink(report_path);
	}
	free(layers);
	free(actual);
	free(expected);
	free(reference_data);
	free(extents);
	free_gguf_tensors(target_tensors, target_info.tensor_count);
	free_gguf_tensors(reference_tensors, reference_info.tensor_count);
	free(target_header);
	free(reference_header);
	if (target_fd >= 0)
		close(target_fd);
	if (reference_fd >= 0)
		close(reference_fd);
	return ret;
}

int dumpit_gpu_verify(int device, const struct dumpit_gpu_select *selection,
		      const char *path, const char *map_path,
		      uint64_t vram_offset, uint64_t size, bool have_size,
		      uint64_t read_size, uint64_t file_offset,
		      bool have_file_offset, const char *map_out_path,
		      bool auto_map)
{
	struct stat st;
	struct extent *extents = NULL, linear;
	struct gguf_tensor *target_tensors = NULL;
	struct gguf_info info;
	unsigned char *header_buffer = NULL;
	uint64_t file_size, total;
	size_t extent_count;
	int fd = -1, ret = 1;

	if (dumpit_gpu_is_runtime_metadata(path)) {
		if (!auto_map || map_path || map_out_path || have_file_offset ||
		    vram_offset || have_size) {
			fprintf(stderr, "Runtime metadata verification requires runtime.jsonl and automatic mapping\n");
			return 1;
		}
		return dumpit_gpu_runtime_verify(device, selection, path, read_size);
	}
	fd = open(path, O_RDONLY | O_CLOEXEC);
	if (fd < 0) {
		fprintf(stderr, "Open model %s: %s\n", path, strerror(errno));
		goto out;
	}
	if (fstat(fd, &st)) {
		fprintf(stderr, "Stat model %s: %s\n", path, strerror(errno));
		goto out;
	}
	if (!S_ISREG(st.st_mode) || st.st_size < 0) {
		fprintf(stderr, "%s: verification input must be a regular file\n", path);
		goto out;
	}
	file_size = (uint64_t)st.st_size;
	printf("Self-integrity scope: mapped model-weight payloads; activation/steering execution is not assessed.\n");
	if (auto_map) {
		enum gguf_result result;
		size_t i;

		header_buffer = malloc(GGUF_HEADER_LIMIT);
		if (!header_buffer) {
			perror("malloc GGUF header");
			goto out;
		}
		result = read_gguf_file(fd, path, file_size, header_buffer,
					&info, &target_tensors);
		printf("Model GGUF: version %" PRIu32 ", %" PRIu64 " tensors\n",
		       info.version, info.tensor_count);
		print_gguf_string("architecture", &info.architecture);
		print_gguf_string("name", &info.name);
		if (result != GGUF_VALID) {
			fprintf(stderr, "--verify --auto-map requires a valid GGUF model\n");
			goto out;
		}
		if (build_auto_map(device, selection, fd, path, &info,
				   target_tensors, read_size, &extents, &extent_count))
			goto out;
		if (map_out_path && write_auto_map(map_out_path, extents, extent_count))
			goto out;
		total = 0;
		for (i = 0; i < extent_count; ++i)
			total += extents[i].length;
		{
			char total_text[32];

			dumpit_format_bytes(total, total_text, sizeof(total_text));
			printf("Self-integrity verification\n"
			       "  Model: %s\n  Mapping: automatic\n  Mapped: %s in %zu extent(s)\n",
			       path, total_text, extent_count);
		}
		ret = compare_extents(device, selection, fd, path, extents,
				      extent_count, read_size);
		goto out;
	}
	if (map_path) {
		if (load_map(map_path, file_size, selection, true, &extents,
			     &extent_count, &total))
			goto out;
		printf("Self-integrity verification\n"
		       "  Model: %s\n  Map: %s\n  Mapped: %" PRIu64
		       " bytes in %zu extent(s)\n", path, map_path, total,
		       extent_count);
		ret = compare_extents(device, selection, fd, path, extents,
				      extent_count, read_size);
		goto out;
	}

	if (!have_file_offset) {
		header_buffer = malloc(GGUF_HEADER_LIMIT);
		if (!header_buffer) {
			perror("malloc GGUF header");
			goto out;
		}
		{
			enum gguf_result 		result = read_gguf_file(fd, path, file_size,
							 header_buffer, &info, NULL);
			if (result == GGUF_IO_ERROR)
				goto out;
			if (result == GGUF_VALID) {
				file_offset = info.data_offset;
				printf("GGUF header: version %" PRIu32 ", %" PRIu64
				       " tensor(s), tensor data offset 0x%" PRIx64 ".\n",
				       info.version, info.tensor_count, info.data_offset);
				print_gguf_string("general.name", &info.name);
			} else {
				uint64_t header_size;
				result = read_safetensors_file(fd, path, file_size,
							       &file_offset, &header_size);
				if (result == GGUF_IO_ERROR)
					goto out;
				if (result == GGUF_VALID)
					printf("Safetensors header: 0x%" PRIx64
					       " bytes, tensor data offset 0x%" PRIx64 ".\n",
					       header_size, file_offset);
				else
					file_offset = 0;
			}
		}
	}
	if (file_offset > file_size) {
		fprintf(stderr, "Disk offset 0x%" PRIx64
			" exceeds model file size 0x%" PRIx64 "\n",
			file_offset, file_size);
		goto out;
	}
	if (!have_size)
		size = file_size - file_offset;
	if (!size || size > file_size - file_offset) {
		fprintf(stderr, !size ? "No file bytes selected for verification\n" :
			"Requested verification length exceeds model file size\n");
		goto out;
	}
	if ((vram_offset % VRAM_PAGE_SIZE) ||
	    vram_offset > selection->readable_size ||
	    size > selection->readable_size - vram_offset) {
		fprintf(stderr, "Requested verification range exceeds CE-readable VRAM "
			"or has an unaligned physical offset\n");
		goto out;
	}
	linear.file_offset = file_offset;
	linear.vram_offset = vram_offset;
	linear.length = size;
	printf("Self-integrity verification\n"
	       "  Model: %s\n  Disk offset: 0x%" PRIx64
	       "\n  Physical VRAM offset: 0x%" PRIx64
	       "\n  Length: 0x%" PRIx64 " bytes\n",
	       path, file_offset, vram_offset, size);
	ret = compare_extents(device, selection, fd, path, &linear, 1, read_size);
out:
	free_gguf_tensors(target_tensors, info.tensor_count);
	free(header_buffer);
	free(extents);
	if (fd >= 0)
		close(fd);
	return ret;
}
