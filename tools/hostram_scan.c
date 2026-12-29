// SPDX-License-Identifier: MIT
/*
 * Module Name: PyTorch TensorImpl host-memory scanner
 * Abstract: Recover CUDA tensor storage and shape metadata without engine instrumentation.
 * Author: Matt Suiche (@msuiche), 2026-12-28
 */
#define _GNU_SOURCE
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "hostram_scan.h"

#define SCAN_CHUNK (1024 * 1024)

struct tensor_impl { uint64_t qword[22]; };
struct storage_impl { uint64_t qword[12]; };

static int read_memory(int fd, uint64_t address, void *buffer, size_t size)
{
	return pread(fd, buffer, size, (off_t)address) == (ssize_t)size ? 0 : -1;
}

static uint16_t load_u16(const unsigned char *data)
{
	uint16_t value;
	memcpy(&value, data, sizeof(value));
	return value;
}

static uint32_t dtype_size(uint16_t type)
{
	switch (type) {
	case 0: case 1: case 11: case 12: case 13: case 14:
	case 23: case 24: case 25: case 26: case 44:
		return 1;
	case 2: case 5: case 8: case 9: case 15: case 27:
		return 2;
	case 3: case 6: case 10: case 28:
		return 4;
	case 4: case 7: case 29:
		return 8;
	default:
		return 0;
	}
}

uint32_t hostram_dtype_size(uint32_t type)
{
	return dtype_size((uint16_t)type);
}

static int plausible_tensor(const struct tensor_impl *tensor)
{
	uint64_t dimensions = tensor->qword[7];
	uint64_t numel = tensor->qword[19];
	uint64_t product = 1;

	if (dimensions > HOSTRAM_MAX_DIMENSIONS || !numel ||
	    load_u16((const unsigned char *)&tensor->qword[20]) > 64 ||
	    load_u16((const unsigned char *)&tensor->qword[20] + 2) != 1)
		return 0;
	for (uint64_t i = 0; i < dimensions; ++i) {
		uint64_t dimension = tensor->qword[8 + i];
		if (!dimension || dimension > (1ULL << 32) ||
		    product > UINT64_MAX / dimension)
			return 0;
		product *= dimension;
	}
	return product == numel && tensor->qword[18] < (1ULL << 40);
}

static int valid_storage(int fd, uint64_t address, uint64_t *gpu_va,
			 uint64_t *bytes)
{
	struct storage_impl storage;
	uint64_t device, size;

	if (!address || read_memory(fd, address, &storage, sizeof(storage)))
		return 0;
	device = storage.qword[5];
	size = storage.qword[6];
	if ((uint8_t)device != 1 || !size || size > (1ULL << 50))
		return 0;
	*gpu_va = storage.qword[2];
	*bytes = size;
	return *gpu_va != 0;
}

static int append_tensor(struct hostram_tensor **tensors, size_t *count,
			 size_t *capacity, const struct hostram_tensor *tensor)
{
	if (*count == *capacity) {
		size_t new_capacity = *capacity ? *capacity * 2 : 4096;
		struct hostram_tensor *new_tensors = realloc(*tensors,
			new_capacity * sizeof(*new_tensors));
		if (!new_tensors)
			return -1;
		*tensors = new_tensors;
		*capacity = new_capacity;
	}
	(*tensors)[(*count)++] = *tensor;
	return 0;
}

int hostram_scan_tensors(pid_t pid, struct hostram_tensor **tensors,
			 size_t *count, uint64_t *host_bytes_read)
{
	char line[4096], permissions[8], path[1024], proc_path[64];
	uint64_t start, end, inode, bytes_read = 0;
	size_t capacity = 0;
	int fd, ret = -1;
	FILE *maps;

	*tensors = NULL;
	*count = 0;
	*host_bytes_read = 0;
	snprintf(proc_path, sizeof(proc_path), "/proc/%d/mem", pid);
	fd = open(proc_path, O_RDONLY | O_CLOEXEC);
	if (fd < 0) {
		perror("open process memory");
		return -1;
	}
	snprintf(proc_path, sizeof(proc_path), "/proc/%d/maps", pid);
	maps = fopen(proc_path, "re");
	if (!maps) {
		perror("open process maps");
		close(fd);
		return -1;
	}
	while (fgets(line, sizeof(line), maps)) {
		unsigned char *buffer;
		path[0] = '\0';
		if (sscanf(line, "%" SCNx64 "-%" SCNx64 " %7s %*s %*s %" SCNu64 " %s",
			   &start, &end, permissions, &inode, path) < 4 ||
		    strcmp(permissions, "rw-p"))
			continue;
		buffer = malloc(SCAN_CHUNK + 176);
		if (!buffer)
			goto out;
		for (uint64_t offset = start; offset < end;) {
			size_t prefix = offset == start ? 0 : 176;
			uint64_t read_start = offset - prefix;
			size_t size = end - read_start > SCAN_CHUNK + prefix ?
				SCAN_CHUNK + prefix : (size_t)(end - read_start);
			if (read_memory(fd, read_start, buffer, size)) {
				offset += SCAN_CHUNK;
				continue;
			}
			bytes_read += size - prefix;
			for (size_t i = 16; i + 176 <= size; i += 8) {
				const struct tensor_impl *tensor =
					(const struct tensor_impl *)(buffer + i - 16);
				struct hostram_tensor recovered = {0};
				uint32_t element_size;
				if (i - 16 + 176 <= prefix)
					continue;
				element_size = dtype_size(
					load_u16((const unsigned char *)&tensor->qword[20]));
				if (!element_size || !plausible_tensor(tensor))
					continue;
				recovered.tensor_impl = read_start + i - 16;
				recovered.storage_impl = tensor->qword[2];
				if (!valid_storage(fd, recovered.storage_impl,
						   &recovered.storage_va, &recovered.storage_bytes))
					continue;
				recovered.pyobj = tensor->qword[6];
				recovered.ndim = (uint32_t)tensor->qword[7];
				recovered.numel = tensor->qword[19];
				recovered.dtype_id = load_u16((const unsigned char *)&tensor->qword[20]);
				recovered.gpu_va = recovered.storage_va + tensor->qword[18] * element_size;
				recovered.bytes = recovered.numel * element_size;
				for (uint32_t d = 0; d < recovered.ndim; ++d) {
					recovered.dimensions[d] = tensor->qword[8 + d];
					recovered.strides[d] = tensor->qword[13 + d];
				}
				if (append_tensor(tensors, count, &capacity, &recovered)) {
					free(buffer);
					goto out;
				}
			}
			offset += size - prefix;
		}
		free(buffer);
	}
	*host_bytes_read = bytes_read;
	ret = 0;
out:
	fclose(maps);
	close(fd);
	if (ret) {
		free(*tensors);
		*tensors = NULL;
		*count = 0;
	}
	return ret;
}
