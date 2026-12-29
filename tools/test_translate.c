// SPDX-License-Identifier: MIT
/*
 * Module Name: dumpit-gpu translation test
 * Abstract: Verify PID/GPU-VA physical extents against a complete expected payload.
 * Author: Matt Suiche (@msuiche), 2026-12-28
 */
#define _FILE_OFFSET_BITS 64
#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "dumpit_gpu_uapi.h"

static int parse_uuid(const char *text, uint8_t uuid[DUMPIT_GPU_UUID_SIZE])
{
	size_t count = 0;

	if (!strncmp(text, "GPU-", 4))
		text += 4;
	while (*text && count < DUMPIT_GPU_UUID_SIZE) {
		char digits[3] = {0};
		char *end;
		unsigned long value;

		if (*text == '-') {
			++text;
			continue;
		}
		if (!isxdigit((unsigned char)text[0]) ||
		    !isxdigit((unsigned char)text[1]))
			return -1;
		digits[0] = text[0];
		digits[1] = text[1];
		value = strtoul(digits, &end, 16);
		if (*end)
			return -1;
		uuid[count++] = (uint8_t)value;
		text += 2;
	}
	return *text || count != DUMPIT_GPU_UUID_SIZE ? -1 : 0;
}

static int read_exact(int fd, void *buffer, size_t size, uint64_t offset)
{
	size_t done = 0;

	if (offset & 4095) {
		uint64_t aligned = offset & ~UINT64_C(4095);
		size_t skip = (size_t)(offset - aligned);
		size_t bytes = (skip + size + 4095) & ~((size_t)4095);
		unsigned char *temporary = malloc(bytes);
		ssize_t got;

		if (!temporary)
			return -1;
		got = pread(fd, temporary, bytes, (off_t)aligned);
		if (got != (ssize_t)bytes) {
			free(temporary);
			return -1;
		}
		memcpy(buffer, temporary + skip, size);
		free(temporary);
		return 0;
	}
	while (done < size) {
		ssize_t got = pread(fd, (unsigned char *)buffer + done,
				    size - done, (off_t)(offset + done));
		if (got < 0 && errno == EINTR)
			continue;
		if (got <= 0)
			return -1;
		done += (size_t)got;
	}
	return 0;
}

int main(int argc, char **argv)
{
	struct dumpit_gpu_select selection = {0};
	struct dumpit_gpu_translate request = {0};
	struct dumpit_gpu_physical_extent *extents = NULL;
	unsigned char *expected = NULL, *actual = NULL;
	struct stat st;
	uint64_t va, expected_offset = 0, mismatches = 0;
	int nvidia = -1, device = -1, reference = -1, ret = 1;

	if (argc != 5) {
		fprintf(stderr, "usage: %s HOST_PID GPU_VA EXPECTED_PAYLOAD GPU_UUID\n",
			argv[0]);
		return 2;
	}
	if (parse_uuid(argv[4], selection.uuid)) {
		fprintf(stderr, "Invalid GPU UUID\n");
		return 2;
	}
	va = strtoull(argv[2], NULL, 0);
	reference = open(argv[3], O_RDONLY | O_CLOEXEC);
	if (reference < 0 || fstat(reference, &st) || st.st_size <= 0) {
		perror("expected payload");
		goto out;
	}
	request.pid = (uint32_t)strtoul(argv[1], NULL, 0);
	request.gpu_va = va;
	request.length = (uint64_t)st.st_size;
	request.max_extents = 65536;
	extents = calloc(request.max_extents, sizeof(*extents));
	expected = malloc((size_t)st.st_size);
	actual = malloc((size_t)st.st_size);
	if (!extents || !expected || !actual ||
	    read_exact(reference, expected, (size_t)st.st_size, 0)) {
		perror("allocate/read expected payload");
		goto out;
	}
	nvidia = open("/dev/nvidia0", O_RDWR | O_CLOEXEC);
	device = open("/dev/dumpit-gpu", O_RDONLY | O_CLOEXEC);
	if (nvidia < 0 || device < 0) {
		perror("open NVIDIA/dumpit-gpu");
		goto out;
	}
	if (ioctl(device, DUMPIT_GPU_IOC_SELECT, &selection)) {
		perror("DUMPIT_GPU_IOC_SELECT");
		goto out;
	}
	request.extents = (uint64_t)(uintptr_t)extents;
	if (ioctl(device, DUMPIT_GPU_IOC_TRANSLATE, &request)) {
		perror("DUMPIT_GPU_IOC_TRANSLATE");
		goto out;
	}
	printf("Translation: PID %u, GPU VA 0x%" PRIx64 ", page size %u, %u extents\n",
	       request.pid, va, request.page_size, request.extent_count);
	for (uint32_t i = 0; i < request.extent_count; ++i) {
		uint64_t length = extents[i].length;
		uint64_t file_offset = extents[i].gpu_va - va;
		uint64_t done = 0;

		printf("  GPU VA [0x%" PRIx64 ", 0x%" PRIx64 ") -> physical [0x%"
		       PRIx64 ", 0x%" PRIx64 ")\n",
		       (uint64_t)extents[i].gpu_va,
		       (uint64_t)extents[i].gpu_va + length,
		       (uint64_t)extents[i].physical_offset,
		       (uint64_t)extents[i].physical_offset + length);
		while (done < length) {
			size_t chunk = length - done > 1024 * 1024 ?
				1024 * 1024 : (size_t)(length - done);
			if (read_exact(device, actual + done, chunk,
				       extents[i].physical_offset + done)) {
				perror("read translated VRAM");
				goto out;
			}
			for (size_t j = 0; j < chunk; ++j)
				mismatches += actual[done + j] !=
					expected[file_offset + done + j];
			done += chunk;
		}
		expected_offset += length;
	}
	if (expected_offset != request.length) {
		fprintf(stderr, "Translation covered 0x%" PRIx64 " of 0x%" PRIx64
		       " bytes\n", expected_offset, (uint64_t)request.length);
		goto out;
	}
	printf("TRANSLATE %s: %" PRIu64 " bytes compared, %" PRIu64
	       " different\n", mismatches ? "MISMATCH" : "OK", expected_offset,
	       mismatches);
	ret = mismatches ? 3 : 0;
out:
	if (reference >= 0)
		close(reference);
	if (device >= 0)
		close(device);
	if (nvidia >= 0)
		close(nvidia);
	free(extents);
	free(expected);
	free(actual);
	return ret;
}
