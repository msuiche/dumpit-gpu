/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#include "load_capture.h"
#include "format.h"
#include "progress.h"
#include "safetensors_header.h"
#include "sha256.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int original_read_at(int fd, void *buffer, size_t size, uint64_t offset)
{
	size_t done = 0;
	while (done < size) {
		ssize_t got = pread(fd, (unsigned char *)buffer + done, size - done,
			(off_t)(offset + done));
		if (got <= 0) return -1;
		done += (size_t)got;
	}
	return 0;
}

struct original_scale {
	char *name;
	unsigned char bytes[4];
};

static void free_original_scales(struct original_scale *scales, size_t count)
{
	for (size_t i = 0; i < count; ++i) free(scales[i].name);
	free(scales);
}

static int read_original_scales(const char *path, struct original_scale **output,
	size_t *count)
{
	FILE *stream = fopen(path, "rb");
	struct original_scale *scales = NULL;
	size_t used = 0;
	if (!stream) return -1;
	for (;;) {
		uint32_t length;
		if (fread(&length, 1, 4, stream) != 4) {
			if (feof(stream)) break;
			goto error;
		}
		if (!length || length > 4096) goto error;
		struct original_scale *items = realloc(scales, (used + 1) * sizeof(*items));
		if (!items) goto error;
		scales = items;
		memset(&scales[used], 0, sizeof(scales[used]));
		scales[used].name = malloc((size_t)length + 1);
		if (!scales[used].name) goto error;
		++used;
		if (fread(scales[used - 1].name, 1, length, stream) != length ||
		    fread(scales[used - 1].bytes, 1, 4, stream) != 4) goto error;
		scales[used - 1].name[length] = '\0';
	}
	fclose(stream);
	*output = scales;
	*count = used;
	return 0;
error:
	fclose(stream);
	free_original_scales(scales, used);
	return -1;
}

static const unsigned char *find_original_scale(const struct original_scale *scales,
	size_t count, const char *name)
{
	for (size_t i = 0; i < count; ++i)
		if (!strcmp(scales[i].name, name)) return scales[i].bytes;
	return NULL;
}

static int original_name(const char *capture_directory, const char *header_name,
	char *output, size_t output_size)
{
	char path[PATH_MAX];
	snprintf(path, sizeof(path), "%s/%s", capture_directory, header_name);
	char *suffix = strstr(path, ".header");
	if (!suffix) return -1;
	strcpy(suffix, ".name");
	int fd = open(path, O_RDONLY | O_CLOEXEC);
	if (fd < 0) return -1;
	ssize_t got = read(fd, output, output_size - 1);
	close(fd);
	if (got <= 0 || (size_t)got >= output_size) return -1;
	output[got] = '\0';
	return strchr(output, '/') || strchr(output, '\\') ? -1 : 0;
}

static int tensor_offset_compare(const void *left, const void *right)
{
	const struct dumpit_st_tensor *const *a = left, *const *b = right;
	return (*a)->first < (*b)->first ? -1 : (*a)->first > (*b)->first;
}

static int write_fully(int fd, const void *data, size_t size)
{
	size_t done = 0;
	while (done < size) {
		ssize_t put = write(fd, (const unsigned char *)data + done, size - done);
		if (put <= 0) return -1;
		done += (size_t)put;
	}
	return 0;
}

static int copy_payload(int output, int input, uint64_t offset, uint64_t size,
	unsigned char *buffer, size_t buffer_size)
{
	uint64_t done = 0;
	while (done < size) {
		size_t wanted = size - done < buffer_size ? (size_t)(size - done) : buffer_size;
		if (original_read_at(input, buffer, wanted, offset + done)) return -1;
		size_t written = 0;
		while (written < wanted) {
			ssize_t put = write(output, buffer + written, wanted - written);
			if (put <= 0) return -1;
			written += (size_t)put;
		}
		done += wanted;
	}
	return 0;
}

static int reconstruct_one(const char *capture_directory, const char *header_name,
	const char *consolidated_path, const struct dumpit_st_header *consolidated,
	const char *output_directory, unsigned char *buffer, size_t buffer_size)
{
	char path[PATH_MAX], original[PATH_MAX], scale_path[PATH_MAX];
	struct dumpit_st_header original_header = {0};
	struct original_scale *scales = NULL;
	size_t scale_count = 0;
	struct dumpit_st_tensor **ordered = NULL;
	int input = -1, output = -1, ret = -1;
	snprintf(path, sizeof(path), "%s/%s", capture_directory, header_name);
	if (dumpit_st_header_read(path, &original_header) ||
	    original_name(capture_directory, header_name, original, sizeof(original))) goto out;
	if (!dumpit_st_tensor_find(consolidated, original_header.tensors[0].name)) {
		ret = 0;
		goto out;
	}
	snprintf(scale_path, sizeof(scale_path), "%s", path);
	char *header_suffix = strstr(scale_path, ".header");
	if (!header_suffix) goto out;
	strcpy(header_suffix, ".scales");
	if (read_original_scales(scale_path, &scales, &scale_count)) goto out;
	ordered = malloc(original_header.count * sizeof(*ordered));
	if (!ordered) goto out;
	for (size_t i = 0; i < original_header.count; ++i) ordered[i] = &original_header.tensors[i];
	qsort(ordered, original_header.count, sizeof(*ordered), tensor_offset_compare);
	if (snprintf(path, sizeof(path), "%s/%s", output_directory, original) >=
	    (int)sizeof(path)) goto out;
	output = open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
	if (output < 0) { perror(path); goto out; }
	if (write_fully(output, original_header.raw, (size_t)original_header.raw_size)) goto out;
	input = open(consolidated_path, O_RDONLY | O_CLOEXEC);
	if (input < 0) goto out;
	uint64_t expected = 0;
	for (size_t i = 0; i < original_header.count; ++i) {
		const struct dumpit_st_tensor *source = ordered[i];
		const struct dumpit_st_tensor *recovered = dumpit_st_tensor_find(consolidated, source->name);
		uint64_t bytes = source->last - source->first;
		if (source->first != expected || !recovered ||
		    recovered->last - recovered->first != bytes) goto out;
		const unsigned char *scale = find_original_scale(scales, scale_count, source->name);
		if (scale) {
			if (bytes != 4 || write_fully(output, scale, 4)) goto out;
		} else if (copy_payload(output, input,
		    8 + consolidated->json_size + recovered->first, bytes, buffer, buffer_size)) goto out;
		expected = source->last;
	}
	if (close(output)) { output = -1; goto out; }
	output = -1;
	char hash[65];
	if (dumpit_sha256_file(path, hash)) goto out;
	char size_text[32];
	dumpit_format_count(expected, size_text, sizeof(size_text));
	dumpit_progress_row("Original shard", "OK", "%s | %s payload bytes | SHA-256 %s",
		original, size_text, hash);
	ret = 1;
out:
	if (input >= 0) close(input);
	if (output >= 0) { close(output); unlink(path); }
	free(ordered);
	free_original_scales(scales, scale_count);
	dumpit_st_header_free(&original_header);
	return ret;
}

int dumpit_gpu_reconstruct_original_shards(const char *consolidated_path,
	const char *capture_directory, const char *output_directory)
{
	struct dumpit_st_header consolidated = {0};
	unsigned char *buffer = NULL;
	DIR *directory = NULL;
	struct dirent *entry;
	int outputs = 0, ret = -1;
	if (dumpit_st_header_read(consolidated_path, &consolidated)) goto out;
	if (mkdir(output_directory, 0700) && errno != EEXIST) goto out;
	directory = opendir(capture_directory);
	if (!directory) goto out;
	buffer = malloc(16 * 1024 * 1024);
	if (!buffer) goto out;
	while ((entry = readdir(directory))) {
		size_t length = strlen(entry->d_name);
		if (length < 7 || strcmp(entry->d_name + length - 7, ".header")) continue;
		int result = reconstruct_one(capture_directory, entry->d_name, consolidated_path,
			&consolidated, output_directory, buffer, 16 * 1024 * 1024);
		if (result < 0) {
			fprintf(stderr, "Cannot reconstruct original shard from %s\n", entry->d_name);
			goto out;
		}
		outputs += result;
	}
	if (!outputs) goto out;
	dumpit_progress_row("Original reconstruction", "OK",
		"%d byte-preserving shards | raw RAM headers + RAM scales + VRAM payloads", outputs);
	ret = 0;
out:
	if (directory) closedir(directory);
	free(buffer);
	dumpit_st_header_free(&consolidated);
	return ret;
}
