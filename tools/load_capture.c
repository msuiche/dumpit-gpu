/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#include "load_capture.h"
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
#include <time.h>
#include <unistd.h>

#define MAX_HEADER (64U * 1024U * 1024U)
#define QUIET_SECONDS 10.0

struct scale {
	char *name;
	unsigned char bytes[4];
	uint64_t address;
};

struct capture {
	pid_t pid;
	uint64_t start;
	uint64_t end;
	uint64_t offset;
	char permissions[5];
	char *path;
	char *header_file;
	char *scale_file;
	char *name_file;
	uint64_t header_bytes;
	size_t tensor_count;
	char header_sha256[65];
	struct scale *scales;
	size_t scale_count;
};

struct watcher {
	const char *directory;
	struct capture *captures;
	size_t count;
};

static double now_seconds(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec / 1000000000.0;
}

static int read_at(int fd, void *buffer, size_t size, uint64_t offset)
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

static int write_new(const char *path, const void *data, size_t size)
{
	int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
	size_t done = 0;
	if (fd < 0) return -1;
	while (done < size) {
		ssize_t put = write(fd, (const unsigned char *)data + done, size - done);
		if (put <= 0) { close(fd); unlink(path); return -1; }
		done += (size_t)put;
	}
	if (close(fd)) { unlink(path); return -1; }
	return 0;
}

static void json_string(FILE *stream, const char *text)
{
	fputc('"', stream);
	for (const unsigned char *p = (const unsigned char *)text; *p; ++p) {
		if (*p == '"' || *p == '\\') fputc('\\', stream);
		if (*p == '\n') { fputs("\\n", stream); continue; }
		if (*p == '\r') { fputs("\\r", stream); continue; }
		if (*p == '\t') { fputs("\\t", stream); continue; }
		fputc(*p, stream);
	}
	fputc('"', stream);
}

static int already_captured(const struct watcher *watcher, pid_t pid,
	uint64_t start, const char *path)
{
	for (size_t i = 0; i < watcher->count; ++i)
		if (watcher->captures[i].pid == pid && watcher->captures[i].start == start &&
		    !strcmp(watcher->captures[i].path, path)) return 1;
	return 0;
}

static int scale_compare(const void *left, const void *right)
{
	const struct scale *const *a = left, *const *b = right;
	return strcmp((*a)->name, (*b)->name);
}

static int capture_mapping(struct watcher *watcher, pid_t pid, uint64_t start,
	uint64_t end, uint64_t offset, const char *permissions, const char *path)
{
	char memory_path[64], prefix[16];
	struct dumpit_st_header header = {0};
	struct capture capture = {0};
	unsigned char *raw = NULL;
	int fd = -1, ret = -1;
	if (offset || already_captured(watcher, pid, start, path)) return 0;
	snprintf(memory_path, sizeof(memory_path), "/proc/%d/mem", pid);
	fd = open(memory_path, O_RDONLY | O_CLOEXEC);
	if (fd < 0 || read_at(fd, prefix, sizeof(prefix), start)) goto out;
	uint64_t header_size;
	memcpy(&header_size, prefix, 8);
	if (header_size < 2 || header_size > MAX_HEADER || header_size + 8 > end - start ||
	    header_size + 8 > SIZE_MAX) goto out;
	raw = malloc((size_t)header_size + 8);
	if (!raw) goto out;
	memcpy(raw, prefix, 8);
	if (read_at(fd, raw + 8, (size_t)header_size, start + 8)) goto out;
	if (dumpit_st_header_parse(raw, header_size + 8, &header)) {
		raw = NULL;
		goto out;
	}
	raw = NULL;
	capture.pid = pid;
	capture.start = start;
	capture.end = end;
	capture.offset = offset;
	memcpy(capture.permissions, permissions, 4);
	capture.path = strdup(path);
	capture.header_bytes = header_size;
	capture.tensor_count = header.count;
	if (!capture.path) goto out;
	const char *base = strrchr(path, '/');
	base = base ? base + 1 : path;
	char file[PATH_MAX];
	int index = (int)watcher->count;
	snprintf(file, sizeof(file), "%s/%04d-%s.header", watcher->directory, index, base);
	capture.header_file = strdup(strrchr(file, '/') + 1);
	snprintf(file, sizeof(file), "%s/%04d-%s.scales", watcher->directory, index, base);
	capture.scale_file = strdup(strrchr(file, '/') + 1);
	snprintf(file, sizeof(file), "%s/%04d-%s.name", watcher->directory, index, base);
	capture.name_file = strdup(strrchr(file, '/') + 1);
	if (!capture.header_file || !capture.scale_file || !capture.name_file) goto out;
	struct dumpit_sha256 sha;
	dumpit_sha256_init(&sha);
	dumpit_sha256_update(&sha, header.raw, (size_t)header.raw_size);
	dumpit_sha256_final(&sha, capture.header_sha256);
	for (size_t i = 0; i < header.count; ++i) {
		const struct dumpit_st_tensor *tensor = &header.tensors[i];
		size_t length = strlen(tensor->name);
		if (strcmp(tensor->dtype, "F32") || length < 14 ||
		    strcmp(tensor->name + length - 14, "weight_scale_2") ||
		    tensor->last - tensor->first != 4) continue;
		uint64_t address = start + 8 + header_size + tensor->first;
		if (address + 4 > end) continue;
		struct scale *items = realloc(capture.scales,
			(capture.scale_count + 1) * sizeof(*items));
		if (!items) goto out;
		capture.scales = items;
		struct scale *scale = &capture.scales[capture.scale_count];
		memset(scale, 0, sizeof(*scale));
		scale->name = strdup(tensor->name);
		scale->address = address;
		if (!scale->name) goto out;
		++capture.scale_count;
		if (read_at(fd, scale->bytes, 4, address)) goto out;
	}
	snprintf(file, sizeof(file), "%s/%s", watcher->directory, capture.header_file);
	if (write_new(file, header.raw, (size_t)header.raw_size)) goto out;
	snprintf(file, sizeof(file), "%s/%s", watcher->directory, capture.name_file);
	if (write_new(file, base, strlen(base))) goto out;
	snprintf(file, sizeof(file), "%s/%s", watcher->directory, capture.scale_file);
	int scale_fd = open(file, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
	if (scale_fd < 0) goto out;
	for (size_t i = 0; i < capture.scale_count; ++i) {
		uint32_t length = (uint32_t)strlen(capture.scales[i].name);
		if (write(scale_fd, &length, 4) != 4 ||
		    write(scale_fd, capture.scales[i].name, length) != (ssize_t)length ||
		    write(scale_fd, capture.scales[i].bytes, 4) != 4) {
			close(scale_fd); goto out;
		}
	}
	if (close(scale_fd)) goto out;
	struct capture *items = realloc(watcher->captures,
		(watcher->count + 1) * sizeof(*items));
	if (!items) goto out;
	watcher->captures = items;
	watcher->captures[watcher->count++] = capture;
	memset(&capture, 0, sizeof(capture));
	dumpit_progress_row("Load-time RAM", "OK",
		"PID %d | %s | %zu tensors | %zu original scales",
		pid, base, header.count, watcher->captures[watcher->count - 1].scale_count);
	ret = 0;
out:
	if (fd >= 0) close(fd);
	free(raw);
	dumpit_st_header_free(&header);
	free(capture.path);
	free(capture.header_file);
	free(capture.scale_file);
	free(capture.name_file);
	for (size_t i = 0; i < capture.scale_count; ++i) free(capture.scales[i].name);
	free(capture.scales);
	return ret;
}

static int save_manifest(const struct watcher *watcher)
{
	char path[PATH_MAX];
	snprintf(path, sizeof(path), "%s/captured.json", watcher->directory);
	int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
	if (fd < 0) return -1;
	FILE *stream = fdopen(fd, "w");
	if (!stream) { close(fd); return -1; }
	fputs("[\n", stream);
	for (size_t i = 0; i < watcher->count; ++i) {
		const struct capture *c = &watcher->captures[i];
		fprintf(stream, "%s{\"pid\":%d,\"mapping\":{\"start\":\"0x%" PRIx64
			"\",\"end\":\"0x%" PRIx64 "\",\"file_offset\":%" PRIu64
			",\"permissions\":\"%s\",\"path\":",
			i ? ",\n" : "", c->pid, c->start, c->end, c->offset, c->permissions);
		json_string(stream, c->path);
		fprintf(stream, ",\"origin\":\"file_backed_ram\",\"access\":\"/proc/%d/mem\"},"
			"\"header\":{\"file\":", c->pid);
		json_string(stream, c->header_file);
		fprintf(stream, ",\"json_bytes\":%" PRIu64 ",\"tensor_records\":%zu,"
			"\"sha256\":\"%s\"},\"scale_file\":", c->header_bytes,
			c->tensor_count, c->header_sha256);
		json_string(stream, c->scale_file);
		fprintf(stream, ",\"name_file\":");
		json_string(stream, c->name_file);
		fputs(",\"weight_scale_2\":{", stream);
		const struct scale **sorted = NULL;
		if (c->scale_count) {
			sorted = malloc(c->scale_count * sizeof(*sorted));
			if (!sorted) { fclose(stream); return -1; }
			for (size_t j = 0; j < c->scale_count; ++j) sorted[j] = &c->scales[j];
			qsort(sorted, c->scale_count, sizeof(*sorted), scale_compare);
		}
		for (size_t j = 0; j < c->scale_count; ++j) {
			const struct scale *s = sorted[j];
			if (j) fputc(',', stream);
			json_string(stream, s->name);
			fprintf(stream, ":{\"little_endian_hex\":\"%02x%02x%02x%02x\","
				"\"address\":\"0x%" PRIx64 "\"}",
				s->bytes[0], s->bytes[1], s->bytes[2], s->bytes[3], s->address);
		}
		free(sorted);
		fputs("}}", stream);
	}
	fputs("\n]\n", stream);
	return fclose(stream) ? -1 : 0;
}

int dumpit_gpu_capture_load(const char *output_directory, unsigned timeout_seconds)
{
	struct watcher watcher = {.directory = output_directory};
	double started = now_seconds(), last_activity = started;
	int ret = -1;
	if (mkdir(output_directory, 0700)) {
		perror("create load-capture directory");
		return -1;
	}
	dumpit_progress_row("Load-time capture", "RUN",
		"Watching the next EngineCore SafeTensors mappings (restart the engine now)");
	while (now_seconds() - started < timeout_seconds) {
		DIR *proc = opendir("/proc");
		struct dirent *entry;
		size_t active = 0;
		if (!proc) goto out;
		while ((entry = readdir(proc))) {
			if (entry->d_name[0] < '0' || entry->d_name[0] > '9') continue;
			char path[PATH_MAX], comm[32] = {0};
			snprintf(path, sizeof(path), "/proc/%s/comm", entry->d_name);
			int fd = open(path, O_RDONLY | O_CLOEXEC);
			if (fd < 0) continue;
			ssize_t got = read(fd, comm, sizeof(comm) - 1);
			close(fd);
			if (got <= 0 || strncmp(comm, "VLLM::Engine", 12)) continue;
			pid_t pid = (pid_t)strtol(entry->d_name, NULL, 10);
			snprintf(path, sizeof(path), "/proc/%d/maps", pid);
			FILE *maps = fopen(path, "r");
			if (!maps) continue;
			char *line = NULL;
			size_t capacity = 0;
			while (getline(&line, &capacity, maps) >= 0) {
				if (!strstr(line, ".safetensors")) continue;
				uint64_t start, end, offset;
				char permissions[5];
				int path_at = 0;
				if (sscanf(line, "%" SCNx64 "-%" SCNx64 " %4s %" SCNx64
				    " %*s %*s %n", &start, &end, permissions, &offset, &path_at) < 4 ||
				    !path_at) continue;
				char *mapping_path = line + path_at;
				mapping_path[strcspn(mapping_path, "\n")] = '\0';
				if (!strstr(mapping_path, ".safetensors")) continue;
				++active;
				if (!capture_mapping(&watcher, pid, start, end, offset,
				    permissions, mapping_path)) last_activity = now_seconds();
			}
			free(line);
			fclose(maps);
		}
		closedir(proc);
		if (watcher.count && !active && now_seconds() - last_activity >= QUIET_SECONDS) {
			ret = save_manifest(&watcher);
			if (!ret)
				dumpit_progress_row("Load-time capture", "OK",
					"%zu original headers | mappings quiet for %.0f seconds",
					watcher.count, QUIET_SECONDS);
			goto out;
		}
		struct timespec delay = {.tv_nsec = 2000000};
		nanosleep(&delay, NULL);
	}
	fprintf(stderr, "Timed out waiting for complete load-time SafeTensors mappings\n");
out:
	if (ret && watcher.count) (void)save_manifest(&watcher);
	for (size_t i = 0; i < watcher.count; ++i) {
		free(watcher.captures[i].path);
		free(watcher.captures[i].header_file);
		free(watcher.captures[i].scale_file);
		free(watcher.captures[i].name_file);
		for (size_t j = 0; j < watcher.captures[i].scale_count; ++j)
			free(watcher.captures[i].scales[j].name);
		free(watcher.captures[i].scales);
	}
	free(watcher.captures);
	return ret;
}
