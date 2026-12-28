/* SPDX-License-Identifier: MIT */
#ifndef DUMPIT_GPU_OUTPUT_H
#define DUMPIT_GPU_OUTPUT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <zstd.h>

struct output_stream {
	int fd;
	bool close_fd;
	bool sync_fd;
	bool compressed;
	ZSTD_CStream *zstd;
	unsigned char *zstd_buffer;
	size_t zstd_buffer_size;
};

int write_all_fd(int fd, const void *data, size_t size);
int open_new_file(const char *path);
int output_open(struct output_stream *output, const char *path, bool to_stdout,
		bool named_pipe, bool compressed, int compression_level);
int output_write(struct output_stream *output, const void *data, size_t size);
int output_finish(struct output_stream *output);
void output_close(struct output_stream *output);

int tar_append_header(struct output_stream *output, const char *path,
		      uint64_t size);
int tar_append_bytes(struct output_stream *output, const char *path,
		     const void *data, size_t size);
int tar_append_file(struct output_stream *output, const char *source,
		    const char *path, bool required, bool verbose);
int tar_finish(struct output_stream *output);

#endif
