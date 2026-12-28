// SPDX-License-Identifier: MIT
/*
 * Module Name: dumpit-gpu output
 * Abstract: Streaming raw VRAM and compressed tar archives to files, pipes, and stdout.
 * Author: Matt Suiche (@msuiche), 2026-12-27
 */
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "output.h"

#define TAR_BLOCK 512
#define MAX_METADATA_FILE (256U * 1024U * 1024U)

int write_all_fd(int fd, const void *data, size_t size)
{
	const unsigned char *bytes = data;
	size_t done = 0;

	while (done < size) {
		ssize_t written = write(fd, bytes + done, size - done);
		if (written < 0) {
			if (errno == EINTR)
				continue;
			return -1;
		}
		if (!written) {
			errno = EIO;
			return -1;
		}
		done += (size_t)written;
	}
	return 0;
}

int open_new_file(const char *path)
{
	return open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
}

static int zstd_error(size_t status)
{
	if (!ZSTD_isError(status))
		return 0;
	fprintf(stderr, "zstd: %s\n", ZSTD_getErrorName(status));
	errno = EIO;
	return -1;
}

static int output_write_zstd(struct output_stream *output,
			     ZSTD_EndDirective directive, const void *data,
			     size_t size)
{
	ZSTD_inBuffer input = { data, size, 0 };

	do {
		ZSTD_outBuffer compressed = {
			output->zstd_buffer, output->zstd_buffer_size, 0
		};
		size_t remaining = ZSTD_compressStream2(output->zstd, &compressed,
						       &input, directive);
		if (zstd_error(remaining))
			return -1;
		if (write_all_fd(output->fd, compressed.dst, compressed.pos))
			return -1;
		if (directive == ZSTD_e_end && !remaining)
			break;
	} while (input.pos < input.size || directive == ZSTD_e_end);
	return 0;
}

int output_open(struct output_stream *output, const char *path, bool to_stdout,
		bool named_pipe, bool compressed, int compression_level)
{
	memset(output, 0, sizeof(*output));
	output->fd = -1;
	if (to_stdout) {
		output->fd = STDOUT_FILENO;
	} else if (named_pipe) {
		struct stat st;

		if (!stat(path, &st)) {
			if (!S_ISFIFO(st.st_mode)) {
				fprintf(stderr, "%s exists and is not a named pipe\n", path);
				errno = EINVAL;
				return -1;
			}
		} else if (errno == ENOENT) {
			if (mkfifo(path, 0600)) {
				perror(path);
				return -1;
			}
		} else {
			perror(path);
			return -1;
		}
		output->fd = open(path, O_WRONLY | O_CLOEXEC | O_NOFOLLOW);
		output->close_fd = true;
		if (output->fd >= 0 && fstat(output->fd, &st)) {
			close(output->fd);
			output->fd = -1;
		} else if (output->fd >= 0 && !S_ISFIFO(st.st_mode)) {
			close(output->fd);
			output->fd = -1;
			errno = EINVAL;
		}
	} else {
		output->fd = open_new_file(path);
		output->close_fd = true;
		output->sync_fd = true;
	}
	if (output->fd < 0) {
		perror(path);
		return -1;
	}
	if (!compressed)
		return 0;

	output->zstd = ZSTD_createCStream();
	output->zstd_buffer_size = ZSTD_CStreamOutSize();
	output->zstd_buffer = malloc(output->zstd_buffer_size);
	if (!output->zstd || !output->zstd_buffer) {
		errno = ENOMEM;
		if (output->sync_fd)
			unlink(path);
		output_close(output);
		return -1;
	}
	if (zstd_error(ZSTD_CCtx_setParameter(output->zstd,
					      ZSTD_c_compressionLevel,
					      compression_level)) ||
	    zstd_error(ZSTD_CCtx_setParameter(output->zstd,
					      ZSTD_c_checksumFlag, 1))) {
		if (output->sync_fd)
			unlink(path);
		output_close(output);
		return -1;
	}
	output->compressed = true;
	return 0;
}

int output_write(struct output_stream *output, const void *data, size_t size)
{
	if (!size)
		return 0;
	if (!output->compressed)
		return write_all_fd(output->fd, data, size);
	return output_write_zstd(output, ZSTD_e_continue, data, size);
}

int output_finish(struct output_stream *output)
{
	if (output->compressed && output_write_zstd(output, ZSTD_e_end, NULL, 0))
		return -1;
	if (output->sync_fd && fdatasync(output->fd))
		return -1;
	return 0;
}

void output_close(struct output_stream *output)
{
	if (output->zstd)
		ZSTD_freeCStream(output->zstd);
	free(output->zstd_buffer);
	if (output->close_fd && output->fd >= 0)
		close(output->fd);
	memset(output, 0, sizeof(*output));
	output->fd = -1;
}

static void tar_octal(unsigned char *field, size_t size, uint64_t value)
{
	int length = snprintf((char *)field, size, "%0*llo", (int)size - 1,
			      (unsigned long long)value);
	if (length < 0 || (size_t)length >= size)
		memset(field, '0', size);
}

static void tar_size(unsigned char field[12], uint64_t size)
{
	if (size <= 077777777777ULL) {
		tar_octal(field, 12, size);
		return;
	}
	memset(field, 0, 12);
	field[0] = 0x80;
	for (unsigned int i = 0; i < 8; ++i)
		field[11 - i] = (unsigned char)(size >> (i * 8));
}

int tar_append_header(struct output_stream *output, const char *path,
		      uint64_t size)
{
	unsigned char header[TAR_BLOCK] = {0};
	unsigned int checksum = 0;

	if (strlen(path) >= 100) {
		fprintf(stderr, "Archive path is too long: %s\n", path);
		errno = ENAMETOOLONG;
		return -1;
	}
	strcpy((char *)header, path);
	tar_octal(header + 100, 8, 0644);
	tar_octal(header + 108, 8, 0);
	tar_octal(header + 116, 8, 0);
	tar_size(header + 124, size);
	tar_octal(header + 136, 12, 0);
	memset(header + 148, ' ', 8);
	header[156] = '0';
	memcpy(header + 257, "ustar", 5);
	header[263] = '0';
	header[264] = '0';
	memcpy(header + 265, "root", 4);
	memcpy(header + 297, "root", 4);
	for (size_t i = 0; i < TAR_BLOCK; ++i)
		checksum += header[i];
	snprintf((char *)header + 148, 8, "%06o", checksum);
	header[154] = '\0';
	header[155] = ' ';
	return output_write(output, header, sizeof(header));
}

int tar_append_bytes(struct output_stream *output, const char *path,
		     const void *data, size_t size)
{
	unsigned char zeros[TAR_BLOCK] = {0};
	size_t padding = (TAR_BLOCK - size % TAR_BLOCK) % TAR_BLOCK;

	if (tar_append_header(output, path, size) ||
	    output_write(output, data, size) ||
	    output_write(output, zeros, padding))
		return -1;
	return 0;
}

static int read_entire_file(const char *path, unsigned char **data,
			    size_t *size)
{
	int fd = open(path, O_RDONLY | O_CLOEXEC);
	unsigned char *buffer = NULL;
	size_t used = 0, capacity = 0;

	if (fd < 0)
		return -1;
	for (;;) {
		ssize_t got;

		if (used == capacity) {
			unsigned char *larger;
			if (capacity == MAX_METADATA_FILE) {
				errno = EFBIG;
				goto error;
			}
			capacity = capacity ? capacity * 2 : 65536;
			if (capacity > MAX_METADATA_FILE)
				capacity = MAX_METADATA_FILE;
			larger = realloc(buffer, capacity);
			if (!larger)
				goto error;
			buffer = larger;
		}
		got = read(fd, buffer + used, capacity - used);
		if (got < 0) {
			if (errno == EINTR)
				continue;
			goto error;
		}
		if (!got)
			break;
		used += (size_t)got;
	}
	close(fd);
	*data = buffer;
	*size = used;
	return 0;
error:
	close(fd);
	free(buffer);
	return -1;
}

int tar_append_file(struct output_stream *output, const char *source,
		    const char *path, bool required, bool verbose)
{
	unsigned char *data = NULL;
	size_t size = 0;
	int ret;

	if (read_entire_file(source, &data, &size)) {
		if (!required && errno == ENOENT)
			return 0;
		perror(source);
		return -1;
	}
	if (verbose)
		fprintf(stderr, "archive: %s (%zu bytes)\n", path, size);
	ret = tar_append_bytes(output, path, data, size);
	free(data);
	return ret;
}

int tar_finish(struct output_stream *output)
{
	unsigned char zeros[TAR_BLOCK * 2] = {0};
	return output_write(output, zeros, sizeof(zeros));
}
