/* SPDX-License-Identifier: MIT */
#ifndef DUMPIT_GPU_SHA256_H
#define DUMPIT_GPU_SHA256_H

#include <stddef.h>
#include <stdint.h>

struct dumpit_sha256 {
	uint32_t state[8];
	uint64_t bytes;
	unsigned char block[64];
	size_t used;
};

void dumpit_sha256_init(struct dumpit_sha256 *context);
void dumpit_sha256_update(struct dumpit_sha256 *context,
			  const void *data, size_t size);
void dumpit_sha256_final(struct dumpit_sha256 *context, char hex[65]);
int dumpit_sha256_file(const char *path, char hex[65]);

#endif
