/* SPDX-License-Identifier: MIT */
#ifndef DUMPIT_GPU_SAFETENSORS_HEADER_H
#define DUMPIT_GPU_SAFETENSORS_HEADER_H

#include <stddef.h>
#include <stdint.h>

struct dumpit_st_tensor {
	char *name;
	char dtype[16];
	uint64_t first;
	uint64_t last;
};

struct dumpit_st_header {
	unsigned char *raw;
	uint64_t raw_size;
	uint64_t json_size;
	struct dumpit_st_tensor *tensors;
	size_t count;
};

int dumpit_st_header_parse(unsigned char *raw, uint64_t raw_size,
			   struct dumpit_st_header *header);
void dumpit_st_header_free(struct dumpit_st_header *header);
const struct dumpit_st_tensor *dumpit_st_tensor_find(
	const struct dumpit_st_header *header, const char *name);
int dumpit_st_header_read(const char *path, struct dumpit_st_header *header);

#endif
