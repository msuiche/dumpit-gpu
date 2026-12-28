/* SPDX-License-Identifier: MIT */
#ifndef DUMPIT_GPU_Q8_H
#define DUMPIT_GPU_Q8_H

#include <stddef.h>

enum q8_type {
	Q8_TYPE_F32 = 0,
	Q8_TYPE_F16 = 1,
	Q8_TYPE_BF16 = 30
};

/*
 * Q8_0 uses 34 output bytes per 32 elements: a little-endian FP16 scale
 * followed by 32 signed 8-bit values. Both functions return 0 on success and
 * -1 on invalid input, size overflow, or insufficient output space.
 */
int q8_0_encoded_size(size_t element_count, size_t *encoded_size);
int q8_0_encode(const void *source, size_t element_count,
		enum q8_type source_type, void *output, size_t output_size);

#endif
