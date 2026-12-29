/* SPDX-License-Identifier: MIT */
#ifndef DUMPIT_GPU_WEIGHT_LAYOUT_H
#define DUMPIT_GPU_WEIGHT_LAYOUT_H

#include <stdint.h>

int dumpit_inverse_humming_w4a16_weight(const unsigned char *input,
	unsigned char *output, uint64_t n, uint64_t k);
int dumpit_inverse_humming_scale(const unsigned char *input,
	unsigned char *output, uint64_t n, uint64_t groups);
int dumpit_inverse_cutlass_scale(const unsigned char *input,
	unsigned char *output, uint64_t n, uint64_t groups);
int dumpit_inverse_humming_bias(const unsigned char *input,
	unsigned char *output, uint64_t n);

#endif
