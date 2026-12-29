// SPDX-License-Identifier: MIT
/* Exact inverses for the validated Humming and CUTLASS runtime layouts. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "weight_layout.h"

int dumpit_inverse_humming_w4a16_weight(const unsigned char *input,
	unsigned char *output, uint64_t n, uint64_t k)
{
	const uint32_t *words = (const uint32_t *)input;
	uint64_t stride = 2 * n;
	if (n % 64 || k % 64)
		return -1;
	memset(output, 0, n * (k / 2));
	for (uint64_t bx = 0; bx < n / 64; ++bx) {
		for (uint64_t by = 0; by < k / 64; ++by) {
			for (uint32_t thread = 0; thread < 32; ++thread) {
				for (uint32_t i = 0; i < 8; ++i) {
					for (uint32_t j = 0; j < 8; ++j) {
						for (uint32_t k2 = 0; k2 < 2; ++k2) {
							uint64_t src_n = bx * 64 + i * 8 + thread / 4;
							uint64_t src_k = by * 64 + j * 8 + (thread % 4) * 2 + k2;
							uint32_t i1 = j / 2, i3 = i / 2;
							uint32_t tmp = (((((i1 * 4 + i3) * 2 + i % 2) * 2 + j % 2) * 2) + k2);
							uint32_t out_i = tmp / 32;
							uint32_t out_j = (tmp % 32) / 8;
							uint32_t nibble = tmp % 8;
							uint64_t out_row = by * 4 + out_i;
							uint64_t out_col = bx * 128 + thread * 4 + out_j;
							uint32_t word = words[out_row * stride + out_col];
							uint8_t value = (word >> (nibble * 4)) & 0xf;
							uint64_t offset = src_n * (k / 2) + src_k / 2;
							output[offset] |= value << ((src_k % 2) * 4);
						}
					}
				}
			}
		}
	}
	return 0;
}

int dumpit_inverse_humming_scale(const unsigned char *input,
	unsigned char *output, uint64_t n, uint64_t groups)
{
	static const uint8_t permutation[64] = {
		0,8,16,24,32,40,48,56,1,9,17,25,33,41,49,57,
		2,10,18,26,34,42,50,58,3,11,19,27,35,43,51,59,
		4,12,20,28,36,44,52,60,5,13,21,29,37,45,53,61,
		6,14,22,30,38,46,54,62,7,15,23,31,39,47,55,63,
	};
	uint64_t total = n * groups;
	unsigned char *transposed = malloc(total);
	if (!transposed || total % 64)
		goto error;
	for (uint64_t base = 0; base < total; base += 64)
		for (uint32_t i = 0; i < 64; ++i)
			transposed[base + permutation[i]] = input[base + i];
	for (uint64_t row = 0; row < n; ++row)
		for (uint64_t group = 0; group < groups; ++group)
			output[row * groups + group] = transposed[group * n + row];
	free(transposed);
	return 0;
error:
	free(transposed);
	return -1;
}

int dumpit_inverse_cutlass_scale(const unsigned char *input,
	unsigned char *output, uint64_t n, uint64_t groups)
{
	uint64_t nb = n / 128, kb = groups / 4;
	if (n % 128 || groups % 4)
		return -1;
	for (uint64_t block = 0; block < nb; ++block)
		for (uint64_t k = 0; k < kb; ++k)
			for (uint32_t row = 0; row < 32; ++row)
				for (uint32_t a = 0; a < 4; ++a)
					for (uint32_t c = 0; c < 4; ++c) {
						uint64_t source = ((((block * 4 + a) * 32 + row) * kb + k) * 4 + c);
						uint64_t destination = ((((block * kb + k) * 32 + row) * 4 + a) * 4 + c);
						output[source] = input[destination];
					}
	return 0;
}

int dumpit_inverse_humming_bias(const unsigned char *input,
	unsigned char *output, uint64_t n)
{
	static const uint8_t permutation[32] = {
		0,1,8,9,16,17,24,25,2,3,10,11,18,19,26,27,
		4,5,12,13,20,21,28,29,6,7,14,15,22,23,30,31,
	};
	if (n % 32)
		return -1;
	for (uint64_t base = 0; base < n; base += 32)
		for (uint32_t i = 0; i < 32; ++i)
			memcpy(output + (base + permutation[i]) * 2,
			       input + (base + i) * 2, 2);
	return 0;
}
