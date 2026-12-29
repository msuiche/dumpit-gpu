// SPDX-License-Identifier: MIT
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../tools/weight_layout.h"

static const uint8_t scale_permutation[64] = {
	0,8,16,24,32,40,48,56,1,9,17,25,33,41,49,57,
	2,10,18,26,34,42,50,58,3,11,19,27,35,43,51,59,
	4,12,20,28,36,44,52,60,5,13,21,29,37,45,53,61,
	6,14,22,30,38,46,54,62,7,15,23,31,39,47,55,63,
};
static const uint8_t bias_permutation[32] = {
	0,1,8,9,16,17,24,25,2,3,10,11,18,19,26,27,
	4,5,12,13,20,21,28,29,6,7,14,15,22,23,30,31,
};

static void forward_humming_weight(const unsigned char *source,
	unsigned char *destination, uint64_t n, uint64_t k)
{
	uint32_t *words = calloc(n * (k / 2), 1);
	uint64_t stride = 2 * n;
	for (uint64_t bx = 0; bx < n / 64; ++bx)
		for (uint64_t by = 0; by < k / 64; ++by)
			for (uint32_t thread = 0; thread < 32; ++thread)
				for (uint32_t i = 0; i < 8; ++i)
					for (uint32_t j = 0; j < 8; ++j)
						for (uint32_t k2 = 0; k2 < 2; ++k2) {
							uint64_t src_n = bx * 64 + i * 8 + thread / 4;
							uint64_t src_k = by * 64 + j * 8 + (thread % 4) * 2 + k2;
							uint32_t tmp = (((((j / 2 * 4 + i / 2) * 2 + i % 2) * 2 + j % 2) * 2) + k2);
							uint64_t row = by * 4 + tmp / 32;
							uint64_t col = bx * 128 + thread * 4 + (tmp % 32) / 8;
							uint64_t offset = src_n * (k / 2) + src_k / 2;
							uint8_t value = (source[offset] >> ((src_k % 2) * 4)) & 0xf;
							words[row * stride + col] |= (uint32_t)value << ((tmp % 8) * 4);
						}
	memcpy(destination, words, n * (k / 2));
	free(words);
}

static int test_weight(void)
{
	const uint64_t n = 128, k = 128, bytes = n * (k / 2);
	unsigned char *source = malloc(bytes), *packed = malloc(bytes), *output = malloc(bytes);
	int failed = 0;
	if (!source || !packed || !output)
		return 1;
	for (uint64_t i = 0; i < bytes; ++i)
		source[i] = (unsigned char)(i * 37 + i / 7);
	forward_humming_weight(source, packed, n, k);
	if (dumpit_inverse_humming_w4a16_weight(packed, output, n, k) ||
	    memcmp(source, output, bytes))
		failed = 1;
	free(source);
	free(packed);
	free(output);
	return failed;
}

static int test_scales(void)
{
	const uint64_t n = 128, groups = 8, total = n * groups;
	unsigned char source[1024], packed[1024], transposed[1024], output[1024];
	for (uint64_t i = 0; i < total; ++i)
		source[i] = (unsigned char)(i * 11 + 3);
	for (uint64_t row = 0; row < n; ++row)
		for (uint64_t group = 0; group < groups; ++group)
			transposed[group * n + row] = source[row * groups + group];
	for (uint64_t base = 0; base < total; base += 64)
		for (uint32_t i = 0; i < 64; ++i)
			packed[base + i] = transposed[base + scale_permutation[i]];
	if (dumpit_inverse_humming_scale(packed, output, n, groups) ||
	    memcmp(source, output, total))
		return 1;
	for (uint64_t block = 0; block < n / 128; ++block)
		for (uint64_t k = 0; k < groups / 4; ++k)
			for (uint32_t row = 0; row < 32; ++row)
				for (uint32_t a = 0; a < 4; ++a)
					for (uint32_t c = 0; c < 4; ++c) {
						uint64_t source_offset = ((((block * 4 + a) * 32 + row) * (groups / 4) + k) * 4 + c);
						uint64_t destination = ((((block * (groups / 4) + k) * 32 + row) * 4 + a) * 4 + c);
						packed[destination] = source[source_offset];
					}
	return dumpit_inverse_cutlass_scale(packed, output, n, groups) ||
	       memcmp(source, output, total);
}

static int test_bias(void)
{
	uint16_t source[32], packed[32], output[32];
	for (uint32_t i = 0; i < 32; ++i)
		source[i] = (uint16_t)(i * 101 + 7);
	for (uint32_t i = 0; i < 32; ++i)
		packed[i] = source[bias_permutation[i]];
	return dumpit_inverse_humming_bias((const unsigned char *)packed,
		(unsigned char *)output, 32) || memcmp(source, output, sizeof(source));
}

int main(void)
{
	if (test_weight() || test_scales() || test_bias() ||
	    dumpit_inverse_humming_w4a16_weight(NULL, NULL, 63, 64) == 0 ||
	    dumpit_inverse_cutlass_scale(NULL, NULL, 127, 4) == 0 ||
	    dumpit_inverse_humming_bias(NULL, NULL, 31) == 0) {
		puts("weight-layout tests FAILED");
		return 1;
	}
	puts("weight-layout tests passed");
	return 0;
}
