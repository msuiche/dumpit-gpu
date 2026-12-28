// SPDX-License-Identifier: MIT
/*
 * Module Name: dumpit-gpu Q8_0 codec tests
 * Abstract: Deterministic unit vectors for numeric conversion and Q8_0 quantization.
 * Author: Matt Suiche (@msuiche), 2026-12-27
 */
#include "../tools/q8.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int failures;

#define CHECK(condition) do { \
	if (!(condition)) { \
		fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition); \
		++failures; \
	} \
} while (0)

static void check_encoding(const void *source, size_t count, enum q8_type type,
			   const uint8_t *expected, size_t expected_size,
			   const char *name)
{
	uint8_t actual[128];
	size_t encoded_size = 0;
	size_t i;

	memset(actual, 0xa5, sizeof(actual));
	CHECK(q8_0_encoded_size(count, &encoded_size) == 0);
	CHECK(encoded_size == expected_size);
	CHECK(q8_0_encode(source, count, type, actual, sizeof(actual)) == 0);
	if (memcmp(actual, expected, expected_size)) {
		fprintf(stderr, "FAIL %s: encoded bytes differ\n", name);
		for (i = 0; i < expected_size; ++i) {
			if (actual[i] != expected[i])
				fprintf(stderr, "  byte %zu: got %02x, expected %02x\n",
					i, actual[i], expected[i]);
		}
		++failures;
	}
	for (i = expected_size; i < sizeof(actual); ++i) {
		if (actual[i] != 0xa5) {
			fprintf(stderr, "FAIL %s: wrote past encoded output at %zu\n",
				name, i);
			++failures;
			break;
		}
	}
}

static void test_f32_blocks(void)
{
	float values[96] = { 0.0f };
	/* Each expected block is scale.lo, scale.hi, then 32 int8 bytes. */
	static const uint8_t expected[102] = {
		[0] = 0x08, [1] = 0x3c, /* 128 / 127, rounded to FP16 */
		[2] = 0x81, [3] = 0x7e, [4] = 0x01, [5] = 0xff,
		[34] = 0x08, [35] = 0x3c,
		[36] = 0x7f, [37] = 0x82, [38] = 0x01, [39] = 0xff,
		[68] = 0x00, [69] = 0x00, /* zero scale */
	};

	values[0] = -128.0f;
	values[1] = 127.0f;
	values[2] = 1.5f;
	values[3] = -1.5f;
	values[32] = 128.0f;
	values[33] = -127.0f;
	values[34] = 1.5f;
	values[35] = -1.5f;
	check_encoding(values, 96, Q8_TYPE_F32, expected, sizeof(expected),
		"F32 absolute maximum and zero scales across blocks");
}

static void test_f16(void)
{
	uint16_t values[32] = { 0 };
	static const uint8_t expected[34] = {
		[0] = 0x08, [1] = 0x24, /* 2 / 127, rounded to FP16 */
		[2] = 0x81, [3] = 0x5f, [4] = 0x20, [5] = 0xe0,
	};

	values[0] = 0xc000; /* -2.0 */
	values[1] = 0x3e00; /* +1.5 */
	values[2] = 0x3800; /* +0.5 */
	values[3] = 0xb800; /* -0.5 */
	values[4] = 0x0001; /* smallest positive subnormal, quantizes to zero */
	check_encoding(values, 32, Q8_TYPE_F16, expected, sizeof(expected),
		"F16 normal and subnormal decoding");
}

static void test_bf16(void)
{
	uint16_t values[32] = { 0 };
	static const uint8_t expected[34] = {
		[0] = 0x08, [1] = 0x28, /* 4 / 127, rounded to FP16 */
		[2] = 0x81, [3] = 0x6f, [4] = 0xf0, [5] = 0x30,
	};

	values[0] = 0xc080; /* -4.0 */
	values[1] = 0x4060; /* +3.5 */
	values[2] = 0xbf00; /* -0.5 */
	values[3] = 0x3fc0; /* +1.5 */
	values[4] = 0x0001; /* smallest positive subnormal, quantizes to zero */
	check_encoding(values, 32, Q8_TYPE_BF16, expected, sizeof(expected),
		"BF16 normal and subnormal decoding");
}

static void check_rejected(const void *source, size_t count, enum q8_type type,
			   size_t output_size, const char *name)
{
	uint8_t output[34];
	uint8_t untouched[34];

	memset(output, 0xa5, sizeof(output));
	memset(untouched, 0xa5, sizeof(untouched));
	CHECK(q8_0_encode(source, count, type, output, output_size) == -1);
	if (memcmp(output, untouched, sizeof(output))) {
		fprintf(stderr, "FAIL %s: rejected encode modified output\n", name);
		++failures;
	}
}

static void test_malformed_input(void)
{
	float values[32] = { 0.0f };
	uint8_t output[34];
	size_t size = 123;
	const size_t overflowing_count = SIZE_MAX - SIZE_MAX % 32u;

	CHECK(q8_0_encoded_size(0, &size) == 0 && size == 0);
	CHECK(q8_0_encoded_size(32, &size) == 0 && size == 34);
	CHECK(q8_0_encoded_size(64, &size) == 0 && size == 68);
	CHECK(q8_0_encoded_size(31, &size) == -1);
	CHECK(q8_0_encoded_size(33, &size) == -1);
	CHECK(q8_0_encoded_size(overflowing_count, &size) == -1);
	CHECK(q8_0_encoded_size(32, NULL) == -1);

	CHECK(q8_0_encode(NULL, 32, Q8_TYPE_F32, output, sizeof(output)) == -1);
	CHECK(q8_0_encode(values, 32, Q8_TYPE_F32, NULL, sizeof(output)) == -1);
	CHECK(q8_0_encode(NULL, 0, Q8_TYPE_F32, output, 0) == -1);
	CHECK(q8_0_encode(values, 0, Q8_TYPE_F32, NULL, 0) == -1);
	check_rejected(values, 31, Q8_TYPE_F32, sizeof(output),
		"non-block-multiple count");
	check_rejected(values, 32, (enum q8_type)2, sizeof(output),
		"invalid GGUF type");
	check_rejected(values, 32, Q8_TYPE_F32, sizeof(output) - 1,
		"insufficient output");
	check_rejected(values, overflowing_count, Q8_TYPE_F32, sizeof(output),
		"encoded size overflow");
	CHECK(q8_0_encode(values, 0, Q8_TYPE_F32, output, 0) == 0);
}

int main(void)
{
	test_f32_blocks();
	test_f16();
	test_bf16();
	test_malformed_input();
	if (failures) {
		fprintf(stderr, "%d Q8 test(s) failed\n", failures);
		return 1;
	}
	puts("Q8 tests passed");
	return 0;
}
