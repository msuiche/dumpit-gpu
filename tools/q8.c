// SPDX-License-Identifier: MIT
/*
 * Module Name: dumpit-gpu Q8_0 codec
 * Abstract: BF16, F16, and F32 conversion with deterministic Q8_0 quantization.
 * Author: Matt Suiche (@msuiche), 2026-12-27
 */
#include "q8.h"

#include <math.h>
#include <stdint.h>

#define Q8_0_BLOCK_ELEMENTS 32u
#define Q8_0_BLOCK_BYTES 34u

static inline float q8_fp32_from_bits(uint32_t bits)
{
	union {
		uint32_t bits;
		float value;
	} conversion = { bits };

	return conversion.value;
}

static inline uint32_t q8_fp32_to_bits(float value)
{
	union {
		float value;
		uint32_t bits;
	} conversion = { value };

	return conversion.bits;
}

/* These conversions mirror ggml_compute_fp16_to_fp32/fp32_to_fp16. */
static float q8_fp16_to_fp32(uint16_t value)
{
	const uint32_t bits = (uint32_t)value << 16;
	const uint32_t sign = bits & UINT32_C(0x80000000);
	const uint32_t twice_bits = bits + bits;
	const uint32_t exponent_offset = UINT32_C(0xe0) << 23;
	const float normalized = q8_fp32_from_bits((twice_bits >> 4) +
		exponent_offset) * 0x1.0p-112f;
	const float denormalized = q8_fp32_from_bits((twice_bits >> 17) |
		(UINT32_C(126) << 23)) - 0.5f;
	const uint32_t result = sign | (twice_bits < (UINT32_C(1) << 27) ?
		q8_fp32_to_bits(denormalized) : q8_fp32_to_bits(normalized));

	return q8_fp32_from_bits(result);
}

static uint16_t q8_fp32_to_fp16(float value)
{
	float base = (fabsf(value) * 0x1.0p+112f) * 0x1.0p-110f;
	const uint32_t bits = q8_fp32_to_bits(value);
	const uint32_t twice_bits = bits + bits;
	const uint32_t sign = bits & UINT32_C(0x80000000);
	uint32_t bias = twice_bits & UINT32_C(0xff000000);

	if (bias < UINT32_C(0x71000000))
		bias = UINT32_C(0x71000000);
	base = q8_fp32_from_bits((bias >> 1) + UINT32_C(0x07800000)) + base;

	{
		const uint32_t base_bits = q8_fp32_to_bits(base);
		const uint32_t exponent = (base_bits >> 13) & UINT32_C(0x00007c00);
		const uint32_t mantissa = base_bits & UINT32_C(0x00000fff);
		const uint32_t nonsign = exponent + mantissa;

		return (uint16_t)((sign >> 16) |
			(twice_bits > UINT32_C(0xff000000) ? UINT16_C(0x7e00) :
			 nonsign));
	}
}

static float q8_load(const void *source, enum q8_type type, size_t index)
{
	switch (type) {
	case Q8_TYPE_F32:
		return ((const float *)source)[index];
	case Q8_TYPE_F16:
		return q8_fp16_to_fp32(((const uint16_t *)source)[index]);
	case Q8_TYPE_BF16:
		return q8_fp32_from_bits((uint32_t)
			((const uint16_t *)source)[index] << 16);
	default:
		return 0.0f;
	}
}

int q8_0_encoded_size(size_t element_count, size_t *encoded_size)
{
	if (!encoded_size || element_count % Q8_0_BLOCK_ELEMENTS)
		return -1;
	if (element_count / Q8_0_BLOCK_ELEMENTS > SIZE_MAX / Q8_0_BLOCK_BYTES)
		return -1;
	*encoded_size = element_count / Q8_0_BLOCK_ELEMENTS * Q8_0_BLOCK_BYTES;
	return 0;
}

int q8_0_encode(const void *source, size_t element_count,
		enum q8_type source_type, void *output, size_t output_size)
{
	size_t encoded_size;
	size_t block;
	uint8_t *bytes = output;

	if (!source || !output)
		return -1;
	if (source_type != Q8_TYPE_F32 && source_type != Q8_TYPE_F16 &&
	    source_type != Q8_TYPE_BF16)
		return -1;
	if (q8_0_encoded_size(element_count, &encoded_size) ||
	    output_size < encoded_size)
		return -1;

	for (block = 0; block < element_count / Q8_0_BLOCK_ELEMENTS; ++block) {
		const size_t first = block * Q8_0_BLOCK_ELEMENTS;
		const size_t destination = block * Q8_0_BLOCK_BYTES;
		float absolute_max = 0.0f;
		float scale;
		float inverse_scale;
		uint16_t scale_bits;
		size_t j;

		for (j = 0; j < Q8_0_BLOCK_ELEMENTS; ++j) {
			const float value = q8_load(source, source_type, first + j);
			const float absolute = fabsf(value);

			if (absolute_max < absolute)
				absolute_max = absolute;
		}

		scale = absolute_max / 127.0f;
		inverse_scale = scale ? 1.0f / scale : 0.0f;
		scale_bits = q8_fp32_to_fp16(scale);
		bytes[destination] = (uint8_t)scale_bits;
		bytes[destination + 1] = (uint8_t)(scale_bits >> 8);

		for (j = 0; j < Q8_0_BLOCK_ELEMENTS; ++j) {
			const float scaled = q8_load(source, source_type, first + j) *
				inverse_scale;
			const int8_t quantized = (int8_t)roundf(scaled);

			bytes[destination + 2 + j] = (uint8_t)quantized;
		}
	}
	return 0;
}
