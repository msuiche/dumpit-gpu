// SPDX-License-Identifier: MIT
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "sha256.h"

static const uint32_t constants[64] = {
	0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
	0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
	0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
	0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
	0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
	0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
	0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
	0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
};

static uint32_t rotate(uint32_t value, unsigned int bits)
{
	return (value >> bits) | (value << (32 - bits));
}

static void transform(struct dumpit_sha256 *context, const unsigned char block[64])
{
	uint32_t words[64], a, b, c, d, e, f, g, h;
	for (unsigned int i = 0; i < 16; ++i)
		words[i] = (uint32_t)block[i * 4] << 24 | (uint32_t)block[i * 4 + 1] << 16 |
			(uint32_t)block[i * 4 + 2] << 8 | block[i * 4 + 3];
	for (unsigned int i = 16; i < 64; ++i) {
		uint32_t s0 = rotate(words[i - 15], 7) ^ rotate(words[i - 15], 18) ^ (words[i - 15] >> 3);
		uint32_t s1 = rotate(words[i - 2], 17) ^ rotate(words[i - 2], 19) ^ (words[i - 2] >> 10);
		words[i] = words[i - 16] + s0 + words[i - 7] + s1;
	}
	a = context->state[0]; b = context->state[1]; c = context->state[2]; d = context->state[3];
	e = context->state[4]; f = context->state[5]; g = context->state[6]; h = context->state[7];
	for (unsigned int i = 0; i < 64; ++i) {
		uint32_t s1 = rotate(e, 6) ^ rotate(e, 11) ^ rotate(e, 25);
		uint32_t choice = (e & f) ^ (~e & g);
		uint32_t first = h + s1 + choice + constants[i] + words[i];
		uint32_t s0 = rotate(a, 2) ^ rotate(a, 13) ^ rotate(a, 22);
		uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
		uint32_t second = s0 + majority;
		h = g; g = f; f = e; e = d + first;
		d = c; c = b; b = a; a = first + second;
	}
	context->state[0] += a; context->state[1] += b; context->state[2] += c; context->state[3] += d;
	context->state[4] += e; context->state[5] += f; context->state[6] += g; context->state[7] += h;
}

void dumpit_sha256_init(struct dumpit_sha256 *context)
{
	static const uint32_t initial[8] = {
		0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
		0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19,
	};
	memset(context, 0, sizeof(*context));
	memcpy(context->state, initial, sizeof(initial));
}

void dumpit_sha256_update(struct dumpit_sha256 *context,
			  const void *data, size_t size)
{
	const unsigned char *input = data;
	context->bytes += size;
	while (size) {
		size_t wanted = 64 - context->used < size ? 64 - context->used : size;
		memcpy(context->block + context->used, input, wanted);
		context->used += wanted;
		input += wanted;
		size -= wanted;
		if (context->used == 64) {
			transform(context, context->block);
			context->used = 0;
		}
	}
}

void dumpit_sha256_final(struct dumpit_sha256 *context, char hex[65])
{
	uint64_t bits = context->bytes * 8;
	unsigned char digest[32];
	context->block[context->used++] = 0x80;
	if (context->used > 56) {
		memset(context->block + context->used, 0, 64 - context->used);
		transform(context, context->block);
		context->used = 0;
	}
	memset(context->block + context->used, 0, 56 - context->used);
	for (unsigned int i = 0; i < 8; ++i)
		context->block[63 - i] = (unsigned char)(bits >> (i * 8));
	transform(context, context->block);
	for (unsigned int i = 0; i < 8; ++i)
		for (unsigned int j = 0; j < 4; ++j)
			digest[i * 4 + j] = (unsigned char)(context->state[i] >> (24 - j * 8));
	for (unsigned int i = 0; i < 32; ++i)
		snprintf(hex + i * 2, 3, "%02x", digest[i]);
	memset(context, 0, sizeof(*context));
}

int dumpit_sha256_file(const char *path, char hex[65])
{
	struct dumpit_sha256 context;
	unsigned char buffer[1024 * 1024];
	int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW), ret = -1;
	if (fd < 0)
		return -1;
	dumpit_sha256_init(&context);
	for (;;) {
		ssize_t got = read(fd, buffer, sizeof(buffer));
		if (got < 0 && errno == EINTR)
			continue;
		if (got < 0)
			goto out;
		if (!got)
			break;
		dumpit_sha256_update(&context, buffer, (size_t)got);
	}
	dumpit_sha256_final(&context, hex);
	ret = 0;
out:
	close(fd);
	return ret;
}
