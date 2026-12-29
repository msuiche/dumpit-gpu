// SPDX-License-Identifier: MIT
#include <stdio.h>
#include <string.h>

#include "../tools/sha256.h"

static int check(const char *input, const char *expected)
{
	struct dumpit_sha256 context;
	char hex[65];
	dumpit_sha256_init(&context);
	dumpit_sha256_update(&context, input, strlen(input));
	dumpit_sha256_final(&context, hex);
	if (strcmp(hex, expected)) {
		fprintf(stderr, "SHA-256 mismatch: %s\n", hex);
		return 1;
	}
	return 0;
}

int main(void)
{
	if (check("", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") ||
	    check("abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") ||
	    check("The quick brown fox jumps over the lazy dog",
		  "d7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592"))
		return 1;
	puts("SHA-256 tests passed");
	return 0;
}
