// SPDX-License-Identifier: MIT
/*
 * Module Name: dumpit-gpu formatting tests
 * Abstract: Unit tests for human-readable byte and rate formatting.
 * Author: Matt Suiche (@msuiche), 2026-12-27
 */
#include "../tools/format.h"

#include <stdio.h>
#include <string.h>

static int failures;

static void check(uint64_t bytes, const char *expected)
{
	char buffer[32];

	dumpit_format_bytes(bytes, buffer, sizeof(buffer));
	if (strcmp(buffer, expected)) {
		fprintf(stderr, "FAIL %llu: got %s, expected %s\n",
			(unsigned long long)bytes, buffer, expected);
		++failures;
	}
}

int main(void)
{
	check(0, "0 B");
	check(1023, "1023 B");
	check(1024, "1.00 KiB");
	check(1048576, "1.00 MiB");
	check(16777216, "16.00 MiB");
	check(28170907648ULL, "26.24 GiB");
	check(33731706880ULL, "31.42 GiB");
	check(1099511627776ULL, "1.00 TiB");
	{
		char buffer[32];
		dumpit_format_count(0, buffer, sizeof(buffer));
		if (strcmp(buffer, "0")) ++failures;
		dumpit_format_count(1000, buffer, sizeof(buffer));
		if (strcmp(buffer, "1,000")) ++failures;
		dumpit_format_count(17401183328ULL, buffer, sizeof(buffer));
		if (strcmp(buffer, "17,401,183,328")) ++failures;
	}
	if (failures)
		return 1;
	puts("format tests passed");
	return 0;
}
