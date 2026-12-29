// SPDX-License-Identifier: MIT
/*
 * Module Name: dumpit-gpu formatting
 * Abstract: Human-readable formatting for byte sizes and transfer rates.
 * Author: Matt Suiche (@msuiche), 2026-12-27
 */
#include "format.h"

#include <stdio.h>

void dumpit_format_count(uint64_t value, char *buffer, size_t size)
{
	char digits[32];
	size_t length = 0, used = 0;
	if (!size)
		return;
	do {
		digits[length++] = (char)('0' + value % 10);
		value /= 10;
	} while (value && length < sizeof(digits));
	for (size_t i = 0; i < length && used + 1 < size; ++i) {
		if (i && (length - i) % 3 == 0 && used + 1 < size)
			buffer[used++] = ',';
		buffer[used++] = digits[length - i - 1];
	}
	buffer[used] = '\0';
}

void dumpit_format_bytes(uint64_t bytes, char *buffer, size_t size)
{
	static const char *const units[] = { "B", "KiB", "MiB", "GiB", "TiB" };
	double value = (double)bytes;
	size_t unit = 0;

	while (value >= 1024.0 && unit < sizeof(units) / sizeof(units[0]) - 1) {
		value /= 1024.0;
		++unit;
	}
	if (!unit)
		snprintf(buffer, size, "%llu B", (unsigned long long)bytes);
	else
		snprintf(buffer, size, "%.2f %s", value, units[unit]);
}
