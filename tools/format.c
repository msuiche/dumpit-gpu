// SPDX-License-Identifier: MIT
#include "format.h"

#include <stdio.h>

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
