/* SPDX-License-Identifier: MIT */
#ifndef DUMPIT_GPU_FORMAT_H
#define DUMPIT_GPU_FORMAT_H

#include <stddef.h>
#include <stdint.h>

/* Format a byte count with two decimals and a binary unit. */
void dumpit_format_bytes(uint64_t bytes, char *buffer, size_t size);
/* Format an integer with thousands separators. */
void dumpit_format_count(uint64_t value, char *buffer, size_t size);

#endif
