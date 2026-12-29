// SPDX-License-Identifier: MIT
#define _POSIX_C_SOURCE 200809L
#include <stdarg.h>
#include <stdio.h>
#include <time.h>

#include "progress.h"

void dumpit_progress_header(const char *title)
{
	fprintf(stderr, "\n%s\n", title);
	fprintf(stderr, "  %-25s | %-8s | Evidence\n", "Step", "Status");
	fprintf(stderr, "  -------------------------+----------+----------------------------------------\n");
	fflush(stderr);
}

void dumpit_progress_row(const char *step, const char *status,
			 const char *format, ...)
{
	va_list arguments;
	fprintf(stderr, "  %-25s | %-8s | ", step, status);
	va_start(arguments, format);
	vfprintf(stderr, format, arguments);
	va_end(arguments);
	fputc('\n', stderr);
	fflush(stderr);
}

double dumpit_progress_now(void)
{
	struct timespec now;
	clock_gettime(CLOCK_MONOTONIC, &now);
	return (double)now.tv_sec + (double)now.tv_nsec / 1000000000.0;
}
