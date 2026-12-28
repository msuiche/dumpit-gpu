// SPDX-License-Identifier: MIT
/*
 * Module Name: dumpit-gpu banner
 * Abstract: DumpIt-style branding and terminal launch-banner rendering.
 * Author: Matt Suiche (@msuiche), 2026-12-27
 */
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include "banner.h"
#include "metadata.h"

void dumpit_gpu_print_banner(void)
{
	static const char artwork[] =
		" ____  _   _ __  __ ____ ___ _____    ____ ____  _   _\n"
		"|  _ \\| | | |  \\/  |  _ \\_ _|_   _|  / ___|  _ \\| | | |\n"
		"| | | | | | | |\\/| | |_) | |  | |   | |  _| |_) | | | |\n"
		"| |_| | |_| | |  | |  __/| |  | |   | |_| |  __/| |_| |\n"
		"|____/ \\___/|_|  |_|_|  |___| |_|    \\____|_|    \\___/\n";
	const char *green = "";
	const char *dim = "";
	const char *reset = "";

	if (isatty(STDERR_FILENO) && !getenv("NO_COLOR")) {
		green = "\033[1;38;5;118m";
		dim = "\033[2m";
		reset = "\033[0m";
	}
	fprintf(stderr, "%s%s%s", green, artwork, reset);
	fprintf(stderr, "%s  DUMPIT FOR GPU // PHYSICAL VRAM // NVIDIA COPY ENGINE // v%s%s\n",
		dim, DUMPIT_GPU_VERSION, reset);
	fprintf(stderr, "%s  memory forensics never dies%s\n", dim, reset);
	fprintf(stderr,
		"%s  Copyright (c) 2026, Matt Suiche (@msuiche) - All Rights Reserved%s\n\n",
		dim, reset);
}
