/* SPDX-License-Identifier: MIT */
#ifndef DUMPIT_GPU_LOAD_CAPTURE_H
#define DUMPIT_GPU_LOAD_CAPTURE_H

int dumpit_gpu_capture_load(const char *output_directory, unsigned timeout_seconds);
int dumpit_gpu_reconstruct_original_shards(const char *consolidated_path,
	const char *capture_directory, const char *output_directory);

#endif
