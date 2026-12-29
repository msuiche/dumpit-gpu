/* SPDX-License-Identifier: MIT */
/*
 * Module Name: dumpit-gpu runtime metadata mapping
 * Abstract: Exact GPU-VA physical mapping for transformed engine tensors.
 * Author: Matt Suiche (@msuiche), 2026-12-28
 */
#ifndef DUMPIT_GPU_RUNTIME_MAP_H
#define DUMPIT_GPU_RUNTIME_MAP_H

#include <stdbool.h>
#include <stdint.h>
#include "dumpit_gpu_uapi.h"

bool dumpit_gpu_is_runtime_metadata(const char *path);
int dumpit_gpu_runtime_verify(int device,
	const struct dumpit_gpu_select *selection, const char *manifest_path,
	uint64_t read_size);
int dumpit_gpu_runtime_diff(int device,
	const struct dumpit_gpu_select *selection, const char *target_manifest,
	const char *reference_manifest, const char *report_path, bool verbose,
	uint64_t read_size);

#endif
