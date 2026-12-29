/* SPDX-License-Identifier: MIT */
/*
 * Module Name: dumpit-gpu runtime metadata mapping
 * Abstract: Exact GPU-VA physical mapping for transformed engine tensors.
 * Author: Matt Suiche (@msuiche), 2026-12-28
 */
#ifndef DUMPIT_GPU_RUNTIME_MAP_H
#define DUMPIT_GPU_RUNTIME_MAP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "dumpit_gpu_uapi.h"

#define DUMPIT_RUNTIME_MAX_DIMENSIONS 8

struct runtime_record {
	char *name;
	char *kind;
	char *payload;
	char *gpu_uuid;
	char *dtype;
	uint64_t bytes;
	uint64_t gpu_va;
	uint64_t storage_va;
	uint64_t storage_bytes;
	uint64_t dimensions[DUMPIT_RUNTIME_MAX_DIMENSIONS];
	uint32_t ndim;
	struct dumpit_gpu_physical_extent *extents;
	uint32_t extent_count;
	uint32_t page_size;
	bool supported;
};

struct runtime_manifest {
	struct runtime_record *records;
	size_t count;
	char *directory;
	char *source_model;
	char *model_class;
	uint64_t pid;
	uint64_t host_pid;
	uint64_t start_time;
	uint64_t generation;
};

int dumpit_gpu_runtime_load(const char *path, struct runtime_manifest *manifest);
void dumpit_gpu_runtime_free(struct runtime_manifest *manifest);

bool dumpit_gpu_is_runtime_metadata(const char *path);
int dumpit_gpu_runtime_verify(int device,
	const struct dumpit_gpu_select *selection, const char *manifest_path,
	uint64_t read_size);
int dumpit_gpu_runtime_diff(int device,
	const struct dumpit_gpu_select *selection, const char *target_manifest,
	const char *reference_manifest, const char *report_path, bool verbose,
	uint64_t read_size);

#endif
