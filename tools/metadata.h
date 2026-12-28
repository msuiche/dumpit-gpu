/* SPDX-License-Identifier: MIT */
#ifndef DUMPIT_GPU_METADATA_H
#define DUMPIT_GPU_METADATA_H

#include <stddef.h>
#include <stdint.h>
#include "dumpit_gpu_uapi.h"
#include "nvml_info.h"
#include "engine_info.h"

#define DUMPIT_GPU_VERSION "0.2.0"

struct acquisition_metadata {
	const struct gpu_metadata *gpu;
	const struct dumpit_gpu_select *selection;
	const char *nvidia_device;
	const char *raw_member;
	uint64_t offset;
	uint64_t length;
	int compression_level;
	bool archive;
	const struct dumpit_engine_list *engines;
};

int metadata_create_json(const struct acquisition_metadata *metadata,
			 char **json, size_t *json_size);
void format_utc_timestamp(char *buffer, size_t size);

#endif
