/* SPDX-License-Identifier: MIT */
#ifndef DUMPIT_GPU_FORENSICS_H
#define DUMPIT_GPU_FORENSICS_H

#include <stdbool.h>
#include <stdint.h>

#include "dumpit_gpu_uapi.h"

int dumpit_gpu_scan(int device, const struct dumpit_gpu_select *selection,
		    uint64_t offset, uint64_t size, uint64_t read_size);
int dumpit_gpu_locate(int device, const struct dumpit_gpu_select *selection,
		      const char *path, uint64_t file_offset, uint64_t offset,
		      uint64_t size, uint64_t read_size);
int dumpit_gpu_diff(int device, const struct dumpit_gpu_select *selection,
		    const char *target_path, const char *reference_path,
		    const char *map_path, const char *map_out_path,
		    const char *report_path, bool auto_map, bool verbose,
		    uint64_t vram_offset, bool have_vram_offset,
		    uint64_t read_size);
int dumpit_gpu_verify(int device, const struct dumpit_gpu_select *selection,
		      const char *path, const char *map_path,
		      uint64_t vram_offset, uint64_t size, bool have_size,
		      uint64_t read_size, uint64_t file_offset,
		      bool have_file_offset, const char *map_out_path,
		      bool auto_map);

#endif
