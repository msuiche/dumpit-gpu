/* SPDX-License-Identifier: MIT */
#ifndef DUMPIT_GPU_HOSTRAM_SCAN_H
#define DUMPIT_GPU_HOSTRAM_SCAN_H

#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#define HOSTRAM_MAX_DIMENSIONS 5

struct hostram_tensor {
	uint64_t tensor_impl;
	uint64_t storage_impl;
	uint64_t pyobj;
	uint64_t gpu_va;
	uint64_t storage_va;
	uint64_t bytes;
	uint64_t storage_bytes;
	uint64_t numel;
	uint64_t dimensions[HOSTRAM_MAX_DIMENSIONS];
	uint64_t strides[HOSTRAM_MAX_DIMENSIONS];
	uint32_t ndim;
	uint32_t dtype_id;
};

int hostram_scan_tensors(pid_t pid, struct hostram_tensor **tensors,
			 size_t *count, uint64_t *host_bytes_read);
uint32_t hostram_dtype_size(uint32_t type);

#endif
