/* SPDX-License-Identifier: MIT */
#ifndef _DUMPIT_GPU_UAPI_H
#define _DUMPIT_GPU_UAPI_H

#include <linux/ioctl.h>
#include <linux/types.h>

#define DUMPIT_GPU_DEVICE_NAME "dumpit-gpu"
#define DUMPIT_GPU_UUID_SIZE 16

struct dumpit_gpu_select {
	__u8 uuid[DUMPIT_GPU_UUID_SIZE];
	__u64 vram_size;
	__u64 readable_size;
	__u64 max_allocatable_address;
	__u32 io_chunk_size;
	__u32 reserved;
};
struct dumpit_gpu_physical_extent {
	__u64 gpu_va;
	__u64 physical_offset;
	__u64 length;
};

struct dumpit_gpu_translate {
	__u64 gpu_va;
	__u64 length;
	__u32 pid;
	__u32 page_size;
	__u32 extent_count;
	__u32 max_extents;
	__u64 extents;
};

#define DUMPIT_GPU_IOC_MAGIC 0xd6
#define DUMPIT_GPU_IOC_SELECT \
	_IOWR(DUMPIT_GPU_IOC_MAGIC, 0x01, struct dumpit_gpu_select)
#define DUMPIT_GPU_IOC_TRANSLATE \
	_IOWR(DUMPIT_GPU_IOC_MAGIC, 0x02, struct dumpit_gpu_translate)

#endif
