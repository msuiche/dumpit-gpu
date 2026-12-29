/* SPDX-License-Identifier: MIT */
#ifndef DUMPIT_GPU_HOSTRAM_METADATA_H
#define DUMPIT_GPU_HOSTRAM_METADATA_H

#include <stdbool.h>
#include <sys/types.h>

#include "engine_info.h"

int dumpit_gpu_hostram_select_process(const struct dumpit_engine_list *engines,
				      pid_t requested_pid, bool have_requested_pid,
				      pid_t *pid);
int dumpit_gpu_hostram_acquire(pid_t pid, const char *output_directory,
			       const char *gpu_uuid, size_t model_index,
			       bool have_load_evidence);

#endif
