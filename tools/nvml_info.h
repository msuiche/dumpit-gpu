/* SPDX-License-Identifier: MIT */
#ifndef DUMPIT_GPU_NVML_INFO_H
#define DUMPIT_GPU_NVML_INFO_H

#include <stdbool.h>
#include <stdint.h>

struct gpu_metadata {
	unsigned int index;
	unsigned int minor_number;
	char name[96];
	char uuid[96];
	char serial[30];
	char vbios[32];
	char pci_bus_id[32];
	uint32_t pci_device_id;
	uint32_t pci_subsystem_id;
	uint64_t memory_total;
	uint64_t memory_reserved;
	uint64_t memory_free;
	uint64_t memory_used;
	uint64_t bar1_total;
	uint64_t bar1_free;
	uint64_t bar1_used;
	uint32_t persistence_mode;
	uint32_t compute_mode;
	uint32_t power_limit_mw;
	uint32_t temperature_c;
	uint32_t shared_copy_engines;
	char driver_version[80];
	char nvml_version[80];
	bool has_serial;
	bool has_vbios;
	bool has_bar1;
	bool has_persistence;
	bool has_compute_mode;
	bool has_power_limit;
	bool has_temperature;
	bool has_attributes;
};

int gpu_metadata_select(const char *uuid, unsigned int index,
			struct gpu_metadata *metadata);
void gpu_metadata_shutdown(void);

#endif
