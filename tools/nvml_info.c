// SPDX-License-Identifier: MIT
/*
 * Module Name: dumpit-gpu NVML information
 * Abstract: NVIDIA GPU identity, memory, and driver telemetry through NVML.
 * Author: Matt Suiche (@msuiche), 2026-12-27
 */
#include <stdio.h>
#include <string.h>
#include <strings.h>
#include "nvml_info.h"

typedef struct nvmlDevice_st *nvmlDevice_t;

typedef struct {
	unsigned int version;
	unsigned long long total;
	unsigned long long reserved;
	unsigned long long free;
	unsigned long long used;
} nvmlMemory_v2_t;

typedef struct {
	unsigned long long total;
	unsigned long long free;
	unsigned long long used;
} nvmlMemory_t;

typedef struct {
	unsigned long long bar1Total;
	unsigned long long bar1Free;
	unsigned long long bar1Used;
} nvmlBAR1Memory_t;

typedef struct {
	char busIdLegacy[16];
	unsigned int domain;
	unsigned int bus;
	unsigned int device;
	unsigned int pciDeviceId;
	unsigned int pciSubSystemId;
	char busId[32];
} nvmlPciInfo_t;

typedef struct {
	unsigned int multiprocessorCount;
	unsigned int sharedCopyEngineCount;
	unsigned int sharedDecoderCount;
	unsigned int sharedEncoderCount;
	unsigned int sharedJpegCount;
	unsigned int sharedOfaCount;
	unsigned int gpuInstanceSliceCount;
	unsigned int computeInstanceSliceCount;
	unsigned long long memorySizeMB;
} nvmlDeviceAttributes_t;

extern int nvmlInit_v2(void);
extern int nvmlShutdown(void);
extern const char *nvmlErrorString(int result);
extern int nvmlDeviceGetCount_v2(unsigned int *count);
extern int nvmlDeviceGetHandleByIndex_v2(unsigned int index,
					 nvmlDevice_t *device);
extern int nvmlDeviceGetName(nvmlDevice_t device, char *name, unsigned int size);
extern int nvmlDeviceGetMinorNumber(nvmlDevice_t device, unsigned int *minor);
extern int nvmlDeviceGetUUID(nvmlDevice_t device, char *uuid, unsigned int size);
extern int nvmlDeviceGetSerial(nvmlDevice_t device, char *serial,
			       unsigned int size);
extern int nvmlDeviceGetVbiosVersion(nvmlDevice_t device, char *version,
				     unsigned int size);
extern int nvmlDeviceGetPciInfo_v3(nvmlDevice_t device, nvmlPciInfo_t *pci);
extern int nvmlDeviceGetMemoryInfo(nvmlDevice_t device, nvmlMemory_t *memory);
extern int nvmlDeviceGetMemoryInfo_v2(nvmlDevice_t device,
				      nvmlMemory_v2_t *memory);
extern int nvmlDeviceGetBAR1MemoryInfo(nvmlDevice_t device,
				       nvmlBAR1Memory_t *memory);
extern int nvmlDeviceGetPersistenceMode(nvmlDevice_t device,
					unsigned int *mode);
extern int nvmlDeviceGetComputeMode(nvmlDevice_t device, unsigned int *mode);
extern int nvmlDeviceGetPowerManagementLimit(nvmlDevice_t device,
					     unsigned int *limit_mw);
extern int nvmlDeviceGetTemperature(nvmlDevice_t device, unsigned int sensor,
				    unsigned int *temperature);
extern int nvmlDeviceGetAttributes_v2(nvmlDevice_t device,
				      nvmlDeviceAttributes_t *attributes);
extern int nvmlSystemGetDriverVersion(char *version, unsigned int size);
extern int nvmlSystemGetNVMLVersion(char *version, unsigned int size);

static int nvml_initialized;

static int nvml_check(int status, const char *operation)
{
	if (!status)
		return 0;
	fprintf(stderr, "%s: %s\n", operation, nvmlErrorString(status));
	return -1;
}

static int uuid_matches(const char *nvml_uuid, const char *requested)
{
	if (!strncmp(nvml_uuid, "GPU-", 4))
		nvml_uuid += 4;
	if (!strncmp(requested, "GPU-", 4))
		requested += 4;
	return !strcasecmp(nvml_uuid, requested);
}

static int populate_metadata(nvmlDevice_t device, struct gpu_metadata *gpu)
{
	nvmlMemory_v2_t memory = {
		.version = (unsigned int)(sizeof(memory) | (2U << 24U))
	};
	nvmlMemory_t legacy_memory;
	nvmlPciInfo_t pci = {0};

	if (nvml_check(nvmlDeviceGetName(device, gpu->name, sizeof(gpu->name)),
		       "nvmlDeviceGetName") ||
	    nvml_check(nvmlDeviceGetMinorNumber(device, &gpu->minor_number),
		       "nvmlDeviceGetMinorNumber") ||
	    nvml_check(nvmlDeviceGetUUID(device, gpu->uuid, sizeof(gpu->uuid)),
		       "nvmlDeviceGetUUID") ||
	    nvml_check(nvmlDeviceGetPciInfo_v3(device, &pci),
		       "nvmlDeviceGetPciInfo_v3") ||
	    nvml_check(nvmlSystemGetDriverVersion(gpu->driver_version,
						  sizeof(gpu->driver_version)),
		       "nvmlSystemGetDriverVersion") ||
	    nvml_check(nvmlSystemGetNVMLVersion(gpu->nvml_version,
						sizeof(gpu->nvml_version)),
		       "nvmlSystemGetNVMLVersion"))
		return -1;

	if (!nvmlDeviceGetMemoryInfo_v2(device, &memory)) {
		gpu->memory_total = memory.total;
		gpu->memory_reserved = memory.reserved;
		gpu->memory_free = memory.free;
		gpu->memory_used = memory.used;
	} else {
		memset(&legacy_memory, 0, sizeof(legacy_memory));
		if (nvml_check(nvmlDeviceGetMemoryInfo(device, &legacy_memory),
			       "nvmlDeviceGetMemoryInfo"))
			return -1;
		gpu->memory_total = legacy_memory.total;
		gpu->memory_free = legacy_memory.free;
		gpu->memory_used = legacy_memory.used;
	}
	gpu->pci_device_id = pci.pciDeviceId;
	gpu->pci_subsystem_id = pci.pciSubSystemId;
	snprintf(gpu->pci_bus_id, sizeof(gpu->pci_bus_id), "%s", pci.busId);

	if (!nvmlDeviceGetSerial(device, gpu->serial, sizeof(gpu->serial)))
		gpu->has_serial = true;
	if (!nvmlDeviceGetVbiosVersion(device, gpu->vbios, sizeof(gpu->vbios)))
		gpu->has_vbios = true;
	{
		nvmlBAR1Memory_t bar1 = {0};
		if (!nvmlDeviceGetBAR1MemoryInfo(device, &bar1)) {
			gpu->bar1_total = bar1.bar1Total;
			gpu->bar1_free = bar1.bar1Free;
			gpu->bar1_used = bar1.bar1Used;
			gpu->has_bar1 = true;
		}
	}
	if (!nvmlDeviceGetPersistenceMode(device, &gpu->persistence_mode))
		gpu->has_persistence = true;
	if (!nvmlDeviceGetComputeMode(device, &gpu->compute_mode))
		gpu->has_compute_mode = true;
	if (!nvmlDeviceGetPowerManagementLimit(device, &gpu->power_limit_mw))
		gpu->has_power_limit = true;
	if (!nvmlDeviceGetTemperature(device, 0, &gpu->temperature_c))
		gpu->has_temperature = true;
	{
		nvmlDeviceAttributes_t attributes = {0};
		if (!nvmlDeviceGetAttributes_v2(device, &attributes)) {
			gpu->shared_copy_engines = attributes.sharedCopyEngineCount;
			gpu->has_attributes = true;
		}
	}
	return 0;
}

int gpu_metadata_select(const char *uuid, unsigned int index,
			struct gpu_metadata *metadata)
{
	nvmlDevice_t device = NULL;
	unsigned int count = 0;
	unsigned int i;
	int status;

	memset(metadata, 0, sizeof(*metadata));
	status = nvmlInit_v2();
	if (nvml_check(status, "nvmlInit_v2"))
		return -1;
	nvml_initialized = 1;
	if (nvml_check(nvmlDeviceGetCount_v2(&count), "nvmlDeviceGetCount_v2"))
		goto error;
	if (!count) {
		fprintf(stderr, "NVML found no NVIDIA GPUs\n");
		goto error;
	}
	if (uuid) {
		for (i = 0; i < count; ++i) {
			char candidate[96] = {0};
			nvmlDevice_t handle;

			if (nvmlDeviceGetHandleByIndex_v2(i, &handle) ||
			    nvmlDeviceGetUUID(handle, candidate, sizeof(candidate)))
				continue;
			if (uuid_matches(candidate, uuid)) {
				index = i;
				device = handle;
				break;
			}
		}
		if (!device) {
			fprintf(stderr, "GPU UUID not found through NVML: %s\n", uuid);
			goto error;
		}
	} else if (nvml_check(nvmlDeviceGetHandleByIndex_v2(index, &device),
			      "nvmlDeviceGetHandleByIndex_v2")) {
		goto error;
	}

	metadata->index = index;
	if (populate_metadata(device, metadata))
		goto error;
	return 0;
error:
	gpu_metadata_shutdown();
	return -1;
}

void gpu_metadata_shutdown(void)
{
	if (nvml_initialized) {
		nvmlShutdown();
		nvml_initialized = 0;
	}
}
