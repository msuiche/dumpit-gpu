// SPDX-License-Identifier: MIT
/*
 * Module Name: dumpit-gpu metadata
 * Abstract: Host, GPU, acquisition, and inference-engine metadata serialization.
 * Author: Matt Suiche (@msuiche), 2026-12-27
 */
#define _GNU_SOURCE
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/utsname.h>
#include <time.h>
#include <unistd.h>
#include "metadata.h"

void format_utc_timestamp(char *buffer, size_t size)
{
	time_t now = time(NULL);
	struct tm utc;

	gmtime_r(&now, &utc);
	strftime(buffer, size, "%Y-%m-%dT%H:%M:%SZ", &utc);
}

static int read_trimmed(const char *path, char *output, size_t size)
{
	FILE *file = fopen(path, "re");
	size_t length;

	if (!file) {
		output[0] = '\0';
		return -1;
	}
	if (!fgets(output, (int)size, file))
		output[0] = '\0';
	fclose(file);
	length = strlen(output);
	while (length && (output[length - 1] == '\n' ||
			  output[length - 1] == '\r' ||
			  output[length - 1] == ' '))
		output[--length] = '\0';
	return 0;
}

static int read_named_value(const char *path, const char *name, char separator,
			    char *output, size_t size)
{
	FILE *file = fopen(path, "re");
	char *line = NULL;
	size_t capacity = 0;
	ssize_t length;
	int found = -1;

	output[0] = '\0';
	if (!file)
		return -1;
	while ((length = getline(&line, &capacity, file)) >= 0) {
		char *value;
		size_t name_length = strlen(name);

		if (strncmp(line, name, name_length))
			continue;
		value = line + name_length;
		while (*value == ' ' || *value == '\t')
			++value;
		if (*value++ != separator)
			continue;
		while (*value == ' ' || *value == '\t' || *value == '"')
			++value;
		while (length > 0 && (line[length - 1] == '\n' ||
				      line[length - 1] == '\r' ||
				      line[length - 1] == '"' ||
				      line[length - 1] == ' '))
			line[--length] = '\0';
		snprintf(output, size, "%s", value);
		found = 0;
		break;
	}
	free(line);
	fclose(file);
	return found;
}

static size_t valid_utf8_sequence(const unsigned char *p)
{
	if (p[0] >= 0xc2 && p[0] <= 0xdf)
		return (p[1] & 0xc0) == 0x80 ? 2 : 0;
	if (p[0] == 0xe0)
		return p[1] >= 0xa0 && p[1] <= 0xbf && (p[2] & 0xc0) == 0x80 ? 3 : 0;
	if ((p[0] >= 0xe1 && p[0] <= 0xec) || (p[0] >= 0xee && p[0] <= 0xef))
		return (p[1] & 0xc0) == 0x80 && (p[2] & 0xc0) == 0x80 ? 3 : 0;
	if (p[0] == 0xed)
		return p[1] >= 0x80 && p[1] <= 0x9f && (p[2] & 0xc0) == 0x80 ? 3 : 0;
	if (p[0] == 0xf0)
		return p[1] >= 0x90 && p[1] <= 0xbf &&
		       (p[2] & 0xc0) == 0x80 && (p[3] & 0xc0) == 0x80 ? 4 : 0;
	if (p[0] >= 0xf1 && p[0] <= 0xf3)
		return (p[1] & 0xc0) == 0x80 && (p[2] & 0xc0) == 0x80 &&
		       (p[3] & 0xc0) == 0x80 ? 4 : 0;
	if (p[0] == 0xf4)
		return p[1] >= 0x80 && p[1] <= 0x8f &&
		       (p[2] & 0xc0) == 0x80 && (p[3] & 0xc0) == 0x80 ? 4 : 0;
	return 0;
}

static void json_string(FILE *stream, const char *value)
{
	const unsigned char *p = (const unsigned char *)(value ? value : "");

	fputc('"', stream);
	while (*p) {
		if (*p >= 0x80) {
			size_t length = valid_utf8_sequence(p);
			if (!length) {
				fputs("\xef\xbf\xbd", stream);
				++p;
			} else {
				fwrite(p, 1, length, stream);
				p += length;
			}
			continue;
		}
		switch (*p) {
		case '"':
			fputs("\\\"", stream);
			break;
		case '\\':
			fputs("\\\\", stream);
			break;
		case '\b':
			fputs("\\b", stream);
			break;
		case '\f':
			fputs("\\f", stream);
			break;
		case '\n':
			fputs("\\n", stream);
			break;
		case '\r':
			fputs("\\r", stream);
			break;
		case '\t':
			fputs("\\t", stream);
			break;
		default:
			if (*p < 0x20)
				fprintf(stream, "\\u%04x", *p);
			else
				fputc(*p, stream);
		}
		++p;
	}
	fputc('"', stream);
}

static void json_key_string(FILE *stream, const char *key, const char *value,
			    int comma)
{
	json_string(stream, key);
	fputc(':', stream);
	json_string(stream, value);
	if (comma)
		fputc(',', stream);
}

static void json_optional_u64(FILE *stream, const char *key, bool available,
			      uint64_t value)
{
	json_string(stream, key);
	fputc(':', stream);
	if (available)
		fprintf(stream, "%" PRIu64, value);
	else
		fputs("null", stream);
}

int metadata_create_json(const struct acquisition_metadata *metadata,
			 char **json, size_t *json_size)
{
	struct utsname uts = {0};
	char timestamp[32], os_name[256], boot_id[128], cpu_model[256];
	char sys_vendor[128], product_name[256], product_version[128];
	char board_vendor[128], board_name[256], bios_version[128];
	char nvidia_version[1024], uvm_srcversion[128];
	char *buffer = NULL;
	size_t size = 0;
	FILE *stream;
	const struct gpu_metadata *gpu = metadata->gpu;
	const struct dumpit_gpu_select *selection = metadata->selection;

	uname(&uts);
	format_utc_timestamp(timestamp, sizeof(timestamp));
	read_named_value("/etc/os-release", "PRETTY_NAME", '=', os_name,
			 sizeof(os_name));
	read_trimmed("/proc/sys/kernel/random/boot_id", boot_id, sizeof(boot_id));
	read_named_value("/proc/cpuinfo", "model name", ':', cpu_model,
			 sizeof(cpu_model));
	read_trimmed("/sys/class/dmi/id/sys_vendor", sys_vendor, sizeof(sys_vendor));
	read_trimmed("/sys/class/dmi/id/product_name", product_name,
		     sizeof(product_name));
	read_trimmed("/sys/class/dmi/id/product_version", product_version,
		     sizeof(product_version));
	read_trimmed("/sys/class/dmi/id/board_vendor", board_vendor,
		     sizeof(board_vendor));
	read_trimmed("/sys/class/dmi/id/board_name", board_name, sizeof(board_name));
	read_trimmed("/sys/class/dmi/id/bios_version", bios_version,
		     sizeof(bios_version));
	read_trimmed("/proc/driver/nvidia/version", nvidia_version,
		     sizeof(nvidia_version));
	read_trimmed("/sys/module/nvidia_uvm/srcversion", uvm_srcversion,
		     sizeof(uvm_srcversion));

	stream = open_memstream(&buffer, &size);
	if (!stream)
		return -1;
	fputs("{\n  \"format_version\": 1,\n  \"tool\": {\n", stream);
	json_key_string(stream, "name", "dumpit-gpu", 1);
	json_key_string(stream, "version", DUMPIT_GPU_VERSION, 0);
	fputs("\n  },\n  \"created_utc\": ", stream);
	json_string(stream, timestamp);
	fputs(",\n  \"host\": {\n", stream);
	json_key_string(stream, "sysname", uts.sysname, 1);
	json_key_string(stream, "hostname", uts.nodename, 1);
	json_key_string(stream, "kernel_release", uts.release, 1);
	json_key_string(stream, "kernel_version", uts.version, 1);
	json_key_string(stream, "architecture", uts.machine, 1);
	json_key_string(stream, "os_pretty_name", os_name, 1);
	json_key_string(stream, "boot_id", boot_id, 1);
	json_key_string(stream, "cpu_model", cpu_model, 1);
	fprintf(stream, "\"logical_cpus\": %ld,\n", sysconf(_SC_NPROCESSORS_ONLN));
	fprintf(stream, "\"page_size\": %ld,\n", sysconf(_SC_PAGE_SIZE));
	fprintf(stream, "\"system_ram_bytes\": %" PRIu64 ",\n",
		(uint64_t)sysconf(_SC_PHYS_PAGES) *
		(uint64_t)sysconf(_SC_PAGE_SIZE));
	fputs("\"dmi\": {", stream);
	json_key_string(stream, "sys_vendor", sys_vendor, 1);
	json_key_string(stream, "product_name", product_name, 1);
	json_key_string(stream, "product_version", product_version, 1);
	json_key_string(stream, "board_vendor", board_vendor, 1);
	json_key_string(stream, "board_name", board_name, 1);
	json_key_string(stream, "bios_version", bios_version, 0);
	fputs("}\n  },\n  \"driver\": {\n", stream);
	json_key_string(stream, "nvidia_version_text", nvidia_version, 1);
	json_key_string(stream, "nvidia_uvm_srcversion", uvm_srcversion, 1);
	json_key_string(stream, "nvml_driver_version", gpu->driver_version, 1);
	json_key_string(stream, "nvml_version", gpu->nvml_version, 0);
	fputs("\n  },\n  \"gpu\": {\n", stream);
	fprintf(stream, "\"index\": %u,\n", gpu->index);
	fprintf(stream, "\"minor_number\": %u,\n", gpu->minor_number);
	json_key_string(stream, "name", gpu->name, 1);
	json_key_string(stream, "uuid", gpu->uuid, 1);
	json_key_string(stream, "serial", gpu->has_serial ? gpu->serial : "", 1);
	json_key_string(stream, "vbios", gpu->has_vbios ? gpu->vbios : "", 1);
	json_key_string(stream, "pci_bus_id", gpu->pci_bus_id, 1);
	fprintf(stream, "\"pci_device_id\": %" PRIu32 ",\n", gpu->pci_device_id);
	fprintf(stream, "\"pci_subsystem_id\": %" PRIu32 ",\n",
		gpu->pci_subsystem_id);
	fprintf(stream, "\"memory\": {\n");
	fprintf(stream, "\"total\": %" PRIu64 ",\n", gpu->memory_total);
	fprintf(stream, "\"reserved\": %" PRIu64 ",\n", gpu->memory_reserved);
	fprintf(stream, "\"free\": %" PRIu64 ",\n", gpu->memory_free);
	fprintf(stream, "\"used\": %" PRIu64 "\n  },\n", gpu->memory_used);
	fputs("\"bar1\": {\n", stream);
	json_optional_u64(stream, "total", gpu->has_bar1, gpu->bar1_total);
	fputc(',', stream);
	json_optional_u64(stream, "free", gpu->has_bar1, gpu->bar1_free);
	fputc(',', stream);
	json_optional_u64(stream, "used", gpu->has_bar1, gpu->bar1_used);
	fputs("},\n", stream);
	json_optional_u64(stream, "persistence_mode", gpu->has_persistence,
			  gpu->persistence_mode);
	fputc(',', stream);
	json_optional_u64(stream, "compute_mode", gpu->has_compute_mode,
			  gpu->compute_mode);
	fputc(',', stream);
	json_optional_u64(stream, "power_limit_mw", gpu->has_power_limit,
			  gpu->power_limit_mw);
	fputc(',', stream);
	json_optional_u64(stream, "temperature_c", gpu->has_temperature,
			  gpu->temperature_c);
	fputc(',', stream);
	json_optional_u64(stream, "shared_copy_engines", gpu->has_attributes,
			  gpu->shared_copy_engines);
	fputs("\n  },\n  \"acquisition\": {\n", stream);
	json_key_string(stream, "format", metadata->archive ? "tar.zst" : "raw", 1);
	json_key_string(stream, "raw_member", metadata->raw_member, 1);
	json_key_string(stream, "nvidia_device", metadata->nvidia_device, 1);
	json_key_string(stream, "dumpit_device", "/dev/" DUMPIT_GPU_DEVICE_NAME, 1);
	fprintf(stream, "\"physical_offset\": %" PRIu64 ",\n", metadata->offset);
	fprintf(stream, "\"length\": %" PRIu64 ",\n", metadata->length);
	fprintf(stream, "\"vram_size\": %" PRIu64 ",\n",
		(uint64_t)selection->vram_size);
	fprintf(stream, "\"readable_size\": %" PRIu64 ",\n",
		(uint64_t)selection->readable_size);
	fprintf(stream, "\"max_allocatable_address\": %" PRIu64 ",\n",
		(uint64_t)selection->max_allocatable_address);
	fprintf(stream, "\"io_chunk_size\": %u,\n", selection->io_chunk_size);
	fputs("\"atomic\": false,\n", stream);
	json_key_string(stream, "consistency", "live-non-atomic", 1);
	json_key_string(stream, "compression", metadata->archive ? "zstd" : "none", 1);
	fprintf(stream, "\"compression_level\": %d,\n", metadata->compression_level);
	fputs("\"zstd_frame_checksum\": ", stream);
	fputs(metadata->archive ? "true\n" : "false\n", stream);
	fputs("  },\n  \"inference_engines\": [\n", stream);
	if (metadata->engines) {
		for (size_t i = 0; i < metadata->engines->count; ++i) {
			const struct dumpit_engine_info *engine = &metadata->engines->items[i];
			struct dumpit_engine_summary summary;

			dumpit_engine_summarize(engine, metadata->engines, &summary);
			fprintf(stream, "%s    {\"pid\": %d, \"engine\": ",
				i ? ",\n" : "", engine->pid);
			json_string(stream, engine->name);
			fputs(", \"role\": ", stream);
			json_string(stream, summary.role);
			fputs(", \"fields\": {", stream);
			for (size_t j = 0; j < summary.field_count; ++j) {
				fprintf(stream, "%s", j ? ", " : "");
				json_string(stream, summary.fields[j].name);
				fputs(": ", stream);
				json_string(stream, summary.fields[j].value);
			}
			fputs("}, \"command\": ", stream);
			json_string(stream, engine->command);
			fputc('}', stream);
		}
	}
	fputs("\n  ]\n}\n", stream);
	if (fclose(stream)) {
		free(buffer);
		return -1;
	}
	*json = buffer;
	*json_size = size;
	return 0;
}
