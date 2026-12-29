// SPDX-License-Identifier: MIT
/*
 * Module Name: dumpit-gpu CLI
 * Abstract: Command-line orchestration for VRAM acquisition and memory forensics.
 * Author: Matt Suiche (@msuiche), 2026-12-27
 */
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/utsname.h>
#include <time.h>
#include <unistd.h>

#include "dumpit_gpu_uapi.h"
#include "banner.h"
#include "forensics.h"
#include "format.h"
#include "engine_info.h"
#include "progress.h"
#include "hostram_metadata.h"
#include "metadata.h"
#include "nvml_info.h"
#include "output.h"
#include "safetensors.h"
#include "load_capture.h"

#define DEFAULT_READ_SIZE (16ULL * 1024 * 1024)
#define DEFAULT_COMPRESSION_LEVEL 3
#define VRAM_PAGE_SIZE 4096ULL

struct options {
	const char *uuid;
	const char *nvidia_device;
	const char *output_path;
	const char *verify_path;
	const char *diff_path;
	const char *extract_path;
	const char *target_path;
	const char *report_path;
	const char *map_out_path;
	const char *locate_path;
	const char *map_path;
	uint64_t offset;
	uint64_t size;
	uint64_t read_size;
	uint64_t file_offset;
	unsigned int gpu_index;
	int compression_level;
	bool have_size;
	bool have_offset;
	bool have_file_offset;
	bool index_set;
	bool scan;
	bool raw;
	bool verbose;
	bool named_pipe;
	bool to_stdout;
	bool auto_map;
	bool hostram;
	bool capture_load;
	bool have_pid;
	bool have_model_index;
	size_t model_index;
	pid_t hostram_pid;
};

static const struct {
	const char *source;
	const char *member;
	bool required;
} archive_files[] = {
	{ "/proc/kallsyms", "proc/kallsyms", true },
	{ "/proc/cmdline", "proc/cmdline", true },
	{ "/proc/cpuinfo", "proc/cpuinfo", true },
	{ "/proc/meminfo", "proc/meminfo", true },
	{ "/proc/iomem", "proc/iomem", true },
	{ "/proc/modules", "proc/modules", true },
	{ "/proc/version", "proc/version", true },
	{ "/etc/os-release", "etc/os-release", false },
	{ "/proc/driver/nvidia/version", "driver/nvidia/version", false },
};

static void usage(const char *program)
{
	fprintf(stderr,
		"dumpit-gpu %s - physical NVIDIA VRAM acquisition and forensics\n"
		"Usage:\n"
		"  %s [ACQUISITION OPTIONS] [OUTPUT]\n"
		"  %s --hostram [OUTPUT_DIRECTORY]\n"
		"  %s --verify MODEL.gguf|runtime.jsonl\n"
		"  %s --extract runtime.jsonl --output MODEL.safetensors\n"
		"  %s --diff BASE_REFERENCE --target TARGET_MODEL [--report JSON]\n"
		"\n"
		"Acquisition (full CE-readable VRAM; default .tar.zst + metadata):\n"
		"  -g, --gpu UUID          GPU UUID (default: GPU index 0)\n"
		"  -i, --index N           NVML GPU index (default: 0)\n"
		"  -d, --device PATH       Matching NVIDIA device (default: /dev/nvidiaN)\n"
		"  -b, --block-size BYTES  Read size, 4 KiB aligned (default: 16 MiB)\n"
		"  -l, --level N           Zstandard level 1-19 (default: 3)\n"
		"  -r, --raw               Raw VRAM instead of .tar.zst archive\n"
		"  -p, --pipe              OUTPUT is a named pipe; create it if needed\n"
		"  -0, --to-stdout         Write archive or raw stream to stdout\n"
		"  -f, --file PATH         Alias for positional OUTPUT\n"
		"\n"
		"One-command live-model acquisition, verification, and extraction:\n"
		"      --hostram         Discover vLLM, recover tensor metadata, acquire exact\n"
		"                        physical payloads, verify them, and automatically write\n"
		"                        OUTPUT/model.safetensors beside OUTPUT/runtime.jsonl\n"
		"      --capture-load    With --hostram, watch the next engine start and capture\n"
		"                        original SafeTensors headers/scales from mapped RAM;\n"
		"                        extraction also writes OUTPUT/original-shards/\n"
		"      --pid PID         EngineCore override for multi-engine hosts\n"
		"      --model-index N   Zero-based model root by tensor count\n"
		"                        (0: target/largest, 1: draft/second)\n"
		"\n"
		"Optional offline re-extraction:\n"
		"      --extract PATH      Reconstruct source-layout SafeTensors from a\n"
		"                          host-RAM runtime manifest and VRAM payloads without\n"
		"                          repeating acquisition; not needed after --hostram\n"
		"      --output PATH       Output SafeTensors file (alias for --file)\n"
		"\n"
		"Integrity and inspection:\n"
		"  -o, --offset BYTES      Physical offset for a linear runtime mapping\n"
		"      --verify PATH       Compare mapped weights with runtime's own model\n"
		"      --diff BASE.gguf    Compare mapped weights with a base reference\n"
		"      --target PATH       Target Q8_0 GGUF or runtime.jsonl for mapping\n"
		"      --map-out PATH      Save the default automatic map for reuse\n"
		"      --map PATH          Advanced override: FILE_OFFSET VRAM_OFFSET LENGTH\n"
		"                          Maps are runtime/allocation-specific, not model identity\n"
		"      --report PATH       Write --diff tensor/layer results as JSON\n"
		"      --scan              Scan the selected VRAM range for GGUF headers\n"
		"      --locate PATH       Find 16-4096 PATH bytes in VRAM\n"
		"      --file-offset BYTES Disk start for linear verify or locate pattern\n"
		"\n"
		"General:\n"
		"  -v, --verbose           Show all tensors and acquisition details\n"
		"  -V, --version           Print version\n"
		"  -h, --help              Print help\n"
		"\n"
		"Examples:\n"
		"  dumpit-gpu capture.tar.zst\n"
		"  dumpit-gpu --hostram /var/lib/dumpit-gpu/runtime\n"
		"  dumpit-gpu --hostram --capture-load /var/lib/dumpit-gpu/runtime\n"
		"  dumpit-gpu --extract /var/lib/dumpit-gpu/runtime/runtime.jsonl \\\n"
		"    --output /var/lib/dumpit-gpu/model.safetensors\n"
		"  dumpit-gpu --verify /home/msuiche/models/Muse-Glimmer-1.5-30B-UNCENSORED-Q8_0.gguf\n"
		"  dumpit-gpu --diff /home/msuiche/models/meta-models/Muse-Glimmer-1.5-30B-BF16.gguf \\\n"
		"    --target /home/msuiche/models/Muse-Glimmer-1.5-30B-UNCENSORED-Q8_0.gguf \\\n"
		"    --report Muse-Glimmer-1.5-30B-UNCENSORED-provenance.json\n"
		"  dumpit-gpu --verify /var/lib/dumpit-gpu/vllm/runtime.jsonl\n"
		"  dumpit-gpu --diff /var/lib/dumpit-gpu/base-runtime.jsonl \\\n"
		"    --target /var/lib/dumpit-gpu/target-runtime.jsonl --report layers.json\n"
		"\n"
		"runtime.jsonl uses engine tensor/storage VAs and exact UVM PTE translation;\n"
		"no payload signatures are used. The vLLM connector is optional.\n"
		"Exit: 0 success; 1 error; 2 arguments; 3 self mismatch; 4 pattern absent.\n"
		"Base-reference differences are provenance results and return 0.\n"
		"For --diff, map offsets belong to the target GGUF, not the base model.\n"
		"Runtime metadata diffs accept base/target runtime.jsonl references.\n"
		"--hostram discovers the sole running vLLM EngineCore automatically.\n"
		"Scope: weight payloads only. Activation/GLP artifact detection and proof\n"
		"of steering execution require separate ASF analysis; VERIFY OK does not\n"
		"establish that no steering occurred.\n",
		DUMPIT_GPU_VERSION, program, program, program, program, program);
}

static int parse_u64(const char *text, uint64_t *value)
{
	char *end;
	unsigned long long parsed;

	if (!text || !*text || *text == '-')
		return -1;
	errno = 0;
	parsed = strtoull(text, &end, 0);
	if (errno || *end)
		return -1;
	*value = parsed;
	return 0;
}

static int parse_bytes(const char *text, uint64_t *value)
{
	char *end;
	unsigned long long parsed, multiplier = 1;

	if (!text || !*text || *text == '-')
		return -1;
	errno = 0;
	parsed = strtoull(text, &end, 0);
	if (errno || end == text)
		return -1;
	if (*end) {
		if (!strcasecmp(end, "K") || !strcasecmp(end, "KiB"))
			multiplier = 1024ULL;
		else if (!strcasecmp(end, "M") || !strcasecmp(end, "MiB"))
			multiplier = 1024ULL * 1024ULL;
		else if (!strcasecmp(end, "G") || !strcasecmp(end, "GiB"))
			multiplier = 1024ULL * 1024ULL * 1024ULL;
		else
			return -1;
	}
	if (parsed > UINT64_MAX / multiplier)
		return -1;
	*value = parsed * multiplier;
	return 0;
}

static int nibble(char c)
{
	if (c >= '0' && c <= '9')
		return c - '0';
	if (c >= 'a' && c <= 'f')
		return c - 'a' + 10;
	if (c >= 'A' && c <= 'F')
		return c - 'A' + 10;
	return -1;
}

static int parse_uuid(const char *text, uint8_t uuid[DUMPIT_GPU_UUID_SIZE])
{
	unsigned int digits = 0;
	int high = -1;

	if (!strncmp(text, "GPU-", 4))
		text += 4;
	for (; *text; ++text) {
		int value;
		if (*text == '-')
			continue;
		value = nibble(*text);
		if (value < 0 || digits >= DUMPIT_GPU_UUID_SIZE * 2)
			return -1;
		if (high < 0) {
			high = value;
		} else {
			uuid[digits / 2] = (uint8_t)((high << 4) | value);
			high = -1;
		}
		++digits;
	}
	return digits == DUMPIT_GPU_UUID_SIZE * 2 && high < 0 ? 0 : -1;
}

static double seconds_since(const struct timespec *start)
{
	struct timespec now;
	clock_gettime(CLOCK_MONOTONIC, &now);
	return (double)(now.tv_sec - start->tv_sec) +
	       (double)(now.tv_nsec - start->tv_nsec) / 1000000000.0;
}

static void compact_timestamp(char *buffer, size_t size)
{
	time_t now = time(NULL);
	struct tm utc;
	gmtime_r(&now, &utc);
	strftime(buffer, size, "%Y-%m-%d-%H%M", &utc);
}

static int dump_vram(int device, struct output_stream *output,
		     unsigned char *buffer, uint64_t size, uint64_t read_size)
{
	uint64_t done = 0, next_report = 1024ULL * 1024 * 1024;
	struct timespec started;

	clock_gettime(CLOCK_MONOTONIC, &started);
	while (done < size) {
		size_t wanted = (size_t)((size - done) < read_size ?
					 size - done : read_size);
		size_t have = 0;

		while (have < wanted) {
			ssize_t got = read(device, buffer + have, wanted - have);
			if (got < 0) {
				if (errno == EINTR)
					continue;
				perror("read VRAM");
				return -1;
			}
			if (!got) {
				fprintf(stderr, "Unexpected end of VRAM\n");
				return -1;
			}
			have += (size_t)got;
		}
		if (output_write(output, buffer, wanted)) {
			perror("write output");
			return -1;
		}
		done += wanted;
		if (done >= next_report || done == size) {
			double elapsed = seconds_since(&started);
			char done_text[32], total_text[32], rate_text[32];

			dumpit_format_bytes(done, done_text, sizeof(done_text));
			dumpit_format_bytes(size, total_text, sizeof(total_text));
			dumpit_format_bytes(elapsed > 0 ? (uint64_t)(done / elapsed) : 0,
					    rate_text, sizeof(rate_text));
			fprintf(stderr, "%10s / %-10s (%5.1f%%) | %s/s\n",
				done_text, total_text, done * 100.0 / size, rate_text);
			next_report += 1024ULL * 1024 * 1024;
		}
	}
	return 0;
}

static int write_raw_sidecar(const char *output_path, const char *json,
			     size_t json_size, char **sidecar_path)
{
	size_t path_size = strlen(output_path) + 6;
	char *path = malloc(path_size);
	int fd = -1, ret = -1;

	*sidecar_path = NULL;
	if (!path)
		return -1;
	snprintf(path, path_size, "%s.json", output_path);
	fd = open_new_file(path);
	if (fd < 0) {
		perror(path);
		goto out;
	}
	if (write_all_fd(fd, json, json_size) || fdatasync(fd)) {
		perror(path);
		close(fd);
		unlink(path);
		goto out;
	}
	close(fd);
	*sidecar_path = path;
	return 0;
out:
	free(path);
	return ret;
}

int main(int argc, char **argv)
{
	enum {
		OPT_SCAN = 256,
		OPT_VERIFY,
		OPT_DIFF,
		OPT_TARGET,
		OPT_REPORT,
		OPT_LOCATE,
		OPT_MAP,
		OPT_AUTO_MAP,
		OPT_MAP_OUT,
		OPT_FILE_OFFSET,
		OPT_HOSTRAM,
		OPT_PID,
		OPT_MODEL_INDEX,
		OPT_CAPTURE_LOAD,
		OPT_EXTRACT,
	};
	static const struct option long_options[] = {
		{ "gpu", required_argument, NULL, 'g' },
		{ "index", required_argument, NULL, 'i' },
		{ "device", required_argument, NULL, 'd' },
		{ "offset", required_argument, NULL, 'o' },
		{ "block-size", required_argument, NULL, 'b' },
		{ "scan", no_argument, NULL, OPT_SCAN },
		{ "verify", required_argument, NULL, OPT_VERIFY },
		{ "diff", required_argument, NULL, OPT_DIFF },
		{ "target", required_argument, NULL, OPT_TARGET },
		{ "report", required_argument, NULL, OPT_REPORT },
		{ "locate", required_argument, NULL, OPT_LOCATE },
		{ "map", required_argument, NULL, OPT_MAP },
		{ "map-out", required_argument, NULL, OPT_MAP_OUT },
		{ "file-offset", required_argument, NULL, OPT_FILE_OFFSET },
		{ "hostram", no_argument, NULL, OPT_HOSTRAM },
		{ "pid", required_argument, NULL, OPT_PID },
		{ "model-index", required_argument, NULL, OPT_MODEL_INDEX },
		{ "capture-load", no_argument, NULL, OPT_CAPTURE_LOAD },
		{ "extract", required_argument, NULL, OPT_EXTRACT },
		{ "output", required_argument, NULL, 'f' },
		{ "level", required_argument, NULL, 'l' },
		{ "raw", no_argument, NULL, 'r' },
		{ "pipe", no_argument, NULL, 'p' },
		{ "to-stdout", no_argument, NULL, '0' },
		{ "file", required_argument, NULL, 'f' },
		{ "verbose", no_argument, NULL, 'v' },
		{ "version", no_argument, NULL, 'V' },
		{ "help", no_argument, NULL, 'h' },
		{ NULL, 0, NULL, 0 }
	};
	struct options options = {
		.read_size = DEFAULT_READ_SIZE,
		.compression_level = DEFAULT_COMPRESSION_LEVEL,
	};
	struct gpu_metadata gpu;
	struct dumpit_gpu_select select = {0};
	struct dumpit_engine_list engines = {0};
	struct acquisition_metadata acquisition = {0};
	struct output_stream output = { .fd = -1 };
	struct utsname uts = {0};
	struct timespec acquisition_started;
	char default_path[512], raw_member[256], timestamp[32], device_path[64];
	char *json = NULL;
	char *sidecar_path = NULL;
	bool output_created = false;
	size_t json_size = 0;
	size_t archive_members = 2;
	unsigned char *buffer = NULL;
	uint64_t parsed;
	int nvidia = -1, device = -1;
	int option, ret = 1;

	dumpit_gpu_print_banner();
	while ((option = getopt_long(argc, argv, "g:i:d:o:b:l:f:rp0vVh",
				     long_options, NULL)) != -1) {
		switch (option) {
		case 'g':
			options.uuid = optarg;
			break;
		case 'i':
			if (parse_u64(optarg, &parsed) || parsed > UINT_MAX)
				goto usage_error;
			options.gpu_index = (unsigned int)parsed;
			options.index_set = true;
			break;
		case 'd':
			options.nvidia_device = optarg;
			break;
		case 'o':
			if (parse_bytes(optarg, &options.offset))
				goto usage_error;
			options.have_offset = true;
			break;
		case 'b':
			if (parse_bytes(optarg, &options.read_size))
				goto usage_error;
			break;
		case 'l':
			if (parse_u64(optarg, &parsed) || parsed < 1 || parsed > 19)
				goto usage_error;
			options.compression_level = (int)parsed;
			break;
		case 'f':
			if (options.output_path)
				goto usage_error;
			options.output_path = optarg;
			break;
		case 'r':
			options.raw = true;
			break;
		case 'p':
			options.named_pipe = true;
			break;
		case '0':
			options.to_stdout = true;
			break;
		case OPT_SCAN:
			options.scan = true;
			break;
		case OPT_VERIFY:
			if (options.verify_path)
				goto usage_error;
			options.verify_path = optarg;
			break;
		case OPT_DIFF:
			if (options.diff_path)
				goto usage_error;
			options.diff_path = optarg;
			break;
		case OPT_TARGET:
			if (options.target_path)
				goto usage_error;
			options.target_path = optarg;
			break;
		case OPT_REPORT:
			if (options.report_path)
				goto usage_error;
			options.report_path = optarg;
			break;
		case OPT_LOCATE:
			if (options.locate_path)
				goto usage_error;
			options.locate_path = optarg;
			break;
		case OPT_MAP:
			if (options.map_path)
				goto usage_error;
			options.map_path = optarg;
			break;
		case OPT_MAP_OUT:
			if (options.map_out_path)
				goto usage_error;
			options.map_out_path = optarg;
			break;
		case OPT_FILE_OFFSET:
			if (options.have_file_offset ||
			    parse_bytes(optarg, &options.file_offset))
				goto usage_error;
			options.have_file_offset = true;
			break;
		case OPT_HOSTRAM:
			options.hostram = true;
			break;
		case OPT_CAPTURE_LOAD:
			options.capture_load = true;
			break;
		case OPT_EXTRACT:
			if (options.extract_path)
				goto usage_error;
			options.extract_path = optarg;
			break;
		case OPT_PID:
			if (options.have_pid || parse_u64(optarg, &parsed) ||
			    !parsed || parsed > INT_MAX)
				goto usage_error;
			options.hostram_pid = (pid_t)parsed;
			options.have_pid = true;
			break;
		case OPT_MODEL_INDEX:
			if (options.have_model_index || parse_u64(optarg, &parsed) ||
			    parsed > SIZE_MAX)
				goto usage_error;
			options.model_index = (size_t)parsed;
			options.have_model_index = true;
			break;
		case 'v':
			options.verbose = true;
			break;
		case 'V':
			printf("dumpit-gpu %s\n", DUMPIT_GPU_VERSION);
			return 0;
		case 'h':
			usage(argv[0]);
			return 0;
		default:
			goto usage_error;
		}
	}
	if (optind < argc) {
		if (options.output_path || optind + 1 != argc)
			goto usage_error;
		options.output_path = argv[optind];
	}
	if ((options.verify_path || options.diff_path) &&
	    !options.map_path && !options.have_offset)
		options.auto_map = true;
	if (options.hostram &&
	    (options.verify_path || options.diff_path || options.scan ||
	     options.locate_path || options.raw || options.named_pipe ||
	     options.to_stdout || options.map_path || options.map_out_path ||
	     options.have_offset || options.have_size || options.have_file_offset ||
	     options.nvidia_device))
		goto usage_error;
	if ((options.have_pid || options.have_model_index) && !options.hostram)
		goto usage_error;
	if (options.capture_load && !options.hostram)
		goto usage_error;
	if (options.extract_path &&
	    (!options.output_path || options.hostram || options.verify_path ||
	     options.diff_path || options.scan || options.locate_path || options.raw ||
	     options.named_pipe || options.to_stdout || options.map_path ||
	     options.map_out_path || options.report_path || options.target_path ||
	     options.have_offset || options.have_size || options.have_file_offset ||
	     options.uuid || options.index_set || options.nvidia_device))
		goto usage_error;
	if ((options.scan && (options.verify_path || options.locate_path || options.diff_path)) ||
	    (options.verify_path && (options.locate_path || options.diff_path)) ||
	    (options.locate_path && options.diff_path) ||
	    ((options.scan || options.verify_path || options.locate_path || options.diff_path) &&
	     (options.output_path || options.raw || options.named_pipe ||
	      options.to_stdout)) ||
	    (options.diff_path && !options.target_path) ||
	    (options.target_path && !options.diff_path) ||
	    (options.report_path && !options.diff_path) ||
	    (options.diff_path && (options.have_size || options.have_file_offset)) ||
	    (options.auto_map && !options.diff_path && !options.verify_path) ||
	    (options.auto_map && (options.map_path || options.have_offset)) ||
	    (options.map_out_path && !options.auto_map) ||
	    (options.diff_path && !options.map_path && !options.auto_map &&
	     !options.have_offset) ||
	    (options.map_path && !options.verify_path && !options.diff_path) ||
	    (options.have_file_offset && !options.verify_path &&
	     !options.locate_path) ||
	    (options.map_path && (options.have_file_offset || options.have_size ||
				  options.have_offset)))
		goto usage_error;
	if ((options.uuid && options.index_set) ||
	    (options.have_offset && !options.scan && !options.verify_path &&
	     !options.locate_path && !options.diff_path) ||
	    (options.to_stdout && (options.named_pipe || options.output_path)) ||
	    (options.offset % VRAM_PAGE_SIZE && !options.diff_path) ||
	    (options.have_size && !options.size) ||
	    (options.size % VRAM_PAGE_SIZE) || !options.read_size ||
	    (options.read_size % VRAM_PAGE_SIZE) ||
	    options.read_size > SSIZE_MAX)
		goto usage_error;

	if (options.extract_path) {
		ret = dumpit_gpu_safetensors_extract(options.extract_path, options.output_path);
		goto out;
	}
	if (gpu_metadata_select(options.uuid, options.gpu_index, &gpu))
		goto out;
	if (parse_uuid(gpu.uuid, select.uuid)) {
		fprintf(stderr, "NVML returned an invalid GPU UUID\n");
		goto out;
	}
	if (!options.nvidia_device) {
		snprintf(device_path, sizeof(device_path), "/dev/nvidia%u",
			 gpu.minor_number);
		options.nvidia_device = device_path;
	}
	nvidia = open(options.nvidia_device, O_RDWR | O_CLOEXEC);
	if (nvidia < 0) {
		perror(options.nvidia_device);
		goto out;
	}
	device = open("/dev/" DUMPIT_GPU_DEVICE_NAME, O_RDONLY | O_CLOEXEC);
	if (device < 0) {
		perror("open /dev/" DUMPIT_GPU_DEVICE_NAME);
		goto out;
	}
	if (ioctl(device, DUMPIT_GPU_IOC_SELECT, &select)) {
		perror("DUMPIT_GPU_IOC_SELECT");
		goto out;
	}
	if (options.offset >= select.readable_size) {
		fprintf(stderr, "Offset exceeds CE-readable VRAM size 0x%" PRIx64 "\n",
			(uint64_t)select.readable_size);
		goto out;
	}
	dumpit_engines_detect(&engines);
	dumpit_engines_print(&engines);
	if (options.hostram) {
		char manifest_path[PATH_MAX], model_path[PATH_MAX];
		char capture_temp[PATH_MAX], capture_final[PATH_MAX];
		pid_t engine_pid;

		if (!options.output_path) {
			compact_timestamp(timestamp, sizeof(timestamp));
			snprintf(default_path, sizeof(default_path),
				 "dumpit-gpu.hostram.%s", timestamp);
			options.output_path = default_path;
		}
		if (options.capture_load) {
			if (snprintf(capture_temp, sizeof(capture_temp), "%s.load-evidence.tmp",
				     options.output_path) >= (int)sizeof(capture_temp) ||
			    snprintf(capture_final, sizeof(capture_final), "%s/load-evidence",
				     options.output_path) >= (int)sizeof(capture_final))
				goto out;
			if (dumpit_gpu_capture_load(capture_temp, 300))
				goto out;
			dumpit_engines_free(&engines);
			memset(&engines, 0, sizeof(engines));
			dumpit_engines_detect(&engines);
			dumpit_engines_print(&engines);
		}
		if (dumpit_gpu_hostram_select_process(&engines, options.hostram_pid,
						       options.have_pid, &engine_pid))
			goto out;
		{
			char pid_text[32];
			dumpit_format_count((uint64_t)engine_pid, pid_text, sizeof(pid_text));
			dumpit_progress_header("Standalone vLLM acquisition and self-integrity");
			dumpit_progress_row("Process discovery", "OK", "vLLM EngineCore host PID %s (%s)",
				pid_text, options.have_pid ? "explicit" : "automatic");
			dumpit_progress_row("GPU selection", "OK", "%s | %s", gpu.name, gpu.uuid);
			dumpit_progress_row("Output directory", "INFO", "%s", options.output_path);
		}
		ret = dumpit_gpu_hostram_acquire(engine_pid, options.output_path, gpu.uuid,
						 options.model_index, options.capture_load);
		if (ret)
			goto out;
		if (options.capture_load && rename(capture_temp, capture_final)) {
			perror("install load-time evidence");
			goto out;
		}
		if (snprintf(manifest_path, sizeof(manifest_path), "%s/runtime.jsonl",
			     options.output_path) >= (int)sizeof(manifest_path)) {
			fprintf(stderr, "Runtime manifest path is too long\n");
			goto out;
		}
		ret = dumpit_gpu_verify(device, &select, manifest_path, NULL, 0, 0,
					false, options.read_size, 0, false, NULL, true);
		if (ret)
			goto out;
		if (snprintf(model_path, sizeof(model_path), "%s/model.safetensors",
			     options.output_path) >= (int)sizeof(model_path)) {
			fprintf(stderr, "SafeTensors output path is too long\n");
			goto out;
		}
		ret = dumpit_gpu_safetensors_extract(manifest_path, model_path);
		goto out;
	}
	if (options.verify_path || options.diff_path) {
		fprintf(stderr, "Mode: %s\n", options.diff_path ?
			"base-reference provenance" : "self-integrity");
		if (options.diff_path)
			fprintf(stderr, "  Base reference: %s\n  Target model: %s\n",
				options.diff_path, options.target_path);
		else
			fprintf(stderr, "  Model: %s\n", options.verify_path);
		fprintf(stderr, "  Mapping: %s\n", options.auto_map ?
			"automatic (default)" : options.map_path ? "manual map" :
			"linear physical offset");
		if (options.map_path)
			fprintf(stderr, "  Map input: %s\n", options.map_path);
		fprintf(stderr, "  Map export: %s\n", options.map_out_path ?
			options.map_out_path : "disabled");
		if (options.diff_path)
			fprintf(stderr, "  JSON report: %s\n", options.report_path ?
				options.report_path : "disabled (console summary only)");
	}
	if (options.scan || options.verify_path || options.locate_path || options.diff_path) {
		if (options.scan || options.locate_path) {
			if (!options.have_size)
				options.size = select.readable_size - options.offset;
			if (options.size > select.readable_size - options.offset) {
				fprintf(stderr, "Requested range exceeds CE-readable VRAM size\n");
				goto out;
			}
		}
		if (options.scan) {
			ret = dumpit_gpu_scan(device, &select, options.offset,
					      options.size, options.read_size);
		} else if (options.locate_path) {
			ret = dumpit_gpu_locate(device, &select, options.locate_path,
						options.file_offset, options.offset,
						options.size, options.read_size);
		} else if (options.diff_path) {
			ret = dumpit_gpu_diff(device, &select, options.target_path,
					      options.diff_path, options.map_path,
					      options.map_out_path, options.report_path,
					      options.auto_map, options.verbose, options.offset,
					      options.have_offset, options.read_size);
		} else {
			ret = dumpit_gpu_verify(device, &select, options.verify_path,
						options.map_path, options.offset,
						options.size, options.have_size,
						options.read_size, options.file_offset,
						options.have_file_offset, options.map_out_path,
						options.auto_map);
		}
		goto out;
	}
	if (!options.have_size)
		options.size = select.readable_size - options.offset;
	if (options.size > select.readable_size - options.offset) {
		fprintf(stderr, "Requested range exceeds CE-readable VRAM size\n");
		goto out;
	}

	uname(&uts);
	compact_timestamp(timestamp, sizeof(timestamp));
	if (!options.raw)
		snprintf(raw_member, sizeof(raw_member), "vram.%s.%s.raw",
			 timestamp, gpu.uuid);
	if (!options.output_path && !options.to_stdout) {
		snprintf(default_path, sizeof(default_path),
			 "dumpit-gpu.%s.%s.%s.%s", uts.release, timestamp, gpu.uuid,
			 options.raw ? "vram" : "tar.zst");
		options.output_path = default_path;
	}

	clock_gettime(CLOCK_MONOTONIC, &acquisition_started);
	acquisition.gpu = &gpu;
	acquisition.selection = &select;
	acquisition.nvidia_device = options.nvidia_device;
	acquisition.raw_member = options.raw ?
		(options.to_stdout ? "stdout" : options.output_path) : raw_member;
	acquisition.offset = options.offset;
	acquisition.length = options.size;
	acquisition.compression_level = options.compression_level;
	acquisition.archive = !options.raw;
	acquisition.engines = &engines;
	if (metadata_create_json(&acquisition, &json, &json_size)) {
		perror("metadata_create_json");
		goto out;
	}
	if (options.verbose) {
		fprintf(stderr, "GPU %u: %s (%s)\n", gpu.index, gpu.name, gpu.uuid);
		fprintf(stderr, "NVIDIA device: %s\n", options.nvidia_device);
		fprintf(stderr, "Output: %s\n",
			options.to_stdout ? "stdout" : options.output_path);
		fprintf(stderr, "Metadata: %zu bytes JSON\n", json_size);
	}
	fprintf(stderr,
		"Acquisition\n"
		"  Output: %s\n"
		"  Format: %s\n"
		"  Compression: zstd level %d with frame checksum\n"
		"  Range: [0x%" PRIx64 ", 0x%" PRIx64 ") (%.2f GiB)\n"
		"  GPU VRAM: 0x%" PRIx64 " total, 0x%" PRIx64 " CE-readable\n",
		options.to_stdout ? "stdout" : options.output_path,
		options.raw ? "raw VRAM + JSON sidecar" :
		"tar.zst (metadata.json + host/GPU records + raw VRAM)",
		options.compression_level,
		options.offset, options.offset + options.size,
		options.size / 1073741824.0,
		(uint64_t)select.vram_size, (uint64_t)select.readable_size);

	if (output_open(&output, options.output_path, options.to_stdout,
			options.named_pipe, !options.raw, options.compression_level))
		goto out;
	output_created = !options.to_stdout && !options.named_pipe;
	if (options.raw && !options.to_stdout && !options.named_pipe &&
	    write_raw_sidecar(options.output_path, json, json_size, &sidecar_path))
		goto out;
	buffer = malloc((size_t)options.read_size);
	if (!buffer) {
		perror("malloc");
		goto out;
	}
	if (lseek(device, (off_t)options.offset, SEEK_SET) < 0) {
		perror("lseek VRAM");
		goto out;
	}

	if (!options.raw) {
		if (tar_append_bytes(&output, "metadata.json", json, json_size))
			goto out;
		for (size_t i = 0; i < sizeof(archive_files) / sizeof(archive_files[0]);
		     ++i) {
			if (tar_append_file(&output, archive_files[i].source,
					    archive_files[i].member,
					    archive_files[i].required, options.verbose))
				goto out;
			++archive_members;
		}
		if (tar_append_header(&output, raw_member, options.size))
			goto out;
	}
	if (dump_vram(device, &output, buffer, options.size, options.read_size))
		goto out;
	if (!options.raw && tar_finish(&output))
		goto out;
	if (output_finish(&output)) {
		perror("finish output");
		goto out;
	}
	{
		double elapsed = seconds_since(&acquisition_started);
		char size_text[32], rate_text[32], written_text[32];
		struct stat output_stat;

		dumpit_format_bytes(options.size, size_text, sizeof(size_text));
		dumpit_format_bytes(elapsed > 0 ? (uint64_t)(options.size / elapsed) : 0,
				    rate_text, sizeof(rate_text));
		fprintf(stderr, "Acquisition complete\n"
			"  Output: %s\n"
			"  VRAM read: %s in %.2fs (%s/s)\n"
			"  Files: %zu (%s)\n"
			"  Integrity: %s\n",
			options.to_stdout ? "stdout" : options.output_path,
			size_text, elapsed, rate_text, archive_members,
			options.raw ? "raw VRAM + JSON sidecar" :
			"metadata.json + host/GPU records + raw VRAM",
			options.raw ? "exact byte count written" :
			"zstd frame checksum enabled");
		if (!fstat(output.fd, &output_stat)) {
			dumpit_format_bytes((uint64_t)output_stat.st_size,
					    written_text, sizeof(written_text));
			fprintf(stderr, "  Written: %s on disk\n", written_text);
		}
		if (!options.raw) {
			fprintf(stderr,
				"  Contents:\n"
				"    metadata.json: acquisition, host, GPU and driver metadata\n"
				"    proc/*: kernel and system context\n"
				"    etc/os-release + driver/nvidia/version: platform details\n"
				"    %s: full physical VRAM\n", raw_member);
		}
	}
	ret = 0;
	goto out;

usage_error:
	usage(argv[0]);
	return 2;
out:
	output_close(&output);
	if (ret && output_created)
		unlink(options.output_path);
	if (ret && sidecar_path)
		unlink(sidecar_path);
	free(sidecar_path);
	free(buffer);
	free(json);
	if (device >= 0)
		close(device);
	if (nvidia >= 0)
		close(nvidia);
	gpu_metadata_shutdown();
	dumpit_engines_free(&engines);
	return ret;
}
