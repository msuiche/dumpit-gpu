// SPDX-License-Identifier: MIT
/*
 * Module Name: dumpit-gpu engine information
 * Abstract: Inference-engine discovery, sanitized parameters, and metadata summaries.
 * Author: Matt Suiche (@msuiche), 2026-12-27
 */
#define _POSIX_C_SOURCE 200809L
#include "engine_info.h"

#include <ctype.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <dirent.h>

static const char *engine_name(const char *command)
{
	if (strstr(command, "vllm") || strstr(command, "VLLM"))
		return "vLLM";
	if (strstr(command, "llama-server") || strstr(command, "llama.cpp"))
		return "llama.cpp";
	if (strstr(command, "ollama"))
		return "Ollama";
	if (strstr(command, "sglang"))
		return "SGLang";
	if (strstr(command, "text-generation-inference"))
		return "TGI";
	if (strstr(command, "tritonserver"))
		return "Triton";
	return NULL;
}

static int sensitive_option(const char *token)
{
	return !strcmp(token, "--api-key") || !strcmp(token, "--token") ||
	       !strcmp(token, "--hf-token") || !strcmp(token, "--password") ||
	       !strcmp(token, "--access-token");
}

static int sensitive_assignment(const char *token)
{
	return !strncmp(token, "--api-key=", 10) ||
	       !strncmp(token, "--token=", 8) ||
	       !strncmp(token, "--hf-token=", 11) ||
	       !strncmp(token, "--password=", 11) ||
	       !strncmp(token, "HF_TOKEN=", 9) ||
	       !strncmp(token, "API_KEY=", 8);
}

static char *sanitize_command(char *command)
{
	char *output = malloc(strlen(command) + 32);
	char *cursor = command, *token, *save = NULL;
	size_t used = 0;
	int redact_next = 0;

	if (!output)
		return NULL;
	for (token = strtok_r(cursor, " ", &save); token;
	     token = strtok_r(NULL, " ", &save)) {
		size_t length;

		if (redact_next) {
			length = 10;
			if (used + length + 1 >= strlen(command) + 32)
				break;
			memcpy(output + used, "<redacted>", length);
			used += length;
			redact_next = 0;
		} else if (sensitive_assignment(token)) {
			const char *equals = strchr(token, '=');
			size_t prefix = (size_t)(equals - token) + 1;

			memcpy(output + used, token, prefix);
			used += prefix;
			memcpy(output + used, "<redacted>", 10);
			used += 10;
		} else {
			length = strlen(token);
			memcpy(output + used, token, length);
			used += length;
			redact_next = sensitive_option(token);
		}
		if (save && *save)
			output[used++] = ' ';
	}
	output[used] = '\0';
	return output;
}

static void append_engine_environment(int pid, char *command, size_t capacity)
{
	static const char *const allowed[] = {
		"VLLM_MUSE_GLP_PATH=", "VLLM_MUSE_GLP_ALPHA=",
		"VLLM_KV_CACHE_LAYOUT=",
	};
	char path[256], environment[16384];
	ssize_t size;
	int fd;

	snprintf(path, sizeof(path), "/proc/%d/environ", pid);
	fd = open(path, O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return;
	size = read(fd, environment, sizeof(environment));
	close(fd);
	for (ssize_t i = 0; i < size;) {
		const char *entry = environment + i;
		size_t length = strnlen(entry, (size_t)(size - i));

		for (size_t j = 0; j < sizeof(allowed) / sizeof(allowed[0]); ++j) {
			size_t used;
			if (strncmp(entry, allowed[j], strlen(allowed[j])))
				continue;
			used = strlen(command);
			if (used + length + 2 < capacity) {
				command[used++] = ' ';
				memcpy(command + used, entry, length);
				command[used + length] = '\0';
			}
		}
		i += (ssize_t)length + 1;
	}
}

int dumpit_engines_detect(struct dumpit_engine_list *engines)
{
	DIR *proc = opendir("/proc");
	struct dirent *entry;

	if (!proc)
		return -1;
	while (engines->count < DUMPIT_ENGINE_MAX && (entry = readdir(proc))) {
		char path[256], command[65536];
		const char *name;
		ssize_t size;
		int fd, pid;

		if (!isdigit((unsigned char)entry->d_name[0]))
			continue;
		pid = atoi(entry->d_name);
		if (pid == getpid())
			continue;
		snprintf(path, sizeof(path), "/proc/%d/cmdline", pid);
		fd = open(path, O_RDONLY | O_CLOEXEC);
		if (fd < 0)
			continue;
		size = read(fd, command, sizeof(command) - 1);
		close(fd);
		if (size <= 0)
			continue;
		command[size] = '\0';
		for (ssize_t i = 0; i < size; ++i)
			if (!command[i])
				command[i] = ' ';
		command[sizeof(command) - 1] = '\0';
		name = engine_name(command);
		if (!name || strstr(command, "dumpit-gpu"))
			continue;
		append_engine_environment(pid, command, sizeof(command));
		engines->items[engines->count].command = sanitize_command(command);
		if (!engines->items[engines->count].command)
			continue;
		engines->items[engines->count].pid = pid;
		engines->items[engines->count].name = name;
		++engines->count;
	}
	closedir(proc);
	return 0;
}

static void add_field(struct dumpit_engine_summary *summary, const char *name,
		      const char *value)
{
	struct dumpit_engine_field *field;
	size_t i;

	if (!value || !*value || summary->field_count >= DUMPIT_ENGINE_FIELD_MAX)
		return;
	for (i = 0; i < summary->field_count; ++i)
		if (!strcmp(summary->fields[i].name, name))
			return;
	field = &summary->fields[summary->field_count++];
	field->name = name;
	snprintf(field->value, sizeof(field->value), "%s", value);
}

static const char *option_value(const char *token, const char *next,
				const char *name)
{
	size_t length = strlen(name);

	if (!strncmp(token, name, length) && token[length] == '=')
		return token + length + 1;
	if (!strcmp(token, name) && next && next[0] != '-')
		return next;
	return NULL;
}

static const char *environment_value(const char *token, const char *name)
{
	size_t length = strlen(name);

	return !strncmp(token, name, length) && token[length] == '=' ?
		token + length + 1 : NULL;
}

static void format_integer(const char *value, char *output, size_t size)
{
	char digits[64];
	size_t length = 0, i, used = 0;

	if (!value || !*value) {
		output[0] = '\0';
		return;
	}
	for (i = 0; value[i] && length + 1 < sizeof(digits); ++i) {
		if (!isdigit((unsigned char)value[i])) {
			snprintf(output, size, "%s", value);
			return;
		}
		digits[length++] = value[i];
	}
	for (i = 0; i < length && used + 1 < size; ++i) {
		if (i && (length - i) % 3 == 0 && used + 1 < size)
			output[used++] = ',';
		output[used++] = digits[i];
	}
	output[used] = '\0';
}

static void json_scalar(const char *command, const char *key, char *output,
			size_t size)
{
	char needle[96];
	const char *p, *end;
	size_t length;

	snprintf(needle, sizeof(needle), "\"%s\"", key);
	p = strstr(command, needle);
	output[0] = '\0';
	if (!p)
		return;
	p = strchr(p + strlen(needle), ':');
	if (!p)
		return;
	++p;
	while (*p == ' ' || *p == '\"')
		++p;
	end = p;
	while (*end && *end != ',' && *end != '}' && *end != '\"')
		++end;
	length = (size_t)(end - p);
	if (length >= size)
		length = size - 1;
	memcpy(output, p, length);
	output[length] = '\0';
}

static int is_docker_launcher(const char *command)
{
	return !strncmp(command, "docker run ", 11) ||
	       !strncmp(command, "/usr/bin/docker run ", 20);
}

static void summarize_vllm(const struct dumpit_engine_info *engine,
			   const struct dumpit_engine_list *engines,
			   struct dumpit_engine_summary *summary)
{
	char *copy, *token, *save = NULL, *tokens[512];
	size_t token_count = 0, i;
	int docker = is_docker_launcher(engine->command);
	const char *model = NULL, *host = NULL, *port = NULL;
	const char *served = NULL, *tp = NULL, *context = NULL, *seqs = NULL;
	const char *batched = NULL, *memory = NULL, *kv = NULL, *skip = NULL;
	const char *glp_path = NULL, *glp_alpha = NULL, *kv_layout = NULL;
	const char *container = NULL, *gpus = NULL, *mapping = NULL;
	char formatted[64], method[64], speculative_tokens[64];

	if (strstr(engine->command, "VLLM::EngineCore")) {
		snprintf(summary->role, sizeof(summary->role), "EngineCore");
		return;
	}
	snprintf(summary->role, sizeof(summary->role), "%s",
		 docker ? "Docker launcher" : "API server");
	copy = strdup(engine->command);
	if (!copy)
		return;
	for (token = strtok_r(copy, " ", &save); token && token_count < 512;
	     token = strtok_r(NULL, " ", &save))
		tokens[token_count++] = token;
	for (i = 0; i < token_count; ++i) {
		const char *next = i + 1 < token_count ? tokens[i + 1] : NULL;
		const char *value;

		token = tokens[i];

		if ((value = environment_value(token, "VLLM_MUSE_GLP_PATH")))
			glp_path = value;
		if ((value = environment_value(token, "VLLM_MUSE_GLP_ALPHA")))
			glp_alpha = value;
		if ((value = environment_value(token, "VLLM_KV_CACHE_LAYOUT")))
			kv_layout = value;
		if ((value = option_value(token, next, "--name")))
			container = value;
		if ((value = option_value(token, next, "--gpus")))
			gpus = value;
		if ((value = option_value(token, next, "-p")))
			mapping = value;
		if (docker)
			continue;
		if (!strcmp(token, "serve") && next && next[0] != '-')
			model = next;
		if ((value = option_value(token, next, "--served-model-name")))
			served = value;
		if ((value = option_value(token, next, "--host")))
			host = value;
		if ((value = option_value(token, next, "--port")))
			port = value;
		if ((value = option_value(token, next, "--tensor-parallel-size")))
			tp = value;
		if ((value = option_value(token, next, "--max-model-len")))
			context = value;
		if ((value = option_value(token, next, "--max-num-seqs")))
			seqs = value;
		if ((value = option_value(token, next, "--max-num-batched-tokens")))
			batched = value;
		if ((value = option_value(token, next, "--gpu-memory-utilization")))
			memory = value;
		if ((value = option_value(token, next, "--kv-cache-dtype")))
			kv = value;
		if ((value = option_value(token, next, "--kv-cache-dtype-skip-layers")))
			skip = value;
	}
	add_field(summary, "Container", container);
	add_field(summary, "GPU", gpus);
	add_field(summary, "Port mapping", mapping);
	add_field(summary, "Model", model);
	add_field(summary, "Served name", served);
	if (host || port) {
		char listen[96];
		snprintf(listen, sizeof(listen), "%s:%s", host ? host : "0.0.0.0",
			 port ? port : "8000");
		add_field(summary, "Listen", listen);
	}
	add_field(summary, "Tensor parallel", tp);
	if (context) {
		format_integer(context, formatted, sizeof(formatted));
		add_field(summary, "Max context (tokens)", formatted);
	}
	add_field(summary, "Max sequences", seqs);
	if (batched) {
		format_integer(batched, formatted, sizeof(formatted));
		add_field(summary, "Max batched tokens", formatted);
	}
	if (memory) {
		snprintf(formatted, sizeof(formatted), "%g%%", atof(memory) * 100.0);
		add_field(summary, "GPU memory limit", formatted);
	}
	add_field(summary, "KV cache dtype", kv);
	add_field(summary, "KV cache layout", kv_layout);
	add_field(summary, "KV skip layers", skip);
	add_field(summary, "GLP vector", glp_path);
	add_field(summary, "GLP alpha", glp_alpha);
	json_scalar(engine->command, "method", method, sizeof(method));
	json_scalar(engine->command, "num_speculative_tokens", speculative_tokens,
		    sizeof(speculative_tokens));
	add_field(summary, "Speculative method", method);
	add_field(summary, "Speculative tokens", speculative_tokens);
	free(copy);

	if (!docker) {
		size_t i;
		for (i = 0; i < engines->count; ++i) {
			struct dumpit_engine_summary parent;
			size_t j;

			if (strcmp(engines->items[i].name, "vLLM") ||
			    !is_docker_launcher(engines->items[i].command))
				continue;
			memset(&parent, 0, sizeof(parent));
			summarize_vllm(&engines->items[i], engines, &parent);
			for (j = 0; j < parent.field_count; ++j)
				add_field(summary, parent.fields[j].name,
					  parent.fields[j].value);
		}
	}
}

static void summarize_llama(const char *command,
			    struct dumpit_engine_summary *summary)
{
	char *copy = strdup(command), *token, *save = NULL, *tokens[512];
	size_t token_count = 0, i;
	const char *model = NULL, *host = NULL, *port = NULL, *context = NULL;
	const char *layers = NULL;
	char formatted[64];

	snprintf(summary->role, sizeof(summary->role), "API server");
	if (!copy)
		return;
	for (token = strtok_r(copy, " ", &save); token && token_count < 512;
	     token = strtok_r(NULL, " ", &save))
		tokens[token_count++] = token;
	for (i = 0; i < token_count; ++i) {
		const char *next = i + 1 < token_count ? tokens[i + 1] : NULL;
		const char *value;

		token = tokens[i];

		if ((value = option_value(token, next, "-m")) ||
		    (value = option_value(token, next, "--model")))
			model = value;
		if ((value = option_value(token, next, "--host")))
			host = value;
		if ((value = option_value(token, next, "--port")))
			port = value;
		if ((value = option_value(token, next, "--ctx-size")) ||
		    (value = option_value(token, next, "-c")))
			context = value;
		if ((value = option_value(token, next, "--n-gpu-layers")) ||
		    (value = option_value(token, next, "-ngl")))
			layers = value;
	}
	add_field(summary, "Model", model);
	if (host || port) {
		char listen[96];
		snprintf(listen, sizeof(listen), "%s:%s", host ? host : "127.0.0.1",
			 port ? port : "8080");
		add_field(summary, "Listen", listen);
	}
	if (context) {
		format_integer(context, formatted, sizeof(formatted));
		add_field(summary, "Context (tokens)", formatted);
	}
	add_field(summary, "GPU layers", layers);
	free(copy);
}

void dumpit_engine_summarize(const struct dumpit_engine_info *engine,
			     const struct dumpit_engine_list *engines,
			     struct dumpit_engine_summary *summary)
{
	memset(summary, 0, sizeof(*summary));
	snprintf(summary->role, sizeof(summary->role), "Process");
	if (!strcmp(engine->name, "vLLM"))
		summarize_vllm(engine, engines, summary);
	else if (!strcmp(engine->name, "llama.cpp"))
		summarize_llama(engine->command, summary);
}

void dumpit_engines_print(const struct dumpit_engine_list *engines)
{
	size_t i;

	if (!engines->count) {
		fprintf(stderr, "Inference engines: none detected\n");
		return;
	}
	fprintf(stderr, "Inference engines (%zu process(es)):\n", engines->count);
	for (i = 0; i < engines->count; ++i) {
		struct dumpit_engine_summary summary;
		size_t j;

		dumpit_engine_summarize(&engines->items[i], engines, &summary);
		fprintf(stderr, "  %s %s [pid %d]\n", engines->items[i].name,
			summary.role, engines->items[i].pid);
		for (j = 0; j < summary.field_count; ++j)
			fprintf(stderr, "    %s: %s\n", summary.fields[j].name,
				summary.fields[j].value);
	}
}

void dumpit_engines_free(struct dumpit_engine_list *engines)
{
	size_t i;

	for (i = 0; i < engines->count; ++i)
		free(engines->items[i].command);
	engines->count = 0;
}
