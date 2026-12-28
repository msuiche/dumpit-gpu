/* SPDX-License-Identifier: MIT */
#ifndef DUMPIT_GPU_ENGINE_INFO_H
#define DUMPIT_GPU_ENGINE_INFO_H

#include <stddef.h>

#define DUMPIT_ENGINE_MAX 16
#define DUMPIT_ENGINE_FIELD_MAX 24
#define DUMPIT_ENGINE_VALUE_MAX 512

struct dumpit_engine_info {
	int pid;
	const char *name;
	char *command;
};

struct dumpit_engine_list {
	size_t count;
	struct dumpit_engine_info items[DUMPIT_ENGINE_MAX];
};

struct dumpit_engine_field {
	const char *name;
	char value[DUMPIT_ENGINE_VALUE_MAX];
};

struct dumpit_engine_summary {
	char role[40];
	size_t field_count;
	struct dumpit_engine_field fields[DUMPIT_ENGINE_FIELD_MAX];
};

int dumpit_engines_detect(struct dumpit_engine_list *engines);
void dumpit_engine_summarize(const struct dumpit_engine_info *engine,
			     const struct dumpit_engine_list *engines,
			     struct dumpit_engine_summary *summary);
void dumpit_engines_print(const struct dumpit_engine_list *engines);
void dumpit_engines_free(struct dumpit_engine_list *engines);

#endif
