// SPDX-License-Identifier: MIT
/*
 * Module Name: dumpit-gpu engine-information tests
 * Abstract: Unit tests for inference-engine parsing and structured metadata.
 * Author: Matt Suiche (@msuiche), 2026-12-27
 */
#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "engine_info.h"

static const char *field(const struct dumpit_engine_summary *summary,
			 const char *name)
{
	for (size_t i = 0; i < summary->field_count; ++i)
		if (!strcmp(summary->fields[i].name, name))
			return summary->fields[i].value;
	return NULL;
}

int main(void)
{
	struct dumpit_engine_list list = {0};
	struct dumpit_engine_summary summary;
	char docker[] = "docker run --name muse-glimmer --gpus device=0 "
		"-p 127.0.0.1:8032:8000 -e VLLM_MUSE_GLP_PATH=/models/glp.gguf "
		"-e VLLM_MUSE_GLP_ALPHA=0.9 -e VLLM_KV_CACHE_LAYOUT=BLNHC "
		"vllm serve /models/Muse-Glimmer-1.5-30B-NVFP4";
	char server[] = "/usr/bin/python3 /usr/local/bin/vllm serve "
		"/models/Muse-Glimmer-1.5-30B-NVFP4 --served-model-name muse-glimmer "
		"--host 0.0.0.0 --port 8000 --tensor-parallel-size 1 "
		"--max-model-len 1048576 --max-num-seqs 4 "
		"--max-num-batched-tokens 4032 --gpu-memory-utilization 0.95 "
		"--kv-cache-dtype nvfp4 --speculative-config "
		"{\"method\":\"dflash\",\"num_speculative_tokens\":15}";
	char llama[] = "/app/llama-server -m /models/Muse-Glimmer.gguf "
		"--ctx-size 4096 --n-gpu-layers 99 --host 0.0.0.0 --port 8001";

	list.count = 2;
	list.items[0] = (struct dumpit_engine_info){100, "vLLM", docker};
	list.items[1] = (struct dumpit_engine_info){101, "vLLM", server};
	dumpit_engine_summarize(&list.items[1], &list, &summary);
	assert(!strcmp(summary.role, "API server"));
	assert(!strcmp(field(&summary, "Model"), "/models/Muse-Glimmer-1.5-30B-NVFP4"));
	assert(!strcmp(field(&summary, "Listen"), "0.0.0.0:8000"));
	assert(!strcmp(field(&summary, "Max context (tokens)"), "1,048,576"));
	assert(!strcmp(field(&summary, "Max batched tokens"), "4,032"));
	assert(!strcmp(field(&summary, "GPU memory limit"), "95%"));
	assert(!strcmp(field(&summary, "KV cache dtype"), "nvfp4"));
	assert(!strcmp(field(&summary, "KV cache layout"), "BLNHC"));
	assert(!strcmp(field(&summary, "GLP vector"), "/models/glp.gguf"));
	assert(!strcmp(field(&summary, "GLP alpha"), "0.9"));
	assert(!strcmp(field(&summary, "Container"), "muse-glimmer"));
	assert(!strcmp(field(&summary, "Speculative method"), "dflash"));
	assert(!strcmp(field(&summary, "Speculative tokens"), "15"));

	list.items[0].name = "llama.cpp";
	list.items[0].command = llama;
	dumpit_engine_summarize(&list.items[0], &list, &summary);
	assert(!strcmp(field(&summary, "Model"), "/models/Muse-Glimmer.gguf"));
	assert(!strcmp(field(&summary, "Context (tokens)"), "4,096"));
	assert(!strcmp(field(&summary, "GPU layers"), "99"));
	assert(!strcmp(field(&summary, "Listen"), "0.0.0.0:8001"));

	puts("engine-info tests passed");
	return 0;
}
