// SPDX-License-Identifier: MIT
/*
 * Module Name: SafeTensors extraction
 * Abstract: Reconstruct source-layout SafeTensors from exact runtime VRAM payloads.
 * Author: Matt Suiche (@msuiche), 2026-12-29
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "format.h"
#include "load_capture.h"
#include "progress.h"
#include "runtime_map.h"
#include "safetensors.h"
#include "sha256.h"
#include "weight_layout.h"

#define COPY_CHUNK (16U * 1024U * 1024U)
#define MAX_NAME 2048

enum inverse_kind {
	INVERSE_NONE,
	INVERSE_HUMMING_W4A16_WEIGHT,
	INVERSE_HUMMING_SCALE,
	INVERSE_CUTLASS_SCALE,
	INVERSE_HUMMING_BIAS,
	INVERSE_BF16_FROM_F32,
};

struct output_tensor {
	char *name;
	const char *dtype;
	uint64_t shape[DUMPIT_RUNTIME_MAX_DIMENSIONS];
	uint32_t ndim;
	const struct runtime_record *record;
	enum inverse_kind inverse;
	uint64_t segment_offset;
	uint64_t bytes;
	uint64_t full_n;
	uint64_t full_groups;
	uint64_t data_offset;
};

struct builder {
	const struct runtime_manifest *manifest;
	struct output_tensor *items;
	size_t count;
	size_t capacity;
	bool draft_model;
};

static uint64_t dtype_size(const char *dtype)
{
	if (!dtype)
		return 0;
	if (!strcmp(dtype, "U8") || !strcmp(dtype, "F8_E4M3"))
		return 1;
	if (!strcmp(dtype, "BF16"))
		return 2;
	if (!strcmp(dtype, "F32") || !strcmp(dtype, "I32"))
		return 4;
	return 0;
}

static const char *safe_dtype(const char *runtime_dtype)
{
	if (!runtime_dtype)
		return NULL;
	if (!strcmp(runtime_dtype, "torch.uint8"))
		return "U8";
	if (!strcmp(runtime_dtype, "torch.float8_e4m3fn"))
		return "F8_E4M3";
	if (!strcmp(runtime_dtype, "torch.bfloat16"))
		return "BF16";
	if (!strcmp(runtime_dtype, "torch.float32"))
		return "F32";
	if (!strcmp(runtime_dtype, "torch.int32"))
		return "I32";
	return NULL;
}

static int write_all(int fd, const void *data, size_t size)
{
	const unsigned char *p = data;
	while (size) {
		ssize_t written = write(fd, p, size);
		if (written < 0 && errno == EINTR)
			continue;
		if (written <= 0)
			return -1;
		p += written;
		size -= (size_t)written;
	}
	return 0;
}

static int read_all_at(int fd, uint64_t offset, void *data, size_t size)
{
	unsigned char *p = data;
	while (size) {
		ssize_t got = pread(fd, p, size, (off_t)offset);
		if (got < 0 && errno == EINTR)
			continue;
		if (got <= 0)
			return -1;
		p += got;
		offset += (uint64_t)got;
		size -= (size_t)got;
	}
	return 0;
}

static int open_payload(const struct builder *builder,
			const struct runtime_record *record)
{
	char path[4096];
	if (snprintf(path, sizeof(path), "%s/%s", builder->manifest->directory,
		     record->payload) >= (int)sizeof(path))
		return -1;
	return open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
}

static int add_tensor(struct builder *builder, const char *name, const char *dtype,
		      uint32_t ndim, const uint64_t *shape,
		      const struct runtime_record *record, uint64_t segment_offset,
		      uint64_t bytes, enum inverse_kind inverse, uint64_t full_n,
		      uint64_t full_groups)
{
	struct output_tensor *item;
	uint64_t elements = 1, size = dtype_size(dtype);

	if (!size || ndim > DUMPIT_RUNTIME_MAX_DIMENSIONS || !record || !record->payload)
		return -1;
	for (uint32_t i = 0; i < ndim; ++i) {
		if (shape[i] && elements > UINT64_MAX / shape[i])
			return -1;
		elements *= shape[i];
	}
	if (elements > UINT64_MAX / size || elements * size != bytes ||
	    segment_offset > UINT64_MAX - bytes)
		return -1;
	if (builder->count == builder->capacity) {
		size_t capacity = builder->capacity ? builder->capacity * 2 : 4096;
		struct output_tensor *items = realloc(builder->items,
			capacity * sizeof(*items));
		if (!items)
			return -1;
		builder->items = items;
		builder->capacity = capacity;
	}
	item = &builder->items[builder->count];
	memset(item, 0, sizeof(*item));
	item->name = strdup(name);
	if (!item->name)
		return -1;
	item->dtype = dtype;
	item->ndim = ndim;
	for (uint32_t i = 0; i < ndim; ++i)
		item->shape[i] = shape[i];
	item->record = record;
	item->inverse = inverse;
	item->segment_offset = segment_offset;
	item->bytes = bytes;
	item->full_n = full_n;
	item->full_groups = full_groups;
	++builder->count;
	return 0;
}

static const struct runtime_record *find_record(const struct builder *builder,
						const char *name)
{
	for (size_t i = 0; i < builder->manifest->count; ++i) {
		const struct runtime_record *record = &builder->manifest->records[i];
		if (record->supported && !strcmp(record->name, name))
			return record;
	}
	return NULL;
}

static char *replace_all(const char *input, const char *needle, const char *replacement)
{
	size_t count = 0, needle_len = strlen(needle), replacement_len = strlen(replacement);
	const char *p = input;
	char *output, *out;
	while ((p = strstr(p, needle)) != NULL) {
		++count;
		p += needle_len;
	}
	if (!count)
		return strdup(input);
	if (strlen(input) > SIZE_MAX - count * replacement_len)
		return NULL;
	output = malloc(strlen(input) + count * replacement_len + 1);
	if (!output)
		return NULL;
	out = output;
	p = input;
	for (;;) {
		const char *match = strstr(p, needle);
		size_t prefix = match ? (size_t)(match - p) : strlen(p);
		memcpy(out, p, prefix);
		out += prefix;
		if (!match)
			break;
		memcpy(out, replacement, replacement_len);
		out += replacement_len;
		p = match + needle_len;
	}
	*out = '\0';
	return output;
}

static char *source_name(const struct builder *builder, const char *runtime)
{
	if (builder->draft_model) {
		if (!strncmp(runtime, "model.", 6)) runtime += 6;
		return strdup(runtime);
	}
	static const struct { const char *from, *to; } replacements[] = {
		{ "model.layers.", "model.language_model.layers." },
		{ "model.embed_tokens.", "model.language_model.embed_tokens." },
		{ "model.norm.", "model.language_model.norm." },
		{ "vision_encoder.transformer.", "model.vision_tower.layers." },
		{ ".attn.o_proj.", ".attn.proj." },
		{ ".mlp.c_fc.", ".mlp.fc1." },
		{ ".mlp.c_proj.", ".mlp.fc2." },
		{ ".ln_1.", ".norm1." },
		{ ".ln_2.", ".norm2." },
		{ "vision_adapter.c_fc.", "model.vision_adapter.fc1." },
		{ "vision_adapter.c_proj.", "model.vision_adapter.fc2." },
		{ "vision_encoder.ln_pre.", "model.vision_tower.ln_pre." },
		{ "vision_encoder.ln_post.", "model.vision_tower.ln_post." },
		{ "vision_projection.", "model.vision_projection." },
	};
	char *current;
	if (!strcmp(runtime, "vision_encoder.conv1_linear.weight"))
		return strdup("model.vision_tower.patch_embedder.patch_embedding.weight");
	if (!strcmp(runtime, "vision_encoder.positional_embedding_vlm"))
		return strdup("model.vision_tower.patch_embedder.position_embedding_table.weight");
	current = strdup(runtime);
	if (!current)
		return NULL;
	for (size_t i = 0; i < sizeof(replacements) / sizeof(replacements[0]); ++i) {
		char *next = replace_all(current, replacements[i].from, replacements[i].to);
		free(current);
		if (!next)
			return NULL;
		current = next;
	}
	return current;
}

static bool has_suffix(const char *name, const char *suffix)
{
	size_t n = strlen(name), s = strlen(suffix);
	return n >= s && !strcmp(name + n - s, suffix);
}

static bool derived_record(const char *name)
{
	return has_suffix(name, ".alpha") || has_suffix(name, ".input_global_scale") ||
	       has_suffix(name, ".input_global_scale_inv") ||
	       has_suffix(name, ".weight_global_scale");
}

static int add_projection(struct builder *builder, const struct runtime_record *record,
			  const struct runtime_record *weight, const char *name,
			  const char *suffix, const uint64_t *rows, size_t part,
			  size_t part_count)
{
	uint64_t row = rows[part], prior = 0, shape[2], offset, bytes;
	const char *dtype = safe_dtype(record->dtype);
	enum inverse_kind inverse = INVERSE_NONE;
	uint64_t full_n = 0, full_groups = 0;
	for (size_t i = 0; i < part; ++i)
		prior += rows[i];

	if (!strcmp(suffix, "weight")) {
		if (!dtype)
			return -1;
		if (record->ndim == 1) {
			if (prior || row != record->dimensions[0])
				return -1;
			shape[0] = row;
			return add_tensor(builder, name, dtype, 1, shape, record, 0,
					  record->bytes, INVERSE_NONE, 0, 0);
		}
		if (record->ndim != 2)
			return -1;
		if (!strcmp(record->dtype, "torch.int32")) {
			uint64_t k = record->dimensions[0] * 16;
			uint64_t n = record->dimensions[1] / 2;
			if (!k || record->dimensions[0] % 4 || record->dimensions[1] % 2 ||
			    n % 64 || prior + row > n)
				return -1;
			shape[0] = row;
			shape[1] = k / 2;
			offset = prior * (k / 2);
			bytes = row * (k / 2);
			inverse = INVERSE_HUMMING_W4A16_WEIGHT;
			full_n = n;
			full_groups = k;
			dtype = "U8";
		} else {
			if (prior + row > record->dimensions[0])
				return -1;
			shape[0] = row;
			shape[1] = record->dimensions[1];
			offset = prior * record->dimensions[1] * dtype_size(dtype);
			bytes = row * record->dimensions[1] * dtype_size(dtype);
		}
		return add_tensor(builder, name, dtype, 2, shape, record, offset, bytes,
				  inverse, full_n, full_groups);
	}
	if (!strcmp(suffix, "weight_scale") || !strcmp(suffix, "weight_scale_inv")) {
		uint64_t groups, n_scale;
		if (!weight || !dtype)
			return -1;
		if (strstr(record->name, "embed_tokens")) {
			if (record->ndim != 2 || prior + row > record->dimensions[0])
				return -1;
			shape[0] = row;
			shape[1] = record->dimensions[1];
			offset = prior * record->dimensions[1];
			bytes = row * record->dimensions[1];
			return add_tensor(builder, name, dtype, 2, shape, record, offset, bytes,
					  INVERSE_NONE, 0, 0);
		}
		if (!strcmp(weight->dtype, "torch.int32")) {
			if (record->ndim != 2)
				return -1;
			groups = record->dimensions[0];
			n_scale = record->dimensions[1];
			inverse = INVERSE_HUMMING_SCALE;
			dtype = "F8_E4M3";
		} else {
			groups = !strcmp(weight->dtype, "torch.uint8") ?
				weight->dimensions[1] / 8 : weight->dimensions[1] / 32;
			n_scale = record->ndim == 2 ? record->dimensions[0] :
				weight->dimensions[0];
			if (record->ndim == 1)
				dtype = "U8";
			inverse = INVERSE_CUTLASS_SCALE;
		}
		if (!groups || n_scale % 128 || (inverse == INVERSE_CUTLASS_SCALE && groups % 4) ||
		    prior + row > n_scale)
			return -1;
		shape[0] = row;
		shape[1] = groups;
		offset = prior * groups;
		bytes = row * groups;
		return add_tensor(builder, name, dtype, 2, shape, record, offset, bytes,
				  inverse, n_scale, groups);
	}
	if (!strcmp(suffix, "bias")) {
		size_t element = dtype_size(dtype);
		if (!element || record->ndim != 1 || prior + row > record->dimensions[0])
			return -1;
		shape[0] = row;
		offset = prior * element;
		bytes = row * element;
		if (!strcmp(weight->dtype, "torch.int32")) {
			inverse = INVERSE_HUMMING_BIAS;
			full_n = record->dimensions[0];
		}
		return add_tensor(builder, name, dtype, 1, shape, record, offset, bytes,
				  inverse, full_n, 0);
	}
	if (!strcmp(suffix, "weight_scale_2") || !strcmp(suffix, "input_scale")) {
		size_t element = dtype_size(dtype);
		uint32_t ndim = builder->draft_model ||
			(strstr(name, ".language_model.") && strstr(name, ".mlp.")) ? 0 : 1;
		if (!element || record->bytes < element ||
		    (record->bytes > element && record->bytes < part_count * element))
			return -1;
		shape[0] = 1;
		offset = record->bytes == element ? 0 : part * element;
		return add_tensor(builder, name, dtype, ndim, shape, record, offset, element,
				  INVERSE_NONE, 0, 0);
	}
	return -1;
}

static int add_fused(struct builder *builder, const struct runtime_record *record,
		     const char *marker, const char *const *parts,
		     const uint64_t *rows, size_t count)
{
	const char *split = strstr(record->name, marker);
	const char *suffix = split + strlen(marker);
	char runtime_prefix[MAX_NAME], weight_name[MAX_NAME], output_prefix[MAX_NAME];
	const struct runtime_record *weight;
	char *mapped = NULL;
	size_t prefix_len = (size_t)(split - record->name);
	int ret = -1;

	if (prefix_len >= sizeof(runtime_prefix))
		return -1;
	memcpy(runtime_prefix, record->name, prefix_len);
	runtime_prefix[prefix_len] = '\0';
	if (snprintf(weight_name, sizeof(weight_name), "%s%sweight", runtime_prefix, marker) >=
	    (int)sizeof(weight_name))
		return -1;
	weight = find_record(builder, weight_name);
	if (!weight)
		return -1;
	mapped = source_name(builder, runtime_prefix);
	if (!mapped || snprintf(output_prefix, sizeof(output_prefix), "%s", mapped) >=
	    (int)sizeof(output_prefix))
		goto out;
	for (size_t i = 0; i < count; ++i) {
		const char *output_suffix = suffix;
		char name[MAX_NAME];
		if (!strcmp(suffix, "weight_scale") && !strcmp(record->dtype, "torch.uint8") &&
		    record->ndim == 1)
			output_suffix = "weight_scale_inv";
		if (snprintf(name, sizeof(name), "%s.%s.%s", output_prefix, parts[i],
			     output_suffix) >= (int)sizeof(name))
			goto out;
		if (add_projection(builder, record, weight, name, suffix, rows, i, count))
			goto out;
	}
	ret = 0;
out:
	free(mapped);
	return ret;
}

static int build_outputs(struct builder *builder)
{
	for (size_t i = 0; i < builder->manifest->count; ++i) {
		const struct runtime_record *record = &builder->manifest->records[i];
		const char *name = record->name;
		if (!record->supported || strcmp(record->kind, "parameter"))
			continue;
		if (strstr(name, ".qkv_gate_proj.") ||
		    (strstr(name, ".qkv_proj.") && !strstr(name, ".attn.qkv_proj."))) {
			static const char *const gated_parts[] = {
				"q_proj", "k_proj", "v_proj", "gate_proj"
			};
			static const char *const plain_parts[] = { "q_proj", "k_proj", "v_proj" };
			const char *marker = strstr(name, ".qkv_gate_proj.") ?
				".qkv_gate_proj." : ".qkv_proj.";
			const char *const *parts = marker[5] == 'g' ? gated_parts : plain_parts;
			size_t part_count = marker[5] == 'g' ? 4 : 3;
			const char *split = strstr(name, marker);
			char prefix[MAX_NAME], weight_name[MAX_NAME], o_name[MAX_NAME];
			const struct runtime_record *weight, *o_weight;
			uint64_t n, q, rows[4];
			size_t prefix_len = (size_t)(split - name);
			if (derived_record(name) || has_suffix(name, ".input_scale"))
				continue;
			if (prefix_len >= sizeof(prefix))
				return -1;
			memcpy(prefix, name, prefix_len);
			prefix[prefix_len] = '\0';
			if (snprintf(weight_name, sizeof(weight_name), "%s%sweight", prefix, marker) >=
			    (int)sizeof(weight_name) ||
			    snprintf(o_name, sizeof(o_name), "%s.o_proj.weight", prefix) >=
			    (int)sizeof(o_name))
				return -1;
			weight = find_record(builder, weight_name);
			o_weight = find_record(builder, o_name);
			if (!weight || !o_weight || o_weight->ndim != 2) {
				fprintf(stderr, "Missing attention companions for %s: weight=%p o=%p o_ndim=%u o_name=%s\n",
					name, (const void *)weight, (const void *)o_weight,
					o_weight ? o_weight->ndim : 0, o_name);
				return -1;
			}
			n = !strcmp(weight->dtype, "torch.int32") ? weight->dimensions[1] / 2 :
				weight->dimensions[0];
			q = !strcmp(o_weight->dtype, "torch.int32") ? o_weight->dimensions[0] * 16 :
				o_weight->dimensions[1];
			uint64_t attention_rows = part_count == 4 ? 2 * q : q;
			if (n < attention_rows || (n - attention_rows) % 2)
				return -1;
			rows[0] = q;
			rows[1] = rows[2] = (n - attention_rows) / 2;
			if (part_count == 4) rows[3] = q;
			if (add_fused(builder, record, marker, parts, rows, part_count)) {
				fprintf(stderr, "Cannot map fused attention record %s\n", name);
				return -1;
			}
			continue;
		}
		if (strstr(name, ".gate_up_proj.")) {
			static const char *const parts[] = { "gate_proj", "up_proj" };
			char weight_name[MAX_NAME];
			const char *split = strstr(name, ".gate_up_proj.");
			const struct runtime_record *weight;
			uint64_t n, rows[2];
			size_t prefix_len = (size_t)(split - name);
			if ((derived_record(name) && !has_suffix(name, ".weight_global_scale")) ||
			    (builder->draft_model && has_suffix(name, ".input_scale")))
				continue;
			if (has_suffix(name, ".weight_global_scale")) {
				char scale_name[MAX_NAME];
				if (prefix_len >= sizeof(scale_name))
					return -1;
				memcpy(scale_name, name, prefix_len);
				scale_name[prefix_len] = '\0';
				strncat(scale_name, ".gate_up_proj.weight_scale_2",
					sizeof(scale_name) - strlen(scale_name) - 1);
				if (find_record(builder, scale_name))
					continue;
			} else if (!has_suffix(name, ".weight") &&
				   !has_suffix(name, ".weight_scale") &&
				   !has_suffix(name, ".weight_scale_2") &&
				   !has_suffix(name, ".input_scale"))
				continue;
			if (prefix_len >= sizeof(weight_name))
				return -1;
			memcpy(weight_name, name, prefix_len);
			weight_name[prefix_len] = '\0';
			strncat(weight_name, ".gate_up_proj.weight",
				sizeof(weight_name) - strlen(weight_name) - 1);
			weight = find_record(builder, weight_name);
			if (!weight || weight->ndim != 2) {
				fprintf(stderr, "Missing MLP weight %s\n", weight_name);
				return -1;
			}
			n = !strcmp(weight->dtype, "torch.int32") ?
				weight->dimensions[1] / 2 : weight->dimensions[0];
			if (n % 2)
				return -1;
			rows[0] = rows[1] = n / 2;
			if (has_suffix(name, ".weight_global_scale")) {
				char *mapped;
				weight_name[prefix_len] = '\0';
				mapped = source_name(builder, weight_name);
				if (!mapped)
					return -1;
				for (size_t part = 0; part < 2; ++part) {
					char output_name[MAX_NAME];
					if (snprintf(output_name, sizeof(output_name), "%s.%s.weight_scale_2",
						     mapped, parts[part]) >= (int)sizeof(output_name) ||
					    add_projection(builder, record, weight, output_name,
							   "weight_scale_2", rows, part, 2)) {
						free(mapped);
						return -1;
					}
				}
				free(mapped);
			} else if (add_fused(builder, record, ".gate_up_proj.", parts, rows, 2)) {
				fprintf(stderr, "Cannot map fused MLP record %s\n", name);
				return -1;
			}
			continue;
		}
		if (strstr(name, ".attn.qkv_proj.")) {
			static const char *const parts[] = { "attn.q_proj", "attn.k_proj", "attn.v_proj" };
			const struct runtime_record *weight;
			char weight_name[MAX_NAME];
			const char *split = strstr(name, ".attn.qkv_proj.");
			size_t prefix_len = (size_t)(split - name);
			uint64_t rows[3];
			if (prefix_len >= sizeof(weight_name))
				return -1;
			memcpy(weight_name, name, prefix_len);
			weight_name[prefix_len] = '\0';
			strncat(weight_name, ".attn.qkv_proj.weight",
				sizeof(weight_name) - strlen(weight_name) - 1);
			weight = find_record(builder, weight_name);
			if (!weight || weight->ndim != 2 || weight->dimensions[0] % 3) {
				fprintf(stderr, "Missing vision weight %s\n", weight_name);
				return -1;
			}
			rows[0] = rows[1] = rows[2] = weight->dimensions[0] / 3;
			if (add_fused(builder, record, ".attn.qkv_proj.", parts, rows, 3)) {
				fprintf(stderr, "Cannot map fused vision record %s\n", name);
				return -1;
			}
			continue;
		}
		if (builder->draft_model && (strstr(name, ".self_attn.attn.") ||
		    strstr(name, "._context_kv_projs.") || !strcmp(name, "model.mask_embedding")))
			continue;
		if (derived_record(name))
			continue;
		if (has_suffix(name, ".input_scale") &&
		    (builder->draft_model || !strstr(name, ".mlp.down_proj.")))
			continue;
		{
			char *mapped = source_name(builder, name);
			const char *suffix = strrchr(name, '.');
			const struct runtime_record *weight = NULL;
			uint64_t row = 1;
			int result;
			if (!mapped)
				return -1;
			suffix = suffix ? suffix + 1 : name;
			if (has_suffix(name, ".weight_scale") && !strcmp(record->dtype, "torch.uint8") &&
			    record->ndim == 1) {
				char *renamed = replace_all(mapped, "weight_scale", "weight_scale_inv");
				free(mapped);
				mapped = renamed;
				if (!mapped)
					return -1;
			}
			if (!strcmp(suffix, "weight") || !strcmp(suffix, "bias")) {
				weight = record;
				if (record->ndim == 2)
					row = !strcmp(record->dtype, "torch.int32") ?
						record->dimensions[1] / 2 : record->dimensions[0];
				else if (record->ndim == 1)
					row = record->dimensions[0];
				if (!strcmp(suffix, "bias") && strstr(name, ".mlp.c_fc.")) {
					char weight_name[MAX_NAME];
					snprintf(weight_name, sizeof(weight_name), "%.*s.weight",
						 (int)(strlen(name) - strlen(suffix) - 1), name);
					weight = find_record(builder, weight_name);
					if (!weight) {
						fprintf(stderr, "Missing bias weight %s\n", weight_name);
						free(mapped);
						return -1;
					}
				}
			} else if (!strcmp(suffix, "weight_scale") ||
				   !strcmp(suffix, "weight_scale_inv")) {
				char weight_name[MAX_NAME];
				snprintf(weight_name, sizeof(weight_name), "%.*s.weight",
					 (int)(strlen(name) - strlen(suffix) - 1), name);
				weight = find_record(builder, weight_name);
				if (!weight || weight->ndim != 2) {
					fprintf(stderr, "Missing scale weight %s for %s\n", weight_name, name);
					free(mapped);
					return -1;
				}
				row = !strcmp(weight->dtype, "torch.int32") ? weight->dimensions[1] / 2 :
					weight->dimensions[0];
			}
			if (!strcmp(mapped, "model.language_model.norm.weight") &&
			    !strcmp(record->dtype, "torch.float32")) {
				result = add_tensor(builder, mapped, "BF16", record->ndim,
						    record->dimensions, record, 0, record->bytes / 2,
						    INVERSE_BF16_FROM_F32, 0, 0);
			} else if (!strcmp(suffix, "weight") || !strcmp(suffix, "weight_scale") ||
				   !strcmp(suffix, "weight_scale_inv") || !strcmp(suffix, "bias") ||
				   !strcmp(suffix, "weight_scale_2") || !strcmp(suffix, "input_scale")) {
				result = add_projection(builder, record, weight, mapped, suffix,
							&row, 0, 1);
			} else {
				const char *dtype = safe_dtype(record->dtype);
				result = add_tensor(builder, mapped, dtype, record->ndim,
						    record->dimensions, record, 0, record->bytes,
						    INVERSE_NONE, 0, 0);
			}
			if (result)
				fprintf(stderr, "Cannot map runtime record %s as %s\n", name, mapped);
			free(mapped);
			if (result)
				return -1;
		}
	}
	return 0;
}

static int copy_direct(int output, const struct builder *builder,
		       const struct output_tensor *tensor, unsigned char *buffer)
{
	int input = open_payload(builder, tensor->record);
	uint64_t done = 0;
	if (input < 0)
		return -1;
	while (done < tensor->bytes) {
		size_t wanted = tensor->bytes - done < COPY_CHUNK ?
			(size_t)(tensor->bytes - done) : COPY_CHUNK;
		if (read_all_at(input, tensor->segment_offset + done, buffer, wanted) ||
		    write_all(output, buffer, wanted)) {
			close(input);
			return -1;
		}
		done += wanted;
	}
	close(input);
	return 0;
}

static int write_transformed(int output, const struct builder *builder,
			     const struct output_tensor *tensor, unsigned char *buffer)
{
	unsigned char *input = NULL, *transformed = NULL;
	uint64_t input_bytes = tensor->record->bytes, output_bytes = tensor->bytes;
	int fd = -1, ret = -1;
	size_t segment;
	if (tensor->inverse == INVERSE_HUMMING_W4A16_WEIGHT)
		output_bytes = tensor->full_n * (tensor->full_groups / 2);
	else if (tensor->inverse == INVERSE_HUMMING_SCALE ||
		 tensor->inverse == INVERSE_CUTLASS_SCALE)
		output_bytes = tensor->full_n * tensor->full_groups;
	else if (tensor->inverse == INVERSE_HUMMING_BIAS)
		output_bytes = tensor->full_n * 2;
	else if (tensor->inverse == INVERSE_BF16_FROM_F32)
		output_bytes = input_bytes / 2;
	if (input_bytes > SIZE_MAX || output_bytes > SIZE_MAX ||
	    tensor->segment_offset > output_bytes || tensor->bytes > output_bytes - tensor->segment_offset)
		return -1;
	input = malloc(input_bytes);
	transformed = malloc(output_bytes ? output_bytes : 1);
	fd = open_payload(builder, tensor->record);
	if (!input || !transformed || fd < 0 ||
	    read_all_at(fd, 0, input, input_bytes))
		goto out;
	switch (tensor->inverse) {
	case INVERSE_HUMMING_W4A16_WEIGHT:
		if (dumpit_inverse_humming_w4a16_weight(input, transformed, tensor->full_n,
					   tensor->full_groups))
			goto out;
		break;
	case INVERSE_HUMMING_SCALE:
		if (dumpit_inverse_humming_scale(input, transformed, tensor->full_n,
					  tensor->full_groups))
			goto out;
		break;
	case INVERSE_CUTLASS_SCALE:
		if (dumpit_inverse_cutlass_scale(input, transformed, tensor->full_n,
					  tensor->full_groups))
			goto out;
		break;
	case INVERSE_HUMMING_BIAS:
		if (dumpit_inverse_humming_bias(input, transformed, tensor->full_n))
			goto out;
		break;
	case INVERSE_BF16_FROM_F32:
		for (uint64_t i = 0; i < input_bytes; i += 4) {
			if (input[i] || input[i + 1])
				goto out;
			transformed[i / 2] = input[i + 2];
			transformed[i / 2 + 1] = input[i + 3];
		}
		break;
	default:
		goto out;
	}
	segment = tensor->bytes;
	if (write_all(output, transformed + tensor->segment_offset, segment))
		goto out;
	ret = 0;
out:
	if (fd >= 0)
		close(fd);
	free(input);
	free(transformed);
	(void)buffer;
	return ret;
}

static void json_string(FILE *file, const char *value)
{
	fputc('"', file);
	for (const unsigned char *p = (const unsigned char *)value; *p; ++p) {
		if (*p == '"' || *p == '\\')
			fputc('\\', file);
		fputc(*p, file);
	}
	fputc('"', file);
}

static int compare_outputs(const void *a, const void *b)
{
	const struct output_tensor *left = a, *right = b;
	return strcmp(left->name, right->name);
}

static int write_header(int fd, struct builder *builder, uint64_t *data_offset)
{
	char *json = NULL;
	size_t size = 0, padded;
	FILE *stream = open_memstream(&json, &size);
	uint64_t offset = 0, little;
	if (!stream)
		return -1;
	qsort(builder->items, builder->count, sizeof(*builder->items), compare_outputs);
	fputs("{\"__metadata__\":{\"format\":\"pt\",\"producer\":\"dumpit-gpu\",", stream);
	fputs("\"layout\":\"source-restored\"}", stream);
	for (size_t i = 0; i < builder->count; ++i) {
		struct output_tensor *item = &builder->items[i];
		if (i && !strcmp(item->name, builder->items[i - 1].name)) {
			fclose(stream);
			free(json);
			return -1;
		}
		fputc(',', stream);
		json_string(stream, item->name);
		fputs(":{\"dtype\":", stream);
		json_string(stream, item->dtype);
		fputs(",\"shape\":[", stream);
		for (uint32_t d = 0; d < item->ndim; ++d)
			fprintf(stream, "%s%" PRIu64, d ? "," : "", item->shape[d]);
		fprintf(stream, "],\"data_offsets\":[%" PRIu64 ",%" PRIu64 "]}",
			offset, offset + item->bytes);
		item->data_offset = offset;
		offset += item->bytes;
	}
	fputc('}', stream);
	if (fclose(stream))
		goto error;
	padded = (size + 7) & ~(size_t)7;
	little = padded;
	if (write_all(fd, &little, sizeof(little)) || write_all(fd, json, size))
		goto error;
	for (size_t i = size; i < padded; ++i)
		if (write_all(fd, " ", 1))
			goto error;
	*data_offset = 8 + padded;
	free(json);
	return 0;
error:
	free(json);
	return -1;
}

static int reconstruct_load_evidence(const char *manifest_path, const char *output_path)
{
	char capture[PATH_MAX], parent[PATH_MAX], shards[PATH_MAX];
	struct stat st;
	const char *slash;
	if (strlen(manifest_path) >= sizeof(capture) || strlen(output_path) >= sizeof(parent))
		return -1;
	strcpy(capture, manifest_path);
	slash = strrchr(capture, '/');
	if (slash) *(char *)slash = '\0';
	else strcpy(capture, ".");
	if (strlen(capture) + strlen("/load-evidence") >= sizeof(capture)) return -1;
	strcat(capture, "/load-evidence");
	if (stat(capture, &st) || !S_ISDIR(st.st_mode)) return 0;
	strcpy(parent, output_path);
	slash = strrchr(parent, '/');
	if (slash) *(char *)slash = '\0';
	else strcpy(parent, ".");
	if (snprintf(shards, sizeof(shards), "%s/original-shards", parent) >=
	    (int)sizeof(shards)) return -1;
	return dumpit_gpu_reconstruct_original_shards(output_path, capture, shards);
}

int dumpit_gpu_safetensors_extract(const char *manifest_path, const char *output_path)
{
	struct runtime_manifest manifest = {0};
	struct builder builder = {0};
	unsigned char *buffer = NULL;
	uint64_t data_offset = 0, written = 0;
	double started = dumpit_progress_now();
	int fd = -1, ret = 1;
	dumpit_progress_header("Offline SafeTensors extraction");
	dumpit_progress_row("Runtime manifest", "INFO", "%s", manifest_path);
	if (dumpit_gpu_runtime_load(manifest_path, &manifest)) {
		fprintf(stderr, "Cannot parse runtime manifest %s\n", manifest_path);
		goto out;
	}
	builder.manifest = &manifest;
	builder.draft_model = manifest.model_class &&
		!strcmp(manifest.model_class, "DFlash2Qwen3ForCausalLM");
	{
		char records[32];
		dumpit_format_count(manifest.count, records, sizeof(records));
		dumpit_progress_row("Runtime manifest", "OK", "%s tensor records loaded | %s",
			records, manifest.model_class ? manifest.model_class : "unknown model");
	}
	dumpit_progress_row("Source reconstruction", "RUN", "Mapping names, fusions, and inverse layouts");
	if (build_outputs(&builder) || !builder.count) {
		fprintf(stderr, "Unsupported or incomplete runtime tensor layout\n");
		goto out;
	}
	{
		char outputs[32], humming[32], scales[32], direct[32];
		size_t humming_count = 0, scale_count = 0, direct_count = 0;
		for (size_t i = 0; i < builder.count; ++i) {
			if (builder.items[i].inverse == INVERSE_HUMMING_W4A16_WEIGHT) ++humming_count;
			if (builder.items[i].inverse == INVERSE_HUMMING_SCALE ||
			    builder.items[i].inverse == INVERSE_CUTLASS_SCALE) ++scale_count;
			if (builder.items[i].inverse == INVERSE_NONE) ++direct_count;
		}
		dumpit_format_count(builder.count, outputs, sizeof(outputs));
		dumpit_format_count(humming_count, humming, sizeof(humming));
		dumpit_format_count(scale_count, scales, sizeof(scales));
		dumpit_format_count(direct_count, direct, sizeof(direct));
		dumpit_progress_row("Source reconstruction", "OK", "%s output tensors", outputs);
		dumpit_progress_row("Layout inversion", "INFO",
			"%s Humming weights | %s scale tensors | %s direct tensors",
			humming, scales, direct);
	}
	dumpit_progress_row("Output file", "INFO", "%s", output_path);
	fd = open(output_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
	if (fd < 0) {
		perror(output_path);
		goto out;
	}
	if (write_header(fd, &builder, &data_offset)) {
		fprintf(stderr, "Cannot write SafeTensors header\n");
		goto out;
	}
	{
		char header_bytes[32];
		dumpit_format_count(data_offset, header_bytes, sizeof(header_bytes));
		dumpit_progress_row("SafeTensors header", "OK", "%s bytes including metadata and tensor directory",
			header_bytes);
	}
	buffer = malloc(COPY_CHUNK);
	if (!buffer)
		goto out;
	for (size_t i = 0; i < builder.count; ++i) {
		const struct output_tensor *item = &builder.items[i];
		int result = item->inverse == INVERSE_NONE ?
			copy_direct(fd, &builder, item, buffer) :
			write_transformed(fd, &builder, item, buffer);
		if (result) {
			fprintf(stderr, "Cannot extract tensor %s\n", item->name);
			goto out;
		}
		written += item->bytes;
		if ((i + 1) % 128 == 0 || i + 1 == builder.count) {
			char done[32], total[32], bytes[32];
			dumpit_format_count(i + 1, done, sizeof(done));
			dumpit_format_count(builder.count, total, sizeof(total));
			dumpit_format_bytes(written, bytes, sizeof(bytes));
			dumpit_progress_row("Write tensor payloads", "RUN", "%s / %s tensors | %s | %.2fs",
				done, total, bytes, dumpit_progress_now() - started);
		}
	}
	if (fsync(fd)) {
		perror("fsync SafeTensors");
		goto out;
	}
	{
		char tensors[32], payload[32], file_bytes[32], digest[65];
		dumpit_format_count(builder.count, tensors, sizeof(tensors));
		dumpit_format_bytes(written, payload, sizeof(payload));
		dumpit_format_bytes(data_offset + written, file_bytes, sizeof(file_bytes));
		dumpit_progress_row("Write tensor payloads", "OK", "%s tensors | %s payload | %s file",
			tensors, payload, file_bytes);
		dumpit_progress_row("SHA-256", "RUN", "Streaming %s output file for full-file digest", file_bytes);
		if (dumpit_sha256_file(output_path, digest)) {
			fprintf(stderr, "Cannot hash %s\n", output_path);
			goto out;
		}
		dumpit_progress_row("SHA-256", "OK", "%s", digest);
		dumpit_progress_row("Extraction complete", "OK", "%s | %.2fs",
			output_path, dumpit_progress_now() - started);
	}
	fprintf(stderr, "EXTRACT OK: %s\n", output_path);
	if (reconstruct_load_evidence(manifest_path, output_path)) {
		fprintf(stderr, "Original shard reconstruction failed\n");
		goto out;
	}
	ret = 0;
out:
	if (fd >= 0)
		close(fd);
	if (ret && fd >= 0)
		unlink(output_path);
	free(buffer);
	for (size_t i = 0; i < builder.count; ++i)
		free(builder.items[i].name);
	free(builder.items);
	dumpit_gpu_runtime_free(&manifest);
	return ret;
}
