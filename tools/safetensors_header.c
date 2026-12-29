/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#include "safetensors_header.h"

#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

struct parser {
	const unsigned char *data;
	size_t size;
	size_t at;
};

static void whitespace(struct parser *p)
{
	while (p->at < p->size && (p->data[p->at] == ' ' || p->data[p->at] == '\n' ||
	       p->data[p->at] == '\r' || p->data[p->at] == '\t')) ++p->at;
}

static int literal(struct parser *p, char c)
{
	whitespace(p);
	if (p->at >= p->size || p->data[p->at] != (unsigned char)c) return -1;
	++p->at;
	return 0;
}

static int string(struct parser *p, char **output)
{
	size_t start, capacity;
	char *text;
	whitespace(p);
	if (p->at >= p->size || p->data[p->at++] != '"') return -1;
	start = p->at;
	capacity = p->size - p->at + 1;
	text = malloc(capacity);
	if (!text) return -1;
	size_t used = 0;
	while (p->at < p->size) {
		unsigned char c = p->data[p->at++];
		if (c == '"') {
			text[used] = '\0';
			*output = text;
			return 0;
		}
		if (c < 0x20) break;
		if (c == '\\') {
			if (p->at >= p->size) break;
			c = p->data[p->at++];
			switch (c) {
			case '"': case '\\': case '/': break;
			case 'b': c = '\b'; break;
			case 'f': c = '\f'; break;
			case 'n': c = '\n'; break;
			case 'r': c = '\r'; break;
			case 't': c = '\t'; break;
			default:
				/* Tensor names and dtypes in the supported evidence are ASCII. */
				free(text);
				(void)start;
				return -1;
			}
		}
		text[used++] = (char)c;
	}
	free(text);
	return -1;
}

static int skip_string(struct parser *p)
{
	whitespace(p);
	if (p->at >= p->size || p->data[p->at++] != '"') return -1;
	while (p->at < p->size) {
		unsigned char c = p->data[p->at++];
		if (c == '"') return 0;
		if (c < 0x20) return -1;
		if (c != '\\') continue;
		if (p->at >= p->size) return -1;
		c = p->data[p->at++];
		if (c == 'u') {
			for (unsigned i = 0; i < 4; ++i) {
				if (p->at >= p->size) return -1;
				unsigned char h = p->data[p->at++];
				if (!((h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') ||
				      (h >= 'A' && h <= 'F'))) return -1;
			}
		} else if (!strchr("\"\\/bfnrt", c)) return -1;
	}
	return -1;
}

static int number(struct parser *p, uint64_t *value)
{
	uint64_t n = 0;
	size_t digits = 0;
	whitespace(p);
	while (p->at < p->size && p->data[p->at] >= '0' && p->data[p->at] <= '9') {
		unsigned digit = p->data[p->at++] - '0';
		if (n > (UINT64_MAX - digit) / 10) return -1;
		n = n * 10 + digit;
		++digits;
	}
	if (!digits) return -1;
	*value = n;
	return 0;
}

static int skip_value(struct parser *p, unsigned depth);

static int skip_array(struct parser *p, unsigned depth)
{
	if (literal(p, '[')) return -1;
	whitespace(p);
	if (p->at < p->size && p->data[p->at] == ']') { ++p->at; return 0; }
	for (;;) {
		if (skip_value(p, depth + 1)) return -1;
		whitespace(p);
		if (p->at < p->size && p->data[p->at] == ']') { ++p->at; return 0; }
		if (literal(p, ',')) return -1;
	}
}

static int skip_object(struct parser *p, unsigned depth)
{
	if (literal(p, '{')) return -1;
	whitespace(p);
	if (p->at < p->size && p->data[p->at] == '}') { ++p->at; return 0; }
	for (;;) {
		if (skip_string(p) || literal(p, ':') || skip_value(p, depth + 1)) return -1;
		whitespace(p);
		if (p->at < p->size && p->data[p->at] == '}') { ++p->at; return 0; }
		if (literal(p, ',')) return -1;
	}
}

static int skip_value(struct parser *p, unsigned depth)
{
	uint64_t ignored;
	if (depth > 64) return -1;
	whitespace(p);
	if (p->at >= p->size) return -1;
	if (p->data[p->at] == '{') return skip_object(p, depth);
	if (p->data[p->at] == '[') return skip_array(p, depth);
	if (p->data[p->at] == '"') return skip_string(p);
	if (p->data[p->at] == '-' || (p->data[p->at] >= '0' && p->data[p->at] <= '9')) {
		if (p->data[p->at] == '-') ++p->at;
		if (number(p, &ignored)) return -1;
		if (p->at < p->size && p->data[p->at] == '.') {
			++p->at;
			if (number(p, &ignored)) return -1;
		}
		if (p->at < p->size && (p->data[p->at] == 'e' || p->data[p->at] == 'E')) {
			++p->at;
			if (p->at < p->size && (p->data[p->at] == '+' || p->data[p->at] == '-')) ++p->at;
			if (number(p, &ignored)) return -1;
		}
		return 0;
	}
	if (p->size - p->at >= 4 && !memcmp(p->data + p->at, "null", 4)) p->at += 4;
	else if (p->size - p->at >= 4 && !memcmp(p->data + p->at, "true", 4)) p->at += 4;
	else if (p->size - p->at >= 5 && !memcmp(p->data + p->at, "false", 5)) p->at += 5;
	else return -1;
	return 0;
}

static int offsets(struct parser *p, struct dumpit_st_tensor *tensor)
{
	if (literal(p, '[') || number(p, &tensor->first) || literal(p, ',') ||
	    number(p, &tensor->last) || literal(p, ']') || tensor->last < tensor->first)
		return -1;
	return 0;
}

static int tensor_object(struct parser *p, struct dumpit_st_tensor *tensor)
{
	int have_dtype = 0, have_offsets = 0;
	if (literal(p, '{')) return -1;
	for (;;) {
		char *key = NULL;
		if (string(p, &key) || literal(p, ':')) { free(key); return -1; }
		if (!strcmp(key, "dtype")) {
			char *dtype = NULL;
			if (string(p, &dtype)) { free(key); return -1; }
			if (strlen(dtype) >= sizeof(tensor->dtype)) {
				free(dtype); free(key); return -1;
			}
			strcpy(tensor->dtype, dtype);
			free(dtype);
			have_dtype = 1;
		} else if (!strcmp(key, "data_offsets")) {
			if (offsets(p, tensor)) { free(key); return -1; }
			have_offsets = 1;
		} else if (skip_value(p, 0)) {
			free(key); return -1;
		}
		free(key);
		whitespace(p);
		if (p->at < p->size && p->data[p->at] == '}') {
			++p->at;
			return have_dtype && have_offsets ? 0 : -1;
		}
		if (literal(p, ',')) return -1;
	}
}

static int append_tensor(struct dumpit_st_header *header, struct dumpit_st_tensor *tensor)
{
	struct dumpit_st_tensor *items = realloc(header->tensors,
		(header->count + 1) * sizeof(*items));
	if (!items) return -1;
	header->tensors = items;
	header->tensors[header->count++] = *tensor;
	return 0;
}

int dumpit_st_header_parse(unsigned char *raw, uint64_t raw_size,
			   struct dumpit_st_header *header)
{
	struct parser p = {0};
	uint64_t json_size;
	if (!raw || !header || raw_size < 10 || raw_size - 8 > SIZE_MAX) return -1;
	memset(header, 0, sizeof(*header));
	memcpy(&json_size, raw, sizeof(json_size));
	if (json_size != raw_size - 8 || json_size > SIZE_MAX) return -1;
	header->raw = raw;
	header->raw_size = raw_size;
	header->json_size = json_size;
	p.data = raw + 8;
	p.size = (size_t)json_size;
	if (literal(&p, '{')) goto error;
	whitespace(&p);
	if (p.at < p.size && p.data[p.at] == '}') { ++p.at; goto error; }
	for (;;) {
		char *name = NULL;
		struct dumpit_st_tensor tensor = {0};
		if (string(&p, &name) || literal(&p, ':')) { free(name); goto error; }
		if (!strcmp(name, "__metadata__")) {
			free(name);
			if (skip_value(&p, 0)) goto error;
		} else {
			tensor.name = name;
			if (tensor_object(&p, &tensor) || append_tensor(header, &tensor)) {
				free(name); goto error;
			}
		}
		whitespace(&p);
		if (p.at < p.size && p.data[p.at] == '}') { ++p.at; break; }
		if (literal(&p, ',')) goto error;
	}
	whitespace(&p);
	if (p.at != p.size || !header->count) goto error;
	return 0;
error:
	dumpit_st_header_free(header);
	return -1;
}

void dumpit_st_header_free(struct dumpit_st_header *header)
{
	if (!header) return;
	for (size_t i = 0; i < header->count; ++i) free(header->tensors[i].name);
	free(header->tensors);
	free(header->raw);
	memset(header, 0, sizeof(*header));
}

const struct dumpit_st_tensor *dumpit_st_tensor_find(
	const struct dumpit_st_header *header, const char *name)
{
	for (size_t i = 0; i < header->count; ++i)
		if (!strcmp(header->tensors[i].name, name)) return &header->tensors[i];
	return NULL;
}

int dumpit_st_header_read(const char *path, struct dumpit_st_header *header)
{
	int fd = open(path, O_RDONLY | O_CLOEXEC);
	unsigned char prefix[8];
	uint64_t size;
	unsigned char *raw = NULL;
	if (fd < 0 || read(fd, prefix, 8) != 8) goto error;
	memcpy(&size, prefix, 8);
	if (size > SIZE_MAX - 8) goto error;
	raw = malloc((size_t)size + 8);
	if (!raw) goto error;
	memcpy(raw, prefix, 8);
	size_t done = 0;
	while (done < size) {
		ssize_t got = read(fd, raw + 8 + done, (size_t)size - done);
		if (got <= 0) goto error;
		done += (size_t)got;
	}
	close(fd);
	return dumpit_st_header_parse(raw, size + 8, header);
error:
	if (fd >= 0) close(fd);
	free(raw);
	return -1;
}
