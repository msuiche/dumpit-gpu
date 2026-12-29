#include "safetensors_header.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void parse_case(const char *json, int expected)
{
	size_t size = strlen(json);
	unsigned char *raw = malloc(size + 8);
	struct dumpit_st_header header;
	assert(raw);
	memcpy(raw, &size, 8);
	memcpy(raw + 8, json, size);
	assert((dumpit_st_header_parse(raw, size + 8, &header) == 0) == expected);
	if (expected) dumpit_st_header_free(&header);
}

int main(void)
{
	const char *json =
		"{\"__metadata__\":{\"format\":\"pt\"},"
		"\"scale\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[0,4]},"
		"\"weight\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[4,6]}}";
	size_t size = strlen(json);
	unsigned char *raw = malloc(size + 8);
	struct dumpit_st_header header;
	assert(raw);
	memcpy(raw, &size, 8);
	memcpy(raw + 8, json, size);
	assert(dumpit_st_header_parse(raw, size + 8, &header) == 0);
	assert(header.count == 2);
	assert(header.raw_size == size + 8);
	assert(!memcmp(header.raw + 8, json, size));
	const struct dumpit_st_tensor *scale = dumpit_st_tensor_find(&header, "scale");
	const struct dumpit_st_tensor *weight = dumpit_st_tensor_find(&header, "weight");
	assert(scale && weight);
	assert(!strcmp(scale->dtype, "F32"));
	assert(scale->first == 0 && scale->last == 4);
	assert(weight->first == 4 && weight->last == 6);
	assert(!dumpit_st_tensor_find(&header, "missing"));
	dumpit_st_header_free(&header);
	parse_case("{\"x\":{\"dtype\":\"F32\",\"shape\":[]}}", 0);
	parse_case("[]", 0);
	parse_case("{\"x\":{\"dtype\":\"F32\",\"data_offsets\":[2,1]}}", 0);
	parse_case("{\"__metadata__\":{\"note\":\"\\u006f\\u006b\"},"
		   "\"x\":{\"dtype\":\"U8\",\"data_offsets\":[0,1]}}", 1);
	puts("SafeTensors header tests passed");
	return 0;
}
