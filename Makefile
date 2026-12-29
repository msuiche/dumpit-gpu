KDIR ?= /lib/modules/$(shell uname -r)/build
NVIDIA_SRC ?= /usr/src/nvidia-open
NVIDIA_VERSION ?= $(shell sed -n 's/^NVIDIA_VERSION = //p' $(NVIDIA_SRC)/version.mk)
NVIDIA_UVM_SRCVERSION ?= $(shell modinfo -F srcversion nvidia_uvm 2>/dev/null)
CC ?= cc
CLI_SOURCES := tools/dumpit-gpu.c tools/forensics.c tools/runtime_map.c tools/q8.c tools/format.c tools/engine_info.c tools/output.c tools/metadata.c tools/nvml_info.c tools/banner.c tools/hostram_metadata.c tools/hostram_scan.c tools/safetensors.c tools/weight_layout.c tools/progress.c tools/sha256.c tools/load_capture.c tools/original_shards.c tools/safetensors_header.c
CLI_HEADERS := include/dumpit_gpu_uapi.h tools/forensics.h tools/runtime_map.h tools/q8.h tools/format.h tools/engine_info.h tools/output.h tools/metadata.h tools/nvml_info.h tools/banner.h tools/hostram_metadata.h tools/hostram_scan.h tools/safetensors.h tools/weight_layout.h tools/progress.h tools/sha256.h tools/load_capture.h tools/safetensors_header.h

.PHONY: all module tools nvidia-conftest clean test

all: module tools

nvidia-conftest:
	@test -s $(NVIDIA_SRC)/kernel-open/conftest/functions.h || \
	$(MAKE) -C $(KDIR) M=$(abspath $(NVIDIA_SRC)/kernel-open) \
		NV_KERNEL_SOURCES=$(abspath $(KDIR)) NV_KERNEL_OUTPUT=$(abspath $(KDIR)) \
		NV_KERNEL_MODULES="nvidia nvidia-uvm" NV_SPECTRE_V2=0 \
		nvidia-uvm/uvm_rubin.o

module: nvidia-conftest
	@test -n "$(NVIDIA_VERSION)" || { echo "NVIDIA_VERSION is empty; check NVIDIA_SRC" >&2; exit 1; }
	@test -n "$(NVIDIA_UVM_SRCVERSION)" || { echo "Set NVIDIA_UVM_SRCVERSION from modinfo -F srcversion nvidia_uvm" >&2; exit 1; }
	$(MAKE) -C $(KDIR) M=$(CURDIR) NVIDIA_SRC=$(NVIDIA_SRC) \
		NVIDIA_VERSION=$(NVIDIA_VERSION) \
		NVIDIA_UVM_SRCVERSION=$(NVIDIA_UVM_SRCVERSION) modules

tools: dumpit-gpu

dumpit-gpu: $(CLI_SOURCES) $(CLI_HEADERS)
	$(CC) -O2 -Wall -Wextra -Werror -std=c11 -D_FILE_OFFSET_BITS=64 \
		-Iinclude -o $@ $(CLI_SOURCES) -lzstd -lnvidia-ml -lm

test-translate: tools/test_translate.c include/dumpit_gpu_uapi.h
	$(CC) -O2 -Wall -Wextra -Werror -std=c11 -D_FILE_OFFSET_BITS=64 \
		-Iinclude -o /tmp/dumpit-gpu-test-translate tools/test_translate.c

test: tools/q8.c tools/q8.h tests/test_q8.c tools/format.c tools/format.h tests/test_format.c tools/engine_info.c tools/engine_info.h tests/test_engine_info.c tools/weight_layout.c tools/weight_layout.h tests/test_weight_layout.c tools/sha256.c tools/sha256.h tests/test_sha256.c tools/safetensors_header.c tools/safetensors_header.h tests/test_safetensors_header.c
	$(CC) -O2 -Wall -Wextra -Werror -std=c11 -Iinclude -Itools \
		tools/q8.c tests/test_q8.c -lm -o /tmp/dumpit-gpu-test-q8
	/tmp/dumpit-gpu-test-q8
	$(CC) -O2 -Wall -Wextra -Werror -std=c11 -Iinclude -Itools \
		tools/format.c tests/test_format.c -o /tmp/dumpit-gpu-test-format
	/tmp/dumpit-gpu-test-format
	$(CC) -O2 -Wall -Wextra -Werror -std=c11 -Iinclude -Itools \
		tools/engine_info.c tests/test_engine_info.c -o /tmp/dumpit-gpu-test-engine-info
	/tmp/dumpit-gpu-test-engine-info
	$(CC) -O2 -Wall -Wextra -Werror -std=c11 -Iinclude -Itools \
		tools/weight_layout.c tests/test_weight_layout.c -o /tmp/dumpit-gpu-test-weight-layout
	/tmp/dumpit-gpu-test-weight-layout
	$(CC) -O2 -Wall -Wextra -Werror -std=c11 -Iinclude -Itools \
		tools/sha256.c tests/test_sha256.c -o /tmp/dumpit-gpu-test-sha256
	/tmp/dumpit-gpu-test-sha256
	$(CC) -O2 -Wall -Wextra -Werror -std=c11 -Iinclude -Itools \
		tools/safetensors_header.c tests/test_safetensors_header.c -o /tmp/dumpit-gpu-test-safetensors-header
	/tmp/dumpit-gpu-test-safetensors-header

clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR) clean
	$(RM) dumpit-gpu dumpit-gpu-hostram
