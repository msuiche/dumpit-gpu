obj-m := dumpit-gpu.o
dumpit-gpu-y := dumpit_gpu.o

ccflags-y += -I$(src)/include
ccflags-y += -I$(NVIDIA_SRC)/kernel-open/nvidia-uvm
ccflags-y += -I$(NVIDIA_SRC)/kernel-open/common/inc
ccflags-y += -I$(NVIDIA_SRC)/kernel-open
ccflags-y += -I$(NVIDIA_SRC)/src/common/inc
ccflags-y += -I$(NVIDIA_SRC)/src/common/sdk/nvidia/inc
ccflags-y += -I$(NVIDIA_SRC)/src/nvidia/generated
ccflags-y += -DNVIDIA_UVM_ENABLED -DNVIDIA_UNDEF_LEGACY_BIT_MACROS
ccflags-y += -DNV_UVM_ENABLE -DNV_KERNEL_INTERFACE_LAYER -DNVRM
ccflags-y += -DLinux -D__linux__ -UDEBUG -U_DEBUG -DNDEBUG
ccflags-y += -ffreestanding -fno-strict-aliasing
ccflags-y += -DNV_VERSION_STRING=\"$(NVIDIA_VERSION)\"
ccflags-y += -DDUMPIT_EXPECTED_SRCVERSION=\"$(NVIDIA_UVM_SRCVERSION)\"
ccflags-y += -Wall -Wno-unused-function
