// SPDX-License-Identifier: (MIT OR GPL-2.0-only)
/*
 * Module Name: dumpit-gpu kernel module
 * Abstract: NVIDIA UVM copy-engine access for physical VRAM acquisition.
 * Author: Matt Suiche (@msuiche), 2026-12-27
 */
/*
 * dumpit-gpu: proof-of-concept physical NVIDIA VRAM acquisition through UVM's
 * privileged copy-engine channels.
 *
 * This intentionally targets one NVIDIA UVM build. The private UVM ABI is
 * resolved with kprobes and pinned before use; NVIDIA_UVM_SRCVERSION must match
 * the loaded nvidia_uvm module and NVIDIA_SRC must contain its matching source.
 */
#include <linux/capability.h>
#include <linux/cdev.h>
#include <linux/device.h>
#include <linux/err.h>
#include <linux/file.h>
#include <linux/fs.h>
#include <linux/highmem.h>
#include <linux/kprobes.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/pid.h>
#include <linux/sched/mm.h>
#include <linux/slab.h>
#include <linux/uaccess.h>

#include "dumpit_gpu_uapi.h"
#include "uvm_gpu.h"
#include "uvm_hal.h"
#include "uvm_map_external.h"
#include "uvm_push.h"
#include "uvm_va_space_mm.h"

#define DUMPIT_GPU_CHUNK_SIZE (128ULL * 1024)
#define DUMPIT_GPU_PAGE_SIZE 4096ULL

static char *expected_srcversion = DUMPIT_EXPECTED_SRCVERSION;
module_param(expected_srcversion, charp, 0444);
MODULE_PARM_DESC(expected_srcversion, "Required nvidia_uvm srcversion");

struct dumpit_uvm_api {
	NV_STATUS (*retain)(const NvProcessorUuid *uuid,
			    const uvm_rm_user_object_t *user_rm_device,
			    const uvm_test_parent_gpu_inject_error_t *error,
			    bool enable_devmem, uvm_gpu_t **gpu_out);
	void (*release)(uvm_gpu_t *gpu);
	NV_STATUS (*push_begin)(uvm_channel_manager_t *manager,
				uvm_channel_type_t type, uvm_gpu_t *dst_gpu,
				uvm_tracker_t *tracker, uvm_push_t *push,
				const char *filename, const char *function,
				int line, const char *format, ...);
	NV_STATUS (*push_end_wait)(uvm_push_t *push);
	NV_STATUS (*dma_alloc)(NvU64 size, uvm_gpu_t *gpu, gfp_t flags,
			       void **cpu_addr, NvU64 *dma_addr);
	void (*dma_free)(NvU64 size, uvm_parent_gpu_t *gpu, void *cpu_addr,
			 NvU64 dma_addr);
	bool (*channel_is_privileged)(uvm_channel_t *channel);
	bool (*needs_static_vidmem)(uvm_parent_gpu_t *gpu);
	bool (*needs_dynamic_vidmem)(uvm_parent_gpu_t *gpu);
	bool (*needs_dynamic_sysmem)(uvm_parent_gpu_t *gpu);
	void *(*fd_get_type)(struct file *filp, uvm_fd_type_t type);
	uvm_va_range_t *(*va_range_find)(uvm_va_space_t *va_space, NvU64 addr);
	uvm_range_tree_node_t *(*range_tree_find)(uvm_range_tree_t *tree,
						 NvU64 addr);
	NV_STATUS (*tracker_wait)(uvm_tracker_t *tracker);
	struct module *(*module_address)(unsigned long address);
};

static struct dumpit_uvm_api uvm;
static struct module *uvm_owner;
static dev_t dumpit_devt;
static struct cdev dumpit_cdev;
static struct class *dumpit_class;

struct dumpit_gpu_file {
	struct mutex lock;
	uvm_gpu_t *gpu;
	void *bounce;
	NvU64 bounce_dma;
};

static int nv_error(NV_STATUS status)
{
	switch (status) {
	case NV_OK:
		return 0;
	case NV_ERR_NO_MEMORY:
		return -ENOMEM;
	case NV_ERR_INVALID_ARGUMENT:
		return -EINVAL;
	case NV_ERR_INVALID_ADDRESS:
		return -EFAULT;
	case NV_ERR_GPU_UUID_NOT_FOUND:
		return -ENODEV;
	case NV_ERR_NOT_SUPPORTED:
		return -EOPNOTSUPP;
	case NV_ERR_BUSY_RETRY:
	case NV_ERR_STATE_IN_USE:
		return -EBUSY;
	case NV_ERR_INSUFFICIENT_PERMISSIONS:
		return -EPERM;
	default:
		return -EIO;
	}
}

static unsigned long resolve_text(const char *name)
{
	struct kprobe probe = { .symbol_name = name };
	unsigned long address;
	int ret;

	ret = register_kprobe(&probe);
	if (ret)
		return 0;
	address = (unsigned long)probe.addr;
	unregister_kprobe(&probe);
	return address;
}

static int resolve_uvm_symbol(void **target, const char *name)
{
	unsigned long address = resolve_text(name);
	struct module *owner;

	if (!address) {
		pr_err("dumpit-gpu: cannot resolve %s\n", name);
		return -ENOENT;
	}

	rcu_read_lock();
	owner = uvm.module_address(address);
	if (!owner) {
		rcu_read_unlock();
		pr_err("dumpit-gpu: %s is not owned by a module\n", name);
		return -EINVAL;
	}
	if (uvm_owner && owner != uvm_owner) {
		rcu_read_unlock();
		pr_err("dumpit-gpu: %s resolved outside nvidia_uvm\n", name);
		return -EINVAL;
	}
	if (!uvm_owner) {
		if (!try_module_get(owner)) {
			rcu_read_unlock();
			return -EBUSY;
		}
		uvm_owner = owner;
	}
	rcu_read_unlock();
	*target = (void *)address;
	return 0;
}

static int resolve_uvm_api(void)
{
	int ret;

	uvm.module_address = (void *)resolve_text("__module_address");
	if (!uvm.module_address) {
		pr_err("dumpit-gpu: cannot resolve __module_address\n");
		return -ENOENT;
	}
#define RESOLVE_UVM(field, symbol) do { \
	ret = resolve_uvm_symbol((void **)&uvm.field, symbol); \
	if (ret) \
		goto err; \
} while (0)
	RESOLVE_UVM(retain, "uvm_gpu_retain_by_uuid");
	RESOLVE_UVM(release, "uvm_gpu_release");
	RESOLVE_UVM(push_begin, "__uvm_push_begin_acquire_with_info");
	RESOLVE_UVM(push_end_wait, "uvm_push_end_and_wait");
	RESOLVE_UVM(dma_alloc, "uvm_gpu_dma_alloc");
	RESOLVE_UVM(dma_free, "uvm_parent_gpu_dma_free");
	RESOLVE_UVM(channel_is_privileged, "uvm_channel_is_privileged");
	RESOLVE_UVM(needs_static_vidmem,
		    "uvm_mmu_parent_gpu_needs_static_vidmem_mapping");
	RESOLVE_UVM(needs_dynamic_vidmem,
		    "uvm_mmu_parent_gpu_needs_dynamic_vidmem_mapping");
	RESOLVE_UVM(needs_dynamic_sysmem,
		    "uvm_mmu_parent_gpu_needs_dynamic_sysmem_mapping");
	RESOLVE_UVM(fd_get_type, "uvm_fd_get_type");
	RESOLVE_UVM(va_range_find, "uvm_va_range_find");
	RESOLVE_UVM(range_tree_find, "uvm_range_tree_find");
	RESOLVE_UVM(tracker_wait, "uvm_tracker_wait");
#undef RESOLVE_UVM

#ifdef CONFIG_MODULE_SRCVERSION_ALL
	if (!expected_srcversion || !*expected_srcversion ||
	    !uvm_owner->srcversion ||
	    strcmp(expected_srcversion, uvm_owner->srcversion)) {
		pr_err("dumpit-gpu: nvidia_uvm srcversion mismatch (loaded %s, expected %s)\n",
		       uvm_owner->srcversion ?: "<unknown>",
		       expected_srcversion ?: "<unset>");
		ret = -EINVAL;
		goto err;
	}
#else
	if (!expected_srcversion || !*expected_srcversion) {
		ret = -EINVAL;
		goto err;
	}
#endif
	return 0;
err:
	if (uvm_owner) {
		module_put(uvm_owner);
		uvm_owner = NULL;
	}
	return ret;
}

static u64 dumpit_gpu_readable_size(const struct dumpit_gpu_file *state)
{
	u64 size = state->gpu->mem_info.size;

	if ((uvm.needs_static_vidmem(state->gpu->parent) ||
	     uvm.needs_dynamic_vidmem(state->gpu->parent)) &&
	    state->gpu->mem_info.max_allocatable_address != U64_MAX)
		size = min_t(u64, size,
			     state->gpu->mem_info.max_allocatable_address + 1);
	return size;
}

static void file_release_gpu(struct dumpit_gpu_file *state)
{
	if (state->bounce) {
		uvm.dma_free(DUMPIT_GPU_CHUNK_SIZE, state->gpu->parent,
			     state->bounce, state->bounce_dma);
		state->bounce = NULL;
	}
	if (state->gpu) {
		uvm.release(state->gpu);
		state->gpu = NULL;
	}
}

static int dumpit_gpu_open(struct inode *inode, struct file *file)
{
	struct dumpit_gpu_file *state;

	if (!capable(CAP_SYS_RAWIO))
		return -EPERM;
	state = kzalloc(sizeof(*state), GFP_KERNEL);
	if (!state)
		return -ENOMEM;
	mutex_init(&state->lock);
	file->private_data = state;
	return 0;
}

static int dumpit_gpu_release(struct inode *inode, struct file *file)
{
	struct dumpit_gpu_file *state = file->private_data;

	mutex_lock(&state->lock);
	file_release_gpu(state);
	mutex_unlock(&state->lock);
	kfree(state);
	return 0;
}

static long dumpit_gpu_select(struct dumpit_gpu_file *state,
			      void __user *arg)
{
	struct dumpit_gpu_select info;
	uvm_rm_user_object_t user_object = {0};
	uvm_test_parent_gpu_inject_error_t inject_error = {0};
	NvProcessorUuid uuid;
	NV_STATUS status;
	int ret = 0;

	if (copy_from_user(&info, arg, sizeof(info)))
		return -EFAULT;
	if (info.reserved)
		return -EINVAL;
	if (state->gpu)
		return -EBUSY;

	BUILD_BUG_ON(sizeof(uuid.uuid) != sizeof(info.uuid));
	memcpy(uuid.uuid, info.uuid, sizeof(info.uuid));
	status = uvm.retain(&uuid, &user_object, &inject_error, false,
			    &state->gpu);
	if (status != NV_OK)
		return nv_error(status);

	status = uvm.dma_alloc(DUMPIT_GPU_CHUNK_SIZE, state->gpu, GFP_KERNEL,
			       &state->bounce, &state->bounce_dma);
	if (status != NV_OK) {
		ret = nv_error(status);
		file_release_gpu(state);
		return ret;
	}

	info.vram_size = state->gpu->mem_info.size;
	info.readable_size = dumpit_gpu_readable_size(state);
	info.max_allocatable_address = state->gpu->mem_info.max_allocatable_address;
	info.io_chunk_size = DUMPIT_GPU_CHUNK_SIZE;
	info.reserved = 0;
	if (!info.readable_size) {
		file_release_gpu(state);
		return -EOPNOTSUPP;
	}
	if (copy_to_user(arg, &info, sizeof(info))) {
		file_release_gpu(state);
		return -EFAULT;
	}
	return 0;
}

static long dumpit_gpu_translate(struct dumpit_gpu_file *state,
				 void __user *arg);

static long dumpit_gpu_ioctl(struct file *file, unsigned int cmd,
			     unsigned long arg)
{
	struct dumpit_gpu_file *state = file->private_data;
	long ret;

	if (cmd != DUMPIT_GPU_IOC_SELECT && cmd != DUMPIT_GPU_IOC_TRANSLATE)
		return -ENOTTY;
	if (mutex_lock_interruptible(&state->lock))
		return -ERESTARTSYS;
	if (cmd == DUMPIT_GPU_IOC_SELECT)
		ret = dumpit_gpu_select(state, (void __user *)arg);
	else
		ret = dumpit_gpu_translate(state, (void __user *)arg);
	mutex_unlock(&state->lock);
	return ret;
}

static uvm_gpu_address_t dumpit_gpu_address_copy(
	uvm_gpu_t *gpu, uvm_gpu_phys_address_t physical)
{
	if (physical.aperture == UVM_APERTURE_VID) {
		if (uvm.needs_static_vidmem(gpu->parent) ||
		    uvm.needs_dynamic_vidmem(gpu->parent))
			return uvm_gpu_address_virtual(
				gpu->parent->flat_vidmem_va_base + physical.address);
	} else if (uvm.needs_dynamic_sysmem(gpu->parent)) {
		return uvm_parent_gpu_address_virtual_from_sysmem_phys(
			gpu->parent, physical.address);
	}
	return uvm_gpu_address_from_phys(physical);
}

static int copy_physical_chunk(struct dumpit_gpu_file *state,
			       uvm_gpu_phys_address_t physical, size_t length)
{
	uvm_gpu_address_t source;
	uvm_gpu_address_t destination;
	uvm_push_t push;
	uvm_push_info_t *push_info;
	NV_STATUS status;

	if (!length || length > DUMPIT_GPU_CHUNK_SIZE)
		return -EINVAL;
	source = dumpit_gpu_address_copy(state->gpu, physical);
	destination = dumpit_gpu_address_copy(
		state->gpu,
		uvm_gpu_phys_address(UVM_APERTURE_SYS, state->bounce_dma));

	status = uvm.push_begin(state->gpu->channel_manager,
				UVM_CHANNEL_TYPE_GPU_TO_CPU, NULL, NULL, &push,
				__FILE__, __func__, __LINE__,
				"dumpit-gpu physical VRAM acquisition");
	if (status != NV_OK)
		return nv_error(status);

	/* UVM retains these pointers for channel diagnostics after this module
	 * can be unloaded. The inline description is owned by UVM and is safe.
	 */
	push_info = uvm_push_info_from_push(&push);
	push_info->filename = NULL;
	push_info->function = NULL;

	if (!uvm.channel_is_privileged(push.channel) ||
	    uvm_channel_is_proxy(push.channel) ||
	    uvm_channel_is_wlc(push.channel) ||
	    uvm_channel_is_lcic(push.channel)) {
		uvm.push_end_wait(&push);
		return -EOPNOTSUPP;
	}

	state->gpu->parent->ce_hal->memcopy(&push, destination, source, length);
	status = uvm.push_end_wait(&push);
	return nv_error(status);
}

static ssize_t copy_vram_page_chunk(struct dumpit_gpu_file *state,
				    char __user *output, u64 offset,
				    size_t length)
{
	int ret = copy_physical_chunk(
		state, uvm_gpu_phys_address(UVM_APERTURE_VID, offset), length);

	if (ret)
		return ret;
	if (copy_to_user(output, state->bounce, length))
		return -EFAULT;
	return length;
}

static int find_process_va_space(u32 pid, uvm_va_space_t **space_out,
				 struct file **file_out)
{
	struct pid *pid_ref;
	struct task_struct *task;
	unsigned int fd = 0;
	struct file *file;
	int ret = -ESRCH;

	pid_ref = find_get_pid((pid_t)pid);
	if (!pid_ref)
		return -ESRCH;
	task = get_pid_task(pid_ref, PIDTYPE_PID);
	put_pid(pid_ref);
	if (!task)
		return -ESRCH;
	while ((file = fget_task_next(task, &fd)) != NULL) {
		uvm_va_space_t *space = uvm.fd_get_type(file, UVM_FD_VA_SPACE);

		if (space) {
			uvm_va_space_down_read(space);
			*space_out = space;
			*file_out = file;
			ret = 0;
			break;
		}
		fput(file);
		++fd;
	}
	put_task_struct(task);
	return ret;
}

struct dumpit_table_cache {
	uvm_page_directory_t *table;
	unsigned char *data;
};

static int read_table_entry(struct dumpit_gpu_file *state,
			    uvm_page_directory_t *table, u32 offset,
			    u32 size, struct dumpit_table_cache *cache,
			    void *output)
{
	uvm_mmu_page_table_alloc_t *allocation = &table->phys_alloc;
	int ret;

	if (allocation->size > DUMPIT_GPU_PAGE_SIZE ||
	    offset > allocation->size || size > allocation->size - offset)
		return -EINVAL;
	if (cache->table != table) {
		if (allocation->addr.aperture == UVM_APERTURE_SYS) {
			unsigned char *mapping;
			u64 page_offset = allocation->addr.address &
				(DUMPIT_GPU_PAGE_SIZE - 1);

			if (page_offset + allocation->size > DUMPIT_GPU_PAGE_SIZE)
				return -EINVAL;
			mapping = kmap_local_page(allocation->handle.page);
			memcpy(cache->data, mapping + page_offset, allocation->size);
			kunmap_local(mapping);
		} else if (allocation->addr.aperture == UVM_APERTURE_VID) {
			ret = copy_physical_chunk(state, allocation->addr,
						  allocation->size);
			if (ret)
				return ret;
			memcpy(cache->data, state->bounce, allocation->size);
		} else {
			return -EOPNOTSUPP;
		}
		cache->table = table;
	}
	memcpy(output, cache->data + offset, size);
	return 0;
}

static int append_extent(struct dumpit_gpu_translate *request,
			 struct dumpit_gpu_physical_extent *extents,
			 u64 gpu_va, u64 physical, u64 length)
{
	u32 count = request->extent_count;

	if (count) {
		struct dumpit_gpu_physical_extent *previous = &extents[count - 1];

		if (previous->gpu_va + previous->length == gpu_va &&
		    previous->physical_offset + previous->length == physical) {
			previous->length += length;
			return 0;
		}
	}
	if (count >= request->max_extents)
		return -E2BIG;
	extents[count].gpu_va = gpu_va;
	extents[count].physical_offset = physical;
	extents[count].length = length;
	request->extent_count = count + 1;
	return 0;
}

static int translate_map_range(struct dumpit_gpu_file *state,
			       uvm_ext_gpu_map_t *map, u64 *current_io, u64 end,
			       struct dumpit_gpu_translate *request,
			       struct dumpit_gpu_physical_extent *extents,
			       struct dumpit_table_cache *cache)
{
	u64 current_va = *current_io;
	u64 map_end = min(end, map->base.node.end + 1);
	u64 range_start = map->base.pt_range_vec.start;
	u32 page_size = map->base.pt_range_vec.page_size;
	size_t range_index;

	if (!is_power_of_2(page_size) ||
	    map->base.pt_range_vec.start != map->base.node.start)
		return -EOPNOTSUPP;
	if (request->page_size && request->page_size != page_size)
		return -EOPNOTSUPP;
	request->page_size = page_size;
	for (range_index = 0;
	     range_index < map->base.pt_range_vec.range_count && current_va < map_end;
	     ++range_index) {
		uvm_page_table_range_t *range =
			&map->base.pt_range_vec.ranges[range_index];
		u64 range_bytes = (u64)range->entry_count * page_size;
		u64 range_end = range_start + range_bytes;
		u32 entry_size = uvm_mmu_pte_size(
			map->base.pt_range_vec.tree, page_size);

		if (current_va < range_start || current_va >= range_end) {
			range_start = range_end;
			continue;
		}
		while (current_va < range_end && current_va < map_end) {
			u64 page_index = (current_va - range_start) / page_size;
			u64 page_offset = current_va & (page_size - 1);
			u64 length = min(map_end - current_va, page_size - page_offset);
			u64 entry_offset = (range->start_index + page_index) * entry_size;
			u64 pte_words[2], physical;
			u32 aperture;
			int ret;

			ret = read_table_entry(state, range->table, entry_offset,
					       entry_size, cache, pte_words);
			if (ret)
				return ret;
			if (!(pte_words[0] & 1))
				return -EADDRNOTAVAIL;
			aperture = (pte_words[0] >> 1) & 3;
			if (aperture != 0)
				return -EADDRNOTAVAIL;
			physical = (pte_words[0] & ((1ULL << 40) - 1)) &
				~(u64)(DUMPIT_GPU_PAGE_SIZE - 1);
			physical += page_offset;
			if (physical > dumpit_gpu_readable_size(state) ||
			    length > dumpit_gpu_readable_size(state) - physical)
				return -EADDRNOTAVAIL;
			ret = append_extent(request, extents, current_va, physical, length);
			if (ret)
				return ret;
			current_va += length;
		}
		range_start = range_end;
	}
	if (current_va != map_end)
		return -EADDRNOTAVAIL;
	*current_io = current_va;
	return 0;
}

static long dumpit_gpu_translate(struct dumpit_gpu_file *state,
				 void __user *arg)
{
	struct dumpit_gpu_translate request;
	struct dumpit_gpu_physical_extent *extents = NULL;
	struct dumpit_table_cache cache = {0};
	uvm_va_space_t *space = NULL;
	uvm_va_range_external_t *external;
	uvm_ext_gpu_range_tree_t *range_tree;
	uvm_ext_gpu_map_t *map;
	struct file *uvm_file = NULL;
	u64 current_va, end;
	int ret;

	if (!state->gpu)
		return -ENODEV;
	if (copy_from_user(&request, arg, sizeof(request)))
		return -EFAULT;
	if (!request.length || request.gpu_va + request.length < request.gpu_va ||
	    request.length > (1ULL << 30) || !request.extents ||
	    !request.max_extents || request.max_extents > 65536)
		return -EINVAL;

	ret = find_process_va_space(request.pid, &space, &uvm_file);
	if (ret)
		return ret;
	extents = kvcalloc(request.max_extents, sizeof(*extents), GFP_KERNEL);
	cache.data = kmalloc(DUMPIT_GPU_PAGE_SIZE, GFP_KERNEL);
	if (!extents || !cache.data) {
		ret = -ENOMEM;
		goto out;
	}
	end = request.gpu_va + request.length;
	current_va = request.gpu_va;
	while (current_va < end) {
		uvm_va_range_t *range = uvm.va_range_find(space, current_va);

		if (!range || range->type != UVM_VA_RANGE_TYPE_EXTERNAL) {
			ret = -EADDRNOTAVAIL;
			goto out;
		}
		external = uvm_va_range_to_external(range);
		range_tree = uvm_ext_gpu_range_tree(external, state->gpu);
		uvm_mutex_lock(&range_tree->lock);
		map = uvm_ext_gpu_map_container(
			uvm.range_tree_find(&range_tree->tree, current_va));
		if (!map || map->base.gpu != state->gpu || !map->mem_handle) {
			uvm_mutex_unlock(&range_tree->lock);
			ret = -EADDRNOTAVAIL;
			goto out;
		}
		ret = nv_error(uvm.tracker_wait(&map->tracker));
		if (!ret)
			ret = translate_map_range(state, map, &current_va, end,
						  &request, extents, &cache);
		uvm_mutex_unlock(&range_tree->lock);
		cache.table = NULL;
		if (ret)
			goto out;
	}
	if (copy_to_user((void __user *)(uintptr_t)request.extents, extents,
			 request.extent_count * sizeof(*extents)) ||
	    copy_to_user(arg, &request, sizeof(request))) {
		ret = -EFAULT;
		goto out;
	}
	ret = 0;
out:
	if (uvm_file) {
		uvm_va_space_up_read(space);
		fput(uvm_file);
	}
	kvfree(extents);
	kfree(cache.data);
	return ret;
}

static ssize_t dumpit_gpu_read(struct file *file, char __user *buffer,
			       size_t count, loff_t *position)
{
	struct dumpit_gpu_file *state = file->private_data;
	size_t done = 0;
	ssize_t ret = 0;

	if (mutex_lock_interruptible(&state->lock))
		return -ERESTARTSYS;
	if (!state->gpu) {
		ret = -ENODEV;
		goto out;
	}
	if (*position < 0 || (*position % DUMPIT_GPU_PAGE_SIZE) ||
	    (count % DUMPIT_GPU_PAGE_SIZE)) {
		ret = -EINVAL;
		goto out;
	}
	if ((u64)*position >= dumpit_gpu_readable_size(state) || !count)
		goto out;
	if (count > dumpit_gpu_readable_size(state) - (u64)*position)
		count = dumpit_gpu_readable_size(state) - (u64)*position;
	if (count > SSIZE_MAX)
		count = SSIZE_MAX;

	while (done < count) {
		size_t chunk = min_t(size_t, count - done,
				     DUMPIT_GPU_CHUNK_SIZE);

		ret = copy_vram_page_chunk(state, buffer + done,
					   (u64)*position + done, chunk);
		if (ret < 0)
			break;
		done += chunk;
	}
	if (done) {
		*position += done;
		ret = done;
	}
out:
	mutex_unlock(&state->lock);
	return ret;
}

static loff_t dumpit_gpu_llseek(struct file *file, loff_t offset, int whence)
{
	struct dumpit_gpu_file *state = file->private_data;
	loff_t ret;

	if (mutex_lock_interruptible(&state->lock))
		return -ERESTARTSYS;
	if (!state->gpu)
		ret = -ENODEV;
	else
		ret = fixed_size_llseek(file, offset, whence,
					dumpit_gpu_readable_size(state));
	mutex_unlock(&state->lock);
	return ret;
}

static const struct file_operations dumpit_gpu_fops = {
	.owner = THIS_MODULE,
	.open = dumpit_gpu_open,
	.release = dumpit_gpu_release,
	.unlocked_ioctl = dumpit_gpu_ioctl,
	.read = dumpit_gpu_read,
	.llseek = dumpit_gpu_llseek,
};

static char *dumpit_gpu_devnode(const struct device *dev, umode_t *mode)
{
	if (mode)
		*mode = 0600;
	return NULL;
}

static int __init dumpit_gpu_init(void)
{
	struct device *device;
	int ret;

	if (!IS_ENABLED(CONFIG_KPROBES))
		return -EOPNOTSUPP;
	request_module("nvidia-uvm");
	ret = resolve_uvm_api();
	if (ret)
		return ret;

	ret = alloc_chrdev_region(&dumpit_devt, 0, 1, DUMPIT_GPU_DEVICE_NAME);
	if (ret)
		goto err_module;
	cdev_init(&dumpit_cdev, &dumpit_gpu_fops);
	dumpit_cdev.owner = THIS_MODULE;
	ret = cdev_add(&dumpit_cdev, dumpit_devt, 1);
	if (ret)
		goto err_chrdev;

	dumpit_class = class_create(DUMPIT_GPU_DEVICE_NAME);
	if (IS_ERR(dumpit_class)) {
		ret = PTR_ERR(dumpit_class);
		goto err_cdev;
	}
	dumpit_class->devnode = dumpit_gpu_devnode;
	device = device_create(dumpit_class, NULL, dumpit_devt, NULL,
			       DUMPIT_GPU_DEVICE_NAME);
	if (IS_ERR(device)) {
		ret = PTR_ERR(device);
		goto err_class;
	}
	pr_info("dumpit-gpu: ready (nvidia_uvm srcversion %s)\n",
		expected_srcversion);
	return 0;

err_class:
	class_destroy(dumpit_class);
err_cdev:
	cdev_del(&dumpit_cdev);
err_chrdev:
	unregister_chrdev_region(dumpit_devt, 1);
err_module:
	module_put(uvm_owner);
	uvm_owner = NULL;
	return ret;
}

static void __exit dumpit_gpu_exit(void)
{
	device_destroy(dumpit_class, dumpit_devt);
	class_destroy(dumpit_class);
	cdev_del(&dumpit_cdev);
	unregister_chrdev_region(dumpit_devt, 1);
	module_put(uvm_owner);
}

module_init(dumpit_gpu_init);
module_exit(dumpit_gpu_exit);

MODULE_LICENSE("Dual MIT/GPL");
MODULE_AUTHOR("dumpit-gpu contributors");
MODULE_DESCRIPTION("Physical NVIDIA VRAM acquisition through the copy engine");
MODULE_SOFTDEP("pre: nvidia-uvm");
