# From GPU Virtual Addresses to Physical VRAM

## Reverse-engineering NVIDIA UVM external allocations on Blackwell

**Author:** Matt Suiche (@msuiche)  
**Date:** 2026-12-28  
**Evidence platform:** NVIDIA RTX 5090, 32,607 MiB VRAM  
**Driver:** NVIDIA open 620.85.02, UVM `srcversion` `164D75EDECD09016F732239`  
**Kernel:** `7.3.9-1-MANJARO`

Model-weight integrity requires more than finding a byte sequence in VRAM. An
inference engine can fuse projections, swizzle scales, quantize values, and pad
rows before it launches its first kernel. Those transformations change the
payload. The authoritative mapping comes from the engine's tensor object and
the driver's address-translation metadata, not from the payload's contents.

DumpIt GPU now resolves external CUDA allocations through this chain:

```text
Engine parameter and storage GPU VA
  -> target process UVM file and VA space
  -> external VA range and per-GPU external map
  -> exact page-table range and PTE
  -> physical VRAM extent list
  -> complete payload verification through the copy engine
```

No payload signatures participate in that mapping. Physical contiguity is never
assumed.

## 1. Ownership of the mapping

The inference framework determines what a tensor means. vLLM and PyTorch know
the parameter name, logical source, fused components, post-layout shape, dtype,
strides, storage offset, and GPU virtual address. Backend libraries determine
Humming, Marlin, CUTLASS, and other executable layouts.

CUDA and NVIDIA UVM do not know those names or layouts. They manage virtual
address ranges, allocation handles, physical backing, page tables, and GPU MMU
mappings. A driver-only analysis can recover where pages reside, but it cannot
identify `model.layers.26.mlp.down_proj.weight` without engine metadata.

The required evidence therefore crosses two domains:

| Domain | Evidence |
|---|---|
| Engine | Name, source model, transformed payload, dtype/shape, tensor/storage VA |
| UVM/RM | VA space, external allocation map, page-table range, physical backing |
| DumpIt GPU | Physical extent acquisition and complete byte comparison |

CUDA's public pointer APIs expose device pointers and memory types, not physical
addresses. The translator uses UVM internals from the exact matching open-driver
source build and enforces the loaded UVM `srcversion` before resolving any of
them.

## 2. Starting with controlled ground truth

The first controlled allocation was a 4 MiB CUDA tensor filled with sequential
32-bit integers. The engine supplied:

```text
Host PID:       1032215
GPU VA:         0x7fa759000000
Payload length: 4,194,304 bytes
GPU UUID:       GPU-50898f5c-a7b0-04b8-2e56-b71458c74cc6
```

A second experiment used CUDA VMM rather than ordinary `cudaMalloc`. Eight
independent physical chunks were mapped in reverse order behind one contiguous
16 MiB virtual range. This created ground truth that a VA-contiguous buffer was
deliberately not physically contiguous.

The final experiment used `MuseGlimmerForCausalLM` under vLLM. A post-load hook
captured 2,528 parameters, including Humming NVFP4, FlashInfer CUTLASS, fused
projections, MXFP8 vision tensors, small scale scalars, and the LM head. Their
total payload was 17,401,181,866 bytes (16.21 GiB).

## 3. Resolving the target process UVM file

Every CUDA process using UVM has at least one `/dev/nvidia-uvm` file. Its file
private state identifies the corresponding `uvm_va_space_t`.

DumpIt GPU obtains a task reference with `get_pid_task()` and iterates its file
descriptors with `fget_task_next()`. Each returned file has a reference. UVM's
`uvm_fd_get_type(file, UVM_FD_VA_SPACE)` identifies the relevant file without
walking non-exported global driver lists.

An early implementation omitted the caller-side fd increment:

```c
while ((file = fget_task_next(task, &fd)) != NULL) {
    /* inspect file */
    fput(file);
    ++fd; /* required */
}
```

Without `++fd`, the loop inspected fd 0 indefinitely. A live kprobe trace showed
repeated `fget_task_next` and `uvm_fd_get_type` calls with no page-table access.
The fix was mechanical, but the failure also established an important property
of this API: `fget_task_next` locates the next file; it does not advance the
caller's fd variable.

Once the UVM file is found, DumpIt GPU holds its file reference and takes the VA
space read lock with `uvm_va_space_down_read()`. The file reference protects the
file lifetime; the VA-space lock protects its range tree while translation is in
progress.

## 4. Finding the external allocation

For the requested GPU VA, `uvm_va_range_find()` returns the covering
`uvm_va_range_t`. Ordinary CUDA device allocations use
`UVM_VA_RANGE_TYPE_EXTERNAL`; managed UVM allocations use a different path and
are rejected rather than misinterpreted.

An external VA range contains a per-GPU tree of `uvm_ext_gpu_map_t` objects. The
tree is protected by `external_range->gpu_ranges[gpu]->lock`. The external map
provides:

- the map's GPU VA start and end;
- the mapping GPU;
- the RM memory handle and allocation lifetime;
- residency type (local device, system, peer, fabric);
- a tracker for outstanding page-table writes;
- `uvm_page_table_range_vec_t`, the exact page-table ranges for this map.

The translator checks the selected GPU, rejects sparse maps without a memory
handle, and waits for `map->tracker` with `uvm_tracker_wait()` before reading
PTEs. The VA-space and range-tree locks remain held while the map and its tables
are used.

A single CUDA VMM reservation can contain multiple external maps, and each
`cuMemMap` operation can also produce another external VA range. Translation
therefore repeats the VA-range and external-map lookup at each segment boundary.
Reusing the first range's tree caused the reverse-VMM test to fail at the second
2 MiB chunk; resolving both objects at every boundary fixed it.

## 5. Using the exact page-table range

The external map's `uvm_page_table_range_vec_t` removes the need to guess a root
page-directory address or an allocation offset. Its important fields are:

```text
start        first GPU VA represented by this vector
size         byte length of the mapped range
page_size    mapping page size, 2 MiB in the controlled examples
range_count  number of uvm_page_table_range_t entries
ranges       exact table/start-index ranges
tree         GPU page-tree and MMU HAL
```

For each `uvm_page_table_range_t`:

```text
range->table              uvm_page_directory_t for the PTE table
range->start_index        first entry used by this range
range->entry_count        number of entries used
range->page_size          bytes covered by each entry
```

The PTE index for an address is:

```text
page_index = (gpu_va - range_start) / page_size
entry      = range->start_index + page_index
```

The physical address of that entry within the table allocation is:

```text
table->phys_alloc.addr + entry * uvm_mmu_pte_size(tree, page_size)
```

This uses UVM's own range metadata. It does not infer the mapping from VA
arithmetic, allocation sizes, or an assumed zero allocation offset.

## 6. Reading the table safely

A table's `uvm_mmu_page_table_alloc_t` describes its aperture, address, size,
and backing object. On this Blackwell configuration a table allocation is at
most 4 KiB, although the 64 KiB table format can be smaller.

System-memory tables are read through their `struct page` with
`kmap_local_page()`. Video-memory tables are read through the same privileged
copy-engine channel used for acquisition, into DumpIt GPU's 128 KiB DMA bounce
buffer. A per-map table cache avoids rereading a table for every page. The cache
is invalidated at map boundaries so an allocator-reused directory pointer cannot
make stale bytes appear current.

Blackwell's 2 MiB entries occupy 16 bytes. An early test copied those 16 bytes
into an 8-byte local and triggered the kernel's fortify check. The decoder now
uses a two-word buffer and interprets the VER3 fields from the first word. This
is why table entry size comes from the MMU HAL rather than a hard-coded `uint64_t`.

## 7. Blackwell page-table organization

Blackwell inherits Hopper's MMU mode and changes the supported large-page
layout. UVM's depth mapping is:

| UVM depth | Hardware level | GPU VA bits |
|---:|---|---|
| 0 | PDE4 | 56:56 |
| 1 | PDE3 | 55:47 |
| 2 | PDE2 or 256 GiB PTE | 46:38 |
| 3 | PDE1 or 512 MiB PTE | 37:29 |
| 4 | PDE0, dual 64/4 KiB PDE, or 2 MiB PTE | 28:21 |
| 5 | 64/4 KiB PTE | 20:16 / 20:12 |

Blackwell supports 4 KiB, 64 KiB, 2 MiB, 512 MiB, and 256 GiB mappings. The
external maps in the controlled CUDA tests used 2 MiB mappings.

The source path for these definitions is:

- `kernel-open/nvidia-uvm/uvm_blackwell_mmu.c`
- `kernel-open/nvidia-uvm/uvm_hopper_mmu.c`
- `kernel-open/nvidia-uvm/hwref/hopper/gh100/dev_mmu.h`

Blackwell inherits Hopper's VER3 `make_pte` implementation. The decoder needs
only fields defined by that implementation:

| Field | Bits | Meaning |
|---|---|---|
| `VALID` | 0 | Entry is valid |
| `APERTURE` | 2:1 | 0 video, 1 peer, 2 coherent system, 3 non-coherent system |
| `ADDRESS_VID` | 39:12 | Local video-memory physical page address |

The physical address calculation for local video memory is:

```c
physical = pte & ((1ULL << 40) - 1) & ~0xfffULL;
physical += gpu_va & (page_size - 1);
```

System and peer apertures return `EADDRNOTAVAIL`, not a fabricated local VRAM
address. Invalid entries and addresses outside the CE-readable VRAM range are
also rejected.

## 8. Producing physical extents

Each translated page produces:

```text
GPU VA start
physical VRAM offset
byte length
```

Adjacent pages are coalesced only when both the GPU VAs and physical addresses
are contiguous. The resulting list preserves every discontinuity.

The userspace ABI is `DUMPIT_GPU_IOC_TRANSLATE`:

```c
struct dumpit_gpu_physical_extent {
    __u64 gpu_va;
    __u64 physical_offset;
    __u64 length;
};

struct dumpit_gpu_translate {
    __u64 gpu_va;
    __u64 length;
    __u32 pid;
    __u32 page_size;
    __u32 extent_count;
    __u32 max_extents;
    __u64 extents; /* userspace array */
};
```

The caller supplies a host PID, GPU VA, byte length, and output array capacity.
The kernel returns the allocation page size and physical extents. Requests are
bounded to 1 GiB and 65,536 extents; larger model tensors can be queried in
chunks. Unaligned starts and lengths are supported.

`DUMPIT_GPU_IOC_SELECT` still selects the exact GPU before translation. A
per-file mutex serializes translation with physical acquisition on that device.

## 9. Recovering engine metadata

The optional vLLM connector in `tools/connectors/vllm_sitecustomize.py` runs
only when `DUMPIT_GPU_VLLM_METADATA` is set. It allows the normal model loader
to finish first, then records post-layout parameters without modifying them.

Each `runtime.jsonl` record contains:

- fully qualified parameter name and `parameter` kind;
- post-layout shape, dtype, and strides;
- exact transformed payload in a sibling `.bin` file;
- tensor `data_ptr` as `gpu_va`;
- storage base VA, storage offset, and storage byte length;
- GPU UUID and supported/unsupported state.

The manifest header contains the model class, source model path, capture
generation, process PID, and process start time. Payload paths are restricted to
safe sibling filenames and must have exactly the declared length.

A non-contiguous tensor view or non-CUDA tensor is marked unsupported. It is not
copied into a new layout and presented as the runtime's original representation.

## 10. Resolving container process identity

The kernel needs the host PID. Inside Docker, `/proc/self/status` may expose
only the namespace PID. The controlled vLLM worker reported PID 168, while the
host worker had a different PID.

The connector therefore records field 22 of `/proc/self/stat`, the process
start time in clock ticks. On the host, DumpIt GPU reads each candidate's
`NSpid` and start time and requires both to match. A missing or ambiguous
identity fails explicitly. This avoids guessing from the numeric PID alone and
avoids a manual host-PID map.

PyTorch reports the UUID without the `GPU-` prefix used by NVML. The connector
normalizes it before comparison with `DUMPIT_GPU_IOC_SELECT`.

## 11. Verifying complete payloads

Physical translation is an address result, not an integrity verdict. For each
record, userspace walks the returned extents and compares every expected payload
byte with physical VRAM through the copy engine. Reads are aligned around the
requested physical interval, while comparison uses the exact unaligned byte
range.

Self-integrity uses the target manifest's expected post-layout payload.
Base-reference provenance locates the target through its GPU VA and then
compares those physical bytes with a stock runtime manifest's normalized
payload. The JSON report includes changed/unchanged status, different-byte
count, every physical extent, per-layer totals, and aggregate coverage.

`VERIFY OK` requires all supported parameters to be mapped and all their bytes
to match. Unsupported or unmapped parameters produce `VERIFY INCOMPLETE`, not a
silent reduction in coverage.

## 12. Controlled VA translation result

The initial controlled allocation translated as follows:

```text
GPU VA [0x7fa759000000, 0x7fa759400000)
  -> physical [0x7d8a00000, 0x7d8e00000)
Page size: 2 MiB
Extents: 1
Payload compared: 4,194,304 bytes
Different bytes: 0
```

This established the complete process/file/range/table/PTE path before any
model-specific mapping was attempted.

## 13. Reverse-mapped VMM result

The VMM fixture reserved eight 2 MiB chunks and mapped them in reverse physical
order. The translator returned:

| GPU VA start | Physical offset | Length |
|---:|---:|---:|
| `0x7f0679000000` | `0x7d9800000` | 2 MiB |
| `0x7f0679200000` | `0x7d9600000` | 2 MiB |
| `0x7f0679400000` | `0x7d9400000` | 2 MiB |
| `0x7f0679600000` | `0x7d9200000` | 2 MiB |
| `0x7f0679800000` | `0x7d9000000` | 2 MiB |
| `0x7f0679a00000` | `0x7d8e00000` | 2 MiB |
| `0x7f0679c00000` | `0x7d8c00000` | 2 MiB |
| `0x7f0679e00000` | `0x7d8a00000` | 2 MiB |

All 16,777,216 bytes matched the expected payload. This validates independent
external VA ranges, allocation-map boundaries, physical discontinuities, and
complete-payload acquisition. A flat VA-to-PA formula would have failed after
the first chunk.

## 14. Full vLLM transformed-weight verification

The vLLM connector captured 2,528 parameters. The exact translator mapped every
one, and complete comparison produced:

```text
VERIFY SUMMARY: 2528 matched, 0 mismatched, 0 unmapped; 16.21 GiB compared.
VERIFY OK
```

This includes tensors whose raw disk signatures cannot locate their runtime
layouts. The mapped payload was 17,401,181,866 bytes.

For the provenance control, a single byte was changed in a stock reference copy
of `model.layers.0.self_attn.o_proj.weight`. The result was:

```text
changed   model.layers.0.self_attn.o_proj.weight   13.00 MiB   1 B
DIFF SUMMARY: 1 changed, 2527 unchanged, 0 unmapped; 16.21 GiB compared.
DIFF LAYER 0: 1/30 compared tensors changed
```

The JSON report contained 2,528 compared tensor records and
17,401,181,866 compared bytes. Provenance returned 0 because a derivative
difference is a measurement, not a self-integrity failure.

## 15. Debugging evidence

Three implementation defects illustrate why the complete chain matters:

1. **Process-file iteration:** omitting the fd increment caused an infinite
   kernel loop. Kprobe tracing identified repeated file inspection before any
   PTE read.
2. **Entry width:** treating every table entry as 8 bytes triggered a 16-byte
   fortify violation on a 2 MiB mapping. The MMU HAL's entry size is required.
3. **Allocation boundaries:** reusing the first external range failed at the
   next VMM chunk. Each boundary requires a fresh VA-range and map lookup.

The crashed test was recovered without a forced module unload or reboot. A
temporary kprobe advanced the stuck fd loop, and a second recovery path located
the release frame's saved dumpit state and released its ioctl mutex. Those
recovery probes were removed after the test exited. They are not part of the
translator.

## 16. Current limits

The implementation is deliberately explicit about unsupported states:

- exact Blackwell VER3 format and the pinned UVM `srcversion` only;
- external device allocations, not general managed-UVM migration;
- local video memory only; system and peer apertures are rejected;
- one mapping page size per translation request;
- no integrity claim for unmapped or unsupported parameters;
- no inference that physical contiguity follows from GPU-VA contiguity.

The page-table structures and private symbols are version-locked. A driver
update requires matching open-kernel sources, review of these structures, and a
new controlled VMM/vLLM validation. This is not a stable NVIDIA API.

The engine connector is authorized telemetry. It is not a claim that arbitrary
runtime tensor names can be recovered from the driver alone.

## 17. Reproduction

Build against the exact driver sources:

```sh
make NVIDIA_SRC=/tmp/nvidia-open-620.85.02
make test
make test-translate
sudo insmod ./dumpit-gpu.ko
```

The low-level test takes a host PID, GPU VA, expected payload, and GPU UUID. It
translates the complete range and compares every byte:

```sh
sudo /tmp/dumpit-gpu-test-translate \
  1040785 0x7f0679000000 vmm.bin \
  GPU-50898f5c-a7b0-04b8-2e56-b71458c74cc6
```

For vLLM, place the connector as `sitecustomize.py` on `PYTHONPATH` and set
`DUMPIT_GPU_VLLM_METADATA` in the authorized engine environment. Then:

```sh
sudo ./dumpit-gpu --verify /path/to/runtime.jsonl
sudo ./dumpit-gpu --diff /path/to/stock-runtime.jsonl \
  --target /path/to/target-runtime.jsonl \
  --report provenance.json
```

The kernel and CLI remain pure C. The vLLM connector is optional and runs in
the engine's native Python environment.

## 18. Relationship to Activation-Space Forensics

This work closes a weight-location gap. It maps a post-layout parameter from an
engine object to physical VRAM even when the original disk payload no longer
resembles the runtime representation.

It does not establish which activation transformation occurred. A parameter can
match every expected byte while a GLP direction and alpha buffer steer the
residual stream. Artifact presence, weight integrity, and execution evidence
remain separate questions.

Activation-Space Forensics needs residual-stream and temporal evidence in
addition to this address-resolution layer. The same UVM translation machinery
can help locate activation and KV-cache allocations, but their token and request
semantics require separate controls.
