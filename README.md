# dumpit-gpu

![DumpIt GPU](docs/dumpit-gpu-banner.png)

DumpIt GPU is a pure-alpha **GPU memory forensics** tool for physical NVIDIA
VRAM acquisition and runtime model analysis. The kernel module uses NVIDIA
UVM's privileged channels to copy physical vidmem into a small DMA bounce
buffer. The C userspace tool streams raw VRAM or a Zstandard-compressed tar
archive without buffering the full image.

Read the technical deep dive: [Reconstructing model checkpoints from RAM and
VRAM](https://www.msuiche.com/posts/dumpit-gpu-model-extraction/).

**Activation-Space Programming (ASP)**, including GLP steering, changes
execution through runtime activations rather than persistent checkpoint
weights. **Activation-Space Forensics (ASF)** investigates that execution by
retrieving steering artifacts and analyzing runtime state. Weight integrity,
steering-artifact presence, and proof that an intervention executed are three
separate evidence questions.

![dumpit-gpu acquisition and integrity workflow](docs/dumpit-gpu-flow.svg)

The four primary workflows are:

```sh
# One-command live-model acquisition, self-integrity verification, and
# SafeTensors extraction. Writes runtime.jsonl and model.safetensors together.
sudo ./dumpit-gpu --hostram /var/lib/dumpit-gpu/runtime

# Full CE-readable VRAM, host/GPU records, and parsed engine metadata.
sudo ./dumpit-gpu capture.tar.zst

# Self-integrity: runtime weights versus their own model artifact.
sudo ./dumpit-gpu --verify /home/msuiche/models/Muse-Glimmer-1.5-30B-UNCENSORED-Q8_0.gguf

# Base-reference provenance: changed tensors and layers versus a stock model.
sudo ./dumpit-gpu --diff /home/msuiche/models/meta-models/Muse-Glimmer-1.5-30B-BF16.gguf \
  --target /home/msuiche/models/Muse-Glimmer-1.5-30B-UNCENSORED-Q8_0.gguf \
  --report Muse-Glimmer-1.5-30B-UNCENSORED-provenance.json
```

Integrity modes automatically locate uniquely matching target tensors in
physical VRAM and compare complete payloads. No map file is required. Maps are
runtime- and allocation-specific, not durable model identities; `--map-out`
exports one for inspection or reuse, and `--map` is an advanced override.

Progress, byte totals, rates, tensor tables, and acquisition summaries use
human-readable units. Startup output describes the selected inputs and mapping
mode, detected model metadata, and parsed inference-engine settings. JSON
reports retain exact integer byte counts.

Weight integrity and activation-space evidence are separate: `VERIFY OK` does
not establish that no steering occurred. Steering-artifact detection and proof
of activation intervention require separate ASF analysis.

## Requirements

- Linux with kernel headers and kprobe support.
- Root privileges (`CAP_SYS_RAWIO` for the device, plus NVML access).
- NVIDIA kernel driver and `nvidia_uvm` loaded. The driver is mandatory: this
  implementation reuses UVM's GPU state, DMA mappings, channels, and CE methods.
- Matching NVIDIA open-kernel-module source for the loaded UVM build.
- A C compiler, `make`, `libzstd`, and NVML (`libnvidia-ml`).
- No Rust or Cargo installation.

The module resolves private UVM entry points with kprobes. Build it against the
same driver source and require the loaded module's exact `srcversion`. A driver
update requires a matching source tree and a rebuild.

## Build

Example for driver 620.85.02:

```sh
git clone --depth 1 --branch 620.85.02 \
  https://github.com/NVIDIA/open-gpu-kernel-modules.git /tmp/nvidia-open
make NVIDIA_SRC=/tmp/nvidia-open
```

Outputs:

- `dumpit-gpu.ko`: kernel module.
- `dumpit-gpu`: C acquisition utility.

`NVIDIA_UVM_SRCVERSION` defaults to `modinfo -F srcversion nvidia_uvm`. Override
it when building for another machine:

```sh
make NVIDIA_SRC=/tmp/nvidia-open \
  NVIDIA_UVM_SRCVERSION=164D75EDECD09016F732239
```

The Makefile generates NVIDIA's conftest headers when they are absent.

Run the deterministic Q8_0, human-formatting, and engine-parser tests:

```sh
make test
```

## Load and unload

```sh
sudo insmod ./dumpit-gpu.ko
# /dev/dumpit-gpu appears with mode 0600.
sudo rmmod dumpit_gpu
```

A missing symbol or `srcversion` mismatch prevents loading. The module pins
`nvidia_uvm` while loaded. Secure confidential-computing channels are rejected.

## Usage

```text
dumpit-gpu [OPTIONS] [OUTPUT]

-g, --gpu UUID          GPU UUID; defaults to NVML index 0
-i, --index N           NVML GPU index
-d, --device PATH       Matching /dev/nvidiaN device
-o, --offset BYTES      Physical offset for linear forensic mappings
-b, --block-size BYTES  Userspace read size, 4 KiB aligned; default 16 MiB
-l, --level N           Zstandard compression level 1-19; default 3
    --scan              Scan for valid GGUF headers and model metadata
    --hostram           Acquire, verify, and extract a live model in one command
    --capture-load      Capture load evidence; also reconstruct original-shards/
    --model-index N     Select a model root by descending tensor count
    --extract PATH      Optional offline re-extraction from runtime.jsonl
    --output PATH       Output SafeTensors file for --extract
    --verify PATH       Self-integrity against the runtime's own model
    --diff BASE.gguf    Base-reference provenance diff
    --target PATH       Target Q8_0 GGUF for --diff; used for mapping only
    --report PATH       Write --diff tensor/layer results as JSON
    --locate PATH       Find up to 4096 PATH bytes in VRAM; returns 4 if absent
    --map-out PATH      Save the default automatic map for reuse
    --map PATH          Manual extent map for non-linear --verify or --diff
    --file-offset BYTES Disk offset for linear --verify or --locate
-r, --raw               Raw VRAM instead of a compressed archive
-p, --pipe              OUTPUT is a named pipe; create it if needed
-0, --to-stdout         Write the selected stream to stdout
-f, --file PATH         Alias for positional OUTPUT
-v, --verbose           Print archive and acquisition details
-V, --version           Print version
-h, --help              Print help
```

Acquisition always covers the full CE-readable VRAM range. There is no partial
acquisition mode. The default output name is
`dumpit-gpu.KERNEL.TIMESTAMP.GPU.tar.zst`, or `.vram` with `--raw`.
Existing regular files are never overwritten.

### Compressed archive

Dump all CE-readable VRAM from GPU 0:

```sh
sudo ./dumpit-gpu
```

Select a GPU by UUID and capture its complete CE-readable VRAM:

```sh
sudo ./dumpit-gpu -g GPU-50898f5c-a7b0-04b8-2e56-b71458c74cc6 capture.tar.zst
```

Inspect and extract:

```sh
zstd -t capture.tar.zst
tar -I zstd -tf capture.tar.zst
mkdir extracted
tar -I zstd -xf capture.tar.zst -C extracted
```

Each archive contains:

- `metadata.json`: UTC time, kernel and OS details, CPU, DMI, boot ID, NVIDIA
  and UVM versions, NVML GPU identity, PCI identifiers, VRAM/BAR1 usage,
  acquisition bounds, and detected inference engines. Engine records include
  sanitized commands plus parsed model, role, context, KV-cache, speculative
  decoding, container, and GLP settings when present.
- `proc/kallsyms`, `cmdline`, `cpuinfo`, `meminfo`, `iomem`, `modules`, and
  `version`.
- `etc/os-release` and `driver/nvidia/version` when available.
- `vram.TIMESTAMP.GPU-UUID.raw`: raw physical VRAM; file offset zero
  corresponds to the requested physical offset in `metadata.json`.

Zstandard compression happens during acquisition. Frames include the zstd
content checksum. The tar writer uses GNU base-256 sizes for images larger than
the 8 GiB ustar octal limit.

### Raw image and sidecar metadata

```sh
sudo ./dumpit-gpu --raw capture.vram
```

This creates `capture.vram` and `capture.vram.json`. Raw output to stdout or a
FIFO has no sidecar; use archive mode when metadata must travel with the image.

### Standard output

```sh
sudo ./dumpit-gpu -0 > capture.tar.zst
sudo ./dumpit-gpu --raw -0 > capture.vram
```

Diagnostics and progress go to stderr.

### Launch banner

Every launch prints the DumpIt for GPU ASCII banner, tool version, the tagline
`memory forensics never dies`, and
`Copyright (c) 2026, Matt Suiche (@msuiche) - All Rights Reserved` to stderr,
including `--help` and `--version`. Binary stdout is never contaminated. ANSI
green and
secondary-text styling are enabled only when stderr is a terminal. Set
`NO_COLOR=1` to retain the banner without escape sequences.

### Named pipe

```sh
mkfifo /tmp/vram.pipe
zstd -dc /tmp/vram.pipe | tar -tf - &
sudo ./dumpit-gpu -p /tmp/vram.pipe
```

Omit `--raw` for a `.tar.zst` stream, or add it for uncompressed VRAM.

## Model inspection

Scan the CE-readable range for valid GGUF headers and print their physical
offset, version, tensor count, architecture, model name, and tensor-data offset
when those fields are present:

```sh
sudo ./dumpit-gpu --scan
```

Restrict the scan start with `--offset`, or the read chunk size with
`--block-size`. A negative scan
means only that no valid GGUF header was found in the scanned bytes. Runtimes
frequently keep the GGUF header and metadata in host RAM and copy only tensor
payloads to VRAM. Model weights in VRAM do not imply that `general.name` or the
model filename is also present.

## Weight-integrity verification

`--verify` is the self-integrity mode: the reference is the runtime's own model
artifact. `--diff` is the base-reference provenance mode: the reference is an
explicitly supplied base model, and differences describe a derivative rather
than automatically indicating corruption.

For automatic self-integrity mapping, provide only the runtime's own GGUF:

```sh
sudo ./dumpit-gpu --verify /home/msuiche/models/Muse-Glimmer-1.5-30B-UNCENSORED-Q8_0.gguf
```

Automatic mapping is the default for both integrity modes when neither `--map`
nor `--offset` is supplied. The same single-pass mapper used by `--diff`
locates uniquely matching tensors and compares their complete payloads. Add
`--map-out model.vram.map` to export
the generated map. Missing or ambiguous signatures are excluded from the
verified byte total and reported in the automatic-map summary.

Locate an exact byte pattern of 16–4096 bytes before deriving a manual mapping:

```sh
sudo ./dumpit-gpu --locate tensor-signature.bin
```

The locator returns 0 when at least one physical match exists and 4 when no
match exists. Use `--file-offset` to select the pattern's disk start and
`--offset` and `--block-size` to control the VRAM search range.
Candidate discovery uses signatures; final integrity always uses complete byte
comparison, not a hash-only or signature-only match.

Compare a raw tensor blob with a linear physical VRAM range:

```sh
sudo ./dumpit-gpu --verify weights.bin -o 0x40000000
```

For a valid GGUF input, verification starts at the tensor-data offset recorded
in the header. Safetensors input starts after the 64-bit header-length field
and JSON header. For sharded models, verify each shard independently;
`model.safetensors.index.json` maps tensor names to shards, not GPU virtual or
physical addresses. Override the data offset explicitly when the runtime
mapping starts elsewhere:

```sh
sudo ./dumpit-gpu --verify /home/msuiche/models/Muse-Glimmer-1.5-30B-UNCENSORED-Q8_0.gguf \
  -o 0x40000000 --file-offset 0x123000
```

Use an extent map for non-linear mappings. Each non-comment line contains a
file offset, absolute physical VRAM offset, and length. Offsets accept decimal
or `0x` hexadecimal notation. VRAM offsets and lengths must be 4 KiB aligned:

```text
# file_offset  vram_offset  length
0x100000       0x40000000   0x200000
0x900000       0x48000000   0x200000
```

```sh
sudo ./dumpit-gpu --verify /home/msuiche/models/Muse-Glimmer-1.5-30B-UNCENSORED-Q8_0.gguf \
  --map weights.map
```

Verification streams both sides without creating a VRAM image. It prints the
first ten mismatches with file offsets, physical offsets, and expected/actual
bytes. Exit status 0 means every mapped byte matched, 3 means at least one
mismatch, 1 means an acquisition or parsing error, and 2 means invalid command
arguments.

### Base-reference provenance

Compare a Q8_0 GGUF runtime with a BF16, F16, or F32 GGUF base reference:

```sh
sudo ./dumpit-gpu --diff /home/msuiche/models/meta-models/Muse-Glimmer-1.5-30B-BF16.gguf \
  --target /home/msuiche/models/Muse-Glimmer-1.5-30B-UNCENSORED-Q8_0.gguf \
  --report Muse-Glimmer-1.5-30B-UNCENSORED-provenance.json
```

The default mapper scans physical VRAM once for aligned target-tensor
signatures, builds the runtime map internally, and then compares complete payloads. It does
not require a hand-written map. Uniquely located tensors are compared; missing
or repeatedly matched signatures are counted as unmapped rather than guessed.
Add `--map-out target.map` to save the generated map for inspection or reuse.
`--map target.map` remains available for manually recovered or non-standard
layouts.

The target GGUF supplies tensor names, shapes, types, and disk offsets for the
runtime map. Its payload is not used as the reference. The base GGUF supplies
the expected values. For Q8_0 target tensors, dumpit-gpu deterministically
quantizes reference values using llama.cpp's 32-element `abs_max / 127` Q8_0
format and compares every encoded payload byte. F32 target tensors require F32
reference tensors and are compared directly. Other type pairs fail explicitly.

With a manual or exported map, each row is
`TARGET_GGUF_FILE_OFFSET PHYSICAL_VRAM_OFFSET PAYLOAD_BYTE_LENGTH`: it locates
a target tensor in physical VRAM. The offsets do not belong to the base
reference, which needs no VRAM map. Unmapped tensors are counted in the report,
and a partially mapped tensor is an error. Map offsets and lengths need only
tensor alignment in this mode; the 4 KiB requirement remains specific to
self-integrity maps. Without `--map`, use
`--offset` to give the physical start of the target's contiguous tensor-data
region:

```sh
sudo ./dumpit-gpu --diff /home/msuiche/models/meta-models/Muse-Glimmer-1.5-30B-BF16.gguf \
  --target /home/msuiche/models/Muse-Glimmer-1.5-30B-UNCENSORED-Q8_0.gguf \
  -o 0x40000000
```

The JSON report records each compared tensor, mismatching byte count,
unchanged/changed status, unmapped count, per-layer totals, and aggregate byte
counts. The CLI prints changed tensors and layers. A successful provenance diff
returns 0 whether or not differences exist; parsing, mapping, and acquisition
errors return 1, and invalid arguments return 2. Unlike self-integrity, a
base-reference difference is not itself a verification failure.

`VERIFY OK` covers only the supplied byte mapping. It does not establish that
the entire runtime model is unchanged. Safetensors, NVFP4, dtype conversion,
dequantization, tensor parallelism, and kernel-specific repacking can make the
GPU representation differ legitimately from the disk representation. Verify
stable weight extents, not KV cache or other mutable allocations. Base-model
shards and runtime steering vectors are separate artifacts and require separate
reference mappings. A mismatch can indicate modification, a wrong extent map,
a transformed layout, or a concurrent write; it is not proof of tampering by
itself.

### Exact metadata-guided AutoMap for transformed weights

Payload-signature AutoMap cannot locate a tensor after an engine has fused,
swizzled, repacked, or requantized its disk representation. The standalone
`dumpit-gpu --hostram` recovers the missing address and layout evidence from
host process memory without instrumenting the engine or requiring Python at
runtime. One command discovers the running vLLM `EngineCore`, acquires the
complete physical payloads, writes the runtime manifest, verifies every captured
tensor, and extracts `model.safetensors` automatically:

```sh
sudo ./dumpit-gpu --hostram /var/lib/dumpit-gpu/stock-runtime
sudo ./dumpit-gpu --diff /var/lib/dumpit-gpu/stock-runtime/runtime.jsonl \
  --target /var/lib/dumpit-gpu/target-runtime/runtime.jsonl \
  --report transformed-provenance.json
```

The output directory must not already exist. If omitted, DumpIt creates a
timestamped `dumpit-gpu.hostram.*` directory. Process discovery is automatic;
`--pid` is an optional override when more than one `EngineCore` is running.
GPU index 0 is selected by default, with `--gpu UUID` and `--index N` available
for multi-GPU hosts. The tool scans PyTorch `TensorImpl`/`StorageImpl` objects,
recovers dtype, dimensions, strides, storage
offset, and GPU VA, then reconstructs parameter names through CPython's
`_parameters` and `_modules` object graph. It handles combined, split, and
inline dictionaries and managed-dictionary pre-headers, preserves first
registration order for aliases, and selects the primary model's module root.
For target-plus-draft configurations, `--model-index N` selects a model root
by descending tensor count: index 0 is the target and index 1 is the draft in
the validated DFlash configuration. Acquire each root into its own directory.
It then translates every GPU VA through UVM and writes `runtime.jsonl` plus
complete physical-payload files. After `VERIFY OK`, the same invocation writes
`model.safetensors` in the output directory and reports `EXTRACT OK`; no second
command is required. Each tensor record also preserves every UVM physical
extent. The CPython 3.14 and measured PyTorch layouts are
version-locked; other Python ABIs are rejected.

### Automatic SafeTensors extraction and optional offline re-extraction

`--hostram` automatically reconstructs
`OUTPUT_DIRECTORY/model.safetensors` after acquisition and self-integrity
verification. For an additional offline copy without repeating acquisition, use
the same binary with a new output path:

```sh
./dumpit-gpu --extract /var/lib/dumpit-gpu/stock-runtime/runtime.jsonl \
  --output /var/lib/dumpit-gpu/model-offline.safetensors
```

This optional `--extract` mode requires no engine, GPU, PID, Python, or kernel
module. Extraction restores source tensor names, splits fused projections, and
reverses validated Humming W4A16, Humming scale/bias, and CUTLASS block-scale
layouts. Without load-time evidence, the output preserves the live runtime weights;
backend-derived reciprocal scales can differ from the original checkpoint by
one ULP and are not replaced with guessed values.

For exact original checkpoint reconstruction, start the acquisition immediately
before restarting the engine:

```sh
sudo ./dumpit-gpu --hostram --capture-load /var/lib/dumpit-gpu/exact-runtime
# Restart vLLM while this command is watching, then wait for VERIFY OK and EXTRACT OK.
```

`--capture-load` watches the next `EngineCore` and captures original SafeTensors
headers and pre-transform scales through file-backed process RAM. The same
invocation then writes `original-shards/` beside the consolidated output,
preserving the captured raw headers, original shard names, offsets, and scale
bytes while using
VRAM-derived tensor payloads. The validated target and DFlash draft each
require their own acquisition/model index and load window. All six reconstructed
files matched their original checkpoint shards byte-for-byte. See
`docs/safetensors-extraction.md` for evidence provenance, hashes, and the
post-load versus load-time recovery boundary.

The optional connector `tools/connectors/vllm_sitecustomize.py` is ground truth
for validation only. It is not required by acquisition, verification, or diff.
Keep each `runtime.jsonl` beside its numbered payload files.

For each tensor, the kernel resolves the target process's UVM file, external VA
range, external map, and exact page-table range. It reads the Blackwell VER3
PTE and returns every physical extent. The CLI then compares the complete
expected payload through the copy engine. **No payload signatures or guesses
about physical contiguity are used.** A stock runtime metadata capture can serve
as the normalized base reference for Humming, Marlin, CUTLASS, fused, and other
backend-transformed tensors. JSON reports include per-layer totals and all
physical extents, not just the first address.

The current translator targets UVM external device allocations on Blackwell,
including `cudaMalloc`/PyTorch allocations and CUDA VMM mappings with separate
physical chunks. Unsupported, nonresident, system, peer, stale, and unmapped
records are reported rather than scanned for substitutes. The exact NVIDIA UVM
`srcversion` check remains mandatory. Container namespace PIDs are resolved to
host PIDs using `NSpid` plus process start time.

The reverse-engineered structures, PTE fields, locking rules, and validation
experiments are documented in `docs/uvm-va-to-physical.md`. Host-RAM tensor and
CPython graph recovery is documented in `docs/hostram-metadata-recovery.md`.

### SM120 NVFP4-KV batch-invariant inference

`integrations/vllm/` contains a scoped vLLM/FlashInfer patch and derived-image
build for deterministic production inference on RTX 5090. It preserves NVFP4
KV, DFlash, and the full 1,048,576-token context while enabling
`VLLM_BATCH_INVARIANT=1`. The original and VRAM-reconstructed target plus draft
matched exactly on the recorded text workload, including token logprobs.
Repeated batches, concurrent-versus-single requests, and tested multimodal
requests were exact under invariant mode. See
`docs/nvfp4-batch-invariant.md` for scope, raw evidence, and the
measured 2.57x concurrent-request latency cost.

### Verified base-model coverage

The mapping and verification exercise covered 2,465 resident tensors and
17,401,085,148 bytes with zero mismatches. It included direct packed tensors,
fused QKV/QKV+gate layouts, Humming NVFP4 transformations, FlashInfer CUTLASS
scale layouts, MXFP8 scale swizzling, and an FP32-widened final norm. Another
313 four-byte scale scalars were retired by the runtime and correctly excluded
from the resident-byte total. `VERIFY OK` always comes from comparing complete
tensor payloads; SHA-256 values in reports identify references but are not used
as a substitute for byte verification.

## Acquisition limits

The image is live and non-atomic; running GPU work can change VRAM during the
read. The output contains physical bytes, not per-process allocation mappings.
On GPUs that require UVM flat vidmem mappings, readable VRAM ends at
`max_allocatable_address + 1`. The tool reports both total and CE-readable
sizes before acquisition.

## Acknowledgement

gimpy (el8 brain), Christopher Bowen, Golden Richard III, Andrew Case, and James Ghawaly.

## License

MIT. See [LICENSE](LICENSE). The kernel module retains its dual MIT/GPL-2.0-only
SPDX identifier for Linux kernel compatibility.
