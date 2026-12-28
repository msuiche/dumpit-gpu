# dumpit-gpu integrity workflow and presentation

## User-facing commands

```sh
# Full CE-readable VRAM plus metadata and host/GPU records
sudo dumpit-gpu capture.tar.zst

# Self-integrity against the runtime's own model
sudo dumpit-gpu --verify /home/msuiche/models/Muse-Glimmer-1.5-30B-UNCENSORED-Q8_0.gguf

# Provenance against a supplied base reference
sudo dumpit-gpu --diff /home/msuiche/models/meta-models/Muse-Glimmer-1.5-30B-BF16.gguf \
  --target /home/msuiche/models/Muse-Glimmer-1.5-30B-UNCENSORED-Q8_0.gguf \
  --map-out Muse-Glimmer-1.5-30B-UNCENSORED-physical-vram.map \
  --report Muse-Glimmer-1.5-30B-UNCENSORED-provenance.json
```

Automatic mapping is the default for both integrity modes with supported GGUF
targets. `--map` is an advanced override, and `--offset` selects a linear
physical mapping. Maps describe runtime physical allocations, not model
identity; they are runtime- and allocation-specific and must be regenerated or
validated for each runtime. `--map-out` exports an automatically generated map
for inspection or reuse. `--verbose` includes unchanged provenance tensors; the
default prints changed tensors and aggregate results.

Partial acquisition was removed. The tool determines the full CE-readable VRAM
size from the driver and always captures the entire range. Raw acquisition
remains available with `--raw`; the default is a compressed `.tar.zst` archive
with `metadata.json`, host/GPU records, and raw VRAM.

## Integrity semantics

Self-integrity answers whether the runtime matches its own model artifact.
Base-reference provenance answers how a derivative differs from a supplied base
model. Provenance differences return 0 and are not automatically corruption.
Self-integrity mismatches return 3. Argument errors return 2, acquisition or
parsing errors return 1, and an absent locate pattern returns 4.

Automatic mapping uses aligned target-GGUF signatures only for candidate
discovery. Unique signatures become runtime extents. Missing or ambiguous
signatures remain unmapped instead of being guessed. Integrity decisions use
complete payload comparison, not signatures or hashes.

Base-reference comparison currently supports Q8_0 and F32 targets. Q8_0 targets
accept BF16, F16, or F32 GGUF references. F32 targets require F32 references.
The Q8_0 codec uses llama.cpp's deterministic 32-element `abs_max / 127` format.
JSON reports preserve exact integer byte counts and mismatch offsets.

Weight integrity and activation-space artifact detection are separate evidence
domains. `VERIFY OK` means that complete mapped weight payloads match; it does
not establish that no GLP artifact is resident, that steering was not applied,
or what computation occurred. Base-reference diffing likewise characterizes
weight provenance, not behavioral provenance. GLP normalized-stack and alpha
buffer identification remains a separate ASF operation. The CLI help and
result output state this boundary explicitly.

## Model evidence

Full stock reference:

`/home/msuiche/models/meta-models/Muse-Glimmer-1.5-30B-BF16.gguf`

The reference contains 731 tensors and was converted from the original stock
BF16 safetensors. A temporary tokenizer-config compatibility overlay was used
for conversion; the original checkpoint was not modified.

Runtime target:

`/home/msuiche/models/Muse-Glimmer-1.5-30B-UNCENSORED-Q8_0.gguf`

Full-model verification results:

- Self-integrity: 626 unique runtime mappings, 28,170,907,648 bytes compared,
  zero mismatches.
- Deliberate one-byte model-file change: exact disk and physical offsets,
  one mismatching byte, exit status 3.
- Provenance: 626 compared tensors, 76 changed, 550 unchanged, 105 unmapped.
- Total different payload bytes: 3,578,669,879.
- All 626 C tensor mismatch counts matched the independently verified Python
  results exactly.

The 76 edits affect `attn_output.weight` and `ffn_down.weight` in layers 7–44.
Their low-rank structure is documented in `notes/muse-glimmer-delta-structure.md`.

## Output presentation

Startup output describes the selected mode, model/reference paths, mapping
method, map input/export, JSON report destination, acquisition format, and
compression settings. GGUF output includes architecture, model name, version,
and tensor count.

Progress and results use binary units and percentages instead of long integer
counters:

```text
10.00 GiB / 31.42 GiB ( 31.8%) | 723.93 MiB/s
31.42 GiB / 31.42 GiB (100.0%) | 1.01 GiB/s
```

A verified acquisition produced this completion summary:

```text
Acquisition complete
  Output: /home/msuiche/dumpit-gpu-full-vram.tar.zst
  VRAM read: 31.42 GiB in 31.57s (1019.00 MiB/s)
  Files: 11 (metadata.json + host/GPU records + raw VRAM)
  Integrity: zstd frame checksum enabled
  Written: 17.07 GiB on disk
```

Archive contents are described as acquisition/host/GPU/driver metadata, kernel
and system context, platform details, and full physical VRAM. Exact archive
member names remain available through `tar -I zstd -tf`.

## Inference-engine metadata

Host `/proc` command lines are scanned for vLLM, llama.cpp, Ollama, SGLang, TGI,
and Triton. Console output parses the data into engine role, model, served name,
listen address, tensor parallelism, context and batching limits, GPU memory,
KV-cache settings, speculative decoding, container details, and GLP path/alpha
when present. Whitelisted GLP and KV-layout environment variables are read for
containerized vLLM processes. Raw command-line dumps are not printed. Common
API-key, token, and password arguments are redacted.

`metadata.json` stores each process's role, parsed fields, and sanitized command
in `inference_engines`. EngineCore processes are identified without repeating
the API-server configuration. llama.cpp output includes model path, context,
GPU-layer count, host, and port. Parser tests cover Docker-launched vLLM,
GLP/llama.cpp fields, and fallback configuration propagation.

## Storage and runtime state

The full compressed archive can exceed the 31 GiB `/tmp` tmpfs. Use a filesystem
with enough free space for the complete VRAM image and archive overhead. The
verified full archive was written to `/home/msuiche/dumpit-gpu-full-vram.tar.zst`
on the large NVMe filesystem, not to `/tmp`.

The vLLM service was restored after testing in the valid GLP-loaded,
alpha-0 state. This build requires `_glp_token_alpha` and cannot run with the
GLP path removed. `dumpit_gpu` is unloaded and the UVM reference count is 4.

## Verification and videos

Build checks use `-Wall -Wextra -Werror`. Q8 and format unit tests pass on local
and remote builds. A native differential test matched llama.cpp on 15,000 Q8
blocks across F32, F16, and BF16.

Publishable videos use full original model filenames, not aliases or subset
fixtures:

- `reports/videos/dumpit-demo-help.mp4`
- `reports/videos/dumpit-demo-acquisition.mp4`
- `reports/videos/dumpit-demo-self.mp4`
- `reports/videos/dumpit-demo-diff.mp4`

Source asciinema recordings and scripts are in `reports/videos/casts/` and
`reports/videos/scripts/`. Final rendered frames were reviewed in
`reports/videos/review/` for clipping, readability, incorrect status, and
human-readable output.
