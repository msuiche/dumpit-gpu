# SafeTensors extraction from acquired VRAM

`dumpit-gpu --hostram` is the complete acquisition command: it discovers the
engine, recovers host-RAM tensor metadata, acquires physical VRAM payloads,
verifies the captured tensors, and automatically reconstructs
`OUTPUT_DIRECTORY/model.safetensors`. A successful invocation reports both
`VERIFY OK` and `EXTRACT OK`; no second command is required.

```sh
sudo ./dumpit-gpu --hostram /var/lib/dumpit-gpu/runtime
# Creates /var/lib/dumpit-gpu/runtime/runtime.jsonl and
# /var/lib/dumpit-gpu/runtime/model.safetensors automatically.
```

The result is one standard SafeTensors file with a `format: pt` metadata entry,
source tensor names, dtypes, shapes, and contiguous data offsets.

## Optional offline re-extraction

`dumpit-gpu --extract` reconstructs another source-layout SafeTensors file from
an existing `runtime.jsonl` manifest and its numbered payload files. It does not
repeat acquisition or open the engine, GPU, NVIDIA driver, or DumpIt kernel
module, and it has no Python dependency. Use a new output path because the
output must not already exist:

```sh
./dumpit-gpu --extract /var/lib/dumpit-gpu/runtime/runtime.jsonl \
  --output /var/lib/dumpit-gpu/model-offline.safetensors
```

A failed extraction removes its partial file.

For exact original shard recovery, start the same binary before the engine
restart:

```sh
sudo dumpit-gpu --hostram --capture-load /var/lib/dumpit-gpu/exact-runtime
# Restart vLLM while the watcher is active. The same invocation then writes
# exact-runtime/model.safetensors and exact-runtime/original-shards/.
```

The load watcher captures original SafeTensors headers and pre-transform scales
through `/proc/PID/mem` while the loader has file-backed mappings. It records
PID, mapping path, virtual address, header hash, and every captured scale's RAM
address. After ten quiet seconds with no checkpoint mappings, normal host-RAM
metadata recovery and physical VRAM acquisition proceed. The pure-C watcher has
no Python dependency and does not read checkpoint files directly.

When `load-evidence/` is present, extraction also writes `original-shards/`
beside the consolidated output. Original raw header bytes, filenames, tensor
order, and offsets come from load-time RAM; original FP32 scale bits come from
the same mappings; remaining tensor payloads come from the VRAM reconstruction.
The writer requires contiguous, nonoverlapping source ranges and fails closed on
missing or inconsistent evidence. Each model root requires its own acquisition
and load window.

## Acquisition evidence

Each successful host-RAM tensor record contains:

- engine parameter name and post-layout dtype, shape, and strides;
- GPU VA, storage VA, storage offset, and complete VRAM payload;
- every UVM physical extent as `gpu_va`, `physical_offset`, and `length`;
- TensorImpl, StorageImpl, and Python-object provenance.

Physical discontinuities are preserved. The extractor reads the numbered
payloads; it does not reinterpret GPU-VA-contiguous storage as physically
contiguous or search for tensor signatures.

The runtime manifest labels evidence origins explicitly. Tensor metadata and
CPython object addresses come from host RAM through `/proc/PID/mem`; tensor
payloads come from GPU VRAM through UVM translation and the recorded physical
extents. The SafeTensors container is regenerated, not represented as an
acquired original header. Per-tensor `metadata_origin` and `payload_origin`
fields preserve this distinction when records are moved or analyzed separately.

A post-load scan of the validated EngineCore and its parent found no file-backed
checkpoint mappings, complete length-prefixed SafeTensors headers, or raw
`data_offsets`/`__metadata__` JSON strings. A physical-VRAM scan likewise found
no `data_offsets` signature. Therefore original container headers cannot be
recovered after initialization in that process state. The second-run load
capture above recovers them during the transient mapping window instead.
File-backed RAM, anonymous RAM, allocator remnants, and VRAM are distinct
provenance classes; a header recovered from one of them retains its mapping path
and address rather than being silently described as reconstructed metadata.

The host scanner overlaps adjacent read chunks by one `TensorImpl`. Candidates
whose payload ends in the overlapped prefix are recovered there, while fully
preceding candidates are skipped. This prevents rare omitted parameters at
chunk boundaries and preserves their exact object addresses.

## Source reconstruction

The extractor maps runtime module names back to checkpoint names and splits
fused projections:

| Runtime tensor | Recovered source tensors |
|---|---|
| `qkv_gate_proj` | `q_proj`, `k_proj`, `v_proj`, `gate_proj` |
| `gate_up_proj` | `gate_proj`, `up_proj` |
| vision/draft `qkv_proj` | `q_proj`, `k_proj`, `v_proj` |

Gate/up partitions are equal, as are vision and draft Q/K/V partitions. Draft
`DFlash2Qwen3ForCausalLM` records use their checkpoint namespace without the
target model's `model.language_model` prefix. Derived attention scales, context
projections, mask embeddings, and runtime-only input scales are not emitted as
checkpoint tensors. For the fused
language attention layer, O-projection input size determines Q size, gate
matches Q, and K/V divide the remaining rows equally. The corresponding scale
and bias tensors use the same row boundaries.

Validated inverse operators in `tools/weight_layout.c` cover:

- Humming W4A16 64×64-tile weight repacking, including packed FP4 nibbles;
- Humming transposed 64-element scale permutation;
- CUTLASS 128-row/four-group block-scale swizzling;
- Humming 32-element bias permutation;
- BF16-to-FP32 norm promotion where the original BF16 bits are recoverable.

Vocabulary and alignment padding is removed only where the matrix dimensions
prove the original extent. Embedding payloads remain direct. Unknown or
inconsistent layouts fail closed rather than producing mislabeled tensors.

Deterministic round-trip tests live in `tests/test_weight_layout.c`. Full-model
validation additionally compares every extracted name, shape, dtype, and
payload byte against the independent source checkpoint.

## Runtime values versus original checkpoint bytes

The output represents the acquired live model. It is not always a byte-for-byte
copy of the checkpoint that was loaded. This is not a second quantization of the
model: the source was already NVFP4-quantized and all recovered matrix payloads
are exact. The observed precision loss is limited to FP32 scalar scales:

- Some backend preparation computes `1 / weight_global_scale` and then takes a
  reciprocal again. In the validated NVFP4 model, 23 FP32 global scales differ
  from their checkpoint values by exactly one ULP. For all 23, two adjacent FP32
  source values produce the acquired runtime value. The surviving reciprocal
  does not disambiguate them. The extractor preserves the acquired runtime
  values rather than guessing adjacent original floats.
- If a fused original global-scale record is absent, the derived shared global
  scale is used for each fused source partition. This reproduces runtime
  semantics; unequal discarded per-partition originals cannot be inferred.

These boundaries apply to scalar scales, not to the recovered matrix payloads.
Signatures and small hashes are never used as integrity proof.

## Validated full-model result

The RTX 5090/Muse NVFP4 acquisition recovered 2,527 runtime records with zero
unmapped tensors and a physical-extent list on every record. Extraction produced
2,778 source tensors: 311 inverse Humming weights, 717 inverse scale tensors,
and 1,699 direct tensors.

Independent comparison against the five source shards verified:

- all 2,778 source names, shapes, and dtypes;
- 2,755 complete payload matches;
- 23 runtime-derived global scales, each exactly one ULP from the source;
- 17,401,086,400 compared payload bytes;
- no other differing payloads.

The reconstructed file's SHA-256 is
`be60530e98e896ad09badb3d119e633a81522ac7cc635982dd8e1c9e530ea78c`.
The canonical original and reconstructed tensor-stream hashes differ because of
the 23 documented one-ULP runtime values; the complete byte comparison above
identifies every difference rather than treating a file hash as integrity proof.

The DFlash draft acquisition recovered 196 runtime records with zero unmapped
tensors. Extraction produced all 153 source tensors with matching names,
shapes, and dtypes: 144 complete payload matches and nine one-ULP FP32 global
scales. Its 1,870,224,520-byte file has SHA-256
`ccf6b815e06e9ff056067b9728fc83814b5cc95bf7a88ca8a393bb099521f5b4`.
Together, the validated production target and draft contain 2,899 exact tensor
payloads and 32 documented one-ULP runtime scales, with no other differences.
All 32 have two valid preimages under the engine's reciprocal round-trip; none
of their original bit patterns occurs in a census of 1,121 live FP32 scalar
`TensorImpl` objects. Exact live-model reconstruction is therefore verified,
but original checkpoint identity cannot be claimed from post-load state alone.

The second-run capture recovered all 32 original values from file-backed RAM:
23 target and nine draft scales, with zero missing or mismatched values. It
captured six raw headers and 504 original `weight_scale_2` values in total.
Using those RAM artifacts with the VRAM-derived payloads produced all six
original files byte-for-byte. Full-file SHA-256 results:

| Reconstructed file | SHA-256 |
|---|---|
| `model-00001-of-00005.safetensors` | `577b775ce43d7b3d25bc5e4ee0e7d816ec7ad5c0c9228e1381c6c8bb4c426ebc` |
| `model-00002-of-00005.safetensors` | `902df414111bb503977d1f9b37543d4bd4e97790344dfe4729e61f0952cb383d` |
| `model-00003-of-00005.safetensors` | `e7f1b594a42bf44e5777fd34736b5825ce87b7625dbc70d1577d95623d8dfddd` |
| `model-00004-of-00005.safetensors` | `8d18a0b35eaf0d2d4a0cb6d1bc4a5b5642e4659ae7e1e5b275006110d1aa8b4b` |
| `model-00005-of-00005.safetensors` | `331a47e37b049a1bc10e1c37bcc30ae8558046618ec048a491d5fac7f3fad32b` |
| draft `model.safetensors` | `afc273ea55477d3a64e32082ad3b06f4b55004146d4f7e96e4f990eef0a07cfe` |

The source files were used only for the final independent hash and full-byte
comparisons, not as extractor inputs.

## Scope

The file contains model weights, not configuration, tokenizer data, activations,
KV cache, or proof of steering execution. Weight recovery and Activation-Space
Forensics remain separate evidence domains. Layout support is validated against
the captured engine/backend objects and their exact source implementations;
other quantization schemes require their own verified inverse operators.
