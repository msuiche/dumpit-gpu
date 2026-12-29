# SafeTensors extraction from acquired VRAM

`dumpit-gpu --extract` reconstructs a source-layout SafeTensors file from the
`runtime.jsonl` manifest and numbered payload files produced by
`dumpit-gpu --hostram`. Extraction is offline: it does not open the engine,
GPU, NVIDIA driver, or DumpIt kernel module, and it has no Python dependency.

```sh
sudo ./dumpit-gpu --hostram /var/lib/dumpit-gpu/runtime
./dumpit-gpu --extract /var/lib/dumpit-gpu/runtime/runtime.jsonl \
  --output /var/lib/dumpit-gpu/model.safetensors
```

The output path must not already exist. A failed extraction removes its partial
file. The result is one standard SafeTensors file with a `format: pt` metadata
entry, source tensor names, dtypes, shapes, and contiguous data offsets.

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

A live scan of the validated EngineCore and its parent found no file-backed
checkpoint mappings, complete length-prefixed SafeTensors headers, or raw
`data_offsets`/`__metadata__` JSON strings. A physical-VRAM scan likewise found
no `data_offsets` signature. Therefore no original container header was
available to acquire in that process state. File-backed RAM, anonymous RAM,
allocator remnants, and VRAM are distinct provenance classes; a header recovered
from one of them must retain its mapping path and address rather than being
silently described as reconstructed metadata.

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
but original checkpoint identity cannot be claimed for those scalar values.

## Scope

The file contains model weights, not configuration, tokenizer data, activations,
KV cache, or proof of steering execution. Weight recovery and Activation-Space
Forensics remain separate evidence domains. Layout support is validated against
the captured engine/backend objects and their exact source implementations;
other quantization schemes require their own verified inverse operators.
