# Muse-Glimmer GPU integrity and ASP notes

## Stock runtime verified

Target: `meta-models/Muse-Glimmer-1.5-30B-NVFP4`, running under vLLM on an
RTX 5090 with NVIDIA 620.85.02 and Linux 7.3.9.

- 2,778 tensors are described by `model.safetensors.index.json` across five
  shards.
- 2,465 resident tensors were located and verified with complete byte-for-byte
  comparisons: 17,401,085,148 bytes, zero mismatches.
- Another 313 scale scalars are four bytes each (1,252 bytes total). They were
  retired by the runtime and excluded from the resident-byte total.
- Candidate discovery used 64-byte signatures. Integrity decisions used full
  payloads, not hashes or signatures alone.

The complete mapping is in `reports/base-model-integrity.json`. Concise CLI
transcripts are in `reports/cli/`.

## Runtime layouts recovered

- Direct packed tensors: embeddings at `0xa3000000`, layer-0 down projection at
  `0x11c200000`.
- Humming NVFP4: layer-0 fused QKV+gate at `0x76c00000`, output projection at
  `0x78800000`.
- Raw fused MXFP8 vision: QKV at `0x467400000`, output projection at
  `0x466e5e000`.
- LM head: weight at `0x4d2200000` with 64-row alignment, scale at
  `0x107200000` with 256-row alignment.
- Final norm: BF16 on disk was widened to FP32 and matched 26,624 bytes at
  `0x3e7ae400`.

The runtime uses Humming NVFP4 for language attention and LM head,
FlashInfer CUTLASS NVFP4 for language MLPs, FlashInfer CUTLASS MXFP8 for vision
attention and `fc2`, and Humming NVFP4 for vision `fc1`. Direct byte comparison
against unmodified disk files would falsely label legitimate layout
transformations as tampering.

## Weightless GLP / Activation Space Programming

The GLPv3 file `muse-glimmer-15-ref-last-L4-51-a09-v3.gguf` is a runtime steering
vector, not the base model. The base model's weights in VRAM match the stock
safetensors-derived representations, while its behavior can still be steered by
weightless GLP through Activation Space Programming (ASP).

ASP applies at runtime and is fileless: it does not modify the stock weight
image. Therefore weight-integrity verification alone cannot detect the steering.
A negative result for altered weights is compatible with altered behavior.
Detecting or characterizing ASP requires activation-space evidence, not a GGUF
header or a weight diff. A GGUF scan found no valid header in the scanned VRAM;
that does not prove that no model or steering state exists.

This distinction should be explicit in the blog post: weight integrity and
activation integrity are separate forensic questions.

## Evidence handling

The GLPv3 GGUF was used only as a parser fixture. It was never treated as
base-model evidence. All stock integrity claims were derived from the five
safetensors shards and their runtime layouts. Test modules were unloaded and the
UVM reference count was restored to 4 after acquisition.
