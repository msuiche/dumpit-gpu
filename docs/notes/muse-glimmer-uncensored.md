# Muse-Glimmer uncensored runtime comparison

## Definitive result

The low-rank structure and layer-span analysis is in
`notes/muse-glimmer-delta-structure.md`.

The uncensored runtime does contain identifiable weight edits. Exact Q8_0
payload comparison against stock BF16-derived references found **76 changed
matrices**, concentrated in **layers 7–44 inclusive**:

- `blk.N.attn_output.weight`
- `blk.N.ffn_down.weight`

Every layer in that range has exactly those two changed matrices. Layers 0–6
and 45–51 have no Q8_0-observable matrix changes. The other six matrix types in
layers 7–44 also match their stock-derived payloads. The LM head matches, and
all 209 compared norm vectors match exactly.

| Result | Count |
|--------|------:|
| Complete tensor payloads compared | 626 |
| Bytes compared | 28,170,907,648 |
| Weight matrices | 417 |
| Matrices matching stock-derived Q8_0 | 341 |
| Matrices with different Q8_0 payloads | 76 |
| Norm vectors matching exactly | 209 / 209 |

“Unchanged” here means equality with the stock-derived Q8_0 runtime payload. It
does not prove equality of the original BF16 values below Q8_0 quantization
resolution. For the 76 changed matrices, the live runtime payloads differ from
the stock-derived payloads directly; this is not a hash or quantization-noise
inference.

The token embedding was not located as a direct runtime tensor and is excluded.
The compared GGUF contains no vision tensors.

## Numeric magnitude of the edits

Q8_0 dequantization provides a low-noise numeric measurement. Untouched layer-0
controls have relative RMSE from 0.005479 to 0.005718 against stock BF16. The
untouched LM head has relative RMSE 0.005553.

| Changed component | Minimum | Median | Maximum |
|-------------------|--------:|-------:|--------:|
| `attn_output.weight` relative RMSE | 0.017817 | 0.025141 | 0.031937 |
| `ffn_down.weight` relative RMSE | 0.018866 | 0.024890 | 0.030855 |

Layer 26 has the largest combined relative RMSE across its two edited matrices:
0.031042, with cosine 0.999518. Layers 27 and 25 follow at 0.030032 and 0.029582.

## Why the first comparison did not isolate the edits

The initial comparison used stock NVFP4 against uncensored Q4_K_M. It showed
that all 626 tensors differed numerically, including all 417 matrices, but
independent NVFP4 and Q4_K_M rounding dominated RMSE. It could rank deviations
but could not attribute them reliably to weight edits.

The model card identifies the original BF16 checkpoint as the uncensored
release's source. Comparing Q4_K_M against original BF16 removed the NVFP4
rounding term and made 188 norm vectors exactly equal; the other 21 differed
only at floating-point rounding scale. Aggregate matrix comparisons still
retained Q4_K_M quantization noise and an unpublished importance matrix.

Q8_0 resolves that ambiguity. llama.cpp's `quantize_q8_0()` explicitly ignores
its importance-matrix argument and calls the deterministic reference row
quantizer. Stock BF16 values were therefore quantized to Q8_0 and compared with
the complete live Q8_0 runtime payloads. Layer 0 first validated the method:
all eight matrices and four norms matched byte-for-byte. The full comparison
then isolated the 76 changed matrices.

The uncensored GGUF payload was not used as a comparison reference. Candidate
signatures were used only for physical discovery. An independent mapper using
stock norms and runtime VRAM recovered all 209 norm anchors at identical
physical offsets, with zero anchor RMSE in the Q8 capture. The exact reference
payloads were generated from stock BF16, not read from the uncensored GGUF.

## Acquisition

The uncensored Q8_0 server used 28,544 MiB of VRAM with a 256-token context.
`dumpit-gpu` acquired 33,731,706,880 physical VRAM bytes to
`poneyexpress:/home/msuiche/uncensored-q8-runtime.vram`.

The earlier Q4_K_M capture remains at
`poneyexpress:/home/msuiche/uncensored-runtime.vram`.

## Evidence

Definitive Q8_0 results:

- `reports/uncensored/uncensored-q8-exact-summary.{json,csv,txt}`: exact
  per-layer edit map and changed tensor list.
- `reports/uncensored/uncensored-q8-exact-diff.jsonl`: complete per-tensor
  payload comparisons.
- `reports/uncensored/uncensored-q8-changed-numeric.jsonl`: numeric deltas for
  the 76 changed matrices plus controls.
- `reports/uncensored/uncensored-q8-runtime-map.json`: compact physical map.
- `reports/uncensored/uncensored-q8-stock-anchors.json` and
  `uncensored-q8-stock-anchor-validation.json`: independent mapping proof.
- `reports/cli/uncensored-q8-exact.txt`: runtime health, VRAM use, and exact
  comparison summary.
- `reports/uncensored/compare_q8_exact.py` and `summarize_q8_exact.py`:
  comparison and reporting code.

Earlier quantization-noise analyses are preserved as
`uncensored-full-diff.jsonl`, `uncensored-layer-summary.*`, and
`uncensored-bf16-*`. They are supporting evidence, not the final edit map.

The stock vLLM service was restored through its project `start.sh`. `/health`
and `/v1/models` passed during startup on port 8032. The new container is
`muse-glimmer-1.5-8032-448144`. `dumpit_gpu` is unloaded and the UVM reference
count is 4 with vLLM running.
