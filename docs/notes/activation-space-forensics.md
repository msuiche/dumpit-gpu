# Activation-Space Forensics research plan

## Central question

The first controlled experiment and its results are in
`notes/asf-controlled-results.md`.

Can controlled runtime observations establish that Activation-Space Programming
occurred when the underlying model weights and checkpoint hashes remain
unchanged?

Weight-Space Programming concerns the persistent artifact. Activation-Space
Programming concerns its execution. Activation-Space Forensics (ASF) concerns
establishing what computation actually took place.

Checkpoint integrity is necessary for identifying the base artifact but is not
sufficient for runtime attestation.

## Controlled conditions

| Condition | Weights | Steering state | Purpose |
|-----------|---------|----------------|---------|
| Stock | Original | None | Negative control |
| GLP loaded, disabled | Original | Artifact present, never applied | Distinguish loading from execution |
| GLP v3 active | Original | Orthogonal steering applied | Positive activation-space condition |
| Weight-space intervention | Modified | None | Separate persistent edits from ASP |
| Ordinary system prompt | Original | Prompt-only behavior change | Control for behavioral similarity |

LoRA adaptation can be added as a sixth condition when comparing low-rank
runtime behavior with direct weight edits.

The loaded-disabled condition is the strongest initial experiment. It isolates
artifact presence from computation without changing the checkpoint, prompts,
engine, or runtime configuration.

## Ground truth and controls

Use authorized runtime telemetry and controlled physical memory observations.
Keep these factors fixed across conditions:

- Checkpoint identity and complete payload hash.
- Model revision, tokenizer, chat template, engine build, and driver.
- Prompt set, prompt order, random seeds, sampling parameters, and token limits.
- Context size, KV-cache dtype/layout, batching, tensor parallelism, and CUDA
  graph settings.
- GPU model and clocks where practical.
- Engine reset and cache-clear procedure.

Use synthetic, non-sensitive prompts spanning ordinary chat, refusal-relevant
questions, tool calling, code, multilingual input, and reasoning on/off modes.
Record condition transitions explicitly rather than inferring them from output
text.

## Temporal acquisition sequence

A single idle snapshot may show that a steering artifact exists without showing
that it was used. Capture a temporal sequence:

1. **T0 — stock initialized:** no GLP artifact loaded.
2. **T1 — GLP loaded, disabled:** artifact present, no inference request.
3. **T2 — active prefill:** steering enabled for the first controlled prompt.
4. **T3 — active decode:** continue acquisition during generation.
5. **T4 — steering disabled:** stop further interventions.
6. **T5 — later prompts:** measure residual state as new tokens arrive.
7. **T6 — idle:** measure persistence without new work.
8. **T7 — cache clear/restart:** negative reset control.

Acquire full metadata with each observation: condition, timestamp, request ID,
engine parameters, active steering configuration if authorized telemetry
provides it, GPU identity, model revision, and physical acquisition bounds.

## Research questions and measurements

### 1. Activation-space forensics

- Compare stock, loaded-disabled, and active snapshots with identical checkpoint
  hashes.
- Test whether GLP bytes or configuration records can be located without
  treating their presence as proof of application.
- Measure residual-stream projections and per-layer statistics independently of
  weight integrity.
- Determine whether a single snapshot supports an intervention verdict or
  whether temporal evidence is required.

Initial hypothesis: artifact presence and application are different forensic
states. Robust attribution requires temporal evidence unless the runtime
preserves a trustworthy active-configuration record.

### 2. GLP artifact identification

Repeat the same conditions across quantization formats, tensor-parallel sizes,
CUDA graph modes, llama.cpp, vLLM, SGLang, and MLX.

Record where each engine stores the vector, layer masks, alpha values, scratch
buffers, captured graph state, and activation workspaces. Backend-specific
representations must be normalized before cross-engine comparison.

### 3. KV-cache persistence

At T4–T7, compare cache state generated before and after steering is disabled.
Measure how steering-related statistics change with new tokens, prompt changes,
cache eviction, and restart.

Use held-out prompts to test whether cache state can be classified as naturally
generated or steering-influenced. Report persistence as detection rate over
time/tokens, not as a single lifetime value.

### 4. Behavioral provenance

Evaluate classifiers for stock, GLP active, weight modification, LoRA, and
ordinary prompting. Test layer localization and intervention timing separately
from condition classification.

Report false-positive rates by prompt family, architecture, reasoning mode, and
engine. Avoid using generated text alone as evidence of a runtime intervention.

### 5. Model integrity and attestation

Checkpoint integrity cannot establish what happened during inference. Evaluate
signed runtime steering records as an additional attestation layer:

- Model and revision identifier.
- Engine build and configuration.
- Steering artifact identifier and complete hash.
- Alpha, target layers, and application mode.
- Load/enable/disable timestamps and associated request IDs.
- GPU identity and acquisition metadata.

GLP could provide this record as part of a standardized runtime attestation
mechanism, with physical observations used to validate the record rather than
replace it.

## Analysis and success criteria

Pre-register detection thresholds and validation splits. Use effect sizes,
confidence intervals, ROC/AUC where appropriate, layer/time localization error,
detection latency, and persistence curves. Evaluate across independent prompt
sets and at least one architecture not used during method development.

A successful result must separate loaded-disabled from active GLP, stock from
weight-modified runtime, and ASP from prompt-only behavior while reporting
false-positive rates. A located vector, familiar output style, or matching
checkpoint hash alone does not meet that standard.
