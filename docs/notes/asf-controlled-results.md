# Controlled Activation-Space Forensics results

## Controlled sequence

Five full physical VRAM snapshots were acquired from the same stock
`Muse-Glimmer-1.5-30B-NVFP4` revision on the RTX 5090. Engine settings were
identical except for GLP state: vLLM, BF16 KV cache, 65,536-token model limit,
temperature 0, and the same controlled prompt with a 1,024-token limit.

| Snapshot | Ground truth |
|----------|--------------|
| `t0-stock-active` | Stock inference, no GLP loaded |
| `t1-glp-loaded-disabled` | GLP loaded, no inference request |
| `t2-glp-active` | Controlled request with `glp_alpha=0.9` |
| `t4-glp-disabled` | Controlled request with `glp_alpha=0.0` |
| `t5-glp-idle` | Idle after the disabled request |

The GLP artifact contains 48 direction tensors, `direction.4` through
`direction.51`, with 6,656 FP32 values each. The stock checkpoint was not
modified. vLLM normalizes every direction before storing it.

Raw snapshots and acquisition sidecars remain on
`poneyexpress:/home/msuiche/asf/`. Reports, response JSON, metadata, and
analysis scripts are in `reports/asf/`.

## Snapshot findings

| Condition | Normalized GLP stack | Per-token alpha buffer |
|-----------|----------------------|------------------------|
| Stock active | Absent | No long `0.9` run |
| GLP loaded-disabled | 48/48 directions | `0.9` repeated 4,032 times |
| GLP active | 48/48 directions | `0.9` repeated 4,032 times |
| GLP disabled | 48/48 directions | Buffer changed to `0.0` |
| GLP idle | 48/48 directions | Buffer remains `0.0` |

The alpha buffer is at physical offset `0xd736e00` in all GLP-loaded snapshots.
All normalized direction signatures are at identical physical offsets across
T1, T2, T4, and T5. Examples:

- `direction.4`: `0x41e8a8000`
- `direction.26`: `0x41e9c6000`
- `direction.51`: `0x41eb0b000`

An initial raw-file signature scan found only 15 directions. No BF16-encoded
directions were found. Runtime-normalized signatures found all 48, explaining
the initial mismatch as normalization rather than missing or quantized data.

## Interpretation

A single snapshot reliably distinguishes stock from a GLP-loaded runtime. It
can also establish the alpha value currently stored in the per-token buffer.
It does not, by itself, establish that steering was applied to a particular
request: loaded-disabled and active snapshots both contain the same normalized
stack and `0.9` alpha buffer.

The temporal sequence is what separates loaded-disabled from active execution.
The disabled request then provides a separate, directly measurable state change
from `0.9` to `0.0` while the normalized directions remain resident. This is
configuration evidence, not proof that a particular activation was modified.

Checkpoint integrity cannot establish the computation that took place.

## Evidence separation

Artifact detection and weight integrity are independent observations. The ASF
signature scans establish that normalized GLP tensors are resident in physical
VRAM. They do not establish that model weights match disk, that a particular
request was steered, or that an activation was modified.

`dumpit-gpu --verify` compares complete mapped model-weight payloads against
the model's own files. `VERIFY OK` is explicitly scoped to those weights and
does not assess activation or steering execution. `dumpit-gpu --diff` likewise
reports weight-payload provenance, not behavioral provenance. GLP artifact
identification remains a separate ASF analysis.

Physical extent maps are runtime- and allocation-specific implementation
artifacts, not reusable model identities. They must be regenerated or validated
for each controlled runtime rather than treated as model properties.

## Full GLP-enabled weight verification

A separate instrumented GLP-enabled vLLM run captured the engine's exact
post-loading parameters after its normal Humming/CUTLASS/backend layout
processing. The instrument did not modify tensor values. A fresh full physical
VRAM snapshot was acquired from that same process. Automatic mapping used
64-byte candidate signatures and 512-byte allocation contexts for 1,090 scalar
parameters; every integrity decision compared complete payloads.

| Evidence | Result |
|----------|--------|
| Runtime parameters matched | 2,528 / 2,528 |
| Unmatched parameters | 0 |
| Complete parameter payload compared | 17,401,181,866 bytes |
| Direct safetensors tensors matched | 1,077 / 1,077 |
| Direct disk payload compared | 12,432,535,560 bytes |

The direct disk check includes fused language gate/up projections and fused
vision Q/K/V weights and biases. Backend-transformed parameters were compared
against the engine-generated post-load references. GLP steering tensors, rotary
caches, alpha buffers, and other non-parameter runtime buffers were excluded
from the weight set.

This proves that the GLP-enabled runtime's mapped model weights match the
expected on-disk/backend-derived payloads. It does not prove that steering was
or was not applied. Artifact presence and weight integrity remain independent
observations.

Evidence:

- `reports/asf/glp-postload-context-weight-verification.json`
- `reports/asf/glp-direct-postload-verification.json`
- `reports/asf/glp-postload-manifest.json`
- `reports/asf/scripts/sitecustomize.py`
- `reports/asf/scripts/verify_postload_weights.py`
- `reports/asf/scripts/verify_direct_postload.py`

After verification, the original container configuration was restored without
instrumentation and with GLP alpha 0. The service is healthy, `dumpit_gpu` is
unloaded, and the UVM reference count is 4. Removing the GLP path is not a valid
stock configuration for this build: its forward path requires
`_glp_token_alpha`.

## Activation and KV-cache analysis

A coarse projection test used the first 32 components of the normalized
`direction.4`, `direction.26`, and `direction.51` vectors. BF16 candidate blocks
were sampled every 1,024 bytes in 1 GiB regions, with FP64 dot products and
non-finite blocks excluded.

The largest active-stock `mean_abs` projection shifts were approximately:

- Layer 4: 0.000232
- Layer 26: 0.000166
- Layer 51: 0.000162

These shifts do not provide a statistically defensible activation-only
classifier. They are small relative to the variation across prompts and memory
regions, and only one controlled prompt was tested. No robust KV-cache
persistence claim is made.

The disabled and idle snapshots produced identical regional projection
statistics, consistent with no additional inference work after the disabled
request completed. This does not establish that steering-influenced cache state
was retained or eliminated.

## Next experiments

- Map KV-cache allocations explicitly with authorized engine telemetry instead
  of scanning the entire VRAM image.
- Use a prompt series before, during, and after steering, with held-out prompts
  for false-positive measurements.
- Measure per-layer residual projections during active prefill/decode rather
  than relying only on cache state.
- Repeat across quantization, CUDA graph modes, reasoning modes, tensor
  parallelism, llama.cpp, SGLang, and MLX.
- Compare against signed steering-configuration records to separate trustworthy
  runtime attestation from physical activation evidence.

Evidence:

- `reports/asf/artifact-scan.json`: raw FP32 signature results.
- `reports/asf/artifact-scan-bf16.json`: BF16 signature results.
- `reports/asf/artifact-scan-normed.json`: all 48 normalized directions.
- `reports/asf/alpha-scan-summary.json`: canonical alpha-state summary.
- `reports/asf/projection-scan.json`: regional BF16 projection statistics.
- `reports/asf/*-response.json`: controlled request and response records.
- `reports/asf/scripts/`: capture and analysis code.
