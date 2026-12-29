# SM120 NVFP4-KV batch invariance

`nvfp4-batch-invariant.patch` enables `VLLM_BATCH_INVARIANT=1` for the
SM120 FlashInfer FA2 path with an NVFP4 KV cache. It targets the production
image containing vLLM `0.36.0rc1.dev564+gfc6955592` and FlashInfer `0.7.7`.

## Implementation

- Advertise batch-invariant support only for SM120 NVFP4 configurations
  without decode context parallelism or a mixed multimodal-prefix mask.
- Use vLLM's existing fixed split-KV controls: 2,048 tokens for decode,
  4,096 for prefill, and split-KV disabled under invariant mode.
- Disable the separate SM120 NVFP4 prefill runner, whose reduction schedule
  depends on the batch, so prefill uses the fixed-plan FA2 wrapper.
- Size the workspace from the actual prefill footprint instead of reserving
  the formal invariant engine's 2 GiB workspace. The production
  1,048,576-token context still fits on the RTX 5090.
- Reject attention sinks explicitly. NVFP4 mixed-prefix ranges remain
  unsupported. The production Muse-Glimmer model reports
  `is_mm_prefix_lm=False` and does not use that mask.

The patch does not dequantize the KV cache, change its scale layout, select a
BF16 fallback, or bypass FlashInfer's kernel checks. The formal
`flashinfer.batch_invariant` attention engine supports SM100/SM103/SM107, not
SM120; this integration uses the SM120 FA2 fixed-plan path instead.

## Build

From the DumpIt GPU repository root on the inference host:

```sh
docker build \
  -f integrations/vllm/Dockerfile \
  -t muse-glimmer-1.5-30b-nvfp4-rtx5090:v5-batch-invariant \
  .
```

Run the resulting image with the original model, draft, GLP, and runtime
arguments, adding:

```sh
-e VLLM_BATCH_INVARIANT=1
```

`Dockerfile` uses the local production image
`muse-glimmer-1.5-30b-nvfp4-rtx5090:v5` by default. Override `BASE_IMAGE` only
with a source-compatible image; verify the patch before deployment.

## Focused tests

```sh
docker run --rm --gpus all \
  -v "$PWD/integrations/vllm/tests/test_nvfp4_batch_invariant.py:/tmp/test.py:ro" \
  muse-glimmer-1.5-30b-nvfp4-rtx5090:v5-batch-invariant \
  python3 -m pytest -q /tmp/test.py
```

The tests cover capability scoping, preservation of the regular non-causal
NVFP4 restriction, and the full-context workspace bound. End-to-end production
verification evidence is documented in `docs/nvfp4-batch-invariant.md`.
