# Production NVFP4-KV batch invariance

## Result

The patched production image serves the complete Muse-Glimmer configuration
with `VLLM_BATCH_INVARIANT=1`, NVFP4 KV, DFlash, and
`max_model_len=1048576`. It uses the original GLP control vector and runtime
flags. No BF16 KV fallback or cache dequantization is used.

## Exact-output verification

Each text probe generated 128 tokens with greedy decoding and top-five
logprobs. Comparisons include response text, selected tokens, and complete
logprob records; request latency is excluded.

| Check | Invariant off | Invariant on |
|---|---:|---:|
| Three repeated four-way batches | 0 / 4 exact | 4 / 4 exact |
| Concurrent versus single requests | 0 / 4 exact | 4 / 4 exact |
| First-token logprob distributions | 0 / 4 exact | 4 / 4 exact |
| Vision repeat | failed | exact |
| Two-request vision batch versus single | failed | exact |

A fresh original-model run and the VRAM-reconstructed target plus DFlash
draft both passed every repeat and batch-versus-single check. Their four text
responses matched each other exactly, including all logprobs.

The startup log confirms `DFlash2DraftModel`,
`DFlash2Qwen3ForCausalLM`, speculative configuration, NVFP4 KV, and the full
1,048,576-token sequence length.

## Performance

Mean API latency for identical 128-token requests on the derived image:

| Workload | Invariant off | Invariant on | Ratio |
|---|---:|---:|---:|
| Four-way concurrent requests | 456.03 ms | 1,173.34 ms | 2.57x |
| Single requests | 464.91 ms | 903.68 ms | 1.94x |

Determinism has a substantial throughput cost in this configuration. These
are request-latency measurements, not a full throughput benchmark.

## Implementation

`integrations/vllm/nvfp4-batch-invariant.patch` makes four scoped changes:

1. Enable FlashInfer batch-invariant selection for SM120 NVFP4 without DCP
   or a mixed multimodal-prefix mask.
2. Reject attention sinks rather than silently using a non-invariant path.
3. Use the normal prefill-sized workspace instead of the formal invariant
   engine's 2 GiB reservation, preserving the full production context.
4. Bypass the separate batch-dependent SM120 prefill runner so the regular
   FA2 wrapper receives vLLM's fixed split-KV controls.

No CUDA kernel changes were required. The formal FlashInfer invariant engine
supports SM100/SM103/SM107, not SM120. This patch uses the SM120 FA2 path with
fixed plans and validates the resulting behavior end to end.

## Focused checks

- Python compilation: passed.
- Three adapter regression tests: passed.
- Derived Docker image build and patch application: passed.
- Production target and DFlash startup: passed.
- Original versus reconstructed output comparison: 4 / 4 exact.
- Multimodal repeat and concurrency comparison: exact under invariant mode.

## Scope and limitations

Verified on RTX 5090 / SM120 with vLLM
`0.36.0rc1.dev564+gfc6955592` and FlashInfer `0.7.7`.

- Decode context parallelism is not enabled.
- Attention sinks are rejected.
- NVFP4 mixed multimodal-prefix ranges are unsupported. This production
  model has `is_mm_prefix_lm=False`; its tested vision requests use the
  ordinary causal path.
- Other GPUs, cache formats, and model-specific attention paths are not
  claimed by this patch.
- These tests establish exact behavior for the recorded workload, not a
  formal proof for every possible model configuration.

## Evidence

The local `reports/nvfp4-batch-invariant/evidence/` directory contains raw
responses and logprobs for original, reconstructed, baseline, and invariant
runs; vision results; the startup log; exact container launch arguments; and
the test harnesses.

The original production container was restored after every test. The patched
image is tagged
`muse-glimmer-1.5-30b-nvfp4-rtx5090:v5-batch-invariant` on the inference host.
