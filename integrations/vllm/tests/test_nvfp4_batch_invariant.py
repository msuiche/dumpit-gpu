# SPDX-License-Identifier: Apache-2.0
"""vLLM/FlashInfer SM120 NVFP4 batch-invariant adapter tests."""

from types import SimpleNamespace

import torch

import vllm.v1.attention.backends.flashinfer as flashinfer_backend
from vllm import envs
from vllm.v1.attention.backends.flashinfer import (
    FlashInferBackend,
    FlashInferMetadataBuilder,
)
from vllm.v1.kv_cache_interface import KVCacheLayout


def config(cache_dtype="nvfp4", mm_prefix=False, dcp=1):
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        model_config=SimpleNamespace(is_mm_prefix_lm=mm_prefix),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
    )


def test_sm120_nvfp4_capability_is_scoped(monkeypatch):
    monkeypatch.setattr(
        flashinfer_backend.current_platform,
        "is_device_capability_family",
        lambda family: family == 120,
    )
    monkeypatch.setattr(
        flashinfer_backend,
        "get_current_vllm_config_or_none",
        lambda: config(),
    )
    assert FlashInferBackend.supports_batch_invariance()

    for incompatible in (
        config(cache_dtype="auto"),
        config(mm_prefix=True),
        config(dcp=2),
    ):
        monkeypatch.setattr(
            flashinfer_backend,
            "get_current_vllm_config_or_none",
            lambda incompatible=incompatible: incompatible,
        )
        assert not FlashInferBackend.supports_batch_invariance()


def test_sm120_fixed_plan_uses_normal_workspace_size(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setattr(
        flashinfer_backend.current_platform,
        "is_device_capability_family",
        lambda family: family == 120,
    )
    metadata = FlashInferMetadataBuilder.__new__(FlashInferMetadataBuilder)
    metadata._workspace_buffer = None
    metadata.nvfp4_fa2 = True
    metadata.max_num_batched_tokens = 4032
    metadata.num_qo_heads = 48
    metadata.head_dim = 128
    metadata.device = torch.device("cuda")

    workspace = metadata._get_workspace_buffer()
    estimated = 4032 * 48 * 128 * 16
    assert workspace.numel() >= estimated
    assert workspace.numel() < 1024 * 1024 * 1024


def test_regular_mode_keeps_nvfp4_noncausal_rejection(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    metadata = FlashInferMetadataBuilder.__new__(FlashInferMetadataBuilder)
    metadata._get_workspace_buffer = lambda: workspace
    metadata.cache_config = SimpleNamespace(
        get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLNHC
    )
    metadata.use_dcp = False
    metadata.has_sinks = False
    metadata.is_kvcache_nvfp4 = True
    metadata._noncausal_prefill_wrapper = None

    try:
        metadata._get_prefill_wrapper(causal=False)
    except NotImplementedError as error:
        assert "NVFP4 KV cache" in str(error)
    else:
        raise AssertionError("regular non-causal NVFP4 unexpectedly changed behavior")
