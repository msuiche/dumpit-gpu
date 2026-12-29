# Metadata-guided AutoMap for transformed weights

## Result

DumpIt GPU implements exact metadata-guided mapping for transformed weights without
payload-signature fallback:

```text
Engine parameter/storage GPU VA
  -> process UVM file and VA space
  -> external VA range and uvm_ext_gpu_map_t
  -> exact page-table range and Blackwell VER3 PTE
  -> physical VRAM extents
  -> complete payload comparison through the copy engine
```

The inference framework owns tensor semantics and backend layout. CUDA/UVM/RM own
virtual reservations, allocation handles, physical backing, and translation. The
driver does not know parameter names or Humming/Marlin/CUTLASS layout semantics.

## Implementation

- `dumpit_gpu.c`: `DUMPIT_GPU_IOC_TRANSLATE`, UVM file/range locking, exact external
  map traversal, VID/SYS table reads, Blackwell PTE decoding, physical extent
  coalescing.
- `tools/runtime_map.c`: runtime manifest parsing, namespace-to-host PID identity,
  per-tensor translation, complete payload verification, base-reference provenance,
  per-layer and full-extent JSON reporting.
- `tools/connectors/vllm_sitecustomize.py`: optional authorized post-load connector
  for parameter names, exact transformed payloads, storage addresses, GPU UUID, and
  process identity.
- `tools/test_translate.c`: low-level full-payload translation test.

No signature matching, VA-contiguity assumptions, or size-only tensor attribution is
used. Unsupported, nonresident, system, peer, stale, and unmapped records are
reported rather than scanned for substitutes.

## Validated evidence

- Ordinary CUDA tensor: one 2 MiB mapping; 4,194,304 bytes matched.
- Reverse-mapped CUDA VMM: eight discontinuous 2 MiB extents; 16,777,216 bytes
  matched.
- vLLM post-layout model: 2,528/2,528 parameters matched; 17,401,181,866 bytes
  compared; zero unmapped.
- Provenance control: one changed byte in
  `model.layers.0.self_attn.o_proj.weight`; 1 changed, 2,527 unchanged, zero
  unmapped; full 17,401,181,866-byte comparison.

The detailed structures, source functions, PTE fields, debugging evidence, UAPI,
and reproduction steps are in `docs/uvm-va-to-physical.md`.

## Current boundaries

The current translator targets external device allocations on Blackwell with the
exact UVM `srcversion` check. It does not claim managed-UVM migration support or
translate system/peer apertures as local VRAM. A driver update requires matching
sources and new controlled validation.

Weight integrity remains distinct from Activation-Space Forensics. Exact parameter
translation does not prove whether GLP or another activation-space intervention
executed.
