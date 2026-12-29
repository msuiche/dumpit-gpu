# Connector-free host-RAM metadata recovery

`dumpit-gpu --hostram` discovers the running vLLM `EngineCore` and recovers
parameter names, post-layout tensor metadata, GPU virtual addresses, and
complete physical payloads without instrumenting the inference engine. The
optional vLLM connector is validation evidence only. Acquisition and complete
self-integrity verification run in the same invocation:

```sh
sudo ./dumpit-gpu --hostram /var/lib/dumpit-gpu/stock-runtime
```

No PID argument is required. `--pid` selects an engine only when discovery
finds multiple `EngineCore` processes. If the output directory is omitted,
DumpIt chooses a timestamped directory. GPU index 0 is the default; `--gpu` and
`--index` provide explicit multi-GPU selection. When one engine owns multiple
model graphs, `--model-index N` selects a root by descending named-tensor
count. The validated DFlash target is index 0 and its draft model is index 1:

```sh
sudo ./dumpit-gpu --hostram --model-index 1 /var/lib/dumpit-gpu/draft-runtime
```

## Evidence path

```text
/proc/PID/mem
  → PyTorch TensorImpl and StorageImpl
  → CPython Parameter and module objects
  → _parameters and _modules dictionaries
  → parameter name, dtype, dimensions, strides, storage offset, and GPU VA
  → process UVM file and external allocation
  → Blackwell VER3 page-table entries
  → physical VRAM extents
  → runtime.jsonl and complete payload files
```

The process should be quiescent during acquisition. Weight integrity and
activation/steering execution remain separate evidence domains.

## PyTorch layout

The maintained scanner is in `tools/hostram_scan.c`. The measured layout used
by the validated process is:

| Field | Offset |
|---|---:|
| `TensorImpl.storage_` | 16 |
| `TensorImpl.pyobj_slot_` | 48 |
| dimension count | 56 |
| inline dimensions | 64 |
| inline strides | 104 |
| `storage_offset` | 144 |
| `numel` | 152 |
| scalar type | 160 |
| device | 162 |
| `StorageImpl.data_ptr_` | 16 |
| `StorageImpl.size_bytes_` | 48 |
| `StorageImpl.pyobj_slot_` | 80 |

`sizeof(TensorImpl) = 176`, `sizeof(StorageImpl) = 96`, and
`sizeof(DataPtr) = 32`. The scanner validates the dimension product, scalar
type, CUDA device byte, storage size, and storage address. A zero-dimensional
scalar has `ndim == 0` and `numel == 1`.

For a storage view:

```text
gpu_va = storage.data_ptr + storage_offset * element_size
payload_bytes = numel * element_size
```

Only the defined low device-type byte is validated; the remaining bytes in the
machine word can contain unrelated data. The scanner does not infer names from
allocation order.

## CPython 3.14 layout

The graph resolver is in `tools/hostram_metadata.c` and rejects executables
other than CPython 3.14. Relevant measured fields are:

| Field | Offset |
|---|---:|
| `PyObject.ob_type` | 8 |
| `THPVariable` TensorImpl pointer | 16 |
| `PyTypeObject.tp_name` | 24 |
| `PyTypeObject.tp_basicsize` | 32 |
| `PyHeapTypeObject.ht_cached_keys` | 880 |
| `PyDictObject.ma_used` | 16 |
| `PyDictObject.ma_keys` | 32 |
| `PyDictObject.ma_values` | 40 |
| `PyDictKeysObject.dk_log2_size` | 8 |
| `PyDictKeysObject.dk_log2_index_bytes` | 9 |
| `PyDictKeysObject.dk_kind` | 10 |
| `PyDictKeysObject.dk_usable` | 16 |
| `PyDictKeysObject.dk_nentries` | 24 |
| compact Unicode length | 16 |
| compact ASCII data | 40 |

Dictionary entries begin at:

```text
keys + 32 + (1 << dk_log2_index_bytes)
```

Unicode entries are 16 bytes; general entries are 24 bytes. `dk_usable` can
exceed `dk_nentries` after deletion, so the resolver does not reject that valid
state. A candidate keys table is accepted only when an indexed dictionary's
`ma_keys` points back to it.

The resolver handles all three value-storage forms:

- **Combined:** key and value are in `ma_keys` entries.
- **Split:** `ma_values` holds values indexed through `ma_keys`.
- **Inline:** values follow the object at `tp_basicsize`; the key is validated
  through `ht_cached_keys` and the inline `PyDictValues` index.

Managed dictionary pointers are in the object pre-header: `object - 24` in the
standard build and `object - 8` in the free-threaded build. Module types are
validated through their metaclass, `tp_basicsize`, and `tp_name` before becoming
graph nodes.

Parameter aliases preserve dictionary insertion order. This distinguishes the
registered `weight` name from aliases such as `weight_packed`. Backend objects
such as `HummingLinearForward.tensors` and `ModelWeightParameter` are retained
as layout evidence but are not mistaken for the standard `_parameters` edge.
The primary acquisition set is the coherent module root with the most named
parameters, which excludes unrelated engine objects and stale views.

## Physical acquisition

The CLI scans `/proc` command lines for vLLM `EngineCore`, reads that process's
memory directly, and rejects unsupported Python ABIs before recovery. It then
selects the same GPU through NVML for acquisition and verification.

For each unique named parameter, the tool issues `DUMPIT_GPU_IOC_TRANSLATE` and
reads every returned physical extent. Requests are capped at 65,536 extents,
the kernel ABI limit. Reads use 4 KiB alignment and never assume that adjacent
GPU virtual pages are physically contiguous. No payload signature, first-byte
match, size-only attribution, or flat-VA fallback is used.

The manifest records both namespace and host PIDs, process start time, tensor
implementation/storage/Python object addresses, post-layout dtype/shape/strides,
storage offset, GPU VA, storage size, and GPU UUID. Numbered payload files
contain every byte described by the physical extent list. After all payloads
are written, the same process verifies the manifest against live physical VRAM;
a successful command ends with `VERIFY OK`.

## Validated result

Against the controlled RTX 5090/vLLM process, the unfiltered scanner recovered
10,333 CUDA `TensorImpl` candidates. Graph resolution selected exactly 2,528
records under the primary model root. Independent comparison with the optional
connector found:

- 2,528/2,528 exact parameter names;
- zero missing or extra names;
- identical byte sizes for every parameter;
- 2,528/2,528 physical payload captures, zero unmapped;
- 17,401,181,866 payload bytes acquired;
- complete connector-independent self verification: 2,528 matched, zero
  mismatched, zero unmapped, 16.21 GiB compared;
- complete comparison against the independent connector capture: zero changed,
  2,528 unchanged, zero unmapped, 16.21 GiB compared.

The complete acquisition is a normalized post-layout reference for self
integrity and later provenance diffs. Humming and CUTLASS layout attribution
comes from the recovered engine objects and tensor metadata, not guessed disk
layouts. The connector is not required by this workflow.
