"""Optional vLLM connector for exact dumpit-gpu VA-to-physical AutoMap.

Enabled only with DUMPIT_GPU_VLLM_METADATA. The engine loads and transforms the
model normally; this connector records named parameter/storage addresses and
exact post-layout payloads without changing tensor values.
"""
import json
import os
import pathlib
import threading
import time

_DUMP_DIR = os.environ.get("DUMPIT_GPU_VLLM_METADATA")
if _DUMP_DIR:
    import torch
    from vllm.model_executor.model_loader import BaseModelLoader

    _original = BaseModelLoader.load_model
    _counter = 0
    _lock = threading.Lock()
    _generation = time.time_ns()

    def _process_start_time():
        with open("/proc/self/stat", encoding="utf-8") as stat:
            return int(stat.read().rsplit(") ", 1)[1].split()[19])

    def _host_pid():
        with open("/proc/self/status", encoding="utf-8") as status:
            for line in status:
                if line.startswith("NSpid:"):
                    return int(line.split()[1])
        return os.getpid()

    def _capture_model(model, root):
        root.mkdir(parents=True, exist_ok=True)
        os.chmod(root, 0o700)
        header = {
            "format": "dumpit-gpu-runtime-v1",
            "pid": _host_pid(),
            "start_time": _process_start_time(),
            "generation": _generation,
            "model_class": type(model).__name__,
            "source_model": getattr(getattr(model, "config", None),
                                    "_name_or_path", None),
        }
        count = 0
        manifest_path = root / "runtime.jsonl"
        with open(manifest_path, "w", encoding="utf-8") as manifest:
            manifest.write(json.dumps(header, separators=(",", ":")) + "\n")
            for name, tensor in model.named_parameters():
                record = {
                    "name": name,
                    "kind": "parameter",
                    "bytes": tensor.numel() * tensor.element_size(),
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                    "stride": list(tensor.stride()),
                    "device": str(tensor.device),
                }
                filename = f"{count:05d}.bin"
                if tensor.device.type != "cuda":
                    record["supported"] = False
                    record["reason"] = "not CUDA resident"
                elif not tensor.is_contiguous():
                    record["supported"] = False
                    record["reason"] = "non-contiguous tensor view"
                else:
                    storage = tensor.untyped_storage()
                    storage_va = storage.data_ptr()
                    storage_offset = (tensor.storage_offset() *
                                      tensor.element_size())
                    gpu_va = tensor.data_ptr()
                    if gpu_va != storage_va + storage_offset:
                        raise RuntimeError(f"inconsistent storage address: {name}")
                    value = tensor.detach()
                    if value.ndim == 0:
                        value = value.reshape(1)
                    data = value.view(torch.uint8).cpu()
                    payload = root / filename
                    with open(payload, "wb") as output:
                        data.numpy().tofile(output)
                    os.chmod(payload, 0o600)
                    properties = torch.cuda.get_device_properties(tensor.device)
                    gpu_uuid = str(properties.uuid)
                    if not gpu_uuid.startswith("GPU-"):
                        gpu_uuid = "GPU-" + gpu_uuid
                    record.update({
                        "supported": True,
                        "payload": filename,
                        "gpu_va": gpu_va,
                        "storage_va": storage_va,
                        "storage_offset": storage_offset,
                        "storage_bytes": storage.nbytes(),
                        "gpu_uuid": gpu_uuid,
                    })
                manifest.write(json.dumps({"tensor": record},
                                          separators=(",", ":")) + "\n")
                count += 1
        os.chmod(manifest_path, 0o600)
        print(f"DUMPIT_GPU_METADATA_COMPLETE {manifest_path} {count}", flush=True)

    def _capturing_load_model(self, *args, **kwargs):
        global _counter
        model = _original(self, *args, **kwargs)
        with _lock:
            call = _counter
            _counter += 1
        root = pathlib.Path(_DUMP_DIR) / f"pid-{_host_pid()}-model-{call:02d}"
        _capture_model(model, root)
        return model

    BaseModelLoader.load_model = _capturing_load_model
