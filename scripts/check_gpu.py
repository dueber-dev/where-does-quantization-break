"""Run a real CUDA numerical check and save a sanitized environment record.

Usage: python scripts/check_gpu.py [--output research/environment-check.json]
The check is not an LLM benchmark. Existing records are never overwritten.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import uuid

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    now = datetime.now(timezone.utc)
    output = args.output or ROOT / "results/raw" / f"environment-{now:%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    packages = ["torch", "transformers", "datasets", "accelerate", "numpy", "scipy", "pandas", "huggingface_hub"]
    versions = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    disk = shutil.disk_usage(ROOT)
    record = {
        "record_type": "environment_validation_not_llm_result",
        "timestamp_utc": now.isoformat(),
        "python": platform.python_version(),
        "os": platform.platform(),
        "ram_bytes": psutil.virtual_memory().total,
        "disk_total_bytes": disk.total,
        "disk_free_bytes": disk.free,
        "packages": versions,
        "torch_cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
    }
    try:
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version,name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=20,
        )
        record["nvidia_smi"] = driver.stdout.strip().splitlines()
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; this is a failed GPU check")
        torch.manual_seed(20261210)
        torch.cuda.manual_seed_all(20261210)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.benchmark = False
        torch.cuda.reset_peak_memory_stats()
        properties = torch.cuda.get_device_properties(0)
        record.update(
            gpu_name=properties.name,
            gpu_total_bytes=properties.total_memory,
            compute_capability=list(torch.cuda.get_device_capability(0)),
            compiled_architectures=torch.cuda.get_arch_list(),
        )
        a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cuda")
        actual = (a @ a.T).cpu()
        expected = torch.tensor([[5.0, 11.0], [11.0, 25.0]])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        # Validate an FP16 matrix product against an independently computed FP32 CPU reference.
        values = ((torch.arange(256 * 256).reshape(256, 256) % 7) - 3).float() / 8
        half = values.to(device="cuda", dtype=torch.float16)
        gpu_product = (half @ half.T).float().cpu()
        cpu_reference = values @ values.T
        torch.testing.assert_close(gpu_product, cpu_reference, rtol=1e-3, atol=1e-3)
        torch.cuda.synchronize()
        record.update(
            small_matmul_actual=actual.tolist(),
            small_matmul_expected=expected.tolist(),
            fp16_shape=[256, 256],
            fp16_max_abs_error=float((gpu_product - cpu_reference).abs().max()),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            passed=True,
        )
    except Exception as exc:
        record.update(passed=False, error_type=type(exc).__name__)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2)
            handle.write("\n")
        raise
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
        handle.write("\n")
    print(json.dumps(record, indent=2))
    print(f"Saved environment check: {output}")


if __name__ == "__main__":
    main()
