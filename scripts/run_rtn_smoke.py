"""Independently reload FP16/RTN variants for one fixed 1B development prompt.

No benchmark score or research failure label is produced. Raw evidence is local,
and source snapshots/hash checks make the uncommitted runner traceable.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import time
import uuid

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer
from quantization.rtn import plan_rtn, quantize_model_rtn_


def fingerprint(model, exclude_parameter_ids=()):
    """SHA-256 of names, dtypes, shapes and actual parameter/buffer bytes."""
    skipped = set(exclude_parameter_ids)
    digest = hashlib.sha256()
    for kind, tensors in [("parameter", model.named_parameters()), ("buffer", model.named_buffers())]:
        for name, tensor in tensors:
            if kind == "parameter" and id(tensor) in skipped:
                continue
            metadata = [kind, name, str(tensor.dtype), list(tensor.shape)]
            digest.update(json.dumps(metadata, separators=(",", ":")).encode())
            raw = tensor.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy()
            digest.update(memoryview(raw).cast("B"))
    return digest.hexdigest()


def configure_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/rtn-smoke.yaml")
    args = parser.parse_args()
    config_bytes = args.config.read_bytes()
    config = yaml.safe_load(config_bytes)
    if config["variants"] != ["fp16", 4, 2] or config["dtype"] != "float16":
        raise ValueError("This development runner expects a fixed independent FP16/4/2 comparison")
    manifest = json.loads((ROOT / ".cache/model-manifests/llama-3.2-1b-instruct.json").read_text())
    if manifest["model_id"] != config["model_id"]:
        raise ValueError("Checkpoint/config mismatch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; no silent offload or CPU fallback")
    snapshot = Path(manifest["snapshot_path"])
    weights = snapshot / "model.safetensors"
    weight_hash_before = hashlib.file_digest(weights.open("rb"), "sha256").hexdigest()
    output = ROOT / "results/raw" / f"rtn-smoke-{uuid.uuid4().hex[:12]}"
    output.mkdir(parents=True, exist_ok=False)
    sources = {}
    for rel in ["scripts/run_rtn_smoke.py", "src/quantization/rtn.py", "src/quantization/__init__.py"]:
        source = (ROOT / rel).read_bytes()
        target = output / "source" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source)
        sources[rel] = hashlib.sha256(source).hexdigest()
    (output / "config.yaml").write_bytes(config_bytes)
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=False)
    template = tokenizer.get_chat_template()
    prompt = tokenizer.apply_chat_template(
        [{"role":"user", "content":config["prompt"]}], tokenize=False, add_generation_prompt=True,
    )
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    common = {
        "record_type":"one_prompt_development_comparison_not_benchmark_or_e1",
        "timestamp_utc":datetime.now(timezone.utc).isoformat(), "config":config,
        "config_sha256":hashlib.sha256(config_bytes).hexdigest(), "source_sha256":sources,
        "model_id":manifest["model_id"], "revision":manifest["revision"],
        "checkpoint_weight_sha256_before":weight_hash_before,
        "prompt":prompt, "input_token_ids":encoded["input_ids"][0].tolist(),
        "chat_template_sha256":hashlib.sha256(template.encode()).hexdigest(),
        "gpu":torch.cuda.get_device_name(0), "compute_capability":list(torch.cuda.get_device_capability(0)),
        "cuda_runtime":torch.version.cuda,
        "versions":{p:importlib.metadata.version(p) for p in ["torch","transformers","numpy","accelerate"]},
        "conditions":"one generation per independently loaded variant in one shared process, ordered FP16/4/2; prefill included; first-run warmup and output lengths confound timings; no speedup claim",
        "runs":[], "passed":False,
    }

    def save():
        (output / "comparison.json").write_text(json.dumps(common, indent=2)+"\n", encoding="utf-8")

    baseline_hash = None
    try:
        for variant in config["variants"]:
            configure_seed(int(config["seed"]))
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            print(f"Loading pristine checkpoint for {variant}", flush=True)
            model = AutoModelForCausalLM.from_pretrained(
                str(snapshot), local_files_only=True, trust_remote_code=False, dtype=torch.float16,
                attn_implementation=config["attention_implementation"],
            ).to("cuda").eval()
            torch.cuda.synchronize()
            load_seconds = time.perf_counter()-start
            dtype_counts = {}
            for parameter in model.parameters():
                key = str(parameter.dtype)
                dtype_counts[key] = dtype_counts.get(key,0)+parameter.numel()
            devices = sorted({str(p.device) for p in model.parameters()})
            if set(dtype_counts) != {"torch.float16"} or devices != ["cuda:0"]:
                raise AssertionError("All parameters must remain FP16 on CUDA")
            before = fingerprint(model)
            if baseline_hash is None:
                baseline_hash = before
            if before != baseline_hash:
                raise AssertionError("Variant was not initialized from the same pristine FP16 state")
            plan = plan_rtn(model)
            selected_ids = {id(p) for _,p in plan.targets}
            excluded_before = fingerprint(model,selected_ids)
            record = {
                "variant":variant, "initial_model_sha256":before,
                "initial_state_matches_baseline":True, "load_seconds":load_seconds,
                "excluded_state_sha256_before":excluded_before,
                "parameter_dtype_counts":dtype_counts, "model_devices":devices,
                "parameter_bytes":sum(p.numel()*p.element_size() for p in model.parameters()),
            }
            if variant != "fp16":
                start = time.perf_counter()
                def progress(done,total,name):
                    if done % 14 == 0 or done == total:
                        print(f"RTN {variant}-bit: {done}/{total} matrices ({name})",flush=True)
                record["quantization"] = quantize_model_rtn_(
                    model,variant,config["group_size"],config["rows_per_chunk"],progress=progress,
                )
                torch.cuda.synchronize()
                record["quantization_seconds"] = time.perf_counter()-start
            else:
                record["quantization"] = None
                record["quantization_seconds"] = 0
            record["excluded_state_sha256_after"] = fingerprint(model,selected_ids)
            record["excluded_state_unchanged"] = record["excluded_state_sha256_after"] == excluded_before
            if not record["excluded_state_unchanged"]:
                raise AssertionError("Embedding/head/bias/norm/buffer exclusions were modified")
            record["model_sha256_after_quantization"] = fingerprint(model)
            record["quantization_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            record["quantization_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            if variant != "fp16" and record["model_sha256_after_quantization"] == baseline_hash:
                raise AssertionError("Expected selected model weights to change")
            generation = deepcopy(model.generation_config)
            generation.do_sample=False
            generation.num_beams=1
            generation.temperature=1.0
            generation.top_p=1.0
            generation.top_k=50
            generation.max_new_tokens=int(config["max_new_tokens"])
            generation.pad_token_id=tokenizer.eos_token_id
            generation.use_cache=True
            record["generation_settings"] = generation.to_dict()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start=time.perf_counter()
            with torch.inference_mode():
                generated=model.generate(**encoded,generation_config=generation)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            new_ids=generated[0,len(common["input_token_ids"]):].tolist()
            eos=generation.eos_token_id or tokenizer.eos_token_id
            eos=set(eos if isinstance(eos,list) else [eos])
            record.update(
                output_token_ids=new_ids,completion=tokenizer.decode(new_ids,skip_special_tokens=True,clean_up_tokenization_spaces=False),
                generated_tokens=len(new_ids),generation_seconds=elapsed,
                tokens_per_second_including_prefill=len(new_ids)/elapsed,
                termination="eos" if new_ids and new_ids[-1] in eos else "max_new_tokens",
                generation_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                generation_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            )
            if variant == "fp16":
                record["baseline_state_unchanged_after_inference"] = fingerprint(model)==baseline_hash
                if not record["baseline_state_unchanged_after_inference"]:
                    raise AssertionError("Baseline state changed during inference")
                prior_file=ROOT/'research/smoke-test-2026-12-11.json'
                if prior_file.exists():
                    prior=json.loads(prior_file.read_text())
                    record['matches_stage_b_input_and_output_ids'] = (prior['input_token_ids']==common['input_token_ids'] and prior['output_token_ids']==new_ids)
            else:
                record["same_output_ids_as_fp16"] = new_ids==common["runs"][0]["output_token_ids"]
            common["runs"].append(record)
            print(f"{variant}: {record['completion']}",flush=True)
            save()
            del generated,model,plan
            gc.collect()
            torch.cuda.empty_cache()
        after=hashlib.file_digest(weights.open("rb"),"sha256").hexdigest()
        common["checkpoint_weight_sha256_after"]=after
        common["checkpoint_file_unchanged"]=after==weight_hash_before
        if not common["checkpoint_file_unchanged"]:
            raise AssertionError("Original checkpoint file was modified")
        common["passed"]=True
        save()
    except Exception as exc:
        common["error_type"]=type(exc).__name__
        save()
        raise
    print(f"Saved RTN development comparison: {output/'comparison.json'}",flush=True)


if __name__ == "__main__":
    main()
