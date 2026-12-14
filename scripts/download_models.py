"""Check authorized access or download one immutable official development checkpoint.

No token is accepted as a CLI argument or written into a manifest. Authenticate
with `hf auth login --no-add-to-git-credential` outside this script.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import uuid

from huggingface_hub import HfApi, get_token, hf_hub_download, snapshot_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

ROOT = Path(__file__).resolve().parents[1]
MODEL_IDS = {
    "1b": "meta-llama/Llama-3.2-1B-Instruct",
    "3b": "meta-llama/Llama-3.2-3B-Instruct",
}
CACHE = ROOT / ".cache/huggingface/hub"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Check gated config access; do not download weights")
    parser.add_argument("--revision", help="Pin an immutable checkpoint revision on a new machine")
    parser.add_argument("--model", choices=MODEL_IDS, default="1b", help="Development 1B or formal E1 3B")
    args = parser.parse_args()
    model_id = MODEL_IDS[args.model]
    manifest_path = ROOT / f".cache/model-manifests/llama-3.2-{args.model}-instruct.json"
    token = get_token()
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "credential_present": bool(token),
        "check_only": args.check_only,
    }
    try:
        # Reuse an existing revision instead of silently moving an experiment to latest main.
        previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
        if previous and previous["model_id"] != model_id:
            raise ValueError("Manifest checkpoint does not match the authorized development model")
        if previous and args.revision and previous["revision"] != args.revision:
            raise ValueError("Existing local revision differs; refusing to replace its manifest")
        revision_request = previous["revision"] if previous else (args.revision or "main")
        info = HfApi().model_info(model_id, revision=revision_request, token=token, files_metadata=True)
        revision = info.sha
        if not revision:
            raise ValueError("No immutable model revision returned")
        record["revision"] = revision
        # Metadata alone does not prove access to gated model files.
        config_path = hf_hub_download(model_id, "config.json", revision=revision, token=token, cache_dir=CACHE)
        record["config_access"] = True
        if args.check_only:
            record["weights_downloaded"] = False
        else:
            allow = ["*.json", "*.safetensors", "*.model", "*.tiktoken", "LICENSE*", "USE_POLICY*", "README.md", "chat_template.jinja"]
            sizes = [f.size or 0 for f in info.siblings if f.rfilename.endswith(".safetensors")]
            required = sum(sizes)
            free = shutil.disk_usage(ROOT).free
            record.update(weight_bytes_from_hub=required, disk_free_bytes_before=free)
            if not sizes or required <= 0:
                raise ValueError("Cannot establish checkpoint size; refusing an unbounded download")
            if free < required + 10 * 1024**3:
                raise RuntimeError("Insufficient free space: checkpoint size plus 10 GiB reserve required")
            snapshot = snapshot_download(model_id, revision=revision, token=token, cache_dir=CACHE, allow_patterns=allow, max_workers=2)
            safetensors = sorted(Path(snapshot).glob("*.safetensors"))
            if not safetensors:
                raise RuntimeError("Downloaded snapshot has no safetensors checkpoint")
            manifest = {
                "model_id": model_id,
                "revision": revision,
                "snapshot_path": str(Path(snapshot).resolve()),
                "downloaded_utc": datetime.now(timezone.utc).isoformat(),
                "safetensors_bytes_on_disk": sum(f.stat().st_size for f in safetensors),
            }
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            if previous is None:
                with manifest_path.open("x", encoding="utf-8") as handle:
                    json.dump(manifest, handle, indent=2)
                    handle.write("\n")
            record["weights_downloaded"] = True
        record["passed"] = True
    except (GatedRepoError, HfHubHTTPError) as exc:
        # Never serialize an exception's request, headers or full URL (could expose auth material).
        status = getattr(getattr(exc, "response", None), "status_code", None)
        record.update(passed=False, config_access=False, weights_downloaded=False,
                      http_status=status, error_type=type(exc).__name__)
    output = ROOT / "results/raw" / f"model-access-{uuid.uuid4().hex[:12]}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
        handle.write("\n")
    print(json.dumps(record, indent=2))
    if not record["passed"]:
        print("Model access failed. Request Meta access, then authenticate locally with hf auth login.")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
