"""Resume a failed full-data run when a GPU has enough free memory.

Run this once after a failed model load has left only civilcomments_manifest.json
in the SAE output directory. The token count in that manifest avoids rescanning
the full CivilComments training set before the model is loaded.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def available_gpus(min_free_mib: int) -> list[tuple[int, int]]:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    )
    rows = [tuple(map(int, line.split(","))) for line in result.stdout.splitlines()]
    return sorted(((index, free) for index, free in rows if free >= min_free_mib),
                  key=lambda row: row[1], reverse=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-free-mib", type=int, default=16000)
    parser.add_argument("--poll-seconds", type=int, default=60)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    manifest_path = output / "civilcomments_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if set(output.iterdir()) != {manifest_path}:
        raise ValueError("Expected only the failed run's manifest in the SAE output")
    if not isinstance(manifest.get("packed_source_tokens"), int):
        raise ValueError("Full-dataset token count is missing from the manifest")
    if args.min_free_mib <= 0 or args.poll_seconds <= 0:
        raise ValueError("GPU memory threshold and poll interval must be positive")

    log_path = output.parent / "train-full.log"
    command = [
        sys.executable, "-m", "qwen3_civilcomments.train",
        "--csv", manifest["source_csv"], "--output", str(output),
        "--model", manifest["model_name"],
        "--prompt-version", manifest["prompt_version"],
        "--training-tokens", "all", "--reuse-count-from-manifest",
        "--context-size", str(manifest["context_size"]),
        "--expansion-factor", str(manifest["expansion_factor"]),
        "--l1-coefficient", str(manifest["l1_coefficient"]),
        "--validation-fraction", str(manifest["validation_fraction"]),
        "--seed", str(manifest["seed"]),
        "--checkpoints", "2", "--device", "cuda:0",
    ]
    if manifest["max_rows"] is not None:
        command.extend(["--max-rows", str(manifest["max_rows"])])

    last_status = None
    while True:
        candidates = available_gpus(args.min_free_mib)
        if not candidates:
            if last_status != "waiting":
                with log_path.open("a") as log:
                    print(f"Waiting for a GPU with {args.min_free_mib} MiB free; "
                          f"full dataset has {manifest['packed_source_tokens']} tokens.",
                          file=log, flush=True)
                last_status = "waiting"
            time.sleep(args.poll_seconds)
            continue

        gpu, free = candidates[0]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["HF_HOME"] = str(Path.home() / "sae_interpret/.cache/huggingface")
        env["PYTHONUNBUFFERED"] = "1"
        with log_path.open("a", buffering=1) as log:
            print(f"Starting full training on GPU {gpu} ({free} MiB free).",
                  file=log, flush=True)
            result = subprocess.run(command, env=env, stdout=log,
                                    stderr=subprocess.STDOUT)
            print(f"Trainer exited with code {result.returncode}.", file=log,
                  flush=True)
        if result.returncode == 0:
            return 0
        if (set(output.iterdir()) == {manifest_path}
                and "torch.OutOfMemoryError" in log_path.read_text()[-16000:]):
            with log_path.open("a") as log:
                print("GPU became busy during model load; waiting for another slot.",
                      file=log, flush=True)
            last_status = None
            time.sleep(args.poll_seconds)
            continue
        return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
