"""Combine verified intervention examples from bounded screening runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def merge(paths: list[Path]) -> dict[str, Any]:
    if not paths:
        raise ValueError("At least one screen result is required")
    runs = [json.loads(path.read_text()) for path in paths]
    first = runs[0]
    fields = ("model", "hook", "prompt_version", "feature_map", "label_threshold")
    if any("sae_sha256" in run for run in runs):
        fields += ("sae_sha256",)
    for run in runs[1:]:
        if any(run.get(field) != first.get(field) for field in fields):
            raise ValueError("Screen results use different models, maps, or label rules")
    examples: dict[tuple[str, str], dict[str, Any]] = {}
    for run in runs:
        for example in run["examples"]:
            key = (example["split"], example["id"])
            previous = examples.get(key)
            if previous is None or example["alpha"] < previous["alpha"]:
                examples[key] = example
    stats = {key: sum(run["stats"][key] for run in runs)
             for key in ("examined", "screened_pairs", "generated_pairs")}
    return {**{field: first[field] for field in fields},
            "selection": "bounded sampled searches; generated-answer verified",
            "sources": [{"split": run["split"], "seed": run["seed"],
                         "sample_requested": run["sample_requested"],
                         "max_edited_score": run.get("max_edited_score", 0),
                         "min_score_shift": run.get("min_score_shift", 0)}
                        for run in runs],
            "stats": stats,
            "examples": sorted(examples.values(),
                               key=lambda row: (row["split"], row["id"]))}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    result = merge(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {args.output} with {len(result['examples'])} verified flips")


if __name__ == "__main__":
    main()
