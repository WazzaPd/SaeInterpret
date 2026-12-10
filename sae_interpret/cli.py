"""Command-line entry points for diagnosis, feature discovery, and edits."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import torch

from .behavior import Behavior, Example
from .config import RunConfig
from .intervention import EditSpec
from .runtime import load_runner


def load_behavior(config: RunConfig) -> Behavior:
    module_name, class_name = config.behavior_class.split(":")
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    return cls(**config.behavior_params)


def select_examples(
    behavior: Behavior, config: RunConfig, split: str
) -> list[Example]:
    examples = [
        example
        for example in behavior.load_examples(config.data_path)
        if example.split == split
    ]
    if not examples:
        raise ValueError(f"No examples with split={split!r} in {config.data_path}")
    return examples


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def command_check(config: RunConfig) -> dict[str, Any]:
    behavior = load_behavior(config)
    examples = behavior.load_examples(config.data_path)
    splits: dict[str, int] = {}
    groups: dict[str, int] = {}
    for example in examples:
        splits[example.split] = splits.get(example.split, 0) + 1
        if example.group is not None:
            groups[example.group] = groups.get(example.group, 0) + 1
    return {
        "model": config.model_name,
        "model_class": config.model_class,
        "hook": config.hook_name,
        "compatibility_mode": config.compatibility_mode,
        "sae": config.sae_id or str(config.sae_local_path),
        "data": str(config.data_path),
        "splits": splits,
        "groups": groups,
        "dependencies": {
            name: importlib.util.find_spec(name) is not None
            for name in ("torch", "transformer_lens", "sae_lens")
        },
        "cuda_available": torch.cuda.is_available(),
    }


def command_diagnose(
    config: RunConfig, split: str, output: Path
) -> dict[str, Any]:
    behavior = load_behavior(config)
    examples = select_examples(behavior, config, split)
    runner = load_runner(config)
    rows = [
        {"id": example.id, **runner.reconstruction_diagnostic(example.prompt)}
        for example in examples
    ]
    metrics = ("relative_reconstruction_l2", "next_token_kl", "active_features")
    result = {
        "model": config.model_name,
        "model_class": config.model_class,
        "sae": config.sae_id or str(config.sae_local_path),
        "hook": config.hook_name,
        "compatibility_mode": config.compatibility_mode,
        "split": split,
        "count": len(rows),
        "mean": {
            metric: sum(row[metric] for row in rows) / len(rows)
            for metric in metrics
        },
        "examples": rows,
    }
    save_json(output, result)
    return {"output": str(output), "count": len(rows), "mean": result["mean"]}


def command_discover(
    config: RunConfig,
    split: str,
    group_a: str,
    group_b: str,
    top_k: int,
    output: Path,
) -> dict[str, Any]:
    if group_a == group_b:
        raise ValueError("Discovery groups must differ")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    behavior = load_behavior(config)
    examples = select_examples(behavior, config, split)
    runner = load_runner(config)
    sums: dict[str, torch.Tensor] = {}
    counts = {group_a: 0, group_b: 0}
    for example in examples:
        if example.group not in counts:
            continue
        vector = runner.feature_vector(example.prompt)
        if example.group not in sums:
            sums[example.group] = torch.zeros_like(vector)
        if vector.shape != sums[example.group].shape:
            raise ValueError("SAE feature count changed between examples")
        sums[example.group] += vector
        counts[example.group] += 1
    if not all(counts.values()):
        raise ValueError(f"Both discovery groups need examples; found {counts}")
    mean_a = sums[group_a] / counts[group_a]
    mean_b = sums[group_b] / counts[group_b]
    delta = mean_a - mean_b
    indices = torch.argsort(delta.abs(), descending=True)[:top_k].tolist()
    result = {
        "model": config.model_name,
        "model_class": config.model_class,
        "sae": config.sae_id or str(config.sae_local_path),
        "hook": config.hook_name,
        "compatibility_mode": config.compatibility_mode,
        "split": split,
        "group_a": group_a,
        "group_b": group_b,
        "counts": counts,
        "selection_rule": "absolute difference in mean last-prompt-token SAE activation",
        "candidates": [
            {
                "feature_id": int(i),
                "mean_a": float(mean_a[i]),
                "mean_b": float(mean_b[i]),
                "difference_a_minus_b": float(delta[i]),
            }
            for i in indices
        ],
    }
    save_json(output, result)
    return {"output": str(output), "counts": counts, "candidates": len(indices)}


def command_evaluate(
    config: RunConfig, split: str, edit: EditSpec, output: Path
) -> dict[str, Any]:
    behavior = load_behavior(config)
    examples = select_examples(behavior, config, split)
    runner = load_runner(config)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for example in examples:
            baseline = behavior.score(runner, example)
            intervened = behavior.score(runner, example, edit)
            if baseline.keys() != intervened.keys():
                raise ValueError("Behavior returned different metrics before and after edit")
            row = {
                "id": example.id,
                "split": example.split,
                "group": example.group,
                "prompt": example.prompt,
                "fields": example.fields,
                "model": config.model_name,
                "model_class": config.model_class,
                "sae": config.sae_id or str(config.sae_local_path),
                "hook": config.hook_name,
                "compatibility_mode": config.compatibility_mode,
                "edit": {
                    "feature_ids": list(edit.feature_ids),
                    "mode": edit.mode,
                    "strength": edit.strength,
                },
                "baseline": baseline,
                "intervened": intervened,
                "delta": {
                    key: intervened[key] - baseline[key] for key in baseline
                },
            }
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    return {"output": str(output), "count": len(examples)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sae-interpret", description="Explore and intervene on SAE features"
    )
    parser.add_argument("--config", required=True, help="Path to experiment JSON")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Validate configuration and list data splits")
    diagnose = commands.add_parser("diagnose", help="Check SAE reconstruction")
    diagnose.add_argument("--split", default="discovery")
    diagnose.add_argument("--output", required=True, type=Path)
    discover = commands.add_parser("discover", help="Rank contrastive SAE features")
    discover.add_argument("--split", default="discovery")
    discover.add_argument("--group-a", required=True)
    discover.add_argument("--group-b", required=True)
    discover.add_argument("--top-k", type=int, default=50)
    discover.add_argument("--output", required=True, type=Path)
    evaluate = commands.add_parser("evaluate", help="Score baseline versus feature edit")
    evaluate.add_argument("--split", default="test")
    evaluate.add_argument("--features", required=True, help="Comma-separated SAE feature IDs")
    evaluate.add_argument("--mode", choices=("ablate", "amplify", "clamp"), default="ablate")
    evaluate.add_argument("--strength", type=float, default=1.0)
    evaluate.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = RunConfig.from_file(args.config)
    if args.command == "check":
        result = command_check(config)
    elif args.command == "diagnose":
        result = command_diagnose(config, args.split, args.output)
    elif args.command == "discover":
        result = command_discover(
            config, args.split, args.group_a, args.group_b, args.top_k, args.output
        )
    else:
        ids = tuple(int(value.strip()) for value in args.features.split(","))
        edit = EditSpec(ids, mode=args.mode, strength=args.strength)
        result = command_evaluate(config, args.split, edit, args.output)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
