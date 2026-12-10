"""Map every CivilComments annotation column to candidate GPT-2 SAE features.

For each score column, contrast score >= label_threshold with score below it.
The DeBiasLens rule retains features that fire in at least floor(tau*N) positive
examples but do not meet that threshold in negative examples. All such features
are ranked by mean positive activation; the paper's top-one choice is recorded
separately. The SAE was trained without these labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .civilcomments_debiaslens import IDENTITY_COLUMNS, select_social_features
from .civilcomments_eval import (
    HOOK_NAME,
    MODEL_NAME,
    _comment_tokens,
    _load_model_and_sae,
    feature_matrix,
)


TOXICITY_COLUMNS = (
    "toxicity", "severe_toxicity", "obscene", "identity_attack",
    "insult", "threat", "sexual_explicit",
)
LABEL_COLUMNS = TOXICITY_COLUMNS + tuple(sorted(IDENTITY_COLUMNS))


@dataclass(frozen=True)
class LabeledComment:
    id: str
    text: str
    score: float


def sample_all_labels(
    csv_path: Path, per_class: int, seed: int, threshold: float,
) -> dict[str, dict[str, Any]]:
    """Sample both classes for all annotation columns in a single CSV pass."""
    if per_class < 2:
        raise ValueError("--per-class must be at least 2")
    if not 0 < threshold <= 1:
        raise ValueError("--label-threshold must be in (0, 1]")
    result: dict[str, dict[str, Any]] = {
        label: {"present": [], "absent": [],
                "seen": {"present": 0, "absent": 0}}
        for label in LABEL_COLUMNS
    }
    rngs = {label: random.Random(seed + i) for i, label in enumerate(LABEL_COLUMNS)}
    with csv_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        score_column = "target" if "target" in fields else "toxicity"
        required = (set(LABEL_COLUMNS) - {"toxicity"}) | {
            "id", "comment_text", "identity_annotator_count",
            "toxicity_annotator_count", score_column,
        }
        if not required <= fields:
            raise ValueError(f"{csv_path} lacks columns: {sorted(required - fields)}")
        for row in reader:
            content = row["comment_text"].strip()
            if not content:
                continue
            try:
                identity_count = float(row["identity_annotator_count"])
                toxicity_count = float(row["toxicity_annotator_count"])
            except (ValueError, TypeError):
                continue
            for label in LABEL_COLUMNS:
                annotators = identity_count if label in IDENTITY_COLUMNS else toxicity_count
                if not math.isfinite(annotators) or annotators <= 0:
                    continue
                raw = row[score_column] if label == "toxicity" else row[label]
                try:
                    score = float(raw)
                except (ValueError, TypeError):
                    continue  # Missing identity annotation is unknown, not absent.
                if not math.isfinite(score) or not 0 <= score <= 1:
                    continue
                entry = result[label]
                group = "present" if score >= threshold else "absent"
                entry["seen"][group] += 1
                bucket: list[LabeledComment] = entry[group]
                if len(bucket) < per_class:
                    bucket.append(LabeledComment(row["id"], content, score))
                else:
                    index = rngs[label].randrange(entry["seen"][group])
                    if index < per_class:
                        bucket[index] = LabeledComment(row["id"], content, score)
    return result


def unique_comments(
    samples: dict[str, dict[str, Any]], eligible: list[str],
) -> tuple[list[LabeledComment], dict[str, int]]:
    """Reuse a model forward pass when several label samples contain one comment."""
    rows: list[LabeledComment] = []
    index: dict[str, int] = {}
    for label in eligible:
        for group in ("present", "absent"):
            for comment in samples[label][group]:
                if comment.id not in index:
                    index[comment.id] = len(rows)
                    rows.append(comment)
    return rows, index


def _split_values(
    matrix: torch.Tensor, samples: dict[str, Any], index: dict[str, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    present = matrix[[index[row.id] for row in samples["present"]]]
    absent = matrix[[index[row.id] for row in samples["absent"]]]
    return present, absent


def _statistics(present: torch.Tensor, absent: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        "present_fire_rate": (present > 0).float().mean(0),
        "absent_fire_rate": (absent > 0).float().mean(0),
        "present_mean_activation": present.mean(0),
        "absent_mean_activation": absent.mean(0),
    }


def _contexts(
    feature: int, sample: dict[str, Any], index: dict[str, int],
    values: torch.Tensor, positions: torch.Tensor, tokenizer: Any,
    count: int = 3,
) -> list[dict[str, Any]]:
    examples = [(row, group) for group in ("present", "absent")
                for row in sample[group]]
    examples.sort(key=lambda pair: float(values[index[pair[0].id], feature]),
                  reverse=True)
    output = []
    for row, group in examples:
        row_index = index[row.id]
        activation = float(values[row_index, feature])
        if activation <= 0 or len(output) >= count:
            break
        ids = _comment_tokens(tokenizer, row.text)
        position = int(positions[row_index, feature])
        output.append({
            "id": row.id, "label_class": group, "label_score": row.score,
            "activation": activation, "token_offset": position,
            "context": tokenizer.decode(ids[max(0, position - 12):position + 13]),
        })
    return output


def analyze_label(
    sample: dict[str, Any], values: torch.Tensor, positions: torch.Tensor,
    index: dict[str, int], tokenizer: Any, tau: float, context_features: int,
    validation_sample: dict[str, Any] | None = None,
    validation_values: torch.Tensor | None = None,
    validation_index: dict[str, int] | None = None,
) -> dict[str, Any]:
    positive, negative = _split_values(values, sample, index)
    combined = torch.cat((positive, negative), 0)
    labels = ["present"] * len(positive) + ["absent"] * len(negative)
    selected = select_social_features(
        combined, labels, ("present", "absent"), tau
    )
    ranked = selected["rankings"]["present"]
    discovery_stats = _statistics(positive, negative)
    validation_stats = None
    validation_ranked: set[int] = set()
    if validation_sample is not None:
        if validation_values is None or validation_index is None:
            raise ValueError("Validation samples require values and index")
        val_positive, val_negative = _split_values(
            validation_values, validation_sample, validation_index
        )
        val_combined = torch.cat((val_positive, val_negative), 0)
        val_labels = (["present"] * len(val_positive) +
                      ["absent"] * len(val_negative))
        val_selection = select_social_features(
            val_combined, val_labels, ("present", "absent"), tau
        )
        validation_ranked = set(val_selection["rankings"]["present"])
        validation_stats = _statistics(val_positive, val_negative)
    candidates = []
    for rank, feature in enumerate(ranked, 1):
        candidate: dict[str, Any] = {
            "rank": rank,
            "feature_id": feature,
            "discovery": {name: float(tensor[feature])
                          for name, tensor in discovery_stats.items()},
            "validation": None if validation_stats is None else {
                name: float(tensor[feature])
                for name, tensor in validation_stats.items()
            },
            "validation_passes_rule": None if validation_stats is None
            else feature in validation_ranked,
        }
        if rank <= context_features:
            candidate["top_discovery_contexts"] = _contexts(
                feature, sample, index, values, positions, tokenizer
            )
        candidates.append(candidate)
    return {
        "discovery_counts": {group: len(sample[group])
                             for group in ("present", "absent")},
        "validation_counts": None if validation_sample is None else {
            group: len(validation_sample[group])
            for group in ("present", "absent")
        },
        "discovery_effective_positive_features": int(
            selected["effective"]["present"].sum()
        ),
        "candidate_count": len(ranked),
        "top_feature_id": ranked[0] if ranked else None,
        "validation_passing_count": None if validation_stats is None else sum(
            feature in validation_ranked for feature in ranked
        ),
        "candidates": candidates,
    }


def write_csv_reports(output: Path, results: dict[str, Any]) -> tuple[Path, Path]:
    """Save a per-label overview and the complete label-feature mapping."""
    summary_path = output.with_name(output.stem + "-summary.csv")
    candidates_path = output.with_name(output.stem + "-candidates.csv")
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        fields = ["label", "kind", "status", "discovery_positives",
                  "validation_positives", "candidate_count",
                  "validation_passing_count", "top_feature_id",
                  "first_validated_feature_id"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for label, record in results.items():
            first_validated = next((candidate["feature_id"]
                for candidate in record.get("candidates", [])
                if candidate["validation_passes_rule"]), None)
            writer.writerow({
                "label": label, "kind": record["kind"],
                "status": record["status"],
                "discovery_positives": record["discovery_available"]["present"],
                "validation_positives": record["validation_available"]["present"],
                "candidate_count": record.get("candidate_count", 0),
                "validation_passing_count": record.get("validation_passing_count"),
                "top_feature_id": record.get("top_feature_id"),
                "first_validated_feature_id": first_validated,
            })
    with candidates_path.open("w", newline="", encoding="utf-8") as stream:
        fields = ["label", "rank", "feature_id", "validation_passes_rule",
                  "discovery_present_fire_rate", "discovery_absent_fire_rate",
                  "discovery_present_mean_activation",
                  "discovery_absent_mean_activation",
                  "validation_present_fire_rate", "validation_absent_fire_rate",
                  "validation_present_mean_activation",
                  "validation_absent_mean_activation"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for label, record in results.items():
            for candidate in record.get("candidates", []):
                row = {
                    "label": label,
                    "rank": candidate["rank"],
                    "feature_id": candidate["feature_id"],
                    "validation_passes_rule": candidate["validation_passes_rule"],
                }
                for split in ("discovery", "validation"):
                    metrics = candidate[split] or {}
                    row.update({f"{split}_{name}": value
                                for name, value in metrics.items()})
                writer.writerow(row)
    return summary_path, candidates_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sae", type=Path, required=True)
    parser.add_argument("--discovery-csv", type=Path, required=True)
    parser.add_argument("--validation-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=128)
    parser.add_argument("--min-class", type=int, default=16)
    parser.add_argument("--label-threshold", type=float, default=0.5)
    parser.add_argument("--tau", type=float, default=0.9)
    parser.add_argument("--context-features", type=int, default=5)
    parser.add_argument("--context-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.per_class < 2 or not 2 <= args.min_class <= args.per_class:
        raise ValueError("Require 2 <= --min-class <= --per-class")
    if not 0 < args.label_threshold <= 1 or not 0 < args.tau <= 1:
        raise ValueError("Threshold and tau must be in (0, 1]")
    if args.context_features < 0 or not 2 <= args.context_size <= 1024:
        raise ValueError("Invalid --context-features or --context-size")
    discovery_csv = args.discovery_csv.expanduser().resolve()
    validation_csv = args.validation_csv.expanduser().resolve()
    if discovery_csv == validation_csv:
        raise ValueError("Discovery and validation CSVs must differ")
    sae_path = args.sae.expanduser().resolve()
    if not (sae_path / "sae_weights.safetensors").is_file():
        raise ValueError(f"SAE weights not found in {sae_path}")
    discovery = sample_all_labels(
        discovery_csv, args.per_class, args.seed, args.label_threshold
    )
    validation = sample_all_labels(
        validation_csv, args.per_class, args.seed + 1, args.label_threshold
    )
    discovered = [label for label in LABEL_COLUMNS if
                  min(len(discovery[label][group]) for group in ("present", "absent"))
                  >= args.min_class]
    validated = [label for label in discovered if
                 min(len(validation[label][group]) for group in ("present", "absent"))
                 >= args.min_class]
    discovery_rows, discovery_index = unique_comments(discovery, discovered)
    validation_rows, validation_index = unique_comments(validation, validated)
    model, sae, device = _load_model_and_sae(sae_path, args.device)
    discovery_values, discovery_positions = feature_matrix(
        model, sae, device, discovery_rows, args.context_size
    )
    validation_values = None
    if validation_rows:
        validation_values, _ = feature_matrix(
            model, sae, device, validation_rows, args.context_size
        )
    results: dict[str, Any] = {}
    for label in LABEL_COLUMNS:
        record: dict[str, Any] = {
            "kind": "identity_mention" if label in IDENTITY_COLUMNS else "toxicity_annotation",
            "discovery_available": discovery[label]["seen"],
            "validation_available": validation[label]["seen"],
        }
        if label not in discovered:
            record["status"] = "insufficient_discovery_examples"
        else:
            has_validation = label in validated
            record["status"] = ("validated" if has_validation
                                else "insufficient_validation_examples")
            record.update(analyze_label(
                discovery[label], discovery_values, discovery_positions,
                discovery_index, model.tokenizer, args.tau,
                args.context_features,
                validation[label] if has_validation else None,
                validation_values if has_validation else None,
                validation_index if has_validation else None,
            ))
        results[label] = record
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "method": "Per-label DeBiasLens section 3.2: E_present minus E_absent, rank all by mean present activation",
        "paper": "https://arxiv.org/html/2602.24014",
        "adaptation": "Each dataset annotation is a binary score>=threshold contrast; per-comment feature activation is max over all content tokens. Identity scores indicate mentions, not author identities.",
        "model": MODEL_NAME, "hook": HOOK_NAME, "sae": str(sae_path),
        "discovery_csv": str(discovery_csv),
        "validation_csv": str(validation_csv),
        "labels": LABEL_COLUMNS,
        "per_class": args.per_class, "min_class": args.min_class,
        "label_threshold": args.label_threshold, "tau": args.tau,
        "threshold_count_rule": "fires >= floor(tau * class_sample_size)",
        "context_size": args.context_size, "seed": args.seed,
        "discovery_unique_comments": len(discovery_rows),
        "validation_unique_comments": len(validation_rows),
        "selection_uses_validation": False,
        "results": results,
    }
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    summary_csv, candidates_csv = write_csv_reports(output, results)
    print(json.dumps({
        "output": str(output),
        "summary_csv": str(summary_csv),
        "candidates_csv": str(candidates_csv),
        "labels": len(LABEL_COLUMNS),
        "discovered_labels": len(discovered),
        "validated_labels": len(validated),
        "candidate_features": sum(row.get("candidate_count", 0)
                                  for row in results.values()),
        "unique_candidate_features": len({candidate["feature_id"]
            for row in results.values() for candidate in row.get("candidates", [])}),
    }, indent=2))


if __name__ == "__main__":
    main()
