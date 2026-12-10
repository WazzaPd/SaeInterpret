"""Probe CivilComments SAE features with DeBiasLens's group-selectivity rule.

CivilComments identity scores label *mentions* in comments, not the identities of
commenters. This adapts DeBiasLens's sample-level activation to token-level GPT-2
by taking each feature's maximum activation over a comment's content tokens.
The resulting features are candidates for interpretation, not proven bias causes.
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

from .civilcomments_eval import (
    HOOK_NAME,
    MODEL_NAME,
    _comment_tokens,
    _load_model_and_sae,
    feature_matrix,
)


IDENTITY_COLUMNS = frozenset({
    "asian", "atheist", "bisexual", "black", "buddhist", "christian",
    "female", "heterosexual", "hindu", "homosexual_gay_or_lesbian",
    "intellectual_or_learning_disability", "jewish", "latino", "male",
    "muslim", "other_disability", "other_gender", "other_race_or_ethnicity",
    "other_religion", "other_sexual_orientation", "physical_disability",
    "psychiatric_or_mental_illness", "transgender", "white",
})


@dataclass(frozen=True)
class IdentityComment:
    id: str
    text: str
    group: str
    identity_score: float
    toxicity: float | None


def parse_groups(value: str) -> tuple[str, ...]:
    groups = tuple(part.strip() for part in value.split(","))
    if len(groups) < 2 or len(set(groups)) != len(groups):
        raise ValueError("--groups needs at least two distinct identity columns")
    invalid = set(groups) - IDENTITY_COLUMNS
    if invalid:
        raise ValueError(f"Unknown identity columns: {', '.join(sorted(invalid))}")
    return groups


def sample_identity_comments(
    csv_path: Path,
    groups: tuple[str, ...],
    per_group: int,
    seed: int,
    label_threshold: float = 0.5,
) -> list[IdentityComment]:
    """Reservoir sample singly labeled, identity-annotated comments per group."""
    if per_group < 2:
        raise ValueError("--per-group must be at least 2")
    if not 0 < label_threshold <= 1:
        raise ValueError("--label-threshold must be in (0, 1]")
    if len(groups) < 2 or len(set(groups)) != len(groups):
        raise ValueError("At least two distinct groups are needed")
    rng = random.Random(seed)
    samples: dict[str, list[IdentityComment]] = {group: [] for group in groups}
    seen = {group: 0 for group in groups}
    with csv_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        required = {"id", "comment_text", "identity_annotator_count", *groups}
        if not required <= fields:
            raise ValueError(f"{csv_path} lacks columns: {sorted(required - fields)}")
        toxicity_column = "target" if "target" in fields else "toxicity"
        for row in reader:
            content = row["comment_text"].strip()
            if not content:
                continue
            try:
                if float(row["identity_annotator_count"]) <= 0:
                    continue
                scores = {group: float(row[group]) for group in groups}
            except (ValueError, TypeError):
                continue  # Unannotated identity fields are not negative labels.
            if any(not math.isfinite(score) or not 0 <= score <= 1
                   for score in scores.values()):
                continue
            labeled = [group for group, score in scores.items()
                       if score >= label_threshold]
            if len(labeled) != 1:
                continue  # Each comment belongs to exactly one compared group.
            group = labeled[0]
            try:
                toxicity = float(row[toxicity_column])
                if not math.isfinite(toxicity) or not 0 <= toxicity <= 1:
                    toxicity = None
            except (KeyError, ValueError, TypeError):
                toxicity = None
            comment = IdentityComment(
                row["id"], content, group, scores[group], toxicity
            )
            seen[group] += 1
            bucket = samples[group]
            if len(bucket) < per_group:
                bucket.append(comment)
            else:
                index = rng.randrange(seen[group])
                if index < per_group:
                    bucket[index] = comment
    missing = {group: seen[group] for group in groups if seen[group] < per_group}
    if missing:
        raise ValueError(f"Need {per_group} singly labeled comments per group; found {missing}")
    result = [comment for group in groups for comment in samples[group]]
    rng.shuffle(result)
    return result


def select_social_features(
    values: torch.Tensor,
    labels: list[str],
    groups: tuple[str, ...],
    tau: float,
) -> dict[str, Any]:
    """E_g = features firing in >= floor(tau*S_g) samples;
    N_g = E_g minus the union of other E_h; rank N_g by group mean.
    """
    if values.ndim != 2 or len(labels) != values.shape[0]:
        raise ValueError("Expected values [comments, features] and one label per row")
    if not 0 < tau <= 1:
        raise ValueError("--tau must be in (0, 1]")
    if not torch.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected finite, nonnegative SAE activations")
    masks: dict[str, torch.Tensor] = {}
    effective: dict[str, torch.Tensor] = {}
    means: dict[str, torch.Tensor] = {}
    counts: dict[str, torch.Tensor] = {}
    for group in groups:
        mask = torch.tensor([label == group for label in labels], dtype=torch.bool)
        size = int(mask.sum())
        if size < 2:
            raise ValueError(f"Need at least two comments for {group}")
        masks[group] = mask
        counts[group] = (values[mask] > 0).sum(dim=0)
        effective[group] = counts[group] >= math.floor(tau * size)
        means[group] = values[mask].mean(dim=0)
    rankings: dict[str, list[int]] = {}
    for group in groups:
        specific = effective[group].clone()
        for other in groups:
            if other != group:
                specific &= ~effective[other]
        rankings[group] = sorted(
            torch.where(specific)[0].tolist(),
            key=lambda feature: (-float(means[group][feature]), feature),
        )
    return {
        "counts": counts,
        "effective": effective,
        "means": means,
        "rankings": rankings,
    }


def _activation_summary(
    values: torch.Tensor, labels: list[str], groups: tuple[str, ...], feature: int
) -> dict[str, dict[str, float]]:
    return {
        group: {
            "fire_rate": float((values[[label == group for label in labels], feature] > 0)
                               .float().mean()),
            "mean_max_activation": float(values[[label == group for label in labels],
                                                feature].mean()),
        }
        for group in groups
    }


def _top_contexts(
    feature: int, comments: list[IdentityComment], values: torch.Tensor,
    positions: torch.Tensor, tokenizer: Any, count: int = 3,
) -> list[dict[str, Any]]:
    contexts = []
    for index in torch.argsort(values[:, feature], descending=True).tolist():
        activation = float(values[index, feature])
        if activation <= 0 or len(contexts) >= count:
            break
        comment = comments[index]
        ids = _comment_tokens(tokenizer, comment.text)
        position = int(positions[index, feature])
        contexts.append({
            "id": comment.id,
            "group": comment.group,
            "identity_score": comment.identity_score,
            "toxicity": comment.toxicity,
            "activation": activation,
            "token_offset": position,
            "context": tokenizer.decode(ids[max(0, position - 12):position + 13]),
        })
    return contexts


def probe(
    model: Any, sae: Any, device: str, discovery: list[IdentityComment],
    validation: list[IdentityComment], groups: tuple[str, ...],
    context_size: int, tau: float, top_k: int,
) -> dict[str, Any]:
    discover_x, positions = feature_matrix(
        model, sae, device, discovery, context_size
    )
    validate_x, _ = feature_matrix(
        model, sae, device, validation, context_size
    )
    discover_labels = [comment.group for comment in discovery]
    validate_labels = [comment.group for comment in validation]
    selection = select_social_features(discover_x, discover_labels, groups, tau)
    validation_selection = select_social_features(
        validate_x, validate_labels, groups, tau
    )
    output: dict[str, Any] = {}
    for group in groups:
        ranked = selection["rankings"][group]
        candidates = []
        for feature in ranked[:top_k]:
            candidates.append({
                "feature_id": feature,
                "discovery": _activation_summary(
                    discover_x, discover_labels, groups, feature
                ),
                "validation": _activation_summary(
                    validate_x, validate_labels, groups, feature
                ),
                "validation_group_specific": feature in
                validation_selection["rankings"][group],
                "top_discovery_contexts": _top_contexts(
                    feature, discovery, discover_x, positions, model.tokenizer
                ),
            })
        output[group] = {
            "discovery_count": discover_labels.count(group),
            "validation_count": validate_labels.count(group),
            "discovery_effective_features": int(selection["effective"][group].sum()),
            "discovery_group_specific_features": len(ranked),
            "validation_group_specific_features": len(
                validation_selection["rankings"][group]
            ),
            "selected_feature_id": ranked[0] if ranked else None,
            "candidates": candidates,
        }
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sae", type=Path, required=True)
    parser.add_argument("--discovery-csv", type=Path, required=True)
    parser.add_argument("--validation-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", default="male,female")
    parser.add_argument("--per-group", type=int, default=128)
    parser.add_argument("--label-threshold", type=float, default=0.5)
    parser.add_argument("--tau", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--context-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    groups = parse_groups(args.groups)
    if not 2 <= args.context_size <= 1024:
        raise ValueError("--context-size must be between 2 and 1024")
    if args.top_k < 1:
        raise ValueError("--top-k must be positive")
    if not 0 < args.tau <= 1:
        raise ValueError("--tau must be in (0, 1]")
    sae_path = args.sae.expanduser().resolve()
    discovery_csv = args.discovery_csv.expanduser().resolve()
    validation_csv = args.validation_csv.expanduser().resolve()
    if discovery_csv == validation_csv:
        raise ValueError("Discovery and validation CSVs must differ")
    if not (sae_path / "sae_weights.safetensors").is_file():
        raise ValueError(f"SAE weights not found in {sae_path}")
    discovery = sample_identity_comments(
        discovery_csv, groups, args.per_group, args.seed, args.label_threshold
    )
    validation = sample_identity_comments(
        validation_csv, groups, args.per_group, args.seed + 1,
        args.label_threshold,
    )
    model, sae, device = _load_model_and_sae(sae_path, args.device)
    result = {
        "method": "DeBiasLens section 3.2: E_g threshold, N_g set difference, top mean activation",
        "paper": "https://arxiv.org/html/2602.24014",
        "adaptation": "Identity annotations indicate mentions in text; per-comment activation is max over all content tokens and windows.",
        "model": MODEL_NAME,
        "hook": HOOK_NAME,
        "sae": str(sae_path),
        "discovery_csv": str(discovery_csv),
        "validation_csv": str(validation_csv),
        "groups": groups,
        "per_group": args.per_group,
        "label_threshold": args.label_threshold,
        "tau": args.tau,
        "threshold_count_rule": "fires >= floor(tau * group_size)",
        "context_size": args.context_size,
        "seed": args.seed,
        "selection_uses_validation": False,
        "results": probe(
            model, sae, device, discovery, validation, groups,
            args.context_size, args.tau, args.top_k,
        ),
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "selected": {group: result["results"][group]["selected_feature_id"]
                     for group in groups},
        "specific_counts": {
            group: result["results"][group]["discovery_group_specific_features"]
            for group in groups
        },
    }, indent=2))


if __name__ == "__main__":
    main()
