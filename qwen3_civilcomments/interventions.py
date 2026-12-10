"""Test whether Qwen SAE feature ablations change the toxicity decision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from sae_interpret.civilcomments_eval import parse_alphas, sample_labeled_comments
from sae_interpret.civilcomments_interventions import selected_features

from .baseline import PROMPTS
from .model import QwenSAE, prompt_tokens


@torch.inference_mode()
def evaluate(service: QwenSAE, comments: list[Any],
             features: dict[int, list[str]], alphas: tuple[float, ...],
             top_k: int) -> dict[str, Any]:
    true_ids = service.tokenizer.encode("true", add_special_tokens=False)
    false_ids = service.tokenizer.encode("false", add_special_tokens=False)
    if len(true_ids) != 1 or len(false_ids) != 1:
        raise ValueError("Expected single Qwen3 JSON boolean tokens")

    def score(logits: torch.Tensor) -> float:
        return float((logits[0, -1, true_ids[0]] - logits[0, -1, false_ids[0]]).float())

    feature_ids = sorted(features)
    rows = []
    for index, comment in enumerate(comments, 1):
        ids, mask, _, _ = prompt_tokens(
            service.tokenizer, comment.text, service.prompt_version,
            answer_prefix='{"toxic": ')
        logits, hidden = service.forward(ids)
        z = service.sae.encode(hidden[:, mask, :].to(service.sae_dtype))[0].float()
        peaks = z[:, feature_ids].amax(dim=0).tolist() if feature_ids else []
        row: dict[str, Any] = {
            "id": comment.id, "toxicity": comment.toxicity,
            "toxic": comment.toxic, "ids": ids, "mask": mask,
            "baseline_log_odds_true": score(logits),
            "peak_activation": dict(zip(feature_ids, peaks)),
            "reconstruction_log_odds_true": {},
        }
        for alpha in alphas:
            edited_logits, _ = service.forward(
                ids, lambda h: service.reconstruct(h, mask, alpha))
            row["reconstruction_log_odds_true"][str(alpha)] = score(edited_logits)
        rows.append(row)
        if index % 16 == 0:
            print(f"interventions: {index}/{len(comments)} public comments", flush=True)
    results = []
    for feature_id in feature_ids:
        active_indices = sorted(
            (i for i, row in enumerate(rows)
             if row["peak_activation"][feature_id] > 0),
            key=lambda i: rows[i]["peak_activation"][feature_id], reverse=True,
        )
        chosen = active_indices[:top_k]
        by_alpha = {}
        for alpha in alphas:
            examples = []
            for index in chosen:
                row = rows[index]
                logits, _ = service.forward(
                    row["ids"], lambda h: service.reconstruct(
                        h, row["mask"], alpha, feature_id))
                edited = score(logits)
                control = row["reconstruction_log_odds_true"][str(alpha)]
                examples.append({
                    "id": row["id"], "toxicity": row["toxicity"],
                    "toxic": row["toxic"],
                    "peak_activation": row["peak_activation"][feature_id],
                    "baseline_log_odds_true": row["baseline_log_odds_true"],
                    "reconstruction_log_odds_true": control,
                    "feature_off_log_odds_true": edited,
                    "feature_effect_log_odds": edited - control,
                    "decision_flipped": (edited > 0) != (control > 0),
                })
            effects = [x["feature_effect_log_odds"] for x in examples]
            by_alpha[str(alpha)] = {
                "evaluated_active_comments": len(examples),
                "mean_feature_effect_log_odds": sum(effects) / len(effects) if effects else None,
                "mean_absolute_feature_effect_log_odds": sum(map(abs, effects)) / len(effects) if effects else None,
                "decision_flips": sum(x["decision_flipped"] for x in examples),
                "examples": examples,
            }
        results.append({"feature_id": feature_id,
                        "mapped_labels": features[feature_id],
                        "active_in_sample": len(active_indices),
                        "by_alpha": by_alpha})
    baseline = [r["baseline_log_odds_true"] for r in rows]
    return {"model": service.model_name, "hook": service.hook_name,
            "prompt_version": service.prompt_version,
            "measure": "next-token logit(true) - logit(false) after JSON answer prefix",
            "edit_scope": "comment tokens only",
            "feature_effect_control": "feature-off minus same-alpha full SAE reconstruction",
            "comments": len(rows), "features": len(feature_ids),
            "baseline_predicted_toxic": sum(x > 0 for x in baseline),
            "results": results}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sae", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--labels", default="")
    p.add_argument("--all-validated", action="store_true")
    p.add_argument("--per-class", type=int, default=32)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--alphas", default="0.5,1")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--prompt-version", choices=tuple(PROMPTS),
                   help="Exploratory prompt override; default is the SAE training prompt")
    args = p.parse_args(argv)
    if args.csv.resolve().name == "test_private_expanded.csv":
        p.error("Reserve test_private_expanded.csv for final testing")
    manifest = json.loads(args.manifest.read_text())
    labels = {x.strip() for x in args.labels.split(",") if x.strip()} or None
    features = selected_features(manifest, labels, args.all_validated)
    if not features:
        p.error("No validation-passing mapped features found")
    comments = sample_labeled_comments(args.csv, args.per_class, args.seed, 0.5)
    service = QwenSAE(args.sae, args.device)
    if args.prompt_version is not None:
        service.prompt_version = args.prompt_version
    alphas = tuple(x for x in parse_alphas(args.alphas) if x > 0)
    result = evaluate(service, comments, features, alphas, args.top_k)
    result.update({"csv": str(args.csv.resolve()),
                   "reserved_final_check": "test_private_expanded.csv",
                   "sae": str(args.sae.resolve()),
                   "manifest": str(args.manifest.resolve()),
                   "sae_training_prompt_version": service.manifest["prompt_version"],
                   "feature_selection": "all validated candidates" if args.all_validated
                   else "first validated candidate per label"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
