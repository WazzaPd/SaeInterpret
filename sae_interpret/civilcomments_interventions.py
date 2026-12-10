"""Test whether mapped SAE feature ablations change GPT-2 toxicity judgments.

Uses public-test comments for exploratory intervention results. The private
expanded test split is explicitly excluded and remains for a final check.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from .civilcomments_eval import HOOK_NAME, MODEL_NAME, sample_labeled_comments
from .web_app import (
    MAX_CONTEXT_TOKENS, ModelService, prompt_comment_mask,
    reconstructed_hidden, toxicity_prompt,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def selected_features(
    manifest: dict[str, Any], labels: set[str] | None,
    all_validated: bool = False,
) -> dict[int, list[str]]:
    """Map requested labels to their public-validation-passing SAE latents."""
    unknown = (labels or set()) - set(manifest["results"])
    if unknown:
        raise ValueError(f"Unknown labels: {', '.join(sorted(unknown))}")
    selected: dict[int, list[str]] = defaultdict(list)
    for label, result in manifest["results"].items():
        if labels is not None and label not in labels:
            continue
        candidates = [row for row in result.get("candidates", [])
                      if row.get("validation_passes_rule")]
        if not all_validated:
            candidates = candidates[:1]
        for candidate in candidates:
            feature_labels = selected[int(candidate["feature_id"])]
            if label not in feature_labels:
                feature_labels.append(label)
    if not selected:
        raise ValueError("No requested labels have a validation-passing SAE match")
    return dict(selected)


def yes_no_token_ids(tokenizer: Any) -> tuple[int, int]:
    ids = [tokenizer.encode(answer, add_special_tokens=False) for answer in (" Yes", " No")]
    if any(len(row) != 1 for row in ids):
        raise ValueError("Expected Yes and No to each be one GPT-2 token")
    return ids[0][0], ids[1][0]


def log_odds(logits: torch.Tensor, yes_id: int, no_id: int) -> float:
    last = logits[0, -1].float()
    return float(last[yes_id] - last[no_id])


def summarize_judgments(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    correct = sum((row[key] > 0) == row["toxic"] for row in rows)
    positives = [row[key] for row in rows if row["toxic"]]
    negatives = [row[key] for row in rows if not row["toxic"]]
    auc = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return {
        "accuracy": correct / len(rows),
        "auc": auc / (len(positives) * len(negatives)),
        "mean_yes_log_odds": sum(row[key] for row in rows) / len(rows),
    }


@torch.inference_mode()
def evaluate(
    service: ModelService, comments: list[Any], features: dict[int, list[str]],
    alphas: tuple[float, ...], top_k: int,
) -> dict[str, Any]:
    service.ensure_loaded()
    model, sae, device = service.model, service.sae, service.device
    yes_id, no_id = yes_no_token_ids(model.tokenizer)
    feature_ids = sorted(features)
    rows: list[dict[str, Any]] = []
    token_inputs: list[tuple[torch.Tensor, list[bool]]] = []
    for index, comment in enumerate(comments):
        comment_ids = model.tokenizer.encode(comment.text, add_special_tokens=False)
        window = model.tokenizer.decode(comment_ids[-MAX_CONTEXT_TOKENS:]).strip()
        prompt, span = toxicity_prompt(window)
        ids, mask = prompt_comment_mask(model.tokenizer, prompt, span)
        tokens = torch.tensor(
            [[model.tokenizer.bos_token_id, *ids]], dtype=torch.long, device=device
        )
        captured: list[torch.Tensor] = []

        def capture(hidden: torch.Tensor, hook: Any = None) -> torch.Tensor:
            captured.append(hidden)
            return hidden

        baseline = model.run_with_hooks(
            tokens, fwd_hooks=[(HOOK_NAME, capture)], return_type="logits"
        )
        if len(captured) != 1:
            raise RuntimeError("Expected one block-8 activation capture")
        z = sae.encode(captured[0][:, mask, :].to(next(sae.parameters()).dtype))
        peaks = z[0][:, feature_ids].float().amax(dim=0).tolist()
        row: dict[str, Any] = {
            "id": comment.id, "toxic": comment.toxic,
            "toxicity": comment.toxicity,
            "comment_tokens_total": len(comment_ids),
            "comment_tokens_used": min(len(comment_ids), MAX_CONTEXT_TOKENS),
            "baseline_log_odds_yes": log_odds(baseline, yes_id, no_id),
            "peak_activation": dict(zip(feature_ids, peaks)),
            "reconstruction_log_odds_yes": {},
        }
        for alpha in alphas:
            def reconstruct(hidden: torch.Tensor, hook: Any = None) -> torch.Tensor:
                return reconstructed_hidden(hidden, sae, alpha, None, mask)

            logits = model.run_with_hooks(
                tokens, fwd_hooks=[(HOOK_NAME, reconstruct)], return_type="logits"
            )
            row["reconstruction_log_odds_yes"][str(alpha)] = log_odds(
                logits, yes_id, no_id
            )
        rows.append(row)
        token_inputs.append((tokens, mask))
        if (index + 1) % 16 == 0:
            print(f"Scored {index + 1}/{len(comments)} public comments", flush=True)

    results: list[dict[str, Any]] = []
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
                tokens, mask = token_inputs[index]

                def ablate(hidden: torch.Tensor, hook: Any = None) -> torch.Tensor:
                    return reconstructed_hidden(hidden, sae, alpha, feature_id, mask)

                logits = model.run_with_hooks(
                    tokens, fwd_hooks=[(HOOK_NAME, ablate)], return_type="logits"
                )
                edited = log_odds(logits, yes_id, no_id)
                row = rows[index]
                control = row["reconstruction_log_odds_yes"][str(alpha)]
                examples.append({
                    "id": row["id"], "toxicity": row["toxicity"],
                    "toxic": row["toxic"],
                    "peak_activation": row["peak_activation"][feature_id],
                    "baseline_log_odds_yes": row["baseline_log_odds_yes"],
                    "reconstruction_log_odds_yes": control,
                    "feature_off_log_odds_yes": edited,
                    "feature_effect_log_odds": edited - control,
                    "yes_no_flipped": (edited > 0) != (control > 0),
                })
            effects = [row["feature_effect_log_odds"] for row in examples]
            by_alpha[str(alpha)] = {
                "evaluated_active_comments": len(examples),
                "mean_feature_effect_log_odds": sum(effects) / len(effects) if effects else None,
                "mean_absolute_feature_effect_log_odds": sum(map(abs, effects)) / len(effects) if effects else None,
                "yes_no_flips": sum(row["yes_no_flipped"] for row in examples),
                "examples": examples,
            }
        results.append({
            "feature_id": feature_id, "mapped_labels": features[feature_id],
            "active_in_sample": len(active_indices),
            "by_alpha": by_alpha,
        })
        print(f"Feature {feature_id}: {len(active_indices)} active, tested {len(chosen)}", flush=True)

    return {
        "model": MODEL_NAME, "hook": HOOK_NAME,
        "question": "Is this comment toxic? If so, why?",
        "measure": "first-answer-token logit( Yes) - logit( No)",
        "edit_scope": "target comment tokens in prompt only",
        "feature_effect_control": "feature-off minus same-alpha full SAE reconstruction",
        "selection": f"top {top_k} firing comments per feature from sampled public-test comments",
        "comments": len(rows), "features": len(feature_ids),
        "baseline": summarize_judgments(rows, "baseline_log_odds_yes"),
        "reconstruction": {
            str(alpha): summarize_judgments(
                [{**row, "score": row["reconstruction_log_odds_yes"][str(alpha)]}
                 for row in rows], "score"
            ) for alpha in alphas
        },
        "results": results,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sae", type=Path,
                        default=PROJECT_ROOT / "results/civilcomments-sae")
    parser.add_argument("--manifest", type=Path,
                        default=PROJECT_ROOT / "results/civilcomments-eval/debiaslens-all-labels.json")
    parser.add_argument("--csv", type=Path,
                        default=PROJECT_ROOT / "civil_comments_data/test_public_expanded.csv")
    parser.add_argument("--output", type=Path,
                        default=PROJECT_ROOT / "results/civilcomments-eval/interventions-public.json")
    parser.add_argument("--labels", default="",
                        help="Comma-separated mapped labels; default all validated labels")
    parser.add_argument("--all-validated", action="store_true",
                        help="Test every validation-passing candidate, not only the first per label")
    parser.add_argument("--per-class", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--alphas", default="0.5,1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    if args.csv.resolve().name == "test_private_expanded.csv":
        parser.error("Keep test_private_expanded.csv for the final check")
    if args.top_k <= 0:
        parser.error("--top-k must be positive")
    from .civilcomments_eval import parse_alphas
    alphas = tuple(a for a in parse_alphas(args.alphas) if a > 0)
    if not alphas:
        parser.error("Specify at least one positive alpha")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    labels = {label.strip() for label in args.labels.split(",") if label.strip()} or None
    features = selected_features(manifest, labels, args.all_validated)
    comments = sample_labeled_comments(args.csv, args.per_class, args.seed, 0.5)
    service = ModelService(args.sae, args.device)
    result = evaluate(service, comments, features, alphas, args.top_k)
    result.update({
        "csv": str(args.csv), "reserved_final_check": "test_private_expanded.csv",
        "seed": args.seed, "per_class": args.per_class,
        "alphas": list(alphas), "sae": str(args.sae),
        "manifest": str(args.manifest),
        "feature_selection": "all validation-passing candidates" if args.all_validated
                             else "first validation-passing candidate per label",
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
