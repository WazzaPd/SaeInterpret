"""Qwen3 SAE reconstruction sweep and comment-only feature activations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from sae_interpret.civilcomments_eval import parse_alphas, sample_labeled_comments

from .model import QwenSAE, prompt_tokens


@torch.inference_mode()
def feature_matrix(service: QwenSAE, comments: list[Any]
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    values = []
    positions = []
    for index, comment in enumerate(comments, 1):
        ids, mask, _, _ = prompt_tokens(
            service.tokenizer, comment.text, service.prompt_version, False)
        _, hidden = service.forward(ids)
        z = service.sae.encode(hidden[:, mask, :].to(service.sae_dtype))[0].float()
        peak, position = z.max(dim=0)
        values.append(peak.cpu())
        positions.append(position.int().cpu())
        if index % 50 == 0:
            print(f"features: {index}/{len(comments)} comments", flush=True)
    return torch.stack(values), torch.stack(positions)


@torch.inference_mode()
def reconstruction_sweep(service: QwenSAE, comments: list[Any],
                         alphas: tuple[float, ...]) -> dict[str, Any]:
    totals = {key: {"comments": 0, "tokens": 0, "error_sq": 0.0,
                    "hidden_sq": 0.0, "active": 0,
                    "alphas": {str(alpha): {"nll": 0.0, "kl": 0.0}
                               for alpha in alphas}}
              for key in ("all", "toxic", "non_toxic")}
    for index, comment in enumerate(comments, 1):
        ids, mask, _, _ = prompt_tokens(
            service.tokenizer, comment.text, service.prompt_version, False)
        baseline_logits, hidden = service.forward(ids)
        target_mask = torch.tensor(mask[1:], device=service.device)
        target = torch.tensor(ids[1:], device=service.device)[target_mask]
        baseline_logp = baseline_logits[0, :-1][target_mask].float().log_softmax(-1)
        selected = hidden[:, mask, :]
        z = service.sae.encode(selected.to(service.sae_dtype))
        reconstruction = service.sae.decode(z).float()
        error_sq = float((selected.float() - reconstruction).square().sum())
        hidden_sq = float(selected.float().square().sum())
        groups = (totals["all"], totals["toxic" if comment.toxic else "non_toxic"])
        for group in groups:
            group["comments"] += 1
            group["tokens"] += len(target)
            group["error_sq"] += error_sq
            group["hidden_sq"] += hidden_sq
            group["active"] += int((z > 0).sum())
        for alpha in alphas:
            if alpha == 0:
                logp = baseline_logp
            else:
                edited_logits, _ = service.forward(
                    ids, lambda h: service.reconstruct(h, mask, alpha))
                logp = edited_logits[0, :-1][target_mask].float().log_softmax(-1)
            nll = float(-logp.gather(1, target[:, None]).sum())
            kl = float((baseline_logp.exp() * (baseline_logp - logp)).sum())
            for group in groups:
                group["alphas"][str(alpha)]["nll"] += nll
                group["alphas"][str(alpha)]["kl"] += kl
        if index % 25 == 0:
            print(f"reconstruction: {index}/{len(comments)} comments", flush=True)
    return {name: {"comments": row["comments"], "tokens": row["tokens"],
                   "normalized_mse": row["error_sq"] / max(row["hidden_sq"], 1e-12),
                   "mean_active_features_per_token": row["active"] / max(row["tokens"], 1),
                   "by_alpha": {
                       alpha: {"nll_per_token": score["nll"] / max(row["tokens"], 1),
                               "kl_from_original_per_token": score["kl"] / max(row["tokens"], 1)}
                       for alpha, score in row["alphas"].items()}}
            for name, row in totals.items()}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sae", type=Path, required=True)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--per-class", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--alphas", default="0,0.25,0.5,0.75,1")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args(argv)
    if args.csv.resolve().name == "test_private_expanded.csv":
        p.error("Reserve test_private_expanded.csv for the final check")
    comments = sample_labeled_comments(args.csv, args.per_class, args.seed, 0.5)
    service = QwenSAE(args.sae, args.device)
    alphas = parse_alphas(args.alphas)
    result = {"model": service.model_name, "hook": service.hook_name,
              "sae": str(args.sae.resolve()), "csv": str(args.csv.resolve()),
              "prompt_version": service.prompt_version,
              "sampling": "balanced reservoir from public data",
              "edit_scope": "comment tokens only",
              "metrics": reconstruction_sweep(service, comments, alphas)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "metrics": result["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
