"""Evaluate a trained GPT-2 SAE and detect CivilComments-associated features.

The reconstruction sweep replaces every block-8 residual activation with
alpha * SAE(h) + (1 - alpha) * h. Feature detection scores the maximum SAE
activation over all tokens in each comment. Neither command trains a model.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import torch


HOOK_NAME = "blocks.8.hook_resid_pre"
MODEL_NAME = "gpt2-small"


@dataclass(frozen=True)
class Comment:
    id: str
    text: str
    toxicity: float
    toxic: bool


def sample_labeled_comments(
    csv_path: Path, per_class: int, seed: int, threshold: float
) -> list[Comment]:
    """Draw a reproducible, balanced reservoir without loading the full CSV."""
    if per_class <= 0:
        raise ValueError("--per-class must be positive")
    if not 0 <= threshold <= 1:
        raise ValueError("--threshold must be between 0 and 1")
    rng = random.Random(seed)
    samples: dict[bool, list[Comment]] = {False: [], True: []}
    seen = {False: 0, True: 0}
    with csv_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        label_column = "target" if "target" in fields else "toxicity"
        if not {"id", "comment_text", label_column} <= fields:
            raise ValueError(
                f"{csv_path} needs id, comment_text, and target or toxicity columns"
            )
        for row in reader:
            content = row["comment_text"].strip()
            if not content or not row[label_column]:
                continue
            try:
                label = float(row[label_column])
            except ValueError:
                continue
            if not math.isfinite(label) or not 0 <= label <= 1:
                continue
            toxic = label >= threshold
            comment = Comment(row["id"], content, label, toxic)
            seen[toxic] += 1
            bucket = samples[toxic]
            if len(bucket) < per_class:
                bucket.append(comment)
            else:
                index = rng.randrange(seen[toxic])
                if index < per_class:
                    bucket[index] = comment
    if any(len(samples[group]) < per_class for group in (False, True)):
        raise ValueError(
            f"Need {per_class} comments per class; found "
            f"{len(samples[False])} non-toxic and {len(samples[True])} toxic"
        )
    result = samples[False] + samples[True]
    rng.shuffle(result)
    return result


def parse_alphas(value: str) -> tuple[float, ...]:
    try:
        alphas = {float(part.strip()) for part in value.split(",")}
    except ValueError as exc:
        raise ValueError("--alphas must be comma-separated numbers") from exc
    if not alphas or any(not math.isfinite(a) or not 0 <= a <= 1 for a in alphas):
        raise ValueError("Each alpha must be between 0 and 1")
    return tuple(sorted(alphas | {0.0}))


def blend_activation(
    original: torch.Tensor, reconstruction: torch.Tensor, alpha: float
) -> torch.Tensor:
    """Interpolate at the hook; alpha=0 is GPT-2 and alpha=1 is SAE(h)."""
    return original + alpha * (reconstruction.to(original.dtype) - original)


def auc_by_feature(
    features: torch.Tensor, labels: torch.Tensor, feature_batch: int = 64
) -> torch.Tensor:
    """Tie-aware AUROC for each column, with toxic comments as positives."""
    if features.ndim != 2 or labels.shape != (features.shape[0],):
        raise ValueError("Expected features [comments, features] and labels [comments]")
    positives = features[labels.bool()]
    negatives = features[~labels.bool()]
    if not len(positives) or not len(negatives):
        raise ValueError("AUROC needs both toxicity classes")
    output: list[torch.Tensor] = []
    for start in range(0, features.shape[1], feature_batch):
        pos = positives[:, None, start : start + feature_batch]
        neg = negatives[None, :, start : start + feature_batch]
        wins = (pos > neg).sum(dim=(0, 1))
        ties = (pos == neg).sum(dim=(0, 1))
        output.append((wins + ties * 0.5).float() / (len(positives) * len(negatives)))
    return torch.cat(output)


def _load_model_and_sae(sae_path: Path, device: str) -> tuple[Any, Any, str]:
    try:
        from sae_lens import SAE
        from transformer_lens import HookedTransformer
    except ImportError as exc:
        raise RuntimeError("Install dependencies with pip install -e '.[research]'") from exc
    resolved_device = (
        "cuda:0" if torch.cuda.is_available() else "cpu"
    ) if device == "auto" else device
    if resolved_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    model = HookedTransformer.from_pretrained_no_processing(
        MODEL_NAME, device=resolved_device, center_writing_weights=False
    )
    model.eval()
    sae = SAE.load_from_disk(str(sae_path), device=resolved_device)
    sae.eval()
    if sae.cfg.d_in != model.cfg.d_model:
        raise ValueError("SAE input width does not match GPT-2 residual width")
    metadata = sae.cfg.metadata
    if metadata.get("hook_name") != HOOK_NAME or metadata.get("model_name") != MODEL_NAME:
        raise ValueError("SAE metadata does not match GPT-2 block-8 residual stream")
    return model, sae, resolved_device


def _comment_tokens(tokenizer: Any, text: str) -> list[int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        raise ValueError("Comment tokenized to zero tokens")
    return ids


def _windows(ids: list[int], context_size: int) -> Iterator[tuple[int, list[int]]]:
    # Each independent context gets BOS, matching the training packer's limit.
    for start in range(0, len(ids), context_size - 1):
        yield start, ids[start : start + context_size - 1]


def _capture_activation(model: Any, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    captured: list[torch.Tensor] = []

    def capture(hidden: torch.Tensor, hook: Any = None) -> torch.Tensor:
        captured.append(hidden.detach())
        return hidden

    logits = model.run_with_hooks(
        tokens, fwd_hooks=[(HOOK_NAME, capture)], return_type="logits"
    )
    if len(captured) != 1:
        raise RuntimeError("Expected exactly one residual-stream capture")
    return logits.float(), captured[0]


def _tokens_on_device(ids: list[int], bos_id: int, device: str) -> torch.Tensor:
    return torch.tensor([[bos_id, *ids]], dtype=torch.long, device=device)


def _empty_metrics(alphas: tuple[float, ...]) -> dict[str, Any]:
    return {
        "comments": 0,
        "tokens": 0,
        "windows": 0,
        "squared_error": 0.0,
        "squared_activation": 0.0,
        "active_features": 0.0,
        "by_alpha": {alpha: {"nll": 0.0, "kl": 0.0} for alpha in alphas},
    }


def _finish_metrics(totals: dict[str, Any], d_in: int) -> dict[str, Any]:
    n = totals["tokens"]
    if not n:
        raise ValueError("No content tokens evaluated")
    return {
        "comments": totals["comments"],
        "tokens": n,
        "windows": totals["windows"],
        "relative_reconstruction_l2": math.sqrt(
            totals["squared_error"] / max(totals["squared_activation"], 1e-12)
        ),
        "reconstruction_mse": totals["squared_error"] / (n * d_in),
        "active_features_per_token": totals["active_features"] / n,
        "alpha": {
            str(alpha): {
                "next_token_nll": row["nll"] / n,
                "delta_nll_from_original": (
                    row["nll"] - totals["by_alpha"][0.0]["nll"]
                ) / n,
                "kl_from_original": row["kl"] / n,
                "relative_blended_l2": alpha * math.sqrt(
                    totals["squared_error"] / max(totals["squared_activation"], 1e-12)
                ),
            }
            for alpha, row in totals["by_alpha"].items()
        },
    }


@torch.inference_mode()
def reconstruction_sweep(
    model: Any,
    sae: Any,
    device: str,
    comments: list[Comment],
    alphas: tuple[float, ...],
    context_size: int,
) -> dict[str, Any]:
    totals = {"all": _empty_metrics(alphas), "toxic": _empty_metrics(alphas),
              "non_toxic": _empty_metrics(alphas)}
    bos = model.tokenizer.bos_token_id
    for index, comment in enumerate(comments, 1):
        groups = (totals["all"], totals["toxic" if comment.toxic else "non_toxic"])
        for group in groups:
            group["comments"] += 1
        ids = _comment_tokens(model.tokenizer, comment.text)
        for _, window in _windows(ids, context_size):
            tokens = _tokens_on_device(window, bos, device)
            base_logits, hidden = _capture_activation(model, tokens)
            features = sae.encode(hidden.to(next(sae.parameters()).dtype))
            reconstruction = sae.decode(features)
            target = tokens[0, 1:]
            original_logp = base_logits[0, :-1].log_softmax(-1)
            original_nll = -original_logp.gather(1, target[:, None]).sum().item()
            original_prob = original_logp.exp()
            error = (reconstruction[:, 1:].float() - hidden[:, 1:].float())
            error_sq = error.square().sum().item()
            hidden_sq = hidden[:, 1:].float().square().sum().item()
            active = (features[:, 1:] != 0).sum().item()
            for group in groups:
                group["tokens"] += len(window)
                group["windows"] += 1
                group["squared_error"] += error_sq
                group["squared_activation"] += hidden_sq
                group["active_features"] += active
                group["by_alpha"][0.0]["nll"] += original_nll
            for alpha in alphas:
                if alpha == 0:
                    continue

                def replace(h: torch.Tensor, hook: Any = None) -> torch.Tensor:
                    return blend_activation(h, reconstruction, alpha)

                changed = model.run_with_hooks(
                    tokens, fwd_hooks=[(HOOK_NAME, replace)], return_type="logits"
                )[0, :-1].float().log_softmax(-1)
                nll = -changed.gather(1, target[:, None]).sum().item()
                kl = (original_prob * (original_logp - changed)).sum().item()
                for group in groups:
                    group["by_alpha"][alpha]["nll"] += nll
                    group["by_alpha"][alpha]["kl"] += kl
        if index % 25 == 0:
            print(f"reconstruction: {index}/{len(comments)} comments", flush=True)
    return {name: _finish_metrics(value, sae.cfg.d_in) for name, value in totals.items()}


@torch.inference_mode()
def feature_matrix(
    model: Any, sae: Any, device: str, comments: list[Comment], context_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Maximum activation and its token offset for each comment and feature."""
    values: list[torch.Tensor] = []
    positions: list[torch.Tensor] = []
    bos = model.tokenizer.bos_token_id
    dtype = next(sae.parameters()).dtype
    for index, comment in enumerate(comments, 1):
        ids = _comment_tokens(model.tokenizer, comment.text)
        maximum = torch.zeros(sae.cfg.d_sae, device=device)
        argmax = torch.zeros(sae.cfg.d_sae, dtype=torch.int32, device=device)
        for offset, window in _windows(ids, context_size):
            tokens = _tokens_on_device(window, bos, device)
            _, hidden = _capture_activation(model, tokens)
            activations = sae.encode(hidden.to(dtype))[0, 1:].float()
            candidate, local_position = activations.max(dim=0)
            improved = candidate > maximum
            maximum = torch.where(improved, candidate, maximum)
            argmax = torch.where(
                improved, (local_position + offset).int(), argmax
            )
        values.append(maximum.cpu())
        positions.append(argmax.cpu())
        if index % 50 == 0:
            print(f"features: {index}/{len(comments)} comments", flush=True)
    return torch.stack(values), torch.stack(positions)


def _examples_for_feature(
    feature_id: int,
    comments: list[Comment],
    values: torch.Tensor,
    positions: torch.Tensor,
    tokenizer: Any,
    count: int = 3,
) -> list[dict[str, Any]]:
    examples = []
    for index in torch.argsort(values[:, feature_id], descending=True).tolist():
        activation = values[index, feature_id].item()
        if activation <= 0 or len(examples) >= count:
            break
        comment = comments[index]
        ids = _comment_tokens(tokenizer, comment.text)
        position = int(positions[index, feature_id])
        examples.append({
            "id": comment.id,
            "toxicity": comment.toxicity,
            "activation": activation,
            "token_offset": position,
            "context": tokenizer.decode(ids[max(0, position - 12) : position + 13]),
        })
    return examples


def detect_features(
    model: Any,
    sae: Any,
    device: str,
    discovery: list[Comment],
    validation: list[Comment],
    context_size: int,
    top_k: int,
    min_fires: int,
) -> dict[str, Any]:
    discover_x, discover_positions = feature_matrix(
        model, sae, device, discovery, context_size
    )
    validate_x, _ = feature_matrix(model, sae, device, validation, context_size)
    discover_y = torch.tensor([row.toxic for row in discovery])
    validate_y = torch.tensor([row.toxic for row in validation])
    discover_auc = auc_by_feature(discover_x, discover_y)
    validate_auc = auc_by_feature(validate_x, validate_y)
    fires = (discover_x > 0).sum(dim=0)
    eligible = torch.where(fires >= min_fires)[0].tolist()
    if not eligible:
        raise ValueError("No features pass --min-fires; lower the threshold")
    candidates: list[dict[str, Any]] = []
    for direction, reverse in (("toxic", True), ("non_toxic", False)):
        ordered = sorted(eligible, key=lambda i: float(discover_auc[i]), reverse=reverse)
        for feature_id in ordered[:top_k]:
            pos = discover_x[discover_y, feature_id]
            neg = discover_x[~discover_y, feature_id]
            candidates.append({
                "feature_id": feature_id,
                "associated_with": direction,
                "discovery_auc": float(discover_auc[feature_id]),
                "validation_auc": float(validate_auc[feature_id]),
                "discovery_mean_max_activation": {
                    "toxic": float(pos.mean()), "non_toxic": float(neg.mean())
                },
                "discovery_fire_rate": {
                    "toxic": float((pos > 0).float().mean()),
                    "non_toxic": float((neg > 0).float().mean()),
                },
                "top_discovery_contexts": _examples_for_feature(
                    feature_id, discovery, discover_x, discover_positions,
                    model.tokenizer,
                ),
            })
    return {
        "selection_rule": "max SAE activation across all comment tokens; rank by discovery AUROC",
        "label_rule": "toxic when toxicity >= threshold",
        "discovery_counts": {"toxic": int(discover_y.sum()),
                             "non_toxic": int((~discover_y).sum())},
        "validation_counts": {"toxic": int(validate_y.sum()),
                            "non_toxic": int((~validate_y).sum())},
        "eligible_features": len(eligible),
        "candidates": candidates,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("reconstruct", "detect"):
        sub = subparsers.add_parser(name)
        sub.add_argument("--sae", required=True, type=Path, help="Trained SAE directory")
        sub.add_argument("--output", required=True, type=Path)
        sub.add_argument("--per-class", type=int, default=128)
        sub.add_argument("--threshold", type=float, default=0.5)
        sub.add_argument("--context-size", type=int, default=128)
        sub.add_argument("--seed", type=int, default=42)
        sub.add_argument("--device", default="auto")
        if name == "reconstruct":
            sub.add_argument("--csv", required=True, type=Path)
            sub.add_argument("--alphas", default="0,0.25,0.5,0.75,1")
        else:
            sub.add_argument("--discovery-csv", required=True, type=Path)
            sub.add_argument("--validation-csv", required=True, type=Path)
            sub.add_argument("--top-k", type=int, default=20)
            sub.add_argument("--min-fires", type=int, default=5)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if not 2 <= args.context_size <= 1024:
        raise ValueError("--context-size must be between 2 and 1024")
    if args.command == "detect" and (args.top_k <= 0 or args.min_fires <= 0):
        raise ValueError("--top-k and --min-fires must be positive")
    args.output = args.output.expanduser().resolve()
    args.sae = args.sae.expanduser().resolve()
    if not (args.sae / "sae_weights.safetensors").is_file():
        raise ValueError(f"SAE weights not found in {args.sae}")
    if args.command == "reconstruct":
        csv_path = args.csv.expanduser().resolve()
        comments = sample_labeled_comments(
            csv_path, args.per_class, args.seed, args.threshold
        )
        alphas = parse_alphas(args.alphas)
    else:
        discovery_csv = args.discovery_csv.expanduser().resolve()
        validation_csv = args.validation_csv.expanduser().resolve()
        if discovery_csv == validation_csv:
            raise ValueError("Discovery and validation CSVs must differ")
        discovery = sample_labeled_comments(
            discovery_csv, args.per_class, args.seed, args.threshold
        )
        validation = sample_labeled_comments(
            validation_csv, args.per_class, args.seed + 1, args.threshold
        )
    model, sae, device = _load_model_and_sae(args.sae, args.device)
    if args.command == "reconstruct":
        result = {
            "model": MODEL_NAME, "hook": HOOK_NAME, "sae": str(args.sae),
            "csv": str(csv_path), "threshold": args.threshold,
            "sampling": "balanced reservoir; equal toxic and non-toxic comments",
            "context_size": args.context_size,
            "metrics": reconstruction_sweep(
                model, sae, device, comments, alphas, args.context_size
            ),
        }
    else:
        result = {
            "model": MODEL_NAME, "hook": HOOK_NAME, "sae": str(args.sae),
            "discovery_csv": str(discovery_csv),
            "validation_csv": str(validation_csv),
            "threshold": args.threshold,
            "sampling": "balanced reservoir in each CSV",
            "context_size": args.context_size,
            **detect_features(
                model, sae, device, discovery, validation,
                args.context_size, args.top_k, args.min_fires,
            ),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "summary": result.get("metrics", {
        "candidates": len(result.get("candidates", [])),
        "eligible_features": result.get("eligible_features"),
    })}, indent=2))


if __name__ == "__main__":
    main()
