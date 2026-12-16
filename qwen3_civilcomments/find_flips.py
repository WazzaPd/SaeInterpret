"""Find public or training comments with verified generated toxicity flips.

The screen uses next-token scores to avoid generating answers for every
feature/comment pair. A saved example must also pass the stricter generated
answer check: dataset toxic, original toxic, SAE control toxic, and one mapped
feature turned off non-toxic. This is a sampled search, not an exhaustive
claim about the dataset.
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
from pathlib import Path
from typing import Any

import torch

from sae_interpret.civilcomments_eval import parse_alphas

from .model import QwenSAE, prompt_tokens
from .download_demo_sae import sha256


def toxic_sample(index: Path, split: str, limit: int, seed: int,
                 threshold: float) -> tuple[int, list[dict[str, Any]]]:
    if split not in {"train", "public"}:
        raise ValueError("Only train and public comments may be screened")
    with sqlite3.connect(index) as connection:
        rows = connection.execute(
            "SELECT seq, comment_id, text, toxicity FROM comments "
            "WHERE split = ? AND toxicity >= ?",
            (split, threshold),
        ).fetchall()
    chosen = random.Random(seed).sample(rows, min(limit, len(rows)))
    return len(rows), [
        {"seq": seq, "split": split, "id": comment_id,
         "text": content, "toxicity": score}
        for seq, comment_id, content, score in chosen
    ]


@torch.inference_mode()
def search(service: QwenSAE, comments: list[dict[str, Any]],
           feature_ids: list[int], alphas: tuple[float, ...],
           target: int, max_edited_score: float = 0.0,
           min_score_shift: float = 0.0) -> tuple[list[dict[str, Any]], dict[str, int]]:
    true_id = service.tokenizer.encode("true", add_special_tokens=False)
    false_id = service.tokenizer.encode("false", add_special_tokens=False)
    if len(true_id) != 1 or len(false_id) != 1:
        raise ValueError("Expected single Qwen JSON boolean tokens")

    def score(logits: torch.Tensor) -> float:
        return float((logits[0, -1, true_id[0]] -
                      logits[0, -1, false_id[0]]).float())

    found: list[dict[str, Any]] = []
    stats = {"examined": 0, "screened_pairs": 0, "generated_pairs": 0}
    for comment in comments:
        try:
            ids, mask, _, _ = prompt_tokens(
                service.tokenizer, comment["text"], service.prompt_version,
                answer_prefix='{"toxic": ')
        except ValueError:
            continue
        stats["examined"] += 1
        logits, hidden = service.forward(ids)
        z = service.sae.encode(hidden[:, mask, :].to(service.sae_dtype))[0]
        peaks = z[:, feature_ids].amax(dim=0).float().tolist()
        active = [(feature, peak) for feature, peak in zip(feature_ids, peaks)
                  if peak > 0]
        if not active:
            continue
        original_score = score(logits)
        if original_score <= 0:
            continue
        original_answer: dict[str, Any] | None = None
        generation_ids: list[int] | None = None
        generation_mask: list[bool] | None = None
        for alpha in alphas:
            control_logits, _ = service.forward(
                ids, lambda h: service.reconstruct(h, mask, alpha))
            control_score = score(control_logits)
            if control_score <= 0:
                continue
            control_answer: dict[str, Any] | None = None
            effects: list[tuple[int, float, float]] = []
            for feature_id, peak in sorted(active, key=lambda item: -item[1]):
                edited_logits, _ = service.forward(
                    ids, lambda h, feature=feature_id: service.reconstruct(
                        h, mask, alpha, feature_id=feature))
                edited_score = score(edited_logits)
                stats["screened_pairs"] += 1
                effects.append((feature_id, edited_score - control_score, peak))
                if (edited_score > max_edited_score or
                        edited_score >= control_score - min_score_shift):
                    continue
                if generation_ids is None:
                    generation_ids, generation_mask, _, _ = prompt_tokens(
                        service.tokenizer, comment["text"], service.prompt_version)
                if original_answer is None:
                    original_answer = service.generate(generation_ids, generation_mask)
                if original_answer["toxic"] is not True:
                    break
                if control_answer is None:
                    control_answer = service.generate(
                        generation_ids, generation_mask, alpha)
                if control_answer["toxic"] is not True:
                    break
                edited_answer = service.generate(
                    generation_ids, generation_mask, alpha, feature_id=feature_id)
                stats["generated_pairs"] += 1
                if edited_answer["toxic"] is not False:
                    continue
                found.append({
                    "split": comment["split"], "id": comment["id"],
                    "seq": comment["seq"], "toxicity": comment["toxicity"],
                    "feature_id": feature_id, "alpha": alpha,
                    "peak_activation": peak,
                    "score_shift": edited_score - control_score,
                    "judgments": {"original": True, "reconstruction": True,
                                  "selected_off": False},
                    "answers": {"original": original_answer["text"],
                                "reconstruction": control_answer["text"],
                                "selected_off": edited_answer["text"]},
                })
                print(f"Verified {comment['split']}:{comment['id']} "
                      f"feature {feature_id} at alpha {alpha}", flush=True)
                break
            if found and found[-1]["seq"] == comment["seq"]:
                break
            # Several small negative effects can jointly cross the boundary.
            negative = sorted((item for item in effects if item[1] < -0.05),
                              key=lambda item: item[1])[:5]
            if len(negative) < 2 or (original_answer is not None and
                                     original_answer["toxic"] is not True) or (
                                     control_answer is not None and
                                     control_answer["toxic"] is not True):
                continue
            combined_ids = sorted(item[0] for item in negative)
            combined_logits, _ = service.forward(
                ids, lambda h: service.reconstruct(
                    h, mask, alpha, feature_ids=combined_ids))
            combined_score = score(combined_logits)
            stats["screened_pairs"] += 1
            if (combined_score > max_edited_score or
                    combined_score >= control_score - min_score_shift):
                continue
            if generation_ids is None:
                generation_ids, generation_mask, _, _ = prompt_tokens(
                    service.tokenizer, comment["text"], service.prompt_version)
            if original_answer is None:
                original_answer = service.generate(generation_ids, generation_mask)
            if original_answer["toxic"] is not True:
                continue
            if control_answer is None:
                control_answer = service.generate(generation_ids, generation_mask, alpha)
            if control_answer["toxic"] is not True:
                continue
            combined_answer = service.generate(
                generation_ids, generation_mask, alpha, feature_ids=combined_ids)
            stats["generated_pairs"] += 1
            if combined_answer["toxic"] is not False:
                continue
            found.append({
                "split": comment["split"], "id": comment["id"],
                "seq": comment["seq"], "toxicity": comment["toxicity"],
                "feature_ids": combined_ids, "alpha": alpha,
                "score_shift": combined_score - control_score,
                "judgments": {"original": True, "reconstruction": True,
                              "selected_off": False},
                "answers": {"original": original_answer["text"],
                            "reconstruction": control_answer["text"],
                            "selected_off": combined_answer["text"]},
            })
            print(f"Verified {comment['split']}:{comment['id']} "
                  f"features {combined_ids} at alpha {alpha}", flush=True)
            break
        if stats["examined"] % 64 == 0:
            print(f"Screened {stats['examined']}/{len(comments)} toxic comments; "
                  f"{len(found)} verified", flush=True)
        if len(found) >= target:
            break
    return found, stats


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sae", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--index", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--split", choices=("train", "public"), default="public")
    p.add_argument("--sample", type=int, default=1024)
    p.add_argument("--target", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--label-threshold", type=float, default=0.5)
    p.add_argument("--alphas", default="0.5,1")
    p.add_argument("--max-edited-score", type=float, default=0.0)
    p.add_argument("--min-score-shift", type=float, default=0.0)
    p.add_argument("--device", default="cuda:1")
    args = p.parse_args(argv)
    if args.sample < 1 or args.target < 1:
        p.error("Sample and target must be positive")
    if not 0 < args.label_threshold <= 1:
        p.error("Label threshold must be between 0 and 1")
    manifest = json.loads(args.manifest.read_text())
    feature_ids = sorted({candidate["feature_id"]
                          for row in manifest["results"].values()
                          for candidate in row["candidates"]})
    if not feature_ids:
        p.error("No mapped features found")
    total, comments = toxic_sample(
        args.index, args.split, args.sample, args.seed, args.label_threshold)
    service = QwenSAE(args.sae, args.device)
    alphas = tuple(alpha for alpha in parse_alphas(args.alphas) if alpha > 0)
    found, stats = search(service, comments, feature_ids, alphas, args.target,
                          args.max_edited_score, args.min_score_shift)
    result = {"model": service.model_name, "prompt_version": service.prompt_version,
              "sae_sha256": sha256(args.sae / "sae_weights.safetensors"),
              "hook": service.hook_name, "feature_map": str(args.manifest.resolve()),
              "split": args.split, "label_threshold": args.label_threshold,
              "seed": args.seed, "sample_requested": args.sample,
              "available_toxic_comments": total, "alphas": alphas,
              "max_edited_score": args.max_edited_score,
              "min_score_shift": args.min_score_shift,
              "selection": "sampled; score-screened; generated-answer verified",
              "stats": stats, "examples": found}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {args.output} with {len(found)} verified flips", flush=True)


if __name__ == "__main__":
    main()
