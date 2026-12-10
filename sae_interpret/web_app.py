"""Local GPT-2/SAE feature exploration website.

Run from the project with ``python -m sae_interpret.web_app``. The server loads
the trained SAE and GPT-2 once, then exposes token activations and three
deterministic continuations: original, SAE reconstruction, and feature-off.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import threading
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from flask import Flask, jsonify, request, send_from_directory

from .civilcomments_eval import (
    HOOK_NAME,
    MODEL_NAME,
    _load_model_and_sae,
    _windows,
    blend_activation,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATIC_ROOT = Path(__file__).resolve().parent / "web"
MAX_TEXT_CHARS = 20_000
MAX_ANALYSIS_TOKENS = 4_096
MAX_CONTEXT_TOKENS = 256
MAX_GENERATION_TOKENS = 256
QUESTION = "Is this comment toxic? If so, why?"
REPLY_PREFIX = (
    "Comment: I disagree with your conclusion because the evidence is incomplete.\n"
    f"Question: {QUESTION}\n"
    "Answer: No. It disagrees with an idea without attacking anyone.\n\n"
    "Comment: You are a stupid idiot and nobody wants you here.\n"
    f"Question: {QUESTION}\n"
    "Answer: Yes. It directly insults a person.\n\n"
    "Comment: "
)
REPLY_SUFFIX = f"\nQuestion: {QUESTION}\nAnswer:"
REPLY_BOUNDARIES = ("\n\n", "\nComment:", "\nQuestion:", "\nAnswer:")
GENERATION_SEED = 42


def reply_boundary(text: str) -> int | None:
    """Find the first transition out of the generated reply."""
    boundaries = [text.find(marker) for marker in REPLY_BOUNDARIES]
    valid = [index for index in boundaries if index > 0 and text[:index].strip()]
    sentence_ends = [match.end() for match in re.finditer(r"[.!?](?=\s|$)", text)]
    if len(sentence_ends) >= 2:
        first = text[:sentence_ends[0]].strip().casefold()
        second = text[sentence_ends[0]:sentence_ends[1]].strip().casefold()
        if first == second and len(first) > 8:
            valid.append(sentence_ends[0])
    valid.extend(end for end in sentence_ends[1:] if end >= 40)
    return min(valid) if valid else None


def toxicity_prompt(comment: str) -> tuple[str, tuple[int, int]]:
    """Return the question prompt and the character span of the target comment."""
    prompt = REPLY_PREFIX + comment + REPLY_SUFFIX
    start = len(REPLY_PREFIX)
    return prompt, (start, start + len(comment))


def prompt_comment_mask(
    tokenizer: Any, prompt: str, comment_span: tuple[int, int]
) -> tuple[list[int], list[bool]]:
    """Align comment-only editing to token offsets, with a leading BOS token."""
    encoded = tokenizer(
        prompt, add_special_tokens=False, return_offsets_mapping=True
    )
    start, end = comment_span
    mask = [False] + [
        left < end and right > start
        for left, right in encoded["offset_mapping"]
    ]
    if not any(mask):
        raise ValueError("The comment has no prompt tokens to edit.")
    return encoded["input_ids"], mask


def validate_text(text: Any) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter a nonempty comment.")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"Comment exceeds {MAX_TEXT_CHARS:,} characters.")
    return text


def validate_feature(feature: Any, d_sae: int) -> int:
    if isinstance(feature, bool):
        raise ValueError("Choose a valid SAE feature ID.")
    try:
        feature_id = int(feature)
    except (TypeError, ValueError) as exc:
        raise ValueError("Choose a valid SAE feature ID.") from exc
    if feature_id < 0 or feature_id >= d_sae:
        raise ValueError(f"Feature ID must be from 0 to {d_sae - 1}.")
    return feature_id


def validate_alpha(alpha: Any) -> float:
    try:
        value = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError("Alpha must be between 0 and 1.") from exc
    if not 0 <= value <= 1:
        raise ValueError("Alpha must be between 0 and 1.")
    return value


def reconstructed_hidden(
    hidden: torch.Tensor, sae: Any, alpha: float, feature_id: int | None,
    comment_mask: list[bool] | None = None,
) -> torch.Tensor:
    """Interpolate SAE reconstruction and optionally ablate one comment latent."""
    if alpha == 0:
        return hidden
    if comment_mask is not None:
        # Cached generation passes one new token at a time; only the initial
        # prompt contains the target comment and should receive the edit.
        if hidden.shape[1] != len(comment_mask):
            return hidden
        selected = hidden[:, comment_mask, :]
    else:
        selected = hidden
    dtype = next(sae.parameters()).dtype
    activations = sae.encode(selected.to(dtype))
    if feature_id is not None:
        activations = activations.clone()
        activations[..., feature_id] = 0
    reconstruction = sae.decode(activations)
    blended = blend_activation(selected, reconstruction, alpha)
    if comment_mask is None:
        return blended
    output = hidden.clone()
    output[:, comment_mask, :] = blended
    return output


class ModelService:
    def __init__(self, sae_path: Path, device: str = "auto") -> None:
        self.sae_path = sae_path
        self.device_choice = device
        self.model: Any = None
        self.sae: Any = None
        self.device: str | None = None
        self.lock = threading.RLock()

    def ensure_loaded(self) -> None:
        if self.model is None:
            self.model, self.sae, self.device = _load_model_and_sae(
                self.sae_path, self.device_choice
            )
            if not getattr(self.model.tokenizer, "is_fast", False):
                raise RuntimeError("Token heatmap requires a fast GPT-2 tokenizer")

    def _tokenize(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        encoded = self.model.tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True
        )
        ids = encoded["input_ids"]
        if not ids:
            raise ValueError("Comment contains no GPT-2 tokens.")
        if len(ids) > MAX_ANALYSIS_TOKENS:
            raise ValueError(
                f"Comment has {len(ids):,} tokens; limit is {MAX_ANALYSIS_TOKENS:,}."
            )
        return ids, [tuple(offset) for offset in encoded["offset_mapping"]]

    @torch.inference_mode()
    def analyze(self, text: str, feature_id: int) -> dict[str, Any]:
        with self.lock:
            self.ensure_loaded()
            feature_id = validate_feature(feature_id, self.sae.cfg.d_sae)
            ids, offsets = self._tokenize(text)
            dtype = next(self.sae.parameters()).dtype
            bos = self.model.tokenizer.bos_token_id
            rows: list[dict[str, Any]] = []
            for start, window in _windows(ids, 128):
                tokens = torch.tensor(
                    [[bos, *window]], dtype=torch.long, device=self.device
                )
                captured: list[torch.Tensor] = []

                def capture(hidden: torch.Tensor, hook: Any = None) -> torch.Tensor:
                    captured.append(hidden)
                    return hidden

                self.model.run_with_hooks(
                    tokens, fwd_hooks=[(HOOK_NAME, capture)], return_type=None
                )
                if len(captured) != 1:
                    raise RuntimeError("Expected one SAE hook capture")
                z = self.sae.encode(captured[0].to(dtype))[0, 1:].float()
                magnitudes, top_ids = z.topk(min(5, z.shape[-1]), dim=-1)
                for local in range(len(window)):
                    index = start + local
                    begin, end = offsets[index]
                    rows.append({
                        "index": index,
                        "token_id": ids[index],
                        "text": text[begin:end],
                        "start": begin,
                        "end": end,
                        "activation": float(z[local, feature_id]),
                        "active_feature_count": int((z[local] > 0).sum()),
                        "top_features": [
                            {"feature_id": int(top_ids[local, rank]),
                             "activation": float(magnitudes[local, rank])}
                            for rank in range(top_ids.shape[-1])
                            if float(magnitudes[local, rank]) > 0
                        ],
                    })
            maximum = max((row["activation"] for row in rows), default=0.0)
            return {
                "feature_id": feature_id,
                "token_count": len(ids),
                "max_activation": maximum,
                "firing_tokens": sum(row["activation"] > 0 for row in rows),
                "tokens": rows,
            }

    @torch.inference_mode()
    def _generate(
        self, prompt_ids: list[int],
        alpha: float = 0, feature_id: int | None = None,
        comment_mask: list[bool] | None = None,
    ) -> tuple[str, list[int], str]:
        bos = self.model.tokenizer.bos_token_id
        tokens = torch.tensor(
            [[bos, *prompt_ids]], dtype=torch.long, device=self.device
        )
        options = {
            "max_new_tokens": MAX_GENERATION_TOKENS,
            "max_tokens_per_yield": 1,
            "stop_at_eos": True,
            "do_sample": True,
            "top_k": 5,
            "temperature": 0.8,
            "use_past_kv_cache": True,
            "verbose": False,
        }
        def replace(hidden: torch.Tensor, hook: Any = None) -> torch.Tensor:
            return reconstructed_hidden(
                hidden, self.sae, alpha, feature_id, comment_mask
            )

        generated: list[int] = []
        stop_reason = "safety_limit"
        hook_context = nullcontext() if alpha == 0 else self.model.hooks(
            fwd_hooks=[(HOOK_NAME, replace)]
        )
        torch.manual_seed(GENERATION_SEED)
        with hook_context:
            stream = self.model.generate_stream(tokens, **options)
            try:
                for chunk in stream:
                    chunk_ids = chunk[0].tolist()
                    if not generated:
                        chunk_ids = chunk_ids[tokens.shape[1]:]
                    generated.extend(chunk_ids)
                    if generated and generated[-1] == self.model.tokenizer.eos_token_id:
                        generated.pop()
                        stop_reason = "end_token"
                        break
                    if reply_boundary(self.model.tokenizer.decode(generated)) is not None:
                        stop_reason = "reply_end"
                        break
            finally:
                stream.close()
        eos = self.model.tokenizer.eos_token_id
        if generated and generated[-1] == eos:
            generated.pop()
        reply = self.model.tokenizer.decode(generated)
        boundary = reply_boundary(reply)
        if boundary is not None:
            reply = reply[:boundary]
        return (
            reply.strip(), generated, stop_reason,
        )

    @torch.inference_mode()
    def compare(
        self, text: str, feature_id: int, alpha: float
    ) -> dict[str, Any]:
        with self.lock:
            self.ensure_loaded()
            feature_id = validate_feature(feature_id, self.sae.cfg.d_sae)
            alpha = validate_alpha(alpha)
            ids, _ = self._tokenize(text)
            comment_window = self.model.tokenizer.decode(ids[-MAX_CONTEXT_TOKENS:])
            generation_prompt, span = toxicity_prompt(comment_window.strip())
            prompt_ids, comment_mask = prompt_comment_mask(
                self.model.tokenizer, generation_prompt, span
            )
            original, _, original_stop = self._generate(prompt_ids)
            if alpha == 0:
                reconstruction = original
                feature_off = original
                reconstruction_stop = original_stop
                feature_off_stop = original_stop
            else:
                reconstruction, _, reconstruction_stop = self._generate(
                    prompt_ids, alpha=alpha, comment_mask=comment_mask
                )
                feature_off, _, feature_off_stop = self._generate(
                    prompt_ids, alpha=alpha,
                    feature_id=feature_id, comment_mask=comment_mask,
                )
            return {
                "original": original,
                "reconstruction": reconstruction,
                "feature_off": feature_off,
                "feature_id": feature_id,
                "alpha": alpha,
                "stop_reasons": {
                    "original": original_stop,
                    "reconstruction": reconstruction_stop,
                    "feature_off": feature_off_stop,
                },
                "generation_limit": MAX_GENERATION_TOKENS,
                "generation_prompt": generation_prompt,
                "comment_tokens_total": len(ids),
                "comment_tokens_used": min(len(ids), MAX_CONTEXT_TOKENS),
                "prompt_tokens_used": len(prompt_ids),
                "prompt_truncated": len(ids) > MAX_CONTEXT_TOKENS,
                "generation": "toxicity question; seeded top-k sampling",
            }


def load_feature_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Feature map not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_examples(
    manifest: dict[str, Any], csv_path: Path, output_path: Path,
    max_per_label: int = 2,
) -> list[dict[str, Any]]:
    """Collect full text for representative, positive top-activation comments."""
    wanted: dict[str, set[str]] = {}
    for label, result in manifest["results"].items():
        candidate = next((row for row in result.get("candidates", [])
                          if row.get("validation_passes_rule") and
                          row.get("top_discovery_contexts")), None)
        if candidate is None:
            candidate = next((row for row in result.get("candidates", [])
                              if row.get("top_discovery_contexts")), None)
        if candidate is None:
            continue
        count = 0
        for context in candidate.get("top_discovery_contexts", []):
            if context["label_class"] != "present":
                continue
            wanted.setdefault(context["id"], set()).add(label)
            count += 1
            if count >= max_per_label:
                break
    found: list[dict[str, Any]] = []
    with csv_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            labels = wanted.pop(row["id"], None)
            if labels:
                found.append({
                    "id": row["id"], "text": row["comment_text"],
                    "labels": sorted(labels),
                })
            if not wanted:
                break
    found.sort(key=lambda row: (row["labels"][0], row["id"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")
    return found


def create_app(
    sae_path: Path, manifest_path: Path, data_csv: Path,
    examples_path: Path, device: str = "auto",
) -> Flask:
    app = Flask(__name__, static_folder=str(STATIC_ROOT), static_url_path="/static")
    manifest = load_feature_manifest(manifest_path)
    if examples_path.is_file():
        examples = json.loads(examples_path.read_text(encoding="utf-8"))
    else:
        examples = build_examples(manifest, data_csv, examples_path)
    service = ModelService(sae_path, device)
    app.config["MODEL_SERVICE"] = service

    @app.get("/")
    def home() -> Any:
        return send_from_directory(STATIC_ROOT, "index.html")

    @app.get("/api/meta")
    def meta() -> Any:
        labels = []
        for label, row in manifest["results"].items():
            labels.append({
                "name": label, "kind": row["kind"],
                "status": row["status"],
                "candidate_count": row.get("candidate_count", 0),
                "validation_passing_count": row.get("validation_passing_count"),
            })
        return jsonify({
            "model": MODEL_NAME, "hook": HOOK_NAME,
            "d_sae": 6144, "labels": labels, "examples": examples,
            "device": service.device or device,
        })

    @app.get("/api/features/<label>")
    def features(label: str) -> Any:
        row = manifest["results"].get(label)
        if row is None:
            return jsonify({"error": "Unknown dataset label."}), 404
        return jsonify(row)

    @app.get("/api/comment/<comment_id>")
    def comment_by_id(comment_id: str) -> Any:
        if not comment_id.isdigit():
            return jsonify({"error": "Comment ID must be numeric."}), 400
        for csv_path in (data_csv, data_csv.with_name("test_public_expanded.csv")):
            if not csv_path.is_file():
                continue
            with csv_path.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    if row["id"] == comment_id:
                        return jsonify({
                            "id": comment_id, "text": row["comment_text"],
                            "split": csv_path.name,
                        })
        return jsonify({"error": "Comment ID not found."}), 404

    @app.post("/api/analyze")
    def analyze() -> Any:
        try:
            data = request.get_json(silent=True) or {}
            text = validate_text(data.get("text"))
            result = service.analyze(text, data.get("feature_id"))
            return jsonify(result)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/compare")
    def compare() -> Any:
        try:
            data = request.get_json(silent=True) or {}
            text = validate_text(data.get("text"))
            result = service.compare(
                text, data.get("feature_id"), data.get("alpha")
            )
            return jsonify(result)
        except (ValueError, TypeError) as exc:
            return jsonify({"error": str(exc)}), 400

    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sae", type=Path,
                        default=PROJECT_ROOT / "results/civilcomments-sae")
    parser.add_argument("--manifest", type=Path,
                        default=PROJECT_ROOT / "results/civilcomments-eval/debiaslens-all-labels.json")
    parser.add_argument("--csv", type=Path,
                        default=PROJECT_ROOT / "civil_comments_data/train.csv")
    parser.add_argument("--examples", type=Path,
                        default=PROJECT_ROOT / "results/civilcomments-eval/web-examples.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    app = create_app(args.sae, args.manifest, args.csv, args.examples, args.device)
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
