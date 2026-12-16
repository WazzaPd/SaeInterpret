"""Shared Qwen3 SAE inference, comment alignment, and feature intervention."""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

import torch

from .baseline import messages_for, parse_answer


MAX_PROMPT_TOKENS = 1024
MAX_GENERATION_TOKENS = 192


def prompt_tokens(tokenizer: Any, comment: str, prompt_version: str,
                  add_generation_prompt: bool = True,
                  answer_prefix: str = "") -> tuple[list[int], list[bool], list[tuple[int, int]], str]:
    """Return chat tokens and a mask/offsets for the actual comment only."""
    ids = tokenizer.encode(comment, add_special_tokens=False)
    # Keep the beginning of unusually long comments, leaving room for the
    # question and system instructions. Both UI and evaluation report truncation.
    comment_limit = 640 if prompt_version == "v4_descriptive" else 768
    if len(ids) > comment_limit:
        comment = tokenizer.decode(ids[:comment_limit], skip_special_tokens=False)
    rendered = tokenizer.apply_chat_template(
        messages_for(comment, prompt_version), tokenize=False,
        add_generation_prompt=add_generation_prompt,
        **({"enable_thinking": False} if tokenizer.name_or_path == "Qwen/Qwen3-1.7B" else {}),
    ) + answer_prefix
    marker = "<comment>\n"
    start = rendered.index(marker) + len(marker)
    end = rendered.index("\n</comment>", start)
    encoded = tokenizer(rendered, add_special_tokens=False,
                        return_offsets_mapping=True)
    input_ids = encoded["input_ids"]
    offsets = [tuple(span) for span in encoded["offset_mapping"]]
    if len(input_ids) > MAX_PROMPT_TOKENS:
        raise ValueError(f"Question has {len(input_ids)} tokens; limit is {MAX_PROMPT_TOKENS}")
    mask = [left < end and right > start for left, right in offsets]
    if not any(mask):
        raise ValueError("No comment tokens found in Qwen prompt")
    return input_ids, mask, offsets, rendered


def boolean_token_groups(tokenizer: Any) -> tuple[list[int], list[int]]:
    """Include single-token JSON booleans with common leading whitespace."""
    groups = []
    for label in ("true", "false"):
        ids = set()
        for prefix in ("", " ", "\t", "\n", "\r", "\r\n"):
            encoded = tokenizer.encode(prefix + label, add_special_tokens=False)
            if len(encoded) == 1:
                ids.add(encoded[0])
        if not ids:
            raise ValueError("Expected single-token JSON boolean alternatives")
        groups.append(sorted(ids))
    if set(groups[0]) & set(groups[1]):
        raise ValueError("Boolean alternatives must have distinct token IDs")
    return groups[0], groups[1]


def boolean_metrics(logits: torch.Tensor, true_ids: list[int], false_ids: list[int]
                    ) -> tuple[float, float, float]:
    """Grouped log odds, conditional true probability, and covered token mass."""
    last = logits[0, -1].double()
    masses = torch.stack((last[true_ids].logsumexp(0), last[false_ids].logsumexp(0)))
    margin = float(masses[0] - masses[1])
    conditional_true = float(masses.softmax(0)[0])
    covered_mass = float((masses.logsumexp(0) - last.logsumexp(0)).exp())
    return margin, conditional_true, covered_mass


def parse_demo_answer(text: str) -> tuple[bool | None, str | None, str]:
    """Recover complete two-field demo responses with unescaped reason quotes.

    Baseline evaluation continues to use strict JSON parsing. Never recover
    incomplete output or infer a verdict from words inside the explanation.
    """
    toxic, reason = parse_answer(text)
    if toxic is not None:
        return toxic, reason, "json"
    match = re.fullmatch(
        r'\s*\{\s*"toxic"\s*:\s*(true|false)\s*,\s*"reason"\s*:\s*"(.*)"\s*\}\s*',
        text, re.DOTALL)
    if match and match.group(2).strip():
        return match.group(1) == "true", match.group(2).strip(), "recovered_reason_quotes"
    return None, None, "invalid"


def _hidden(output: Any) -> torch.Tensor:
    return output[0] if isinstance(output, tuple) else output


def _with_hidden(output: Any, hidden: torch.Tensor) -> Any:
    return (hidden, *output[1:]) if isinstance(output, tuple) else hidden


class QwenSAE:
    def __init__(self, sae_path: Path, device: str = "cuda:0") -> None:
        from sae_lens import SAE
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.sae_path = sae_path
        self.device = device
        self.manifest = json.loads((sae_path / "civilcomments_manifest.json").read_text())
        self.model_name = self.manifest["model_name"]
        self.prompt_version = self.manifest["prompt_version"]
        self.hook_name = self.manifest["hook_name"]
        self.layer_index = int(self.hook_name.split(".")[-1])
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
            low_cpu_mem_usage=True,
        ).to(device).eval()
        self.sae = SAE.load_from_disk(str(sae_path), device=device).eval()
        if self.sae.cfg.d_in != self.model.config.hidden_size:
            raise ValueError("SAE width does not match Qwen3 model")
        self.layer = self.model.model.layers[self.layer_index]
        self.sae_dtype = next(self.sae.parameters()).dtype

    @property
    def active_width(self) -> int:
        return getattr(self, "feature_width", self.sae.cfg.d_sae)

    def encode_features(self, hidden: torch.Tensor) -> torch.Tensor:
        # Nested levels use the original encoder and retain the decoder bias.
        z = self.sae.encode(hidden)
        if self.active_width < self.sae.cfg.d_sae:
            z = z.clone()
            z[..., self.active_width:] = 0
        return z

    @contextmanager
    def hook(self, transform: Callable[[torch.Tensor], torch.Tensor]
             ) -> Iterator[None]:
        def callback(_module: Any, _inputs: Any, output: Any) -> Any:
            return _with_hidden(output, transform(_hidden(output)))
        handle = self.layer.register_forward_hook(callback)
        try:
            yield
        finally:
            handle.remove()

    @torch.inference_mode()
    def forward(self, ids: list[int], transform: Callable[[torch.Tensor], torch.Tensor] | None = None
                ) -> tuple[torch.Tensor, torch.Tensor | None]:
        tokens = torch.tensor([ids], dtype=torch.long, device=self.device)
        capture: list[torch.Tensor] = []

        def callback(hidden: torch.Tensor) -> torch.Tensor:
            capture.append(hidden.detach())
            return hidden if transform is None else transform(hidden)

        with self.hook(callback):
            logits = self.model(input_ids=tokens, use_cache=False).logits
        if len(capture) != 1:
            raise RuntimeError("Qwen residual hook did not fire exactly once")
        return logits, capture[0]

    def reconstruct(self, hidden: torch.Tensor, mask: list[bool], alpha: float,
                    feature_id: int | None = None,
                    zero_all_features: bool = False,
                    feature_ids: list[int] | None = None,
                    direction: float = 0.0) -> torch.Tensor:
        if not -5 <= direction <= 1:
            raise ValueError("Direction must be between -5 and 1")
        if alpha == 0 or hidden.shape[1] != len(mask):
            return hidden
        selected = hidden[:, mask, :]
        z = self.encode_features(selected.to(self.sae_dtype))
        if zero_all_features:
            z = torch.zeros_like(z)
        elif feature_id is not None or feature_ids:
            selected_ids = ([feature_id] if feature_id is not None else []) + (feature_ids or [])
            if any(not 0 <= index < self.active_width for index in selected_ids):
                raise ValueError("Feature ID is outside this Qwen SAE")
            z = z.clone()
            z[..., sorted(set(selected_ids))] *= direction
        decoded = self.sae.decode(z)
        changed = selected + alpha * (decoded.to(selected.dtype) - selected)
        output = hidden.clone()
        output[:, mask, :] = changed
        return output

    @torch.inference_mode()
    def generate(self, ids: list[int], mask: list[bool], alpha: float = 0,
                 feature_id: int | None = None,
                 zero_all_features: bool = False,
                 feature_ids: list[int] | None = None,
                 direction: float = 0.0) -> dict[str, Any]:
        tokens = torch.tensor([ids], dtype=torch.long, device=self.device)
        def edit(hidden: torch.Tensor) -> torch.Tensor:
            return self.reconstruct(hidden, mask, alpha, feature_id,
                                    zero_all_features=zero_all_features,
                                    feature_ids=feature_ids, direction=direction)
        with self.hook(edit):
            generated = self.model.generate(
                input_ids=tokens, do_sample=False,
                max_new_tokens=384 if self.prompt_version == "v4_descriptive" else MAX_GENERATION_TOKENS,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        continuation = generated[0, len(ids):].tolist()
        raw = self.tokenizer.decode(continuation, skip_special_tokens=True).strip()
        toxic, reason = parse_answer(raw)
        answer_format = "json" if toxic is not None else "invalid"
        if self.prompt_version == "v4_descriptive" and continuation and continuation[-1] == self.tokenizer.eos_token_id:
            toxic, reason, answer_format = parse_demo_answer(raw)
        return {"text": raw, "toxic": toxic, "reason": reason, "answer_format": answer_format,
                "stop_reason": "end_token" if continuation and continuation[-1] == self.tokenizer.eos_token_id else "safety_limit"}

    @torch.inference_mode()
    def analyze(self, comment: str, feature_id: int | list[int]) -> dict[str, Any]:
        feature_ids = [feature_id] if type(feature_id) is int else list(dict.fromkeys(feature_id))
        if not feature_ids or any(type(index) is not int or not 0 <= index < self.active_width for index in feature_ids):
            raise ValueError("Feature ID is outside this Qwen SAE")
        ids, mask, offsets, rendered = prompt_tokens(
            self.tokenizer, comment, self.prompt_version, False)
        _, hidden = self.forward(ids)
        z = self.encode_features(hidden.to(self.sae_dtype))[0].float()
        comment_start = rendered.index("<comment>\n") + len("<comment>\n")
        rows = []
        for index, included in enumerate(mask):
            if not included:
                continue
            left, right = offsets[index]
            magnitudes, top_ids = z[index].topk(min(5, z.shape[-1]))
            rows.append({
                "index": len(rows), "token_id": ids[index],
                "text": rendered[left:right],
                "start": max(0, left - comment_start),
                "end": min(len(comment), right - comment_start),
                "activation": float(z[index, feature_ids].sum()),
                "active_feature_count": int((z[index] > 0).sum()),
                "top_features": [
                    {"feature_id": int(top_ids[j]), "activation": float(magnitudes[j])}
                    for j in range(len(top_ids)) if float(magnitudes[j]) > 0
                ],
            })
        return {"feature_id": feature_ids[0] if len(feature_ids) == 1 else None,
                "feature_ids": feature_ids, "aggregation": "sum", "token_count": len(rows),
                "max_activation": max((r["activation"] for r in rows), default=0),
                "firing_tokens": sum(r["activation"] > 0 for r in rows),
                "tokens": rows}

    @torch.inference_mode()
    def feature_overview(self, comment: str, alpha: float,
                         feature_ids: list[int], direction: float = 0.0) -> dict[str, Any]:
        """Measure only the discovered candidates on one comment."""
        if not -5 <= direction <= 1:
            raise ValueError("Direction must be between -5 and 1")
        if not 0 <= alpha <= 1:
            raise ValueError("Alpha must be between 0 and 1")
        if any(not 0 <= index < self.active_width for index in feature_ids):
            raise ValueError("Feature ID is outside this Qwen SAE")
        ids, mask, _, _ = prompt_tokens(
            self.tokenizer, comment, self.prompt_version,
            answer_prefix='{"toxic": ')
        _, hidden = self.forward(ids)
        z = self.encode_features(hidden[:, mask, :].to(self.sae_dtype))[0].float()
        peak = z.amax(dim=0)
        active_ids = [index for index in feature_ids if float(peak[index]) > 0]
        effects: dict[int, float] = {}
        if active_ids and alpha > 0:
            true_ids, false_ids = boolean_token_groups(self.tokenizer)

            def score(logits: torch.Tensor) -> float:
                return boolean_metrics(logits, true_ids, false_ids)[0]

            control_logits, _ = self.forward(
                ids, lambda h: self.reconstruct(h, mask, alpha))
            control = score(control_logits)
            for index in active_ids:
                edited_logits, _ = self.forward(
                    ids, lambda h, feature=index: self.reconstruct(
                        h, mask, alpha, feature_id=feature, direction=direction))
                effects[index] = score(edited_logits) - control
        suggested = {index for index, effect in effects.items()
                     if abs(effect) >= 0.05}
        return {"features": [{"feature_id": index,
                              "peak_activation": float(peak[index]),
                              "score_delta": effects.get(index),
                              "suggested": index in suggested}
                             for index in feature_ids],
                "alpha": alpha, "tested_features": len(effects)}

    def compare_many(self, comment: str, feature_ids: list[int], alpha: float,
                     include_all_features_off: bool = False,
                     direction: float = 0.0) -> dict[str, Any]:
        if not -5 <= direction <= 1:
            raise ValueError("Direction must be between -5 and 1")
        if not 0 <= alpha <= 1:
            raise ValueError("Alpha must be between 0 and 1")
        if any(not 0 <= index < self.active_width for index in feature_ids):
            raise ValueError("Feature ID is outside this Qwen SAE")
        if not feature_ids and not include_all_features_off:
            raise ValueError("Choose features to turn off")
        ids, mask, _, rendered = prompt_tokens(
            self.tokenizer, comment, self.prompt_version)
        original = self.generate(ids, mask)
        reconstruction = self.generate(ids, mask, alpha) if alpha else original
        responses = {"original": original, "reconstruction": reconstruction}
        if feature_ids:
            responses["selected_off"] = (
                self.generate(ids, mask, alpha, feature_ids=feature_ids, direction=direction)
                if alpha else original)
        if include_all_features_off:
            responses["all_features_off"] = (
                self.generate(ids, mask, alpha, zero_all_features=True)
                if alpha else original)
        score_ids, score_mask, _, _ = prompt_tokens(
            self.tokenizer, comment, self.prompt_version,
            answer_prefix='{"toxic": ')
        true_ids, false_ids = boolean_token_groups(self.tokenizer)

        control_logits, _ = self.forward(
            score_ids, lambda h: self.reconstruct(h, score_mask, alpha))
        control_score, control_probability, control_mass = boolean_metrics(control_logits, true_ids, false_ids)
        probabilities = {"reconstruction": control_probability}
        boolean_mass = {"reconstruction": control_mass}
        score_shifts: dict[str, float] = {}
        for name in ("selected_off", "all_features_off"):
            if name not in responses:
                continue
            if alpha:
                logits, _ = self.forward(
                    score_ids, lambda h, mode=name: self.reconstruct(
                        h, score_mask, alpha,
                        feature_ids=feature_ids if mode == "selected_off" else None,
                        zero_all_features=mode == "all_features_off", direction=direction))
                value, probability, mass = boolean_metrics(logits, true_ids, false_ids)
            else:
                value, probability, mass = control_score, control_probability, control_mass
            score_shifts[name] = value - control_score
            probabilities[name] = probability
            boolean_mass[name] = mass
        probability_shifts = {name: value - control_probability
                              for name, value in probabilities.items()
                              if name != "reconstruction"}
        return {**{key: result["text"] for key, result in responses.items()},
                "judgments": {key: result["toxic"] for key, result in responses.items()},
                "stop_reasons": {key: result["stop_reason"] for key, result in responses.items()},
                "explanations": {key: result.get("reason") for key, result in responses.items()},
                "answer_formats": {key: result.get("answer_format", "unknown") for key, result in responses.items()},
                "score_shifts": score_shifts,
                "toxic_probabilities": probabilities,
                "probability_shifts": probability_shifts,
                "probability_definition": "P(true | next token is a true/false token, including leading JSON whitespace), fixed JSON answer prefix",
                "boolean_token_mass": boolean_mass,
                "score_version": "grouped_boolean_tokens_v2",
                "feature_ids": feature_ids, "alpha": alpha, "direction": direction,
                "direction_definition": "feature multiplier: -1 reversed, 0 removed, +1 unchanged",
                "generation_limit": 384 if self.prompt_version == "v4_descriptive" else MAX_GENERATION_TOKENS,
                "prompt_version": self.prompt_version,
                "comment_tokens_total": len(self.tokenizer.encode(comment, add_special_tokens=False)),
                "comment_tokens_used": sum(mask),
                "prompt_truncated": sum(mask) < len(self.tokenizer.encode(comment, add_special_tokens=False)),
                "generation_prompt": rendered}

    def compare(self, comment: str, feature_id: int, alpha: float,
                include_all_features_off: bool = False) -> dict[str, Any]:
        if not 0 <= alpha <= 1:
            raise ValueError("Alpha must be between 0 and 1")
        ids, mask, _, rendered = prompt_tokens(
            self.tokenizer, comment, self.prompt_version)
        original = self.generate(ids, mask)
        reconstruction = self.generate(ids, mask, alpha) if alpha else original
        feature_off = self.generate(ids, mask, alpha, feature_id) if alpha else original
        responses = {"original": original, "reconstruction": reconstruction,
                     "feature_off": feature_off}
        if include_all_features_off:
            responses["all_features_off"] = (
                self.generate(ids, mask, alpha, zero_all_features=True)
                if alpha else original
            )
        return {**{key: result["text"] for key, result in responses.items()},
                "judgments": {key: result["toxic"] for key, result in responses.items()},
                "feature_id": feature_id, "alpha": alpha,
                "stop_reasons": {key: result["stop_reason"] for key, result in responses.items()},
                "explanations": {key: result.get("reason") for key, result in responses.items()},
                "answer_formats": {key: result.get("answer_format", "unknown") for key, result in responses.items()},
                "generation_limit": 384 if self.prompt_version == "v4_descriptive" else MAX_GENERATION_TOKENS,
                "prompt_version": self.prompt_version,
                "generation_prompt": rendered,
                "comment_tokens_total": len(self.tokenizer.encode(comment, add_special_tokens=False)),
                "comment_tokens_used": sum(mask),
                "prompt_tokens_used": len(ids),
                "prompt_truncated": sum(mask) < len(self.tokenizer.encode(comment, add_special_tokens=False)),
                "generation": "greedy Qwen3 chat response"}
