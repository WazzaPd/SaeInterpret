"""Model-facing operations shared by every behavior plug-in."""

from __future__ import annotations

from typing import Any, Callable

import torch

from .intervention import EditSpec, SparseAutoencoder, edit_hidden


def _sae_input(hidden: torch.Tensor, sae: SparseAutoencoder) -> torch.Tensor:
    """Match the SAE parameter dtype while keeping outputs in model dtype."""
    parameters = getattr(sae, "parameters", None)
    if parameters is None:
        return hidden
    first = next(iter(parameters()), None)
    return hidden.to(first.dtype) if first is not None else hidden


class ExperimentRunner:
    """Scores continuations and applies one SAE edit at a named hook point.

    The bridge only needs `run_with_hooks`; a behavior can also call `logits`
    directly to implement a task-specific score.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        sae: SparseAutoencoder,
        hook_name: str,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.sae = sae
        self.hook_name = hook_name
        self.device = torch.device(device)

    def encode(self, text: str) -> list[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            raise ValueError("Prompt or continuation tokenized to zero tokens")
        return list(ids)

    def _run(
        self,
        token_ids: list[int],
        position: int,
        edit: EditSpec | None = None,
        capture: Callable[[torch.Tensor], None] | None = None,
    ) -> torch.Tensor:
        if not 0 <= position < len(token_ids):
            raise IndexError("Hook position is outside the token sequence")
        tokens = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        hooks: list[tuple[str, Callable[..., torch.Tensor]]] = []
        if capture is not None or edit is not None:

            def hook_fn(activation: torch.Tensor, hook: Any = None) -> torch.Tensor:
                if activation.ndim != 3 or position >= activation.shape[1]:
                    raise ValueError("Hook must receive [batch, position, d_model]")
                selected = activation[:, position : position + 1, :]
                if capture is not None:
                    capture(selected.detach())
                if edit is None:
                    return activation
                result = activation.clone()
                result[:, position : position + 1, :] = edit_hidden(
                    _sae_input(selected, self.sae), self.sae, edit
                ).to(activation.dtype)
                return result

            hooks.append((self.hook_name, hook_fn))
        with torch.inference_mode():
            logits = self.model.run_with_hooks(
                tokens, fwd_hooks=hooks, return_type="logits"
            )
        if logits.ndim != 3 or logits.shape[:2] != tokens.shape:
            raise ValueError("Model did not return [batch, position, vocab] logits")
        return logits

    def logits(
        self, token_ids: list[int], position: int, edit: EditSpec | None = None
    ) -> torch.Tensor:
        """Run token IDs, editing exactly one model-token position if requested."""
        return self._run(token_ids, position, edit)

    def continuation_logprob(
        self,
        prompt: str,
        continuation: str,
        edit: EditSpec | None = None,
        length_normalize: bool = False,
    ) -> float:
        """Score P(continuation | prompt) using teacher-forced token logits.

        `continuation` should include its intended leading whitespace. The two
        strings are tokenized separately so both candidates share identical
        prompt token IDs and the hook stays at the last prompt token.
        """
        prompt_ids = self.encode(prompt)
        continuation_ids = self.encode(continuation)
        token_ids = prompt_ids + continuation_ids
        position = len(prompt_ids) - 1
        logits = self._run(token_ids, position, edit)
        steps = logits[0, position : len(token_ids) - 1, :].float()
        targets = torch.tensor(continuation_ids, device=steps.device)
        selected = steps.log_softmax(dim=-1).gather(1, targets[:, None])[:, 0]
        result = selected.mean() if length_normalize else selected.sum()
        return float(result.item())

    def feature_vector(self, prompt: str) -> torch.Tensor:
        """Return SAE activations at the prompt's final token (on CPU)."""
        ids = self.encode(prompt)
        captured: list[torch.Tensor] = []
        self._run(ids, len(ids) - 1, capture=captured.append)
        if len(captured) != 1:
            raise RuntimeError(f"Expected one activation capture, got {len(captured)}")
        with torch.inference_mode():
            features = self.sae.encode(_sae_input(captured[0], self.sae))
        return features[0, 0].detach().float().cpu()

    def reconstruction_diagnostic(self, prompt: str) -> dict[str, float]:
        """Quantify whether the SAE reconstructs this model's hook activations."""
        ids = self.encode(prompt)
        position = len(ids) - 1
        captured: list[torch.Tensor] = []
        base = self._run(ids, position, capture=captured.append)[0, position].float()
        if len(captured) != 1:
            raise RuntimeError("Hook did not capture exactly one activation")
        hidden = _sae_input(captured[0], self.sae)
        with torch.inference_mode():
            features = self.sae.encode(hidden)
            reconstructed = self.sae.decode(features)
        relative_l2 = (hidden - reconstructed).norm() / hidden.norm().clamp_min(1e-12)
        replaced = self._run(
            ids, position, EditSpec((), mode="reconstruct")
        )[0, position].float()
        base_logp = base.log_softmax(dim=-1)
        replaced_logp = replaced.log_softmax(dim=-1)
        kl = (base_logp.exp() * (base_logp - replaced_logp)).sum()
        return {
            "relative_reconstruction_l2": float(relative_l2.item()),
            "next_token_kl": float(kl.item()),
            "active_features": float((features != 0).sum().item()),
        }
