"""Optional heavyweight model and SAE loading."""

from __future__ import annotations

from typing import Any

import torch

from .config import RunConfig
from .runner import ExperimentRunner


def load_runner(config: RunConfig) -> ExperimentRunner:
    try:
        from sae_lens import SAE
        if config.model_class == "HookedTransformer":
            from transformer_lens import HookedTransformer
        else:
            from transformer_lens.model_bridge import TransformerBridge
    except ImportError as exc:
        raise RuntimeError(
            "Model dependencies are missing. Install with: pip install -e '.[research]'"
        ) from exc

    device = (
        "cuda" if torch.cuda.is_available() else "cpu"
    ) if config.device == "auto" else config.device
    if config.model_class == "HookedTransformer":
        model = HookedTransformer.from_pretrained_no_processing(
            config.model_name, device=device, center_writing_weights=False
        )
    else:
        model = TransformerBridge.boot_transformers(config.model_name, device=device)
        if config.compatibility_mode:
            # Published legacy TransformerLens SAEs expect folded/centered coordinates.
            model.enable_compatibility_mode()
    model.eval()
    hook_dict = getattr(model, "hook_dict", None)
    if hook_dict is not None and config.hook_name not in hook_dict:
        raise ValueError(f"Unknown model hook: {config.hook_name}")
    get_hook_point = getattr(model, "get_hook_point", None)
    if get_hook_point is not None and get_hook_point(config.hook_name) is None:
        raise ValueError(f"Unknown model hook: {config.hook_name}")

    if config.sae_local_path is not None:
        sae: Any = SAE.load_from_disk(str(config.sae_local_path), device=device)
    else:
        sae = SAE.from_pretrained(
            release=config.sae_release, sae_id=config.sae_id, device=device
        )
    if isinstance(sae, tuple):  # Older SAELens versions returned metadata too.
        sae = sae[0]
    sae.eval()
    return ExperimentRunner(model, model.tokenizer, sae, config.hook_name, device)
