"""Small, explicit configuration for reproducible experiments."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RunConfig:
    model_name: str
    hook_name: str
    sae_release: str | None
    sae_id: str | None
    sae_local_path: Path | None
    behavior_class: str
    data_path: Path
    behavior_params: dict[str, Any]
    compatibility_mode: bool = False
    device: str = "auto"
    model_class: str = "TransformerBridge"

    @classmethod
    def from_file(cls, path: str | Path) -> "RunConfig":
        config_path = Path(path).expanduser().resolve()
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        model = raw["model"]
        sae = raw["sae"]
        behavior = raw["behavior"]
        data_path = Path(behavior["data_path"])
        if not data_path.is_absolute():
            data_path = config_path.parent / data_path
        local_path = sae.get("local_path")
        if local_path is not None:
            local_path = Path(local_path)
            if not local_path.is_absolute():
                local_path = config_path.parent / local_path
        if bool(local_path) == bool(sae.get("release") and sae.get("id")):
            raise ValueError("Specify either sae.local_path or both sae.release and sae.id")
        result = cls(
            model_name=model["name"],
            hook_name=model["hook_name"],
            sae_release=sae.get("release"),
            sae_id=sae.get("id"),
            sae_local_path=local_path,
            behavior_class=behavior["class"],
            data_path=data_path.resolve(),
            behavior_params=behavior.get("params", {}),
            compatibility_mode=bool(model.get("compatibility_mode", False)),
            device=model.get("device", "auto"),
            model_class=model.get("class", "TransformerBridge"),
        )
        if not result.behavior_class.count(":") == 1:
            raise ValueError("behavior.class must look like 'module:ClassName'")
        if result.model_class not in ("TransformerBridge", "HookedTransformer"):
            raise ValueError("model.class must be TransformerBridge or HookedTransformer")
        if result.model_class == "HookedTransformer" and result.compatibility_mode:
            raise ValueError("compatibility_mode applies only to TransformerBridge")
        return result
