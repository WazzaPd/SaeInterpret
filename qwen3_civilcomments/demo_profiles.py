"""Keep each demo's weights, feature map, and verified examples together."""
from pathlib import Path


def demo_paths(root: Path, profile: str = "auto", sae_path: Path | None = None) -> dict:
    if profile not in {"auto", "standard", "matryoshka"}:
        raise ValueError("Choose auto, standard, or matryoshka")
    package = root / "qwen3_civilcomments"
    results = root / "results/qwen3_civilcomments"
    choices = {
        "standard": {
            "sae": results / "sae", "manifest": package / "feature_map.json",
            "examples": package / "verified_flips.json",
            "demo_comments": package / "demo_comments.json",
            "index": results / "web-standard-demo.sqlite",
        },
        "matryoshka": {
            "sae": results / "matryoshka/sae",
            "manifest": package / "demo/matryoshka/feature_map.json",
            "examples": package / "demo/matryoshka/verified_examples.json",
            "demo_comments": package / "demo/matryoshka/comments.json",
            "index": results / "web-matryoshka-demo.sqlite",
        },
    }
    if profile == "auto":
        if sae_path is not None:
            import json
            cfg = json.loads((sae_path / "cfg.json").read_text())
            architecture = cfg.get("metadata", {}).get("training_architecture", cfg.get("architecture"))
            profile = "matryoshka" if architecture == "matryoshka_batchtopk" else "standard"
        else:
            candidate = choices["matryoshka"]
            complete = ((candidate["sae"] / "sae_weights.safetensors").is_file()
                        and all(candidate[key].is_file()
                                for key in ("manifest", "examples", "demo_comments")))
            profile = "matryoshka" if complete else "standard"
    selected = {"profile": profile, **choices[profile]}
    if sae_path is not None:
        selected["sae"] = sae_path
    return selected
