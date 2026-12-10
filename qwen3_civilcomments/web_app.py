"""Small local explorer for the trained Qwen3-1.7B CivilComments SAE."""

from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request, send_from_directory

from sae_interpret.web_app import build_examples, validate_alpha, validate_text

from .model import QwenSAE


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATIC_ROOT = Path(__file__).resolve().parent / "web"


def create_app(sae_path: Path, manifest_path: Path, data_csv: Path,
               examples_path: Path, device: str = "cuda:0") -> Flask:
    app = Flask(__name__, static_folder=str(STATIC_ROOT), static_url_path="/static")
    manifest = json.loads(manifest_path.read_text())
    sae_manifest = json.loads((sae_path / "civilcomments_manifest.json").read_text())
    if sae_manifest["model_name"] != "Qwen/Qwen3-1.7B":
        raise ValueError("This demo requires the trained Qwen3-1.7B SAE")
    if (manifest.get("model") != sae_manifest["model_name"] or
            manifest.get("hook") != sae_manifest["hook_name"]):
        raise ValueError("Feature map does not match the trained Qwen SAE")
    d_sae = json.loads((sae_path / "cfg.json").read_text())["d_sae"]
    features = []
    for label, row in manifest["results"].items():
        for candidate in row.get("candidates", []):
            features.append({"label": label, "feature_id": candidate["feature_id"],
                             "validated": candidate.get("validation_passes_rule") is True,
                             "validation": candidate.get("validation")})
    if not features:
        raise ValueError("No mapped features in the map")
    features.sort(key=lambda row: (not row["validated"], row["label"], row["feature_id"]))
    valid_labels = {row["label"] for row in features}
    all_examples = (json.loads(examples_path.read_text()) if examples_path.is_file()
                    else build_examples(manifest, data_csv, examples_path))
    examples = [row for row in all_examples
                if valid_labels.intersection(row.get("labels", []))]
    service: QwenSAE | None = None
    lock = threading.RLock()

    def loaded() -> QwenSAE:
        nonlocal service
        if service is None:
            service = QwenSAE(sae_path, device)
        return service

    def feature_id(value: Any) -> int:
        if isinstance(value, bool):
            raise ValueError("Choose a valid SAE feature")
        try:
            selected = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("Choose a valid SAE feature") from exc
        if not 0 <= selected < d_sae:
            raise ValueError(f"Feature ID must be from 0 to {d_sae - 1}")
        return selected

    @app.get("/")
    def home() -> Any:
        return send_from_directory(STATIC_ROOT, "index.html")

    @app.get("/api/meta")
    def meta() -> Any:
        return jsonify({"model": sae_manifest["model_name"],
                        "hook": sae_manifest["hook_name"],
                        "d_sae": d_sae, "features": features,
                        "examples": examples})

    @app.post("/api/analyze")
    def analyze() -> Any:
        try:
            data = request.get_json(silent=True) or {}
            text = validate_text(data.get("text"))
            selected = feature_id(data.get("feature_id"))
            with lock:
                return jsonify(loaded().analyze(text, selected))
        except (ValueError, TypeError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/compare")
    def compare() -> Any:
        try:
            data = request.get_json(silent=True) or {}
            text = validate_text(data.get("text"))
            selected = feature_id(data.get("feature_id"))
            alpha = validate_alpha(data.get("alpha"))
            include_all = data.get("include_all_features_off", False)
            if not isinstance(include_all, bool):
                raise ValueError("All-features-off option must be true or false")
            with lock:
                return jsonify(loaded().compare(text, selected, alpha,
                                                include_all_features_off=include_all))
        except (ValueError, TypeError) as exc:
            return jsonify({"error": str(exc)}), 400

    return app


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sae", type=Path, default=PROJECT_ROOT / "results/qwen3_civilcomments/sae")
    p.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "results/qwen3_civilcomments/debiaslens-all-labels.json")
    p.add_argument("--csv", type=Path, default=PROJECT_ROOT / "civil_comments_data/train.csv")
    p.add_argument("--examples", type=Path, default=PROJECT_ROOT / "results/qwen3_civilcomments/web-examples.json")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8766)
    args = p.parse_args(argv)
    app = create_app(args.sae, args.manifest, args.csv, args.examples, args.device)
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
