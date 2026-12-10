"""Local Qwen3 SAE explorer; kept stopped while the full training run uses GPU."""

from __future__ import annotations

import argparse
import csv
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
    examples = (json.loads(examples_path.read_text()) if examples_path.is_file()
                else build_examples(manifest, data_csv, examples_path))
    sae_manifest = json.loads((sae_path / "civilcomments_manifest.json").read_text())
    d_sae = json.loads((sae_path / "cfg.json").read_text())["d_sae"]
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
        labels = [{"name": label, "kind": row["kind"],
                   "status": row["status"],
                   "candidate_count": row.get("candidate_count", 0),
                   "validation_passing_count": row.get("validation_passing_count")}
                  for label, row in manifest["results"].items()]
        return jsonify({"model": sae_manifest["model_name"],
                        "hook": sae_manifest["hook_name"],
                        "d_sae": d_sae, "labels": labels,
                        "examples": examples, "device": device})

    @app.get("/api/features/<label>")
    def features(label: str) -> Any:
        row = manifest["results"].get(label)
        return jsonify(row) if row else (jsonify({"error": "Unknown dataset label"}), 404)

    @app.get("/api/comment/<comment_id>")
    def comment_by_id(comment_id: str) -> Any:
        if not comment_id.isdigit():
            return jsonify({"error": "Comment ID must be numeric"}), 400
        for csv_path in (data_csv, data_csv.with_name("test_public_expanded.csv")):
            if not csv_path.is_file():
                continue
            with csv_path.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    if row["id"] == comment_id:
                        return jsonify({"id": comment_id,
                                        "text": row["comment_text"],
                                        "split": csv_path.name})
        return jsonify({"error": "Comment ID not found"}), 404

    @app.post("/api/analyze")
    def analyze() -> Any:
        try:
            data = request.get_json(silent=True) or {}
            with lock:
                return jsonify(loaded().analyze(validate_text(data.get("text")),
                                                feature_id(data.get("feature_id"))))
        except (ValueError, TypeError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/compare")
    def compare() -> Any:
        try:
            data = request.get_json(silent=True) or {}
            with lock:
                return jsonify(loaded().compare(
                    validate_text(data.get("text")),
                    feature_id(data.get("feature_id")),
                    validate_alpha(data.get("alpha"))))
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
