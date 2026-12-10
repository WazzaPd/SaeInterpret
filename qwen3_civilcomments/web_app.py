"""Local comment and SAE feature explorer for Qwen3-1.7B."""

from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request, send_from_directory

from sae_interpret.web_app import validate_alpha

from .comment_index import ensure_demo_index, ensure_index, get_comment, list_comments
from .model import QwenSAE


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATIC_ROOT = Path(__file__).resolve().parent / "web"


def create_app(sae_path: Path, manifest_path: Path, train_csv: Path,
               public_csv: Path, index_path: Path, device: str = "cuda:0",
               examples_path: Path | None = None,
               demo_comments_path: Path | None = None) -> Flask:
    app = Flask(__name__, static_folder=str(STATIC_ROOT), static_url_path="/static")
    manifest = json.loads(manifest_path.read_text())
    sae_manifest = json.loads((sae_path / "civilcomments_manifest.json").read_text())
    if sae_manifest["model_name"] != "Qwen/Qwen3-1.7B":
        raise ValueError("This demo requires the trained Qwen3-1.7B SAE")
    if (manifest.get("model") != sae_manifest["model_name"] or
            manifest.get("hook") != sae_manifest["hook_name"]):
        raise ValueError("Feature map does not match the trained Qwen SAE")
    d_sae = json.loads((sae_path / "cfg.json").read_text())["d_sae"]
    annotations = []
    mapped_ids: set[int] = set()
    for label, row in manifest["results"].items():
        candidates = []
        for candidate in row.get("candidates", []):
            feature_id = candidate["feature_id"]
            if type(feature_id) is not int or not 0 <= feature_id < d_sae:
                raise ValueError("Feature map contains an invalid SAE feature")
            mapped_ids.add(feature_id)
            candidates.append({"feature_id": feature_id, "rank": candidate["rank"],
                               "validated": candidate.get("validation_passes_rule"),
                               "validation": candidate.get("validation")})
        annotations.append({"label": label, "kind": row["kind"],
                            "status": row["status"], "candidates": candidates,
                            "tau": row.get("tau", manifest.get("tau", 0.9)),
                            "label_threshold": row.get(
                                "label_threshold", manifest.get("label_threshold", 0.5)),
                            "validation_positives": row.get(
                                "validation_available", {}).get("present")})
    if demo_comments_path is None:
        ensure_index(index_path, {"train": train_csv, "public": public_csv})
    else:
        ensure_demo_index(index_path, demo_comments_path)
    if examples_path is None:
        raise ValueError("Verified intervention examples are required")
    screened = json.loads(examples_path.read_text())
    if (screened.get("model") != sae_manifest["model_name"] or
            screened.get("hook") != sae_manifest["hook_name"] or
            screened.get("prompt_version") != sae_manifest["prompt_version"]):
        raise ValueError("Verified examples do not match the trained Qwen SAE")
    verified: dict[int, dict[str, Any]] = {}
    for example in screened["examples"]:
        seq = example["seq"]
        row = get_comment(index_path, seq)
        selected_ids = example.get("feature_ids", [example.get("feature_id")])
        if (row is None or row["split"] != example["split"] or
                row["id"] != example["id"] or row["toxicity"] is None or
                row["toxicity"] < screened["label_threshold"] or
                not isinstance(selected_ids, list) or not selected_ids or
                any(type(feature_id) is not int or feature_id not in mapped_ids
                    for feature_id in selected_ids) or
                example["judgments"] != {"original": True,
                                         "reconstruction": True,
                                         "selected_off": False} or
                not 0 < example["alpha"] <= 1):
            raise ValueError("Verified examples contain an invalid comment or flip")
        verified[seq] = example
    if not verified:
        raise ValueError("No verified toxic-to-non-toxic comments were found")
    if len(verified) > 900:
        raise ValueError("Verified example list exceeds the demo query limit")
    comment_counts = {split: sum(item["split"] == split for item in verified.values())
                      for split in ("train", "public")}
    service: QwenSAE | None = None
    lock = threading.RLock()

    def loaded() -> QwenSAE:
        nonlocal service
        if service is None:
            service = QwenSAE(sae_path, device)
        return service

    def selected_comment(data: dict[str, Any]) -> dict[str, Any]:
        seq = data.get("seq")
        if type(seq) is not int or seq < 1:
            raise ValueError("Choose a comment")
        row = get_comment(index_path, seq)
        if row is None or seq not in verified:
            raise ValueError("Comment not found")
        if "text" in data:
            raise ValueError("Comment editing is unavailable")
        return row

    def selected_features(data: dict[str, Any]) -> list[int]:
        values = data.get("feature_ids", [])
        if not isinstance(values, list) or len(values) > max(32, len(mapped_ids)):
            raise ValueError("Choose valid features")
        if any(type(value) is not int or value not in mapped_ids for value in values):
            raise ValueError("Choose discovered features")
        return list(dict.fromkeys(values))

    @app.get("/")
    def home() -> Any:
        return send_from_directory(STATIC_ROOT, "index.html")

    @app.get("/api/meta")
    def meta() -> Any:
        return jsonify({"model": sae_manifest["model_name"],
                        "tau": manifest.get("tau", 0.9),
                        "label_threshold": manifest.get("label_threshold", 0.5),
                        "annotations": annotations, "counts": comment_counts,
                        "screened": screened["stats"]["examined"]})

    @app.get("/api/comments")
    def comments() -> Any:
        try:
            after = int(request.args.get("after", "0"))
            return jsonify(list_comments(
                index_path, request.args.get("split", "all"),
                request.args.get("q", ""), after,
                allowed_seqs=verified.keys()))
        except (ValueError, TypeError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.get("/api/comments/<int:seq>")
    def comment(seq: int) -> Any:
        if seq not in verified:
            return jsonify({"error": "Comment not found"}), 404
        row = get_comment(index_path, seq)
        if row:
            row.update({"verified_feature_ids": verified[seq].get(
                            "feature_ids", [verified[seq].get("feature_id")]),
                        "verified_alpha": verified[seq]["alpha"]})
        return jsonify(row) if row else (jsonify({"error": "Comment not found"}), 404)

    @app.post("/api/features")
    def features() -> Any:
        try:
            data = request.get_json(silent=True) or {}
            row = selected_comment(data)
            alpha = validate_alpha(data.get("alpha", 0.5))
            with lock:
                return jsonify(loaded().feature_overview(
                    row["text"], alpha, sorted(mapped_ids)))
        except (ValueError, TypeError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/compare")
    def compare() -> Any:
        try:
            data = request.get_json(silent=True) or {}
            row = selected_comment(data)
            feature_ids = selected_features(data)
            alpha = validate_alpha(data.get("alpha"))
            include_all = data.get("include_all_features_off", False)
            if not isinstance(include_all, bool):
                raise ValueError("All-features-off option must be true or false")
            with lock:
                return jsonify(loaded().compare_many(
                    row["text"], feature_ids, alpha,
                    include_all_features_off=include_all))
        except (ValueError, TypeError) as exc:
            return jsonify({"error": str(exc)}), 400

    return app


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sae", type=Path, default=PROJECT_ROOT / "results/qwen3_civilcomments/sae")
    p.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "qwen3_civilcomments/feature_map.json")
    p.add_argument("--train-csv", type=Path, default=PROJECT_ROOT / "civil_comments_data/train.csv")
    p.add_argument("--public-csv", type=Path, default=PROJECT_ROOT / "civil_comments_data/test_public_expanded.csv")
    p.add_argument("--index", type=Path, default=PROJECT_ROOT / "results/qwen3_civilcomments/web-comments.sqlite")
    p.add_argument("--examples", type=Path,
                   default=PROJECT_ROOT / "qwen3_civilcomments/verified_flips.json")
    p.add_argument("--demo-comments", type=Path,
                   default=PROJECT_ROOT / "qwen3_civilcomments/demo_comments.json")
    p.add_argument("--device", default="auto", help="auto, cpu, or a CUDA device such as cuda:0")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8766)
    args = p.parse_args(argv)
    if args.device == "auto":
        import torch
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    app = create_app(args.sae, args.manifest, args.train_csv, args.public_csv,
                     args.index, args.device, args.examples, args.demo_comments)
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
