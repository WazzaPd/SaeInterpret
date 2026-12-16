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
from .baseline import PROMPTS
from .demo_profiles import demo_paths
from .download_demo_sae import sha256


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATIC_ROOT = Path(__file__).resolve().parent / "web"


def create_app(sae_path: Path, manifest_path: Path, train_csv: Path,
               public_csv: Path, index_path: Path, device: str = "cuda:0",
               examples_path: Path | None = None,
               demo_comments_path: Path | None = None,
               prompt_version: str | None = None) -> Flask:
    app = Flask(__name__, static_folder=str(STATIC_ROOT), static_url_path="/static")
    manifest = json.loads(manifest_path.read_text())
    sae_manifest = json.loads((sae_path / "civilcomments_manifest.json").read_text())
    if sae_manifest["model_name"] != "Qwen/Qwen3-1.7B":
        raise ValueError("This demo requires the trained Qwen3-1.7B SAE")
    if (manifest.get("model") != sae_manifest["model_name"] or
            manifest.get("hook") != sae_manifest["hook_name"]):
        raise ValueError("Feature map does not match the trained Qwen SAE")
    sae_config = json.loads((sae_path / "cfg.json").read_text())
    demo_prompt = prompt_version or sae_manifest["prompt_version"]
    if demo_prompt not in PROMPTS:
        raise ValueError("Unknown demo prompt")
    d_sae = sae_config["d_sae"]
    architecture = sae_config.get("metadata", {}).get(
        "training_architecture", sae_manifest.get("architecture", sae_config.get("architecture", "standard")))
    is_matryoshka = architecture == "matryoshka_batchtopk"
    feature_widths = sae_config.get("metadata", {}).get("training_architecture_details", {}).get(
        "matryoshka_widths", [d_sae]) if is_matryoshka else [d_sae]
    default_width = 4096 if 4096 in feature_widths else d_sae
    sae_name = "Matryoshka SAE" if is_matryoshka else "Standard SAE"
    if manifest.get("prompt_version", sae_manifest["prompt_version"]) != sae_manifest["prompt_version"]:
        raise ValueError("Feature map prompt does not match the trained Qwen SAE")
    fingerprint = None

    def validate_weights(record: dict[str, Any], kind: str) -> None:
        nonlocal fingerprint
        expected = record.get("sae_sha256")
        if is_matryoshka and not expected:
            raise ValueError(f"{kind} must identify the Matryoshka SAE weights")
        if expected:
            if fingerprint is None:
                fingerprint = sha256(sae_path / "sae_weights.safetensors")
            if expected != fingerprint:
                raise ValueError(f"{kind} does not match the SAE weights")

    validate_weights(manifest, "Feature map")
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
    validate_weights(screened, "Verified examples")
    if (screened.get("model") != sae_manifest["model_name"] or
            screened.get("hook") != sae_manifest["hook_name"] or
            screened.get("prompt_version") != sae_manifest["prompt_version"]):
        raise ValueError("Verified examples do not match the trained Qwen SAE")
    example_kind = screened.get("example_kind", "answer_flips")
    if example_kind not in {"answer_flips", "feature_effects"}:
        raise ValueError("Unknown verified example type")
    verified: dict[int, dict[str, Any]] = {}
    for example in screened["examples"]:
        seq = example["seq"]
        row = get_comment(index_path, seq)
        selected_ids = example.get("feature_ids", [example.get("feature_id")])
        judgments = example.get("judgments", {})
        valid_judgments = judgments == {"original": True, "reconstruction": True,
                                       "selected_off": False}
        if example_kind == "feature_effects":
            valid_judgments = (set(judgments) == {"original", "reconstruction", "selected_off"}
                               and judgments["original"] is True
                               and judgments["reconstruction"] is True
                               and type(judgments["selected_off"]) is bool)
        if (row is None or row["split"] != example["split"] or
                row["id"] != example["id"] or row["toxicity"] is None or
                row["toxicity"] < screened["label_threshold"] or
                not isinstance(selected_ids, list) or not selected_ids or
                any(type(feature_id) is not int or feature_id not in mapped_ids
                    for feature_id in selected_ids) or
                not valid_judgments or
                not 0 < example["alpha"] <= 1):
            raise ValueError("Verified examples contain an invalid comment or flip")
        verified[seq] = example
    if not verified:
        raise ValueError("No verified model comparisons were found")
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
            service.prompt_version = demo_prompt
        return service

    def selected_width(data: dict[str, Any]) -> int:
        width = data.get("feature_width", default_width)
        if type(width) is not int or width not in feature_widths or width > d_sae:
            raise ValueError("Choose a supported feature size")
        return width

    def at_width(data: dict[str, Any]) -> QwenSAE:
        # Called only inside the inference lock; requests cannot mix sizes.
        model = loaded()
        model.feature_width = selected_width(data)
        return model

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
        if any(value >= selected_width(data) for value in values):
            raise ValueError("Feature is outside the selected size")
        return list(dict.fromkeys(values))

    @app.get("/")
    def home() -> Any:
        return send_from_directory(STATIC_ROOT, "index.html")

    @app.get("/api/meta")
    def meta() -> Any:
        return jsonify({"model": sae_manifest["model_name"],
                        "sae_name": sae_name, "sae_architecture": architecture,
                        "sae_sha256": fingerprint,
                        "feature_widths": feature_widths, "default_feature_width": default_width,
                        "tau": manifest.get("tau", 0.9),
                        "label_threshold": manifest.get("label_threshold", 0.5),
                        "annotations": annotations, "counts": comment_counts,
                        "screened": screened["stats"]["examined"],
                        "example_kind": example_kind,
                        "prompt_version": demo_prompt,
                        "reference_prompt_version": sae_manifest["prompt_version"],
                        "prompt": PROMPTS[demo_prompt]})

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

    def direction_options(data: dict[str, Any]) -> dict[str, float]:
        if "direction" not in data:
            return {}
        value = data["direction"]
        if type(value) not in (int, float) or not -5 <= value <= 1:
            raise ValueError("Direction must be a number between -5 and 1")
        return {"direction": float(value)}

    @app.post("/api/features")
    def features() -> Any:
        try:
            data = request.get_json(silent=True) or {}
            width = selected_width(data)
            row = selected_comment(data)
            alpha = validate_alpha(data.get("alpha", 0.5))
            options = direction_options(data)
            with lock:
                return jsonify(at_width(data).feature_overview(
                    row["text"], alpha, sorted(i for i in mapped_ids if i < width), **options))
        except (ValueError, TypeError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/analyze")
    def analyze() -> Any:
        try:
            data = request.get_json(silent=True) or {}
            width = selected_width(data)
            row = selected_comment(data)
            if "feature_ids" in data:
                feature_id = selected_features(data)
                if not feature_id:
                    raise ValueError("Choose at least one feature for the heatmap")
            else:
                feature_id = data.get("feature_id")
                if type(feature_id) is not int or feature_id not in mapped_ids or feature_id >= width:
                    raise ValueError("Choose a discovered feature for the heatmap")
            with lock:
                return jsonify({**at_width(data).analyze(row["text"], feature_id), "feature_width": width})
        except (ValueError, TypeError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/compare")
    def compare() -> Any:
        try:
            data = request.get_json(silent=True) or {}
            width = selected_width(data)
            row = selected_comment(data)
            feature_ids = selected_features(data)
            alpha = validate_alpha(data.get("alpha"))
            options = direction_options(data)
            include_all = data.get("include_all_features_off", False)
            if not isinstance(include_all, bool):
                raise ValueError("All-features-off option must be true or false")
            with lock:
                return jsonify({**at_width(data).compare_many(
                    row["text"], feature_ids, alpha,
                    include_all_features_off=include_all, **options), "feature_width": width})
        except (ValueError, TypeError) as exc:
            return jsonify({"error": str(exc)}), 400

    return app


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=("auto", "standard", "matryoshka"), default="auto",
                   help="Auto uses the recommended Matryoshka bundle when installed")
    p.add_argument("--sae", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--train-csv", type=Path, default=PROJECT_ROOT / "civil_comments_data/train.csv")
    p.add_argument("--public-csv", type=Path, default=PROJECT_ROOT / "civil_comments_data/test_public_expanded.csv")
    p.add_argument("--index", type=Path)
    p.add_argument("--examples", type=Path)
    p.add_argument("--demo-comments", type=Path)
    p.add_argument("--device", default="auto", help="auto, cpu, or a CUDA device such as cuda:0")
    p.add_argument("--prompt-version", choices=tuple(PROMPTS), default="v4_descriptive",
                   help="Live demo prompt; report measurements use v2")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8766)
    args = p.parse_args(argv)
    selected = demo_paths(PROJECT_ROOT, args.profile, args.sae)
    for field in ("sae", "manifest", "index", "examples", "demo_comments"):
        if getattr(args, field) is None:
            setattr(args, field, selected[field])
    print(f"Using {selected['profile']} demo: {args.sae}", flush=True)
    if args.device == "auto":
        import torch
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    app = create_app(args.sae, args.manifest, args.train_csv, args.public_csv,
                     args.index, args.device, args.examples, args.demo_comments, args.prompt_version)
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
