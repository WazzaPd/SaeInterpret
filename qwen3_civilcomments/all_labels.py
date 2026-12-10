"""Map all 31 CivilComments annotations to Qwen SAE features by DeBiasLens."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from sae_interpret.civilcomments_all_labels import (
    IDENTITY_COLUMNS, LABEL_COLUMNS, analyze_label, sample_all_labels,
    unique_comments, write_csv_reports,
)

from .eval import feature_matrix
from .model import QwenSAE


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sae", type=Path, required=True)
    p.add_argument("--discovery-csv", type=Path, required=True)
    p.add_argument("--validation-csv", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--per-class", type=int, default=128)
    p.add_argument("--min-class", type=int, default=16)
    p.add_argument("--label-threshold", type=float, default=0.5)
    p.add_argument("--tau", type=float, action="append", dest="taus",
                   help="SAE firing fraction; repeat to compare thresholds in one model pass (default: 0.9)")
    p.add_argument("--context-features", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--labels", nargs="+", choices=LABEL_COLUMNS,
                   help="Probe only these annotation columns (default: all 31)")
    args = p.parse_args(argv)
    taus = args.taus or [0.9]
    labels = tuple(args.labels or LABEL_COLUMNS)
    if any(not 0 < tau <= 1 for tau in taus) or len(set(taus)) != len(taus):
        p.error("Each --tau must be unique and in (0, 1]")
    if len(set(labels)) != len(labels):
        p.error("--labels must not repeat a column")
    if args.discovery_csv.resolve() == args.validation_csv.resolve():
        p.error("Use separate discovery and validation CSVs")
    if args.validation_csv.resolve().name == "test_private_expanded.csv" or args.discovery_csv.resolve().name == "test_private_expanded.csv":
        p.error("Reserve test_private_expanded.csv for final testing")
    discovery = sample_all_labels(
        args.discovery_csv, args.per_class, args.seed, args.label_threshold)
    validation = sample_all_labels(
        args.validation_csv, args.per_class, args.seed + 1, args.label_threshold)
    discovered = [label for label in labels if
                  min(len(discovery[label][group]) for group in ("present", "absent"))
                  >= args.min_class]
    validated = [label for label in discovered if
                 min(len(validation[label][group]) for group in ("present", "absent"))
                 >= args.min_class]
    discovery_rows, discovery_index = unique_comments(discovery, discovered)
    validation_rows, validation_index = unique_comments(validation, validated)
    service = QwenSAE(args.sae, args.device)
    discovery_values, discovery_positions = feature_matrix(service, discovery_rows)
    validation_values = None
    if validation_rows:
        validation_values, _ = feature_matrix(service, validation_rows)
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    for tau in taus:
        results: dict[str, Any] = {}
        for label in labels:
            record: dict[str, Any] = {
                "kind": "identity_mention" if label in IDENTITY_COLUMNS else "toxicity_annotation",
                "discovery_available": discovery[label]["seen"],
                "validation_available": validation[label]["seen"],
            }
            if label not in discovered:
                record["status"] = "insufficient_discovery_examples"
            else:
                has_validation = label in validated
                record["status"] = ("validated" if has_validation else
                                    "insufficient_validation_examples")
                record.update(analyze_label(
                    discovery[label], discovery_values, discovery_positions,
                    discovery_index, service.tokenizer, tau,
                    args.context_features,
                    validation[label] if has_validation else None,
                    validation_values if has_validation else None,
                    validation_index if has_validation else None,
                ))
            results[label] = record
        destination = (output if len(taus) == 1 else
                       output.with_name(f"{output.stem}-tau-{tau:g}{output.suffix}"))
        result = {
            "method": "DeBiasLens section 3.2: contrast present versus absent for each annotation",
            "paper": "https://arxiv.org/html/2602.24014",
            "adaptation": "Binary threshold per annotation; maximum SAE activation over comment tokens only. Identity labels indicate mentions, not author identities.",
            "model": service.model_name, "hook": service.hook_name,
            "sae": str(args.sae.resolve()),
            "discovery_csv": str(args.discovery_csv.resolve()),
            "validation_csv": str(args.validation_csv.resolve()),
            "labels": labels, "per_class": args.per_class,
            "min_class": args.min_class, "label_threshold": args.label_threshold,
            "tau": tau, "context_features": args.context_features,
            "seed": args.seed, "prompt_version": service.prompt_version,
            "selection_uses_validation": False,
            "results": results,
        }
        destination.write_text(json.dumps(result, indent=2) + "\n")
        summary, candidates = write_csv_reports(destination, results)
        print(json.dumps({"output": str(destination), "summary_csv": str(summary),
                          "candidates_csv": str(candidates),
                          "labels": len(labels),
                          "candidate_features": sum(r.get("candidate_count", 0)
                                                    for r in results.values())}, indent=2), flush=True)


if __name__ == "__main__":
    main()
