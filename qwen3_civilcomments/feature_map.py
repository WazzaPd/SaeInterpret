"""Export the paper's top-ranked feature per annotation for the small demo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def compact_feature_map(primary: dict[str, Any],
                        overrides: dict[str, dict[str, Any]] | None = None
                        ) -> dict[str, Any]:
    """Keep discovery top-1; validation describes it but never re-ranks it."""
    overrides = overrides or {}
    for label, source in overrides.items():
        if (label not in primary["results"] or label not in source["results"] or
                source["model"] != primary["model"] or
                source["hook"] != primary["hook"] or
                source.get("sae_sha256") != primary.get("sae_sha256") or
                source.get("sae") != primary.get("sae")):
            raise ValueError(f"Invalid override for {label}")
    output = {
        "model": primary["model"], "hook": primary["hook"],
        "paper": primary["paper"], "method": primary["method"],
        "adaptation": primary["adaptation"],
        "selection": "Discovery rank 1 by mean present activation; public validation is reported, not used to choose the rank",
        "tau": primary["tau"], "label_threshold": primary["label_threshold"],
        "per_class": primary["per_class"], "min_class": primary["min_class"],
        "results": {},
    }
    for key in ("sae", "sae_sha256", "prompt_version"):
        if key in primary:
            output[key] = primary[key]
    for label in primary["results"]:
        source = overrides.get(label, primary)
        record = source["results"][label]
        top = record.get("candidates", [])[:1]
        output["results"][label] = {
            "kind": record["kind"], "status": record["status"],
            "candidate_count": record.get("candidate_count", 0),
            "discovery_available": record["discovery_available"],
            "validation_available": record["validation_available"],
            "tau": source["tau"],
            "label_threshold": source["label_threshold"],
            "candidates": [{
                "rank": candidate["rank"],
                "feature_id": candidate["feature_id"],
                "validation_passes_rule": candidate["validation_passes_rule"],
                "discovery": candidate["discovery"],
                "validation": candidate["validation"],
            } for candidate in top],
        }
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--override", nargs=2, action="append", default=[],
                        metavar=("LABEL", "ANALYSIS_JSON"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    primary = json.loads(args.primary.read_text())
    overrides = {label: json.loads(Path(path).read_text())
                 for label, path in args.override}
    result = compact_feature_map(primary, overrides)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "annotations": len(result["results"]),
        "selected": sum(bool(row["candidates"])
                        for row in result["results"].values()),
        "public_passes": sum(bool(row["candidates"]) and
                             row["candidates"][0]["validation_passes_rule"] is True
                             for row in result["results"].values()),
    }, indent=2))


if __name__ == "__main__":
    main()
