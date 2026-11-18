"""A reusable behavior: compare two possible text continuations."""

from __future__ import annotations

import json
from pathlib import Path

from ..behavior import Example
from ..intervention import EditSpec
from ..runner import ExperimentRunner


class ContrastiveCompletion:
    """JSONL fields: id, split, prompt, preferred, alternative, optional group."""

    def __init__(self, length_normalize: bool = False) -> None:
        self.length_normalize = length_normalize

    def load_examples(self, path: Path) -> list[Example]:
        examples: list[Example] = []
        seen: set[str] = set()
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                for key in ("id", "split", "prompt", "preferred", "alternative"):
                    if not isinstance(row.get(key), str) or not row[key]:
                        raise ValueError(f"{path}:{line_number}: missing string {key}")
                if row["id"] in seen:
                    raise ValueError(f"Duplicate example ID: {row['id']}")
                seen.add(row["id"])
                examples.append(
                    Example(
                        id=row["id"],
                        prompt=row["prompt"],
                        split=row["split"],
                        group=row.get("group"),
                        fields={
                            "preferred": row["preferred"],
                            "alternative": row["alternative"],
                        },
                    )
                )
        if not examples:
            raise ValueError(f"No examples in {path}")
        return examples

    def score(
        self,
        runner: ExperimentRunner,
        example: Example,
        edit: EditSpec | None = None,
    ) -> dict[str, float]:
        preferred = runner.continuation_logprob(
            example.prompt,
            example.fields["preferred"],
            edit,
            self.length_normalize,
        )
        alternative = runner.continuation_logprob(
            example.prompt,
            example.fields["alternative"],
            edit,
            self.length_normalize,
        )
        return {
            "preference_gap": preferred - alternative,
            "preferred_logprob": preferred,
            "alternative_logprob": alternative,
        }
