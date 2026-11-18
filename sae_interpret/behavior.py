"""The only interface a new research behavior needs to implement."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .intervention import EditSpec


@dataclass(frozen=True)
class Example:
    id: str
    prompt: str
    split: str
    group: str | None = None
    fields: dict[str, Any] = field(default_factory=dict)


class Behavior(Protocol):
    """A plug-in supplies data and numeric model-output measurements."""

    def load_examples(self, path: Path) -> list[Example]: ...

    def score(
        self, runner: Any, example: Example, edit: EditSpec | None = None
    ) -> dict[str, float]: ...
