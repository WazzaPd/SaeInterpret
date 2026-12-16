"""Download and verify the Qwen3 SAE used by the local demo."""

from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen


RELEASE = "https://github.com/WazzaPd/SaeInterpret/releases/download/demo-sae-v1"
FILES = {
    "cfg.json": "79ffc479a28ece0fa6225aa4a19b07711c39c94c838aee64bfc5c0a72e3a8844",
    "civilcomments_manifest.json": "3f731db4d761c284c6f97f6b8834ec8f3641f9dacd65ed08346d572800617ade",
    "runner_cfg.json": "4058df745d59cd9fe9058884d37006f0a6b308fc868f9116ad64a36237c6f6aa",
    "sae_weights.safetensors": "af994eb697a3c9c5f6f42f3ba55961f6296fc14fab9c8b9aa614e7f669b938e5",
    "sparsity.safetensors": "b6676d50b3ed1a31b33d44b8b0c5a90aa1efb52f298c73531c7a61ccb79721a8",
}
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "results/qwen3_civilcomments/sae"

MATRYOSHKA_RELEASE = "https://github.com/WazzaPd/SaeInterpret/releases/download/demo-matryoshka-v1"
MATRYOSHKA_FILES = {
    "cfg.json": "7eb284c119e2407c36b0aade764882866ef4a12970446d6a0b21f54b7c64c950",
    "civilcomments_manifest.json": "8977c42c6d8317c85b48b1f7b0313e500de6a9523f63a9c5aca43c86b500c40a",
    "sae_weights.safetensors": "86693cd4e6923a9f3ae0dc7b148cbf877dc892a6e38690e37c2b3f555db1e612",
    "sparsity.safetensors": "317f88d0ded43ce3213fe9d603a633a03dd74b876e4eceb65f0dd09f835235a9"
}
MATRYOSHKA_OUTPUT = DEFAULT_OUTPUT.parent / "matryoshka/sae"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(output: Path, base_url: str = RELEASE,
             files: dict[str, str] | None = None) -> None:
    """Fetch missing files, rejecting any content that fails its checksum."""
    output.mkdir(parents=True, exist_ok=True)
    for name, expected in (FILES if files is None else files).items():
        destination = output / name
        if destination.is_file() and sha256(destination) == expected:
            print(f"Verified {name}", flush=True)
            continue
        request = Request(f"{base_url.rstrip('/')}/{name}",
                          headers={"User-Agent": "SaeInterpret-demo-downloader"})
        descriptor, temporary_name = tempfile.mkstemp(prefix="demo-sae-", dir=output)
        temporary = Path(temporary_name)
        try:
            digest = hashlib.sha256()
            with os.fdopen(descriptor, "wb") as target, urlopen(request, timeout=60) as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    target.write(chunk)
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {name}")
            os.replace(temporary, destination)
            print(f"Downloaded {name}", flush=True)
        finally:
            temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("matryoshka", "standard"), default="matryoshka",
                        help="Matryoshka provides all four feature sizes (default)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.profile == "matryoshka":
        download(args.output or MATRYOSHKA_OUTPUT, MATRYOSHKA_RELEASE, MATRYOSHKA_FILES)
    else:
        download(args.output or DEFAULT_OUTPUT, RELEASE, FILES)


if __name__ == "__main__":
    main()
