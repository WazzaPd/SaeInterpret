"""Train a GPT-2 residual-stream SAE on local CivilComments text.

The CSV is streamed, so neither the comments nor model activations are cached
on disk. Toxicity labels are deliberately excluded from SAE training.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import random
from pathlib import Path
from typing import Iterator


def is_validation_id(comment_id: str, fraction: float, seed: int) -> bool:
    """Assign a stable, disjoint validation split without reading the whole CSV."""
    key = f"{seed}:{comment_id}".encode("utf-8")
    value = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")
    return value < fraction * (1 << 64)


def iter_comments(
    csv_path: Path,
    split: str,
    validation_fraction: float,
    seed: int,
    max_rows: int | None = None,
) -> Iterator[str]:
    """Yield text from train.csv only, partitioned by stable comment ID."""
    if split not in ("train", "validation"):
        raise ValueError(f"Unknown split: {split}")
    with csv_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"id", "comment_text"} <= set(reader.fieldnames):
            raise ValueError("CSV needs id and comment_text columns")
        for index, row in enumerate(reader):
            if max_rows is not None and index >= max_rows:
                break
            text = row["comment_text"].strip()
            if not text:
                continue
            belongs_to_validation = is_validation_id(
                row["id"], validation_fraction, seed
            )
            if belongs_to_validation == (split == "validation"):
                yield text


def shuffled_comments(
    comments: Iterator[str], seed: int, buffer_size: int
) -> Iterator[str]:
    """Bounded shuffle to avoid loading 1.8 million comments into memory."""
    rng = random.Random(seed)
    buffer: list[str] = []
    for comment in comments:
        if len(buffer) < buffer_size:
            buffer.append(comment)
            continue
        index = rng.randrange(len(buffer))
        yield buffer[index]
        buffer[index] = comment
    while buffer:
        yield buffer.pop(rng.randrange(len(buffer)))


def _hf_rows(
    csv_path: str,
    validation_fraction: float,
    seed: int,
    max_rows: int | None,
    shuffle_buffer: int,
    context_size: int,
) -> Iterator[dict[str, str]]:
    comments = iter_comments(
        Path(csv_path), "train", validation_fraction, seed, max_rows
    )
    for text in shuffled_comments(comments, seed, shuffle_buffer):
        yield {"text": text}
    # Flush the final comment through SAE Lens's full-context packer.
    yield {"text": "\n" * (context_size * 2)}


def count_packed_tokens(
    csv_path: Path,
    tokenizer: object,
    validation_fraction: float,
    seed: int,
    max_rows: int | None,
    shuffle_buffer: int,
    context_size: int,
) -> int:
    """Count full GPT-2 contexts using the same packing rule as SAE Lens."""
    import torch
    from sae_lens.tokenization_and_batching import concat_and_batch_sequences

    rows = _hf_rows(
        str(csv_path), validation_fraction, seed, max_rows, shuffle_buffer,
        context_size,
    )

    def tokens() -> Iterator[torch.Tensor]:
        while batch := list(itertools.islice(rows, 256)):
            ids_batch = tokenizer(  # type: ignore[operator]
                [row["text"] for row in batch],
                add_special_tokens=False,
                truncation=False,
            )["input_ids"]
            for ids in ids_batch:
                yield torch.tensor(ids, dtype=torch.long)

    contexts = sum(1 for _ in concat_and_batch_sequences(
        tokens(),
        context_size=context_size,
        begin_batch_token_id=tokenizer.bos_token_id,  # type: ignore[attr-defined]
        sequence_separator_token_id=tokenizer.eos_token_id,  # type: ignore[attr-defined]
    ))
    return contexts * context_size


def inspect_data(
    csv_path: Path, validation_fraction: float, seed: int, max_rows: int | None
) -> dict[str, int]:
    """Count the actual source rows and deterministic partitions."""
    counts = {"rows": 0, "train": 0, "validation": 0, "empty_text": 0}
    with csv_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"id", "comment_text"} <= set(reader.fieldnames):
            raise ValueError("CSV needs id and comment_text columns")
        for index, row in enumerate(reader):
            if max_rows is not None and index >= max_rows:
                break
            counts["rows"] += 1
            if not row["comment_text"].strip():
                counts["empty_text"] += 1
                continue
            split = (
                "validation"
                if is_validation_id(row["id"], validation_fraction, seed)
                else "train"
            )
            counts[split] += 1
    return counts


def validate_held_out(
    model: object,
    sae_path: Path,
    csv_path: Path,
    validation_fraction: float,
    seed: int,
    max_rows: int | None,
    context_size: int,
    hook_name: str,
    device: str,
    n_examples: int,
) -> dict[str, object]:
    """Check saved SAE reconstruction on comments excluded from training."""
    from sae_lens import SAE

    from .runner import ExperimentRunner

    sae = SAE.load_from_disk(str(sae_path), device=device)
    tokenizer = model.tokenizer  # type: ignore[attr-defined]
    experiment = ExperimentRunner(model, tokenizer, sae, hook_name, device)
    rows: list[dict[str, float]] = []
    for text in itertools.islice(
        iter_comments(csv_path, "validation", validation_fraction, seed, max_rows),
        n_examples,
    ):
        ids = tokenizer.encode(text, add_special_tokens=False)[:context_size]
        if not ids:
            continue
        prompt = tokenizer.decode(ids)
        rows.append(experiment.reconstruction_diagnostic(prompt))
    if not rows:
        raise ValueError("No validation comments available; increase --max-rows")
    return {
        "examples": len(rows),
        "mean": {
            metric: sum(row[metric] for row in rows) / len(rows)
            for metric in rows[0]
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path, help="CivilComments train.csv")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--training-tokens", default="all",
        help="Train on the full CSV by default; pass a token count for a shorter run",
    )
    parser.add_argument("--context-size", type=int, default=128)
    parser.add_argument("--train-batch-size-tokens", type=int, default=2048)
    parser.add_argument("--store-batch-size-prompts", type=int, default=16)
    parser.add_argument("--expansion-factor", type=int, default=8)
    parser.add_argument("--l1-coefficient", type=float, default=1.0)
    parser.add_argument("--validation-fraction", type=float, default=0.0)
    parser.add_argument("--validation-examples", type=int, default=32)
    parser.add_argument("--shuffle-buffer", type=int, default=4096)
    parser.add_argument("--max-rows", type=int, help="Limit source rows for a smoke run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda:N")
    parser.add_argument("--checkpoints", type=int, default=2)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Inspect CSV without loading a model")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.csv = args.csv.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if not args.csv.is_file():
        raise ValueError(f"CSV does not exist: {args.csv}")
    if args.csv.name != "train.csv":
        raise ValueError("Use CivilComments train.csv; reserve test files for evaluation")
    if not 0 <= args.validation_fraction < 1:
        raise ValueError("--validation-fraction must be between 0 (all training) and 1")
    if args.training_tokens != "all":
        try:
            args.training_tokens = int(args.training_tokens)
        except ValueError as exc:
            raise ValueError("--training-tokens must be 'all' or a positive integer") from exc
        if args.training_tokens <= 0:
            raise ValueError("--training-tokens must be positive")
    for name in (
        "context_size", "train_batch_size_tokens",
        "store_batch_size_prompts", "expansion_factor", "validation_examples",
        "shuffle_buffer",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.context_size > 1024:
        raise ValueError("GPT-2 small supports at most 1024 token positions")
    if args.train_batch_size_tokens % args.context_size:
        raise ValueError("--train-batch-size-tokens must be divisible by --context-size")
    if args.max_rows is not None and args.max_rows <= 0:
        raise ValueError("--max-rows must be positive")
    if args.l1_coefficient < 0 or args.checkpoints < 0:
        raise ValueError("L1 coefficient and checkpoint count must be nonnegative")

    if args.dry_run:
        print(json.dumps(inspect_data(
            args.csv, args.validation_fraction, args.seed, args.max_rows
        ), indent=2))
        return

    if args.output.exists() and any(args.output.iterdir()) and not args.resume_from_checkpoint:
        raise ValueError(f"Output directory is not empty: {args.output}")
    if args.resume_from_checkpoint and not args.resume_from_checkpoint.is_dir():
        raise ValueError(f"Checkpoint directory does not exist: {args.resume_from_checkpoint}")

    try:
        import torch
        from datasets import Features, IterableDataset, Value
        from sae_lens import (
            LanguageModelSAERunnerConfig,
            LanguageModelSAETrainingRunner,
            LoggingConfig,
            StandardTrainingSAEConfig,
        )
    except ImportError as exc:
        raise RuntimeError("Install research dependencies with pip install -e '.[research]'") from exc

    device = ("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this environment")
    torch.manual_seed(args.seed)

    training_tokens_mode = args.training_tokens
    if training_tokens_mode == "all":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        packed_tokens = count_packed_tokens(
            args.csv, tokenizer, args.validation_fraction, args.seed,
            args.max_rows, args.shuffle_buffer, args.context_size,
        )
        if packed_tokens < args.train_batch_size_tokens:
            raise ValueError("Not enough training text for one batch")
        # Norm estimation consumes 20 batches before SGD starts. Include these
        # plus a buffer so every packed context reaches an optimizer step.
        args.training_tokens = (
            (packed_tokens + 20 * args.train_batch_size_tokens
             + 64 * args.context_size + args.train_batch_size_tokens - 1)
            // args.train_batch_size_tokens * args.train_batch_size_tokens
        )
        print(json.dumps({
            "packed_source_tokens": packed_tokens,
            "training_tokens": args.training_tokens,
        }))

    dataset = IterableDataset.from_generator(
        _hf_rows,
        features=Features({"text": Value("string")}),
        gen_kwargs={
            "csv_path": str(args.csv),
            "validation_fraction": args.validation_fraction,
            "seed": args.seed,
            "max_rows": args.max_rows,
            "shuffle_buffer": args.shuffle_buffer,
            "context_size": args.context_size,
        },
    )
    steps = max(1, args.training_tokens // args.train_batch_size_tokens)
    config = LanguageModelSAERunnerConfig(
        model_name="gpt2-small",
        model_class_name="HookedTransformer",
        hook_name="blocks.8.hook_resid_pre",
        dataset_path=str(args.csv),
        streaming=True,
        is_dataset_tokenized=False,
        sae=StandardTrainingSAEConfig(
            d_in=768,
            d_sae=768 * args.expansion_factor,
            apply_b_dec_to_input=True,
            normalize_activations="expected_average_only_in",
            l1_coefficient=args.l1_coefficient,
            l1_warm_up_steps=min(1000, steps // 10),
        ),
        from_pretrained_path=None,
        lr=3e-4,
        lr_warm_up_steps=min(100, steps // 20),
        train_batch_size_tokens=args.train_batch_size_tokens,
        context_size=args.context_size,
        n_sequences_in_buffer=64,
        activations_mixing_fraction=0.0,
        training_tokens=args.training_tokens,
        store_batch_size_prompts=args.store_batch_size_prompts,
        sequence_separator_token="eos",
        prepend_bos=True,
        n_batches_for_norm_estimate=20,
        n_eval_batches=4,
        logger=LoggingConfig(log_to_wandb=False, wandb_log_frequency=20),
        device=device,
        act_store_device="cpu",
        dtype="float32",
        model_from_pretrained_kwargs={"center_writing_weights": False},
        autocast_lm=device.startswith("cuda"),
        seed=args.seed,
        n_checkpoints=args.checkpoints,
        save_final_checkpoint=True,
        checkpoint_path=str(args.output / "checkpoints"),
        output_path=str(args.output),
        resume_from_checkpoint=(
            str(args.resume_from_checkpoint.expanduser().resolve())
            if args.resume_from_checkpoint else None
        ),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "sae_initialization": "random weights; trained from scratch",
        "source_csv": str(args.csv),
        "source_split": "train.csv only",
        "split_rule": "blake2b(seed:id) below validation_fraction",
        "validation_fraction": args.validation_fraction,
        "seed": args.seed,
        "max_rows": args.max_rows,
        "shuffle_buffer": args.shuffle_buffer,
        "training_tokens": args.training_tokens,
        "training_tokens_mode": training_tokens_mode,
        "packed_source_tokens": packed_tokens if training_tokens_mode == "all" else None,
        "context_size": args.context_size,
        "train_batch_size_tokens": args.train_batch_size_tokens,
        "store_batch_size_prompts": args.store_batch_size_prompts,
        "expansion_factor": args.expansion_factor,
        "l1_coefficient": args.l1_coefficient,
        "device": device,
        "checkpoints": args.checkpoints,
        "validation_examples": args.validation_examples,
        "model_class": "HookedTransformer.from_pretrained_no_processing",
        "model_name": "gpt2-small",
        "hook_name": "blocks.8.hook_resid_pre",
        "compatibility_mode": False,
    }
    manifest_path = args.output / "civilcomments_manifest.json"
    if args.resume_from_checkpoint:
        if not manifest_path.is_file():
            raise ValueError(f"Cannot resume without {manifest_path}")
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous != manifest:
            raise ValueError("Resume settings differ from the original run manifest")
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    runner = LanguageModelSAETrainingRunner(config, override_dataset=dataset)
    runner.run()
    validation = None
    if args.validation_fraction:
        validation = validate_held_out(
            runner.model, args.output, args.csv, args.validation_fraction,
            args.seed, args.max_rows, args.context_size,
            "blocks.8.hook_resid_pre", device, args.validation_examples,
        )
        (args.output / "validation.json").write_text(
            json.dumps(validation, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps({"output": str(args.output), "validation": validation}, indent=2))


if __name__ == "__main__":
    main()
