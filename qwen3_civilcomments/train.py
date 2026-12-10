"""Train a new Qwen3 residual-stream SAE on every CivilComments train comment.

The source CSV is streamed. Labels and both test splits are excluded. Each
comment is formatted as the toxicity question seen by the baseline model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time
from typing import Iterator

import torch

from sae_interpret.train_civilcomments import iter_comments, shuffled_comments

from .baseline import PROMPTS, messages_for


DEFAULT_MODEL = "Qwen/Qwen3-1.7B"
SUPPORTED_MODELS = (DEFAULT_MODEL, "Qwen/Qwen3-4B-Instruct-2507")


def wait_for_gpu(min_free_mib: int, poll_seconds: int) -> str:
    """Select a GPU immediately before model loading, after token counting."""
    while True:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free",
             "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True,
        )
        candidates = [tuple(map(int, line.split(",")))
                      for line in result.stdout.splitlines()]
        candidates = [row for row in candidates if row[1] >= min_free_mib]
        if candidates:
            index, free = max(candidates, key=lambda row: row[1])
            print(f"Using GPU {index} ({free} MiB free)", flush=True)
            return f"cuda:{index}"
        print(f"Waiting for a GPU with {min_free_mib} MiB free", flush=True)
        time.sleep(poll_seconds)


def packed_rows(csv_path: str, model_name: str, prompt_version: str,
                context_size: int, seed: int, shuffle_buffer: int,
                max_rows: int | None, validation_fraction: float,
                flush: bool = True) -> Iterator[dict[str, list[int]]]:
    from sae_lens.tokenization_and_batching import concat_and_batch_sequences
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    comments = shuffled_comments(iter_comments(
        Path(csv_path), "train", validation_fraction, seed, max_rows,
    ), seed, shuffle_buffer)

    def sequences() -> Iterator[torch.Tensor]:
        for comment in comments:
            ids = tokenizer.apply_chat_template(
                messages_for(comment, prompt_version), tokenize=True,
                add_generation_prompt=False, return_dict=False,
                **({"enable_thinking": False} if model_name == "Qwen/Qwen3-1.7B" else {}),
            )
            yield torch.tensor(ids, dtype=torch.long)
        if flush:
            # The packer intentionally drops a partial final context. These
            # harmless EOS tokens ensure its last real tokens are included.
            yield torch.full((context_size,), tokenizer.eos_token_id, dtype=torch.long)

    for context in concat_and_batch_sequences(
        sequences(), context_size=context_size,
        begin_batch_token_id=None,
        sequence_separator_token_id=tokenizer.eos_token_id,
    ):
        yield {"tokens": context.tolist()}


def count_tokens(**kwargs: object) -> int:
    contexts = 0
    context_size = int(kwargs["context_size"])
    for _ in packed_rows(**kwargs):
        contexts += 1
        if contexts % 50_000 == 0:
            print(f"Counted {contexts * context_size:,} packed training tokens",
                  flush=True)
    total = contexts * context_size
    print(f"Full training split: {total:,} packed tokens", flush=True)
    return total


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--prompt-version", choices=tuple(PROMPTS), default="v2")
    p.add_argument("--training-tokens", default="all")
    p.add_argument("--reuse-count-from-manifest", action="store_true",
                   help="Reuse a completed full-dataset token count from a matching failed run")
    p.add_argument("--context-size", type=int, default=512)
    p.add_argument("--train-batch-size-tokens", type=int, default=1024)
    p.add_argument("--store-batch-size-prompts", type=int, default=2)
    p.add_argument("--expansion-factor", type=int, default=8)
    p.add_argument("--l1-coefficient", type=float, default=10.0)
    p.add_argument("--validation-fraction", type=float, default=0.0)
    p.add_argument("--shuffle-buffer", type=int, default=4096)
    p.add_argument("--max-rows", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--min-free-mib", type=int, default=12000)
    p.add_argument("--gpu-poll-seconds", type=int, default=60)
    p.add_argument("--checkpoints", type=int, default=2)
    p.add_argument("--resume-from-checkpoint", type=Path)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    args.csv = args.csv.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if args.csv.name != "train.csv" or not args.csv.is_file():
        raise ValueError("Pass the existing CivilComments train.csv only")
    if args.model not in SUPPORTED_MODELS:
        raise ValueError("Choose a Qwen3 model evaluated by the baseline script")
    if args.context_size < 32 or args.context_size > 2048:
        raise ValueError("Context size must be between 32 and 2048")
    if args.train_batch_size_tokens % args.context_size:
        raise ValueError("Train batch tokens must be divisible by context size")
    if not 0 <= args.validation_fraction < 1:
        raise ValueError("Invalid validation fraction")
    if args.max_rows is not None and args.max_rows <= 0:
        raise ValueError("max-rows must be positive")
    if args.expansion_factor <= 0 or args.l1_coefficient < 0:
        raise ValueError("Invalid SAE size or sparsity coefficient")
    if args.min_free_mib <= 0 or args.gpu_poll_seconds <= 0:
        raise ValueError("GPU memory threshold and poll interval must be positive")
    if (args.device == "auto" or args.device.startswith("cuda")) and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(args.model)
    d_in = config.hidden_size
    # The output of HF layer 17 is the residual input to layer 18.
    hook_name = f"model.layers.{config.num_hidden_layers // 2 - 1}"
    row_kwargs = dict(csv_path=str(args.csv), model_name=args.model,
                      prompt_version=args.prompt_version,
                      context_size=args.context_size, seed=args.seed,
                      shuffle_buffer=args.shuffle_buffer,
                      max_rows=args.max_rows,
                      validation_fraction=args.validation_fraction)
    manifest_path = args.output / "civilcomments_manifest.json"
    existing_manifest = (json.loads(manifest_path.read_text())
                         if manifest_path.is_file() else None)
    source_tokens = None
    if args.training_tokens == "all" or args.dry_run:
        if args.reuse_count_from_manifest:
            if not existing_manifest:
                raise ValueError("No existing manifest with a token count")
            expected = {"source_csv": str(args.csv), "model_name": args.model,
                        "hook_name": hook_name, "prompt_version": args.prompt_version,
                        "context_size": args.context_size,
                        "validation_fraction": args.validation_fraction,
                        "max_rows": args.max_rows, "seed": args.seed,
                        "expansion_factor": args.expansion_factor,
                        "l1_coefficient": args.l1_coefficient}
            if any(existing_manifest.get(key) != value for key, value in expected.items()):
                raise ValueError("Token count manifest does not match training settings")
            source_tokens = existing_manifest.get("packed_source_tokens")
            if not isinstance(source_tokens, int):
                raise ValueError("Manifest has no valid token count")
        else:
            source_tokens = count_tokens(**row_kwargs)
        if source_tokens < args.train_batch_size_tokens:
            raise ValueError("Not enough packed training tokens for one batch")
    if args.dry_run:
        print(json.dumps({"source_tokens": source_tokens, "model": args.model,
                          "hook": hook_name, "d_in": d_in}, indent=2))
        return
    if args.training_tokens == "all":
        # SAE Lens consumes 20 batches for norm estimation, before SGD.
        args.training_tokens = ((source_tokens + 20 * args.train_batch_size_tokens
                                 + args.train_batch_size_tokens - 1)
                                // args.train_batch_size_tokens
                                * args.train_batch_size_tokens)
    else:
        args.training_tokens = int(args.training_tokens)
        if args.training_tokens <= 0:
            raise ValueError("training-tokens must be positive")
    if args.output.exists() and not args.resume_from_checkpoint:
        existing_files = set(args.output.iterdir())
        if existing_files and (not args.reuse_count_from_manifest
                               or existing_files != {manifest_path}):
            raise ValueError(f"Output is not empty: {args.output}")
    if args.device == "auto":
        args.device = wait_for_gpu(args.min_free_mib, args.gpu_poll_seconds)

    from datasets import Features, IterableDataset, Sequence, Value
    from sae_lens import (LanguageModelSAERunnerConfig,
                          LanguageModelSAETrainingRunner, LoggingConfig,
                          StandardTrainingSAEConfig)

    dataset = IterableDataset.from_generator(
        packed_rows, gen_kwargs=row_kwargs,
        features=Features({"tokens": Sequence(Value("int64"))}),
    )
    steps = max(1, args.training_tokens // args.train_batch_size_tokens)
    runner_config = LanguageModelSAERunnerConfig(
        model_name=args.model,
        model_class_name="AutoModelForCausalLM",
        hook_name=hook_name,
        dataset_path=str(args.csv),
        streaming=True,
        is_dataset_tokenized=True,
        sae=StandardTrainingSAEConfig(
            d_in=d_in, d_sae=d_in * args.expansion_factor,
            apply_b_dec_to_input=True,
            normalize_activations="expected_average_only_in",
            l1_coefficient=args.l1_coefficient,
            l1_warm_up_steps=min(1000, steps // 10),
        ),
        from_pretrained_path=None,
        lr=3e-4, lr_warm_up_steps=min(100, steps // 20),
        train_batch_size_tokens=args.train_batch_size_tokens,
        context_size=args.context_size,
        n_sequences_in_buffer=32,
        activations_mixing_fraction=0.0,
        training_tokens=args.training_tokens,
        store_batch_size_prompts=args.store_batch_size_prompts,
        sequence_separator_token=None,
        prepend_bos=False,
        n_batches_for_norm_estimate=20,
        n_eval_batches=4,
        logger=LoggingConfig(log_to_wandb=False, wandb_log_frequency=20),
        device=args.device,
        act_store_device="cpu",
        dtype="float32",
        model_from_pretrained_kwargs={"dtype": "bfloat16",
                                      "low_cpu_mem_usage": True},
        autocast_lm=False,
        seed=args.seed,
        n_checkpoints=args.checkpoints,
        # The runner separately saves final inference weights at output_path.
        # A duplicate final optimizer checkpoint is large (~1.2 GB here).
        save_final_checkpoint=False,
        checkpoint_path=str(args.output / "checkpoints"),
        output_path=str(args.output),
        resume_from_checkpoint=(str(args.resume_from_checkpoint.resolve())
                                if args.resume_from_checkpoint else None),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"sae_initialization": "random weights; trained from scratch",
                "source_csv": str(args.csv), "source_split": "train.csv only",
                "model_name": args.model, "hook_name": hook_name,
                "prompt_version": args.prompt_version,
                "prompt": PROMPTS[args.prompt_version],
                "context_size": args.context_size,
                "packed_source_tokens": source_tokens,
                "training_tokens": args.training_tokens,
                "validation_fraction": args.validation_fraction,
                "max_rows": args.max_rows, "seed": args.seed,
                "expansion_factor": args.expansion_factor,
                "l1_coefficient": args.l1_coefficient}
    if existing_manifest and (args.resume_from_checkpoint or args.reuse_count_from_manifest):
        if existing_manifest != manifest:
            raise ValueError("Settings differ from original run")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    runner = LanguageModelSAETrainingRunner(runner_config, override_dataset=dataset)
    runner.run()
    print(json.dumps({"output": str(args.output), "model": args.model,
                      "hook": hook_name}))


if __name__ == "__main__":
    main()
