"""Train a Matryoshka BatchTopK SAE on the Qwen3 CivilComments activations.

Qwen and the SAE can occupy separate GPUs. SAE Lens prefetches Qwen activation
batches so model inference and SAE optimization overlap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .baseline import PROMPTS
from .train import DEFAULT_MODEL, SUPPORTED_MODELS, count_tokens, packed_rows


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default=DEFAULT_MODEL, choices=SUPPORTED_MODELS)
    p.add_argument("--prompt-version", default="v2", choices=tuple(PROMPTS))
    p.add_argument("--training-tokens", default="all")
    p.add_argument("--count-manifest", type=Path,
                   help="Reuse a verified packed-token count from an earlier run")
    p.add_argument("--context-size", type=int, default=512)
    p.add_argument("--train-batch-size-tokens", type=int, default=1024)
    p.add_argument("--store-batch-size-prompts", type=int, default=2)
    p.add_argument("--expansion-factor", type=int, default=8)
    p.add_argument("--widths", default="2048,4096,8192,16384")
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shuffle-buffer", type=int, default=4096)
    p.add_argument("--max-rows", type=int)
    p.add_argument("--validation-fraction", type=float, default=0.0)
    p.add_argument("--llm-device", default="cuda:0")
    p.add_argument("--sae-device", default="cuda:1")
    p.add_argument("--prefetch-batches", type=int, default=2)
    p.add_argument("--act-store-device", default="cpu",
                   help="Device holding buffered activations; use the SAE GPU to avoid CPU round trips")
    p.add_argument("--checkpoints", type=int, default=8)
    p.add_argument("--resume-from-checkpoint", type=Path)
    return p


def _source_token_count(args: argparse.Namespace, hook_name: str,
                        row_kwargs: dict[str, object]) -> int:
    if args.count_manifest is None:
        return count_tokens(**row_kwargs)
    prior = json.loads(args.count_manifest.read_text())
    expected = {
        "source_csv": str(args.csv),
        "model_name": args.model,
        "hook_name": hook_name,
        "prompt_version": args.prompt_version,
        "context_size": args.context_size,
        "validation_fraction": args.validation_fraction,
        "max_rows": args.max_rows,
        "seed": args.seed,
    }
    if any(prior.get(key) != value for key, value in expected.items()):
        raise ValueError("Count manifest does not match the training data settings")
    count = prior.get("packed_source_tokens")
    if not isinstance(count, int) or count <= 0:
        raise ValueError("Count manifest has no valid packed-token count")
    print(f"Reusing verified count: {count:,} packed tokens", flush=True)
    return count



def validate_resume_settings(previous: dict, current: dict,
                             checkpoint_config: dict) -> None:
    """Allow execution tuning while preserving data, architecture and SGD batch size."""
    runtime_keys = {"llm_device", "sae_device", "prefetch_batches",
                    "store_batch_size_prompts", "act_store_device"}
    previous = dict(previous)
    # Older manifests omitted the SGD batch size; recover it from the checkpoint.
    previous.setdefault("train_batch_size_tokens",
                        checkpoint_config.get("train_batch_size_tokens"))
    differences = sorted(key for key in previous.keys() | current.keys()
                         if key not in runtime_keys
                         and previous.get(key) != current.get(key))
    if differences:
        raise ValueError("Resume changes training settings: " + ", ".join(differences))


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    args.csv = args.csv.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if args.csv.name != "train.csv" or not args.csv.is_file():
        raise ValueError("Pass the CivilComments train.csv only")
    if not 32 <= args.context_size <= 2048:
        raise ValueError("Context size must be between 32 and 2048")
    if args.train_batch_size_tokens <= 0 or args.train_batch_size_tokens % args.context_size:
        raise ValueError("Train batch tokens must be divisible by context size")
    if args.store_batch_size_prompts <= 0 or args.shuffle_buffer <= 0:
        raise ValueError("Batch size and shuffle buffer must be positive")
    if not 0 <= args.validation_fraction < 1 or (args.max_rows is not None and args.max_rows <= 0):
        raise ValueError("Invalid training split")
    if args.expansion_factor <= 0 or args.k <= 0 or args.prefetch_batches < 0 or args.checkpoints < 0:
        raise ValueError("Invalid SAE or runner setting")
    if args.llm_device == args.sae_device:
        raise ValueError("Choose two distinct GPUs for the two-GPU run")

    from transformers import AutoConfig

    model_config = AutoConfig.from_pretrained(args.model)
    d_in = model_config.hidden_size
    hook_name = f"model.layers.{model_config.num_hidden_layers // 2 - 1}"
    d_sae = d_in * args.expansion_factor
    widths = [int(value) for value in args.widths.split(",")]
    if len(widths) < 2 or widths[-1] != d_sae or widths[0] <= 0 or any(
        left >= right for left, right in zip(widths, widths[1:])
    ):
        raise ValueError("Widths must increase and finish at expansion_factor * d_in")
    row_kwargs = dict(
        csv_path=str(args.csv), model_name=args.model,
        prompt_version=args.prompt_version, context_size=args.context_size,
        seed=args.seed, shuffle_buffer=args.shuffle_buffer,
        max_rows=args.max_rows, validation_fraction=args.validation_fraction,
    )
    source_tokens = None
    if args.training_tokens == "all":
        source_tokens = _source_token_count(args, hook_name, row_kwargs)
        # SAE Lens consumes 20 batches for activation norm estimation.
        training_tokens = (
            (source_tokens + 20 * args.train_batch_size_tokens + args.train_batch_size_tokens - 1)
            // args.train_batch_size_tokens * args.train_batch_size_tokens
        )
    else:
        training_tokens = int(args.training_tokens)
        if training_tokens <= 0:
            raise ValueError("Training tokens must be positive")
    manifest = {
        "architecture": "matryoshka_batchtopk",
        "sae_initialization": "random weights; trained from scratch",
        "source_csv": str(args.csv), "source_split": "train.csv only",
        "model_name": args.model, "hook_name": hook_name,
        "prompt_version": args.prompt_version, "prompt": PROMPTS[args.prompt_version],
        "context_size": args.context_size,
        "packed_source_tokens": source_tokens,
        "training_tokens": training_tokens,
        "validation_fraction": args.validation_fraction,
        "max_rows": args.max_rows, "seed": args.seed,
        "shuffle_buffer": args.shuffle_buffer,
        "expansion_factor": args.expansion_factor,
        "matryoshka_widths": widths, "k": args.k,
        "auxiliary_loss": "matryoshka_per_level",
        "aux_loss_coefficient": 1.0,
        "llm_device": args.llm_device, "sae_device": args.sae_device,
        "prefetch_batches": args.prefetch_batches,
        "store_batch_size_prompts": args.store_batch_size_prompts,
        "train_batch_size_tokens": args.train_batch_size_tokens,
        "act_store_device": args.act_store_device,
    }
    manifest_path = args.output / "civilcomments_manifest.json"
    if args.resume_from_checkpoint:
        if not manifest_path.is_file():
            raise ValueError("Resume requires the original training manifest")
        validate_resume_settings(
            json.loads(manifest_path.read_text()), manifest,
            json.loads((args.resume_from_checkpoint / "runner_cfg.json").read_text()),
        )
    elif args.output.exists() and any(args.output.iterdir()):
        raise ValueError(f"Output is not empty: {args.output}")

    from datasets import Features, IterableDataset, Sequence, Value
    from sae_lens import (
        LanguageModelSAERunnerConfig, LanguageModelSAETrainingRunner,
        LoggingConfig, MatryoshkaBatchTopKTrainingSAEConfig,
    )

    dataset = IterableDataset.from_generator(
        packed_rows, gen_kwargs=row_kwargs,
        features=Features({"tokens": Sequence(Value("int64"))}),
    )
    steps = max(1, training_tokens // args.train_batch_size_tokens)
    runner_config = LanguageModelSAERunnerConfig(
        model_name=args.model, model_class_name="AutoModelForCausalLM",
        hook_name=hook_name, dataset_path=str(args.csv), streaming=True,
        is_dataset_tokenized=True,
        sae=MatryoshkaBatchTopKTrainingSAEConfig(
            d_in=d_in, d_sae=d_sae, k=args.k,
            matryoshka_widths=widths,
            use_matryoshka_aux_loss=True,
            aux_loss_coefficient=1.0,
            apply_b_dec_to_input=True,
            normalize_activations="expected_average_only_in",
        ),
        from_pretrained_path=None,
        lr=3e-4, lr_warm_up_steps=min(100, steps // 20),
        train_batch_size_tokens=args.train_batch_size_tokens,
        context_size=args.context_size, n_sequences_in_buffer=32,
        activations_mixing_fraction=0.0, training_tokens=training_tokens,
        store_batch_size_prompts=args.store_batch_size_prompts,
        sequence_separator_token=None, prepend_bos=False,
        n_batches_for_norm_estimate=20, n_eval_batches=4,
        logger=LoggingConfig(log_to_wandb=False, wandb_log_frequency=20),
        device=args.sae_device, llm_device=args.llm_device,
        act_store_device=args.act_store_device, prefetch_llm_batches=args.prefetch_batches,
        dtype="float32",
        model_from_pretrained_kwargs={"dtype": "bfloat16", "low_cpu_mem_usage": True},
        autocast_lm=False, seed=args.seed, n_checkpoints=args.checkpoints,
        save_final_checkpoint=False,
        checkpoint_path=str(args.output / "checkpoints"),
        output_path=str(args.output),
        resume_from_checkpoint=(str(args.resume_from_checkpoint.resolve())
                                if args.resume_from_checkpoint else None),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "settings": manifest}, indent=2), flush=True)
    runner = LanguageModelSAETrainingRunner(runner_config, override_dataset=dataset)
    if args.resume_from_checkpoint:
        # SAE Lens 6.56.5 starts prefetching before restoring the dataset in
        # run(), which races the generator during fast-forward. Restore it
        # before the producer exists. The runner's later restore is a no-op
        # because ActivationsStore only advances if its counter is behind.
        runner.activations_store.load_from_checkpoint(args.resume_from_checkpoint)
    runner.run()
    print(f"Saved Matryoshka SAE: {args.output}", flush=True)


if __name__ == "__main__":
    main()
