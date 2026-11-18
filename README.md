# SAE feature intervention starter

This project separates **what behavior to study** from **how to inspect and edit SAE features**. The shared code loads a model and SAE, captures activations, ranks candidate features, applies inference-time edits, and records before/after scores. A behavior plug-in supplies examples and a numeric score. No research result is claimed by the demo data.

## Layout

| Path | Purpose |
| --- | --- |
| `sae_interpret/runner.py` | Model forward passes, feature capture, and continuation log probabilities |
| `sae_interpret/intervention.py` | SAE ablation, amplification, clamping, and reconstruction check |
| `sae_interpret/behavior.py` | Two-method plug-in interface |
| `sae_interpret/behaviors/contrastive.py` | Reusable two-continuation scoring plug-in |
| `sae_interpret/cli.py` | Check, diagnose, discover, and evaluate commands |
| `examples/` | Tiny illustrative experiment; not research data |
| `tests/` | Small model-free checks of edit and scoring behavior |

## Install and check

Use Python 3.10 or newer in your preferred environment:

```bash
python3 -m pip install -e '.[research]'
python3 -m sae_interpret --config examples/gpt2_number_agreement.json check
python3 -m unittest discover -s tests -v
```

The `check` command works even before the research dependencies are installed. `diagnose`, `discover`, and `evaluate` load the GPT-2 model and SAE weights on first use. On this computer CUDA is currently unavailable; a CPU pilot is possible but will be slow. Larger experiments should run on a machine with a suitable GPU.

The example uses the published `gpt2-small-res-jb` SAE at `blocks.8.hook_resid_pre`. Its model configuration enables TransformerLens **compatibility mode** so the model activations use the legacy processed-weight coordinates expected by that SAE. Other model–SAE pairs may need different settings. Always run `diagnose` before interpreting features; high reconstruction error or large next-token KL can indicate an incompatible pair.

## Example workflow

The six example rows only show the file format. Replace them with a properly split dataset before drawing conclusions.

```bash
python3 -m sae_interpret --config examples/gpt2_number_agreement.json diagnose \
  --split discovery --output results/diagnostic.json

python3 -m sae_interpret --config examples/gpt2_number_agreement.json discover \
  --split discovery --group-a singular --group-b plural \
  --top-k 50 --output results/candidates.json

python3 -m sae_interpret --config examples/gpt2_number_agreement.json evaluate \
  --split test --features 1234 --mode ablate --strength 1 \
  --output results/ablation.jsonl
```

`discover` ranks features by the difference in **mean activation** between the two discovery groups. This generates candidates, not causal evidence. `evaluate` records the baseline and edited score for each held-out example. Choose feature IDs and edit strength using a validation split before running the final test set. `diagnose` reports relative activation reconstruction error and next-token KL after full SAE reconstruction at the hook point.

## Plug in a new behavior

For any task expressible as a preference between two continuations, make a JSONL file with one object per line:

```json
{"id":"item_001","split":"discovery","group":"positive","prompt":"Context text","preferred":" target continuation","alternative":" comparison continuation"}
```

Set `behavior.data_path` in a copy of the example configuration. The `preferred` and `alternative` strings should include their intended leading spaces. The plug-in reports `preference_gap = log P(preferred | prompt) - log P(alternative | prompt)` plus each candidate's log probability. It scores full continuations, including multi-token ones. If candidate lengths differ, decide in advance whether to compare summed or per-token mean log probability (`length_normalize` in the config).

For another outcome, write a class with just two methods:

```python
from pathlib import Path
from sae_interpret.behavior import Example
from sae_interpret.intervention import EditSpec

class MyBehavior:
    def load_examples(self, path: Path) -> list[Example]:
        ...  # assign id, prompt, split, optional discovery group, and any fields

    def score(self, runner, example: Example, edit: EditSpec | None = None) -> dict[str, float]:
        ...  # use runner.continuation_logprob(...) or runner.logits(...)
```

Put the class in an importable module and set `behavior.class` to `your_module:MyBehavior`. The shared experiment code does not need to change. Split labels and discovery groups are arbitrary strings; the example's singular/plural labels are only illustrative.

## Intervention semantics

At the configured hook and **last prompt-token position**, the feature edit is

\[
h' = h + \operatorname{decode}(z') - \operatorname{decode}(z),\qquad z=\operatorname{encode}(h).
\]

This keeps the original activation's SAE reconstruction error. `ablate` scales selected feature activations toward zero; `amplify` scales them upward; `clamp` sets them to the requested value. The edit is applied separately when scoring each candidate continuation. Each output row records the model, SAE, hook, edit, baseline metrics, intervened metrics, and differences.

For the research framing and candidate questions, see [RESEARCH_PLAN.md](RESEARCH_PLAN.md). The prior social-bias plan is retained as one optional case study in [SOCIAL_BIAS_CASE_STUDY.md](SOCIAL_BIAS_CASE_STUDY.md).
