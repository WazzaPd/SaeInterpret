# Qwen3 CivilComments SAE

The completed Matryoshka follow-up and current demo selection are documented in
[MATRYOSHKA_ANALYSIS.md](MATRYOSHKA_ANALYSIS.md). On the compute host, the website
offers the Matryoshka sizes 2,048 / 4,096 / 8,192 / 16,384, defaulting to 4,096,
with its own feature map and 23 selected examples. The default downloader installs
these weights from the [Matryoshka release](https://github.com/WazzaPd/SaeInterpret/releases/tag/demo-matryoshka-v1).
Use `download_demo_sae --profile standard` and `web_app --profile standard` for the
previous model. Saved example selection used the earlier scoring method; the live
demo recomputes effects with the corrected Boolean-token score.

This section is separate from the GPT-2 experiment. It trains **new SAE weights
from scratch** on Qwen3 activations. The Qwen prompts, feature map, interventions,
and website are specific to this model. The GPT-2 SAE cannot be used here.

## Model choice

The public, balanced 64-comment baseline uses the original CivilComments
toxicity score threshold of 0.5. We predeclared a 90% valid-JSON and 75%
balanced-accuracy numeric gate, then inspected the reasons manually:

| Model and prompt | Valid JSON | Balanced accuracy | Toxic recall | Non-toxic recall |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-1.7B, v1 | 64/64 | 64.1% | 87.5% | 40.6% |
| Qwen3-1.7B, v2, seed 42 | 64/64 | 76.6% | 68.8% | 84.4% |
| Qwen3-1.7B, v2, seed 43 | 63/64 | 71.9% | 68.8% | 75.0% |
| Qwen3-4B-Instruct-2507, v1 | 63/64 | 73.4% | 50.0% | 96.9% |
| Qwen3-4B-Instruct-2507, v2, seed 42 | 63/64 | 75.0% | 56.3% | 93.8% |
| Qwen3-4B-Instruct-2507, v2, seed 43 | 64/64 | 79.7% | 71.9% | 87.5% |

The v2 prompt clarifies that direct insults count and criticism alone does
not. The selected model is **Qwen3-1.7B** for lower training cost. It missed
the numeric gate on the second sample, and some explanations contradict the
prompt's criteria. Treat its toxicity answers and feature interpretations as
exploratory rather than a validated toxicity classifier. The 4B run was
stopped after about 1% of its planned tokens and before its first checkpoint.
All prompt changes used the public sample only.
`test_private_expanded.csv` remains untouched for the final check.

## Training

The Qwen3-1.7B SAE hook is `model.layers.13`, the output of middle layer 13 and
input to layer 14. The source is **all** of `civil_comments_data/train.csv`, streamed
with labels excluded. Each comment is formatted as the toxicity question, so
training and later interventions see matching chat inputs. The SAE has 16,384
latents (8 times the 2,048-dimensional residual stream). It uses SAE Lens's
native Hugging Face integration.

The launcher caches Hugging Face model weights in
`/data/add_disk0/josewu/.cache/sae-qwen17-hf`. Keep this cache available for
later analysis or redownload the model if it is cleared. The SAE and its two recovery checkpoints stay in this GitHub
project's `results/qwen3_civilcomments` folder. The redundant final optimizer
checkpoint is disabled, while final inference weights are saved separately.
From the GitHub project folder:

```bash
export HF_HOME=/data/add_disk0/josewu/.cache/sae-qwen17-hf
export QWEN_RESULTS=$PWD/results/qwen3_civilcomments
python -m qwen3_civilcomments.train \
  --csv civil_comments_data/train.csv --output "$QWEN_RESULTS/sae" \
  --model Qwen/Qwen3-1.7B --prompt-version v2 \
  --training-tokens all --l1-coefficient 10 --device auto
```

`--training-tokens all` counts packed chat tokens first, then includes extra
tokens so that SAE Lens's norm-estimation batches do not consume part of the
training epoch. The full run can be resumed from saved checkpoints with the
same arguments plus `--resume-from-checkpoint PATH`.

A 256k-token parameter check on the same eight public comments gave:

| L1 coefficient | Active features per comment token | Normalized reconstruction MSE |
| ---: | ---: | ---: |
| 5 | 426 | 0.390 |
| 10 | 238 | 0.465 |
| 20 | 113 | 0.591 |

These pilot numbers came from the 4B model. The completed 1.7B run and its
separate reconstruction and sparsity measurements are reported in
[ANALYSIS.md](ANALYSIS.md).

## After the full SAE run

The completed Qwen3-1.7B public-data results are summarized in
[ANALYSIS.md](ANALYSIS.md).

Run these in order. Each uses only training or public-test comments until the
feature selection and alpha settings are frozen:

```bash
python -m qwen3_civilcomments.eval \
  --sae "$QWEN_RESULTS/sae" \
  --csv civil_comments_data/test_public_expanded.csv \
  --output "$QWEN_RESULTS/reconstruction-public.json"

python -m qwen3_civilcomments.all_labels \
  --sae "$QWEN_RESULTS/sae" \
  --discovery-csv civil_comments_data/train.csv \
  --validation-csv civil_comments_data/test_public_expanded.csv \
  --output "$QWEN_RESULTS/debiaslens-all-labels.json"

python -m qwen3_civilcomments.interventions \
  --sae "$QWEN_RESULTS/sae" \
  --manifest "$QWEN_RESULTS/debiaslens-all-labels.json" \
  --csv civil_comments_data/test_public_expanded.csv \
  --output "$QWEN_RESULTS/interventions-public.json"
```

The feature map applies the DeBiasLens present-versus-absent activation rule
separately to all 31 available toxicity and identity-mention annotations.
Feature discovery uses only the comment token activations. Intervention scores
the log odds of JSON `true` versus `false` after the answer prefix, comparing
feature-off to the same-alpha full SAE reconstruction. One trained SAE supports
all alpha values: `alpha * reconstruction + (1 - alpha) * original`.

The local demo lists all 31 dataset annotations and the top-ranked candidate
per annotation under a lower SAE firing threshold. The tracked mapping is
[`feature_map.json`](feature_map.json). At the 10% firing rule, 27 annotations
had a candidate; 22 top candidates passed the same rule on public data.
`severe_toxicity` uses a separate, 50% firing rule and a dataset score cutoff
of 0.3, giving 28 selectable annotations and 23 public passes overall. Its
public check has only 25 positive examples. Three annotations still lack enough
positive examples. The full candidate lists and threshold comparisons are in
the ignored analysis outputs; the demo follows DeBiasLens's top-one selection.
These are exploratory associations, not proven causal features. See
[ANALYSIS.md](ANALYSIS.md#lower-threshold-follow-up) for the measurements.

The demo's comment picker contains only screened comments whose dataset
toxicity score is at least 0.5 and whose generated Qwen answers changed from
toxic under both the original model and SAE control to non-toxic after a
mapped feature was turned off. Selecting a comment preselects the verified
feature and strength. The search is bounded; this is a set of examples, not an
exhaustive list of all effective interventions. You can still change the
selection, but the flip is only verified for the saved setting.

The saved examples and search totals are reported in
[ANALYSIS.md](ANALYSIS.md#verified-generated-answer-examples). To repeat one
bounded screen and merge its output, first build the comment index by starting
the demo once, then run:

```bash
python -m qwen3_civilcomments.find_flips \
  --sae "$QWEN_RESULTS/sae" \
  --manifest qwen3_civilcomments/feature_map.json \
  --index "$QWEN_RESULTS/web-comments.sqlite" \
  --split public --sample 512 --seed 42 \
  --output "$QWEN_RESULTS/verified-public-flips.json"

python -m qwen3_civilcomments.merge_flips \
  --input "$QWEN_RESULTS/verified-public-flips.json" \
  --output qwen3_civilcomments/verified_flips.json
```

The tracked example file merges six screens; their splits, seeds, sample
sizes, and score-screen settings are recorded in that file. Each saved example
is checked by generating full original, SAE-control, and feature-off answers.

Shading means zeroing that candidate shifted
the model's immediate toxicity score by at least 0.05 log odds; it does not
promise a changed final answer. Compare the original answer, SAE reconstruction
with no features removed, selected candidates removed, and optionally all SAE
features removed. The selected and all-off cards show the score shift from the
same-strength SAE control; a negative value favors the non-toxic answer.
The model loads when a comment is selected for score checks.

To regenerate the lower-threshold demo map after the analyses above:

```bash
python -m qwen3_civilcomments.all_labels \
  --sae "$QWEN_RESULTS/sae" \
  --discovery-csv civil_comments_data/train.csv \
  --validation-csv civil_comments_data/test_public_expanded.csv \
  --output "$QWEN_RESULTS/debiaslens-lower-threshold.json" \
  --tau 0.5 --tau 0.1 --device cuda:1

python -m qwen3_civilcomments.all_labels \
  --sae "$QWEN_RESULTS/sae" \
  --discovery-csv civil_comments_data/train.csv \
  --validation-csv civil_comments_data/test_public_expanded.csv \
  --output "$QWEN_RESULTS/debiaslens-severe-score-0.3.json" \
  --label-threshold 0.3 --tau 0.5 --tau 0.1 \
  --labels severe_toxicity --device cuda:1

python -m qwen3_civilcomments.feature_map \
  --primary "$QWEN_RESULTS/debiaslens-lower-threshold-tau-0.1.json" \
  --override severe_toxicity "$QWEN_RESULTS/debiaslens-severe-score-0.3-tau-0.5.json" \
  --output qwen3_civilcomments/feature_map.json
```

```bash
python -m qwen3_civilcomments.web_app \
  --sae "$QWEN_RESULTS/sae" \
  --manifest qwen3_civilcomments/feature_map.json
```

Prompt v2 remains the demo default. The shorter v3 prompt can be checked with
`baseline --prompt-version v3` and `interventions --prompt-version v3`; the
comparative public results are in [ANALYSIS.md](ANALYSIS.md#prompt-and-intervention-follow-up).

## Matryoshka follow-up

`train_matryoshka.py` trains a separate Matryoshka BatchTopK SAE on the same
Qwen3-1.7B layer, v2 prompt, and unlabeled training comments. Its nested
dictionary widths are 2,048, 4,096, 8,192, and 16,384, with a target of 32
active latents per token. This uses a different sparsity mechanism from the
original ReLU/L1 SAE, so compare reconstruction and feature quality with that
change in mind. The per-level dead-latent auxiliary loss is enabled with
coefficient 1.0; it encourages inactive latents in each width group to
reconstruct that group's residual error.

The two-GPU launcher places Qwen on GPU 0 and the SAE on GPU 1. SAE Lens
prefetches activations, overlapping the two jobs. It does not use distributed
data parallel training. From the repository root, using the same Python
environment as the original run:

```bash
export HF_HOME=/data/add_disk0/josewu/.cache/sae-qwen17-hf
python -m qwen3_civilcomments.train_matryoshka \
  --csv civil_comments_data/train.csv \
  --output results/qwen3_civilcomments/matryoshka/sae \
  --count-manifest results/qwen3_civilcomments/sae/civilcomments_manifest.json \
  --training-tokens all --llm-device cuda:0 --sae-device cuda:1
```

The count manifest verifies that the dataset, model, prompt, hook, and packing
settings match the previous 447,575,552-token run; it avoids counting the
entire dataset again. Results and recovery checkpoints are ignored by Git.
The final inference SAE is saved by SAE Lens as JumpReLU weights. Its smaller
prefixes must be evaluated by zeroing latents above the selected width before
decoding; the existing demo still uses the original SAE.
