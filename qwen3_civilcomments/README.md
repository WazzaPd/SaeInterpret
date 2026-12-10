# Qwen3 CivilComments SAE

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

The local demo lists all 31 dataset annotations. Fifteen annotations have at
least one candidate under the paper's 90% activation rule; their 20 candidate
mappings are selectable by checkbox. The other rows show why no candidate is
available. Eleven annotation labels have at least one candidate that passed
the same rule on public data. The compact, tracked mapping is
[`feature_map.json`](feature_map.json), generated from the full analysis output.
The dataset's `target` column is a toxicity score, but no SAE feature met the
strict mapping rule for it or for the other toxicity annotations. Candidate
associations are not proven causal features.

Choose any training or public comment in the searchable browser, then select
one or more mapped candidates. Shading means zeroing that candidate shifted
the model's immediate toxicity score by at least 0.05 log odds; it does not
promise a changed final answer. Compare the original answer, SAE reconstruction
with no features removed, selected candidates removed, and optionally all SAE
features removed. The model loads when a comment is selected for score checks.

```bash
python -m qwen3_civilcomments.web_app \
  --sae "$QWEN_RESULTS/sae" \
  --manifest qwen3_civilcomments/feature_map.json
