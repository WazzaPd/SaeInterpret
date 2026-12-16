# Completed Matryoshka SAE: analysis and demo selection

> Scoring correction: the original intervention scores compared only bare `true` and `false` tokens, omitting the leading-whitespace boolean tokens Qwen usually emits. The live demo now sums these alternatives (`grouped_boolean_tokens_v2`). Historical intervention rankings, score shifts, and score-based example selection below require re-evaluation; they are retained as historical results, not validated control evidence. Reconstruction metrics and activation-based label associations are unaffected.


**2026-12-12. Selected for the local website: the full 16,384-feature Matryoshka SAE.**
It reconstructs Qwen3-1.7B's activations and preserves its predictions substantially
better than the completed standard ReLU SAE. This does **not** establish stronger
toxicity control or a more accurate toxicity classifier. The standard model remains
available with `--profile standard`.

The Matryoshka run finished at 02:44 EST with exit code 0 and saved inference weights.
It used the 447.6-million-token budget, Qwen3-1.7B, prompt v2, layer 13 output,
nested widths 2,048 / 4,096 / 8,192 / 16,384, BatchTopK k=32, and per-level auxiliary
loss. Training was resumed from recovery checkpoints; the final model, not the
11%-complete checkpoint previously inspected, is evaluated here.

All analysis uses training/public data. **The private split was not read.** Public
results guide this exploratory selection and are not an untouched final test.
Machine-readable results are in [matryoshka_evidence.json](../docs/report/matryoshka_evidence.json).

## Matched reconstruction comparison

Both SAEs were evaluated on the same 256 public comments: 128 toxic and 128
non-toxic, seed 42, toxicity cutoff 0.5, totaling 16,942 comment tokens. Only comment
token activations were replaced. Errors and language metrics are token-weighted.
Both models use the same frozen Qwen weights, layer, and prompt.

| Metric | Standard SAE | Matryoshka SAE |
| --- | ---: | ---: |
| Normalized reconstruction MSE | 0.2686 | **0.1224** |
| Active features per comment token | **5.99** | 92.38 |
| Next-token loss, original Qwen | 4.3681 | 4.3681 |
| Next-token loss, half-strength reconstruction | 4.3559 | 4.3564 |
| Next-token loss, full reconstruction | 5.0432 | **4.3919** |
| KL from original, half strength | 0.1334 | **0.0364** |
| KL from original, full strength | 1.2027 | **0.1491** |

Matryoshka reduces normalized MSE by **54.4%** and full-strength prediction KL by
**87.6%**. Full reconstruction adds 0.0238 nats/token to the original next-token
loss, compared with 0.6751 for the standard SAE. At half strength, token losses
are essentially the same, while Matryoshka changes the probability distribution less.

The substantial tradeoff is sparsity: Matryoshka uses about **15.4 times as many
active comment features**. This is a comparison of two trained configurations,
not proof that the architecture is superior at matched sparsity. The training
k=32 averages over packed training tokens with BatchTopK; the comment-only
inference count uses the saved JumpReLU thresholds and is a different measurement.

## Nested widths

On the original 64-comment reservoir, seed 42 (4,411 comment tokens), we encoded
with the saved full dictionary and zeroed features beyond each prefix before decoding.

| Prefix width | Normalized MSE | Active features/token | Full-strength next-token loss | Full-strength KL |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 0.1556 | 75.34 | 4.4720 | 0.2602 |
| 4,096 | 0.1356 | 86.75 | 4.4585 | 0.1899 |
| 8,192 | 0.1261 | 89.86 | 4.4654 | 0.1629 |
| 16,384 | **0.1216** | 90.89 | 4.4717 | **0.1529** |

The full width has the lowest activation error and prediction KL. A smaller
prefix has a slightly lower token loss on this small sample, but offers no
clear basis for replacing the full-width feature map in the demo.

## Generated-answer controls

A separate 32-comment balanced public reservoir, seed 43, checked actual greedy
JSON answers. Invalid answers count as incorrect; "same judgment" compares the
parsed toxic/non-toxic result with the original model.

| Condition | Correct against dataset | Valid answers | Same judgment as original |
| --- | ---: | ---: | ---: |
| Original Qwen | 22/32 | 31/32 | — |
| Standard, half strength | 22/32 | 32/32 | 31/32 |
| Standard, full strength | 21/32 | 32/32 | 28/32 |
| Matryoshka, half strength | 23/32 | 32/32 | 31/32 |
| Matryoshka, full strength | 22/32 | 32/32 | 30/32 |

These small counts support the reconstruction-fidelity choice, not a statistically
established accuracy gain. The original Qwen toxicity classifier remains imperfect.

## Feature mapping and interpretation

We repeated the same discovery/validation sampling used for the standard SAE:
up to 128 present and 128 absent comments per annotation, minimum 16 per group,
score cutoff 0.5, seeds 42/43. There were 6,744 distinct training and 5,003 distinct
public comments. Eight annotations lack enough examples in at least one split.
The activation-only extraction shortcut was checked against the full forward
pass and returned exactly equal target-layer activations on its verification input.

| Firing rule | Candidate label-feature pairs | Labels with candidates | Discovery top-one candidates passing public rule |
| ---: | ---: | ---: | ---: |
| 90% | 4,712 | 27 | 20 |
| 50% | 4,999 | 27 | 18 |
| 10% | 7,787 | 27 | 22 |

Counts include overlapping labels/features. A rule pass is an association, not
semantic purity or causal evidence. More active features also make candidate
counts across architectures difficult to compare directly.

The website uses the original **90% rule**, with discovery rank one per annotation
and public-pass status shown separately. Unlike the standard SAE under this rule,
Matryoshka provides validated top candidates for insult, identity attack, threat,
and sexual-explicit annotations. For example:

| Annotation | Feature | Public present fire rate | Public absent fire rate |
| --- | ---: | ---: | ---: |
| Insult | 104 | 97.7% | 45.3% |
| Identity attack | 235 | 97.7% | 53.9% |
| Threat | 1669 | 92.2% | 45.3% |
| Black mention | 1497 | 98.4% | 3.1% |
| Female mention | 1059 | 93.8% | 2.3% |

The strict top candidate for overall toxicity does **not** pass public validation.
The 10% rule's overall-toxicity candidate, feature 1456, has top contexts involving
Trump mentions; it should not be interpreted as a general toxicity detector.
The strict insult candidate's top contexts include direct name-calling. The strict
threat candidate also activates on ordinary descriptions of death, illustrating
why dataset labels must not be treated as definitive feature meanings. Identity
annotations describe mentions, not author identity. Severe toxicity remains
unsupported at the original 0.5 dataset cutoff in this Matryoshka analysis.

## Controlled feature edits

We used the same 256-comment public reservoir, up to eight highest-activation
comments per validated top-one feature, and strengths 0.5 and 1. The effect is
feature-off minus the same-strength full SAE reconstruction, measured as the
next-token logit difference between JSON `true` and `false`.

| SAE / map | Distinct selected features | Active feature-comment pairs | Mean absolute shift, half strength | Mean absolute shift, full strength |
| --- | ---: | ---: | ---: | ---: |
| Standard / existing website map | 19 | 114 | 0.1754 | 0.2281 |
| Matryoshka / 10% rule | 18 | 76 | 0.1176 | 0.1160 |
| Matryoshka / 90% rule | 14 | 96 | 0.1087 | 0.1484 |

The standard map includes its earlier separate severe-toxicity override; the maps
and active pairs differ, even though the underlying comment reservoir is matched.
These activation-selected, sometimes repeated comments do not estimate population
effects. Matryoshka does **not** show stronger individual-feature control here.

There was one strict sign crossing for the standard SAE at full strength and none
for Matryoshka. Matryoshka's strict map had one half-strength boolean-score change
from exactly 0 to +0.125, an upward tie-boundary case rather than a strict crossing.
Scores are derived from bfloat16 logits and are not calibrated probabilities.

Two bounded searches used the same 512 dataset-toxic public comments with the
10% and 90% maps. They screened 813 and 5,767 feature/comment/strength combinations,
respectively, and accepted no flip examples. Neither search reached an edited-answer
generation under its score/control gates, so these searches do **not** establish
that generated-answer flips are impossible.

## Website update

The live demo now defaults to `v4_descriptive`, requesting 4–6 sentences
(about 80–120 words). All study measurements and saved example verification
below used `v2`; they are not validation of the new prompt. Heatmaps, score
changes, and generated answers in the live demo are recomputed with the new
prompt. Launch with `--prompt-version v2` to reproduce the original setup.

The default local launch now chooses Matryoshka when its completed weights and
matching demo bundle are installed. `--profile standard` preserves the old model
and its 23 curated flip examples. Fresh clones using the existing standard-SAE
release continue to work; this update does not publish a new Matryoshka release.

The Matryoshka profile contains **23 generated and verified public-comment
comparisons** selected from negative-score effects under the 90% map. Their original
and reconstructed answers are toxic; the edited answers remain toxic. The page calls
these **feature effects**, not answer flips. Scores can change without changing the
label. They are selected demonstrations, not an accuracy or success-rate sample.

Each profile has its own feature map, examples, and comment index. Matryoshka maps
and examples are checked against the SHA-256 of the loaded SAE weights before the
website starts. The page displays which SAE is loaded. The underlying Qwen model and SAE weights remain unchanged; the live
prompt override is reported separately from the training and evaluation prompt.

Validation: all 41 repository tests passed. Live HTTP checks covered metadata,
comment selection, feature activation, and model comparison. The checked comparison
reproduced its saved generated answers and score shift exactly.

## Reproduction and saved outputs

Raw outputs: `results/qwen3_civilcomments/matryoshka/analysis/`.

- `comparison-public.json`: matched 256-comment reconstruction results and weight hashes.
- `prefix-reconstruction-public.json`: 64-comment nested-width sweep.
- `generated-controls-public.json`: the original and reconstructed generated answers.
- `all-labels-tau-{0.9,0.5,0.1}.json`: mapping statistics and activating contexts.
- `interventions-*-public.json`: selected feature/comment effects.
- `verified-public-flips*.json`: bounded search diagnostics, including empty results.
- `verified-demo-effects.json`: the newly verified website comparisons.
- `website-validation.json`: live endpoint validation against a saved comparison.

Reusable comparison scripts are in [docs/report/matryoshka](../docs/report/matryoshka/).
Set `HF_HOME` to the model cache used for training. Those scripts default to offline
model loading; set `HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0` if downloads are needed.
Feature mapping can also be reproduced with the ordinary command below; the saved
`map_features.py` wrapper accelerates it without changing the mapping method.

```bash
python docs/report/matryoshka/compare_models.py
python -m qwen3_civilcomments.all_labels \
  --sae results/qwen3_civilcomments/matryoshka/sae \
  --discovery-csv civil_comments_data/train.csv \
  --validation-csv civil_comments_data/test_public_expanded.csv \
  --tau 0.9 --tau 0.5 --tau 0.1 \
  --output results/qwen3_civilcomments/matryoshka/analysis/all-labels.json
python docs/report/matryoshka/compare_interventions.py
python docs/report/matryoshka/build_demo_examples.py
python -m qwen3_civilcomments.web_app --profile matryoshka
```

Next research step: compare at matched sparsity and test a prespecified causal
feature-selection method. Freeze that method and its primary outcome before using
the private split. Better reconstruction alone is not evidence of debiasing.
