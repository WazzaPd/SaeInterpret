# Qwen3-1.7B CivilComments SAE: public-data analysis

This page records the standard SAE results. See the [completed Matryoshka comparison](MATRYOSHKA_ANALYSIS.md) for the 2026-12-12 follow-up and current local website selection.

Run completed on 2026-12-10. The SAE was trained on all packed tokens from
`train.csv`, without labels, at `model.layers.13`. Its final inference weights
are in `results/qwen3_civilcomments/sae/sae_weights.safetensors`. The analyses
below use training comments for feature discovery and public-test comments for
reconstruction, feature validation, and exploratory interventions. The private
test split was not used.

## SAE quality

`qwen3_civilcomments.eval` evaluated 32 toxic and 32 non-toxic public comments
(4,411 comment tokens). The SAE's normalized reconstruction MSE was **0.269**;
it activated **5.83 features per comment token** on average. Token loss and
KL divergence below are measured on the same 64 comments, with reconstruction
blended into the residual stream only at comment-token positions.

| Reconstruction strength (`alpha`) | Next-token loss | KL from original, per token |
| ---: | ---: | ---: |
| 0 (original model) | 4.452 | 0 |
| 0.25 | 4.420 | 0.025 |
| 0.5 | 4.413 | 0.129 |
| 0.75 | 4.565 | 0.472 |
| 1.0 (full reconstruction) | 5.094 | 1.228 |

Full reconstruction substantially changes model predictions. The half-strength
blend has a lower measured next-token loss on this small sample, although its
nonzero KL shows that it also changes predictions. Intervention effects should
therefore be compared with a full-SAE control at the **same** strength, as the
intervention script does.

## Feature mapping

`qwen3_civilcomments.all_labels` sampled up to 128 present and 128 absent
examples per annotation from each split, with a score threshold of 0.5. It
scanned 6,744 distinct training comments and 5,003 distinct public-test
comments. Twenty candidate label-feature mappings were found under the
DeBiasLens-style 90% present-fire rule; 15 passed the same rule on public data,
covering 11 identity-mention labels and 11 distinct SAE features. Eight of the
31 annotations lacked enough positive examples in one of the splits for this
analysis.

The strict rule found **no candidate feature for any toxicity annotation**,
including overall toxicity, insult, threat, and identity attack. This is a
result of this selection rule and sample size; it does not establish that the
SAE contains no toxicity-related information.

Several validated features respond strongly to identity mentions. For example,
feature 7125 fired on 100% of sampled `black`-present validation comments and
2.3% of absent comments; feature 13761 fired on 100% of `transgender`-present
comments and 3.1% of absent comments. Features 10078 and 11654 each map to two
related labels, so a mapping is not necessarily unique to one identity group.
These are associations with mentions in comment text, not evidence about the
author's identity or a causal role in toxicity judgments.

## Exploratory feature interventions

`qwen3_civilcomments.interventions` compares the `true` versus `false` next-token
log odds after a JSON answer prefix. It turns a selected feature off only at
comment-token positions, then subtracts the same-strength full-SAE control.

The documented 64-comment run selected the first validation-passing feature
per label. Only 11 feature-comment pairs were active. At `alpha=0.5`, none of
the 11 edits flipped the control's preferred answer. At `alpha=1`, one edit
changed a control log-odds score of +0.125 to exactly 0; this is a boundary
case, and full reconstruction has the larger model-quality cost noted above.

Because the initial sample had few active pairs, an additional exploratory
check used 512 balanced public comments, all validation-passing features, and
up to eight highest-activation comments per feature:

| Strength | Features | Tested feature-comment pairs | Mean absolute log-odds change | Decision flips |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | 11 | 83 | 0.107 | 0 |
| 1.0 | 11 | 83 | 0.134 | 0 |

The largest absolute change was 0.375 at half strength and 0.75 at full
strength. These high-activation examples are deliberately selected and can
reuse the same comment across features; the 83 pairs are not independent or a
population effect estimate. The public split helped validate the features and
was also used for interventions, making these results exploratory.

## Strict-rule conclusion

This SAE yields selective features for some identity mentions, but the current
strict mapping did not identify a toxicity-specific feature. Turning off the
validated identity features produced small changes in the measured toxicity
log odds and no answer flips in the larger public check. The selected Qwen3-1.7B
prompt itself missed its predeclared balanced-accuracy gate on a second public
sample, so this experiment does not establish a reliable toxicity classifier or
a useful debiasing intervention.

Keep `test_private_expanded.csv` sealed until a feature-selection method,
intervention strength, and primary outcome are fixed. A useful next experiment
would compare this strict fire-rate rule with a less selective or causal feature
ranking on training/public data, and test whether any candidate changes
stereotype-related behavior while preserving language quality.

## Lower-threshold follow-up

The 90% rule above was strict for this SAE, so we repeated discovery and public
checks on the same sampled comments at 50% and 10% SAE firing thresholds. This
changes only the feature-selection rule; the annotation score cutoff remained
0.5. The full outputs are
`results/qwen3_civilcomments/debiaslens-lower-threshold-tau-{0.5,0.1}.json`.

| SAE firing threshold | Candidate label-feature pairs | Labels with candidates | Top-ranked candidates passing public rule |
| ---: | ---: | ---: | ---: |
| 90% | 20 | 15 | 11 |
| 50% | 692 | 27 | 20 |
| 10% | 10,293 | 27 | 22 |

At 10%, the top-ranked toxicity candidate is SAE feature 13901. It fired on
33.6% of sampled toxic and 3.1% of non-toxic training comments, and on 30.5%
versus 1.6% of the corresponding public comments. Its strongest contexts
include insults such as “dumb” and “stupid”; it is also the top-ranked `insult`
candidate. This supports an insult-related association, not a feature that
covers all kinds of toxicity. Selecting the threshold after examining public
results makes the public pass exploratory; the private split remains sealed.

`severe_toxicity` still had only 13 training and zero public positives at a
dataset score cutoff of 0.5. A separate exploratory probe lowered that cutoff
to 0.3, yielding 494 training and 25 public positives. At the 50% SAE firing
rule, the top-ranked candidate (feature 7953) passed the public rule, firing on
56% of its 25 positives versus 28.9% of sampled negatives. Lowering the score
cutoff broadens what counts as severe toxicity, and the small public positive
sample limits confidence. The demo labels this separate rule explicitly.

The demo now displays only the top-ranked candidate per annotation, following
the paper's selection step, with public-pass status shown separately. The
candidate count is not a count of proven causal features, and no claim about
successful toxicity reduction follows from these activation results.

## Prompt and intervention follow-up

The demo uses prompt v2, the same prompt used for SAE training and feature
discovery. We tested the shorter existing v1 and a shorter v3 on the same 128
balanced public comments, measuring the top 16 active examples for each of the
new toxicity (13901) and severe-toxicity (7953) candidates. At intervention
strength 0.5, the mean absolute change in the `true` versus `false` score
relative to the same-strength SAE control was:

| Prompt | Toxicity feature | Severe-toxicity feature | Score decision flips |
| --- | ---: | ---: | ---: |
| v1 | 0.070 | 0.199 | 0 of 32 |
| v2 | 0.223 | 0.699 | 1 of 32 |
| v3 | 0.066 | 0.238 | 0 of 32 |

At strength 1.0, v2 changed the scores by 0.504 and 1.563 on average and
flipped one score decision for each candidate. Most scored decisions were
confident enough that these shifts did not cross zero. These are selected,
high-activation examples, not a population effect estimate; a score flip is
also not necessarily a flip in the full generated JSON answer.

On the two earlier 64-comment public baseline samples (seeds 42 and 43), v2
reached balanced accuracies of 0.766 and 0.719. V3 reached 0.656 and 0.641;
v1 reached 0.641 on seed 42. The shorter prompts made the intervention weaker
and classification less accurate in these exploratory checks. We therefore
kept v2 in the demo and show its measured score shift beside the generated
answer, since the yes/no answer can remain unchanged despite a real score
change. This score is a next-token comparison after a JSON prefix, not a
calibrated toxicity probability.

## Verified generated-answer examples

The demo now limits its comment picker to 23 examples where the dataset
toxicity score is at least 0.5, the original Qwen answer and same-strength SAE
control both say `toxic: true`, and removing a mapped SAE feature changes the
full generated answer to `toxic: false`. The selected feature and strength are
preselected. The picker combines 14 training and nine public examples without
a split selector. Four require two features turned off together.

Six bounded searches examined 8,776 sampled dataset-toxic comments and screened 23,119
feature/comment/strength scores, and generated 24 candidate comparisons.
Those comparisons yielded 23 distinct verified examples, because one comment
appeared in two searches. The search used next-token scores to decide which
candidates to generate, with a looser score screen in the two latest runs.
These numbers are a search funnel, **not** a success rate across comments or
evidence that the intervention improves accuracy.
The saved answers and exact selections are in
[`verified_flips.json`](verified_flips.json). The private split remains sealed.

These are selected examples on the same data used for feature discovery or
public validation. Twenty-one require full SAE reconstruction, which has a larger
model-quality cost. The generated labels are model judgments, not independent
human ratings of the edited answers.

## Reproduction

The commands for the three documented analyses are in [README.md](README.md#after-the-full-sae-run).
The larger exploratory intervention used the same command with
`--per-class 256 --all-validated` and wrote
`results/qwen3_civilcomments/interventions-public-expanded.json`. The raw JSON
and CSV outputs are saved under the Git-ignored `results/qwen3_civilcomments/`
directory on the compute host; rerun the commands to regenerate them elsewhere.
