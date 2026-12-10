# Qwen3-1.7B CivilComments SAE: public-data analysis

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

## Conclusion and next decision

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

## Reproduction

The commands for the three documented analyses are in [README.md](README.md#after-the-full-sae-run).
The larger exploratory intervention used the same command with
`--per-class 256 --all-validated` and wrote
`results/qwen3_civilcomments/interventions-public-expanded.json`. The raw JSON
and CSV outputs are saved under the Git-ignored `results/qwen3_civilcomments/`
directory on the compute host; rerun the commands to regenerate them elsewhere.
