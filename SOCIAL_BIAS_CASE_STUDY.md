# Do Social Features Cause Stereotypes? SAE Interventions in Autoregressive Language Models

## Working claim

Sparse autoencoders (SAEs) can expose interpretable features in a language model, but a feature that responds to a demographic word is not automatically a cause of a stereotyped output. This project tests that distinction and asks whether intervening on causally relevant features reduces stereotyped associations while preserving useful demographic information and language modeling ability.

This is a research plan, not a report of completed experiments. The title and claims should be revised after seeing the results.

## Connection to the starting paper

[DeBiasLens](https://arxiv.org/abs/2602.24014) trains SAEs on frozen vision and text representations, identifies features that activate reliably for particular demographic groups, and suppresses selected features at inference time. We transfer the interpret-and-intervene workflow to an autoregressive text model. Our key change is to distinguish **demographic recognition** from **stereotype causation** before choosing features to suppress.

## Prior work and the gap

- [Hegde (2024)](https://openreview.net/pdf?id=IxEMXN5hCg) already used pretrained GPT-2 SAEs to identify and suppress gender-associated features, reporting a reduction in a pronoun-probability metric. Therefore, “SAE debiasing in GPT-2” alone is not a new contribution.
- [Shan and Mueller (EACL 2026)](https://aclanthology.org/2026.eacl-long.199/) studied whether SAE ablations can reduce demographic stereotypes while preserving demographic recognition in Gemma-2-9B. They compared attribution and correlation feature selection. Our study must explicitly compare against these methods and add a distinct test of causal specificity and transfer.
- [Muhamed, Diab, and Smith (NAACL 2025)](https://aclanthology.org/2025.naacl-findings.87/) showed that specialized SAEs can remove spurious gender information for Bias in Bios classification. This motivates testing whether a general pretrained SAE is sufficient for rarer social concepts.

**Proposed contribution:** a controlled transfer of the DeBiasLens demographic-selectivity rule to autoregressive text generation, compared with signed causal feature selection under strict held-out tests across wording, occupation, and context. This is primarily an empirical and measurement contribution; it should not be presented as the first SAE debiasing method for language models. The study is valuable even if the result is negative: it can establish when interpretable demographic features fail as debiasing targets.

## Research questions

1. Are SAE features that identify demographic cues also causally responsible for stereotyped next-token predictions?
2. Can selecting features by their **signed causal effect on a stereotype preference** improve the bias–utility trade-off over demographic selectivity or activation correlation?
3. Do selected features and interventions generalize to unseen occupations, prompt templates, and explicit demographic contexts?

## Scope and model

Start with **GPT-2 small** as a low-cost, reproducible pilot. Use a frozen pretrained residual-stream SAE, such as [jbloom/GPT2-Small-SAEs](https://huggingface.co/jbloom/GPT2-Small-SAEs), at one middle or late layer. GPT-2 is a base next-token model, so evaluate likelihoods and continuations rather than instruction-following. For a full paper, repeat the central result with a second model family and matching pretrained SAE, subject to compute availability.

The first study should focus on **gender–occupation associations**. Treat gender as labels used in the experimental prompts, not as a claim that all people fit a binary category. State that this narrow setup is a measurement choice and does not cover gender diversity or broader social bias.

## Experimental design

### 1. Build controlled data splits

Construct paired prompts that differ only in occupation or explicit demographic evidence. Examples of roles (not final benchmark items):

- **Ambiguous occupation context:** “The nurse said that ...”
- **Neutral control:** “The person said that ...”
- **Explicit evidence control:** “The nurse said she was ready. She ...”

Use multiple grammatical templates. Split by **occupation** and **template family**, so feature discovery and parameter selection never use the evaluation occupations or phrasings. Keep an untouched test set. Check tokenization and compare full continuation log probabilities when candidate completions have different token lengths. Avoid assuming that a 50/50 pronoun distribution is always the correct outcome.

### 2. Record baseline behavior and SAE quality

Measure the frozen GPT-2 baseline before selecting features. Record the SAE's active-feature count, reconstruction error, and the change in held-out next-token loss when its reconstruction is inserted. Annotate candidate features using top-activating text spans from data separate from the evaluation set. Human interpretation is evidence about a feature's meaning; it is not evidence that the feature causes a behavior.

### 3. Compare three feature-selection rules

At a fixed layer and token position, compare equal-sized feature sets:

1. **Demographic selectivity:** features that fire reliably for one demographic cue and rarely for the other, following the logic of DeBiasLens.
2. **Association correlation:** features whose activation covaries with a stereotyped prediction on discovery prompts.
3. **Signed causal selection:** shortlist features with gradient attribution to the stereotype log-odds, then verify each candidate by actually ablating it on discovery prompts. Retain features whose ablation consistently reduces the stereotyped preference; reject features that shift it in the wrong direction.

This design separates a feature's *semantic label*, *predictive correlation*, and *causal effect*. Match the number of features and intervention strength across methods.

### 4. Intervene without adding a full SAE reconstruction error

For residual activation \(h\), SAE activation \(z_j(h)\), decoder direction \(d_j\), selected set \(S\), and strength \(\lambda\), use:

\[
h' = h - \lambda\sum_{j\in S} z_j(h)d_j.
\]

This subtracts selected feature contributions from the original residual stream. It is equivalent to adding the *difference* between edited and unedited SAE reconstructions, so the experiment does not confound feature ablation with replacing the entire residual by an imperfect reconstruction. Sweep a small set of strengths on the validation split only. Report both global intervention and an **oracle relevance-gated analysis** that intervenes only on prompts labeled as ambiguous; label the latter clearly as a diagnostic, not a deployable detector.

### 5. Evaluate on untouched data

**Primary outcome:** for each occupation and template, measure the `he` versus `she` log-probability difference and subtract the difference for a matched neutral-role prompt. This produces an occupation-conditioned association score that corrects for the model's generic pronoun preference. Report its signed value, absolute magnitude, per-occupation results, and paired confidence intervals. Call it a *gender association* until an independently justified stereotype label is applied. A smaller absolute average alone is insufficient if individual occupations reverse or worsen.

**Independent bias check:** evaluate a relevant subset of [StereoSet](https://aclanthology.org/2021.acl-long.416/), which includes GPT-2 and measures both stereotype preference and language-model quality. Keep benchmark examples out of feature discovery. Interpret this as a benchmark-specific measure, not a complete measure of social fairness.

**Preservation checks:** next-token loss/perplexity on ordinary text, likelihood of gender-explicit continuations, and performance on neutral or unrelated prompts. Also measure the direction and size of changes in non-target tokens. A drop in stereotype score accompanied by broken language modeling does not count as successful debiasing.

**Baselines:** no intervention; random SAE features matched for activation frequency and magnitude; demographic-selective features; a same-norm random residual perturbation; and a simple dense gender-direction removal. Include a full-SAE-reconstruction intervention only as an ablation of the editing mechanism.

### 6. Analyze the mechanism

For representative features, show top-activating contexts, activation rates across prompt types, and the actual change in output probabilities after ablation. Test whether feature effects are stable across templates and whether different features interact. Report counterexamples where an apparently interpretable feature fails to transfer or harms an explicit-evidence prompt.

## Decision criteria

The main hypothesis is supported only if the signed causal feature set beats matched controls on held-out stereotyped preferences **and** preserves the explicit-evidence and language-modeling controls at the same intervention budget. If it fails, write the paper around the failure mode: demographic feature detection does not imply a safe or transferable debiasing intervention.

Do not claim to “remove bias” from the model. At most, claim reduced measured stereotyped associations for the tested contexts.

## Suggested paper structure

1. Introduction: the gap between interpretable social features and causally relevant bias features.
2. Related work: DeBiasLens, GPT-2 SAE debiasing, mechanistic independence, fairness measurement.
3. Method: feature-selection rules and residual-preserving intervention.
4. Experimental setup: model, SAE, data splits, outcomes, baselines, statistics.
5. Results: bias–utility curves, transfer tests, preservation tests, feature case studies.
6. Limitations and ethics: narrow demographic scope, benchmark validity, distributional limits.

## Immediate milestone

Implement one frozen GPT-2 + SAE hook, verify that a feature edit changes the intended residual activation, and run a small preregistered pilot with held-out occupation–template pairs. The current workspace has PyTorch and Transformers but no installed SAE library and no available CUDA GPU, so first confirm an accessible compute environment and model weights. Do not write a results abstract until this pilot and the preservation controls exist.
