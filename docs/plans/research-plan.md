# Research direction: interpreting and intervening on language-model features with SAEs

## Core idea

Train or load a sparse autoencoder (SAE) on a language model's internal activations. Use its sparse features to form a hypothesis about what the model represents. Then intervene on selected features during inference and measure whether the model's behavior changes as predicted.

This is a **general mechanistic-interpretability workflow**. The [DeBiasLens paper](https://arxiv.org/abs/2602.24014) applies it to demographic features and social bias in vision-language models. The project here can target any well-defined NLP behavior; social bias is only one possible case study.

## What is established, and what needs research

Established practice:

1. Record activations at a chosen model layer and token position.
2. Train or load an SAE that represents those activations as a sparse feature vector.
3. Find candidate features from examples, activation statistics, or contrastive prompts.
4. Ablate, clamp, or amplify candidate features and run the rest of the model.
5. Compare outputs with controls to test a causal hypothesis.

[Cunningham et al. (2023)](https://arxiv.org/abs/2309.08600) and [Anthropic's dictionary-learning work](https://transformer-circuits.pub/2023/monosemantic-features/) established SAEs as a way to extract more interpretable features from language models. [Anthropic's later feature-steering experiments](https://transformer-circuits.pub/2024/scaling-monosemanticity/) explicitly edit SAE feature contributions while preserving the reconstruction error. So applying an SAE and steering a feature is an established method, not by itself a new paper contribution.

The open research question is **when an interpretable feature is a useful and reliable intervention target**. A feature may recognize an input pattern without causing the output behavior we care about. [Arad, Mueller, and Belinkov (2025)](https://arxiv.org/abs/2505.20063) distinguish input-responsive features from output-effective features. [Guo, Li, and Chen (2026)](https://arxiv.org/abs/2610.15850) directly compare observational feature scores with intervention attribution, so that comparison alone is already studied. [Work on steering side effects](https://arxiv.org/abs/2606.08365) finds that interventions can vary across contexts and affect unrelated features. A new paper needs a particular phenomenon, a testable hypothesis, and controls that establish what the intervention actually changes.

## A clean experimental workflow

### 1. Choose a measurable behavior

Define the behavior as a model output score, not just a subjective feature label. Examples:

| Candidate behavior | Model fit | Example outcome | Main concern |
| --- | --- | --- | --- |
| Subject–verb number agreement | GPT-2 is suitable | Log-probability gap between grammatical and ungrammatical verbs | Well studied; needs a sharper research question |
| Sentiment or writing style | GPT-2 is suitable for a pilot | Held-out sentiment/style classifier score and likelihood | Easy to change superficially; check meaning and fluency |
| Factual associations or entity relations | GPT-2 can be a pilot | Correct versus incorrect continuation likelihood | Knowledge may be distributed across many features |
| Refusal or instruction-following | Use an instruction-tuned model | Refusal rate and task success | GPT-2 is a poor model for this behavior |

The target should have positive examples, negative examples, held-out paraphrases, and an unrelated-task control. Select the final target after a small baseline check that the model exhibits the behavior and that the metric captures it.

### 2. Fix a model and SAE

Use GPT-2 small and a [pretrained residual-stream SAE](https://huggingface.co/jbloom/GPT2-Small-SAEs) for a low-cost first experiment. Freeze both. Record the SAE hook point, layer, feature count, reconstruction error, and change in next-token loss when its reconstruction is inserted. Use a second model family or SAE only after the pilot supports a substantive claim.

### 3. Find features without using the test set

On a discovery split, rank features by activation differences between contrastive prompts. Inspect top-activating contexts to propose interpretations. Separately estimate each feature's effect on the target output, using a gradient approximation or direct ablation. Keep an untouched test split with different templates and, where relevant, different entities or vocabulary.

An interpretable activation pattern is a **hypothesis**, not proof that the feature causes the behavior. Compare activation-based ranking with output-effect ranking.

### 4. Intervene and test the causal prediction

For model activation \(h\), SAE feature activation \(z_j(h)\), decoder vector \(d_j\), selected features \(S\), and edit strength \(\lambda\), a simple residual-preserving ablation is:

\[
h' = h - \lambda\sum_{j\in S} z_j(h)d_j.
\]

This changes the selected SAE contributions while retaining the original activation's reconstruction error. Amplification or clamping can be tested with the corresponding positive or fixed change in feature activation. Record the exact layer and token positions edited; those choices can change the result. Use a small validation set to select strength, then lock it before testing.

### 5. Compare against controls

- No intervention.
- Random SAE features matched for activation frequency and edit magnitude.
- A dense activation direction or ordinary neuron intervention with the same edit budget.
- Activation-selected versus causally selected SAE features.
- Full-SAE reconstruction as an ablation of the editing mechanism, if useful.

Evaluate the target effect, off-target effects, fluency/next-token loss, and stability across held-out contexts. Show examples where the edit succeeds and fails. Do not infer that a feature is *the* unique mechanism from one successful ablation; distributed or redundant features can also matter.

## Possible paper-level questions

1. **Feature selection:** When do features selected by high activation fail to control the behavior, and can causal selection predict which ones work? This is already studied in general, so a paper would need a distinct behavior, method, or evaluation gap.
2. **Context dependence:** Can the same SAE feature be edited reliably across prompt formats, token positions, and semantic contexts? What predicts failures and side effects?
3. **Layer and SAE dependence:** Does a claimed feature mechanism persist across layers, SAE training methods, or model families?
4. **Specific NLP phenomenon:** What mechanism supports a particular linguistic or semantic behavior, and can a feature intervention change it while preserving related capabilities?

The strongest contribution will likely combine a **specific phenomenon** with a careful intervention test. Merely finding a feature that has a readable label and changing one output example is a demonstration, not yet a strong paper.

## Immediate milestone

Choose one behavior and define its score, contrastive examples, held-out examples, and preservation controls. Then run a small GPT-2 + pretrained SAE pilot to verify that the hook and edit work and that the target behavior is measurable. The current workspace has PyTorch and Transformers but no installed SAE library or available CUDA GPU, so compute access and model weights need to be confirmed before running the pilot.

The earlier social-bias-specific proposal remains as an optional case study in [social-bias-case-study.md](social-bias-case-study.md).
