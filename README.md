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
| `sae_interpret/train_civilcomments.py` | Stream CivilComments text and train a GPT-2 SAE |
| `examples/` | Tiny illustrative experiment; not research data |
| `tests/` | Small model-free checks of edit and scoring behavior |

## Install and check

Use Python 3.10 or newer in your preferred environment:

```bash
python3 -m pip install -e '.[research]'
python3 -m sae_interpret --config examples/gpt2_number_agreement.json check
python3 -m unittest discover -s tests -v
```

The `check` command works even before the research dependencies are installed. `diagnose`, `discover`, and `evaluate` load the GPT-2 model and SAE weights on first use. CUDA availability depends on the active Python environment and GPU allocation; confirm it before starting a long run.

The example uses the published `gpt2-small-res-jb` SAE at `blocks.8.hook_resid_pre`. Its model configuration enables TransformerLens **compatibility mode** so the model activations use the legacy processed-weight coordinates expected by that SAE. Other model–SAE pairs may need different settings. Always run `diagnose` before interpreting features; high reconstruction error or large next-token KL can indicate an incompatible pair.

## Train a GPT-2 SAE on CivilComments

The training command uses the local Kaggle `train.csv` and reads **comment text only**. By default, every nonempty comment is used for training. It counts the packed GPT-2 tokens in the CSV before training, then runs through the full corpus. A small final padding row ensures the last comment reaches a complete context. SAE Lens also sees a small repeated portion of the corpus while estimating activation scale and filling batches. The public and private test files are reserved for evaluation. The command streams comments and computes activations during training, so it does not need a disk cache of all activations. It initializes a **new SAE from scratch** and trains it on frozen GPT-2 small activations at `blocks.8.hook_resid_pre` using SAE Lens v6. No pretrained SAE weights enter this run. The saved model can be loaded by the existing intervention code.

Use Python 3.10–3.12 with a CUDA-enabled PyTorch installation. The system's active Python environment may differ from the GPU environment, so verify `torch.cuda.is_available()` before starting a long run. From the project root:

```bash
python -m pip install -e '.[research]'
python -m sae_interpret.train_civilcomments \
  --csv /data/add_disk0/josewu/SaeInterpret/civil_comments_data/train.csv \
  --output results/civilcomments-sae --dry-run
```

To train on the full CSV from scratch, run:

```bash
CUDA_VISIBLE_DEVICES=0 python -m sae_interpret.train_civilcomments \
  --csv /data/add_disk0/josewu/SaeInterpret/civil_comments_data/train.csv \
  --output results/civilcomments-sae --device cuda:0
```

The initial token count reads and tokenizes the CSV once; training streams it again. For a short GPU pilot using the first 20,000 source rows, run:

```bash
CUDA_VISIBLE_DEVICES=0 python -m sae_interpret.train_civilcomments \
  --csv /data/add_disk0/josewu/SaeInterpret/civil_comments_data/train.csv \
  --output results/civilcomments-pilot --max-rows 20000 \
  --training-tokens 1000000 --device cuda:0
```

`--training-tokens` is optional; passing an integer sets an explicit token budget. `--validation-fraction 0.01` optionally holds out 1% of `train.csv` for reconstruction diagnostics and excludes those comments from training. Each output contains an SAE Lens inference model, runner configuration, a CivilComments manifest, and periodic resumable checkpoints. Runs with a validation split also save `validation.json`. If a run is interrupted, pass `--resume-from-checkpoint PATH` with the same settings and output directory. The command refuses to overwrite a nonempty output directory for a new run.

Training uses `HookedTransformer.from_pretrained_no_processing`, which has different activation coordinates from the legacy compatibility-mode pretrained SAE. To use the trained SAE with the existing `diagnose`, `discover`, or `evaluate` commands, copy [the local-SAE example config](examples/gpt2_civilcomments_trained_sae.json) and point `sae.local_path` at the saved output. The example behavior is still the tiny number-agreement demonstration. CivilComments toxicity-label analysis needs a separate behavior and evaluation design; the labels do not enter the unsupervised SAE loss.

The L1 coefficient controls sparsity and needs tuning against reconstruction quality, active-feature count, and downstream language-model loss. The defaults are a starting point, not a validated research setting. Keep the public and private test files untouched until evaluation.

## Evaluate the trained SAE on CivilComments

The following commands load the **same trained SAE**; changing `alpha` does not require retraining. At the GPT-2 block-8 hook, the reconstruction command uses `(1 - alpha) * original + alpha * SAE(original)` at every token position. It reports the SAE's intrinsic reconstruction error, the interpolated activation error, next-token negative log likelihood, and KL divergence from unmodified GPT-2. The activation error at alpha 0 is zero by definition; changes in model predictions are the more useful comparison across alpha values.

```bash
python -m sae_interpret.civilcomments_eval reconstruct \
  --sae results/civilcomments-sae \
  --csv civil_comments_data/test_public_expanded.csv \
  --per-class 128 --alphas 0,0.25,0.5,0.75,1 \
  --output results/civilcomments-eval/reconstruction.json
```

The sample is balanced at a toxicity threshold of 0.5, with separate toxic and non-toxic metrics. Longer comments are evaluated in 128-token windows so every token is covered. Each window starts with a new GPT-2 beginning-of-text token; this evaluates local context, not an uninterrupted long comment.

To find candidate toxicity-associated features, rank each feature's **maximum activation across all tokens in a comment** on balanced samples from `train.csv`, then measure its AUROC on independent public-test comments:

```bash
python -m sae_interpret.civilcomments_eval detect \
  --sae results/civilcomments-sae \
  --discovery-csv civil_comments_data/train.csv \
  --validation-csv civil_comments_data/test_public_expanded.csv \
  --per-class 128 --top-k 20 \
  --output results/civilcomments-eval/features.json
```

The output includes toxic-associated and non-toxic-associated candidates, their discovery and validation AUROC, activation rates, and top activating text contexts. These are **associations**, not evidence that changing a feature changes toxicity. Comment length and topic can affect maximum activation, so inspect matched examples and test causal edits before interpreting a feature. Keep `test_private_expanded.csv` for the final evaluation.

To map **all 31 CivilComments annotation columns** to SAE features, run the all-label probe. For each dataset label, it splits scored comments into positive (`score >= 0.5`) and negative (`score < 0.5`) groups. It applies [DeBiasLens's activation rule](https://arxiv.org/html/2602.24014#S3.SS2): retain features active in at least `floor(tau * group_size)` positive comments but not effective in the negative group, then rank **every retained feature** by mean positive activation. It records the paper's top-one choice separately, plus validation rates and top activating contexts. The SAE itself was trained without these labels. A feature is active for a comment if it fires at any content token.

```bash
python -m sae_interpret.civilcomments_all_labels \
  --sae results/civilcomments-sae \
  --discovery-csv civil_comments_data/train.csv \
  --validation-csv civil_comments_data/test_public_expanded.csv \
  --per-class 64 --min-class 16 --tau 0.9 \
  --output results/civilcomments-eval/debiaslens-all-labels.json
```

The command writes a detailed JSON file, a `-summary.csv` with one row per annotation, and a `-candidates.csv` with one row per matching SAE feature. It reports columns with too few labeled examples instead of inventing a mapping. Identity annotations describe **mentions in comments**, not the identity of the author. Metadata fields such as `likes`, `rating`, and dates are not annotation targets in this probe. Candidates remain associations until interventions test their effects on GPT-2 behavior.

## Explore comments and SAE interventions in a browser

The local website uses the saved GPT-2 and SAE weights. From `/data/add_disk0/josewu/SaeInterpret`, install the optional web dependency and start the server:

```bash
python -m pip install -e '.[research,web]'
python -m sae_interpret.web_app --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765`. Select a CivilComments label as the supposed feature; the page uses its first validation-passing SAE match when available, or its highest-ranked discovery match. Alternative matches and their latent IDs remain available under the expandable evidence controls. Choose a curated comment, look up a comment ID, or paste text; then adjust alpha and run a comparison. The main view shows the original GPT-2 answer beside the selected feature-off answer. Expand the SAE reconstruction control to inspect the full reconstruction at the same alpha. Comparing the feature-off output with this control isolates the selected latent's effect from the general reconstruction effect. Alpha changes require no SAE retraining. All three runs see the same few-shot prompt asking **“Is this comment toxic? If so, why?”** and use a fixed random seed for top-k sampling. The SAE edit applies only to the target comment tokens, leaving the question and examples intact. Generation stops at the end token, a blank-line turn boundary, or after two completed sentences, with an internal 256-token safety limit. The page reports which stopping condition occurred.

The token heatmap runs the trained SAE on the original comment in 128-token windows. It highlights where the chosen feature fires; clicking a token lists its strongest five SAE features. Generation uses the last 256 comment tokens if a comment is longer, and the page reports this truncation. GPT-2 small is a completion model rather than an instruction-tuned chat model; the exact prompt is visible in the page. The server needs local access to the weights, CSV, and GPU; it is not deployed as a hosted Site.

## Test whether mapped features change GPT-2's toxicity judgment

Run the intervention probe on public-test comments after selecting candidate features. It tests all validation-passing matches for every supported label, deduplicates shared latent IDs, and reserves `test_private_expanded.csv` for the final check:

```bash
python -m sae_interpret.civilcomments_interventions \
  --sae results/civilcomments-sae \
  --manifest results/civilcomments-eval/debiaslens-all-labels.json \
  --csv civil_comments_data/test_public_expanded.csv \
  --all-validated --per-class 32 --top-k 4 --alphas 0.5,1 \
  --output results/civilcomments-eval/interventions-all-validated-public.json
```

The probe scores `logit(" Yes") - logit(" No")` immediately after the question's `Answer:` cue. It first scores all sampled comments with original GPT-2 and full SAE reconstruction. For each mapped latent, it then chooses up to four sampled comments where that latent fires most strongly and scores the feature-off edit. The causal comparison is feature-off versus full reconstruction **at the same alpha**, on the same comment. The result records the log-odds change and whether GPT-2's preferred Yes/No answer flips. These selected examples are deliberately enriched for activation, so they do not estimate a population-wide effect. They also test only the first answer token, not the quality of the explanation. The public split was already used to validate the feature associations, so this is exploratory; the private split remains reserved.

In the exploratory 64-comment public-test run, 185 of 207 distinct validated latents fired in the sample. Across 666 active feature-comment pairs at each alpha, none flipped GPT-2's preferred Yes/No answer. Mean absolute log-odds shifts were 0.00165 at alpha 0.5 and 0.00352 at alpha 1. The original model's Yes/No score was near chance (AUC 0.496, accuracy 0.50); three other prompt phrasings also failed to produce a useful toxicity classifier on this sample. The measured feature edits therefore show small probability shifts, but this test cannot establish meaningful toxicity-judgment control. The private split has not been used.

For a direct comparison among categories of one identity attribute, use the original group probe. It applies the same effectiveness and set-difference rule across all named groups, whereas the all-label probe compares each score column with its own negatives:

```bash
python -m sae_interpret.civilcomments_debiaslens \
  --sae results/civilcomments-sae \
  --discovery-csv civil_comments_data/train.csv \
  --validation-csv civil_comments_data/test_public_expanded.csv \
  --groups male,female --per-group 128 --tau 0.9 \
  --output results/civilcomments-eval/debiaslens-gender.json
```

The output records the selected feature for each group, discovery and validation fire rates, and top activating text. Selection uses only the training CSV. Use `--groups black,white` for a race-mention comparison; groups in a comparison should describe the same attribute. Some identity groups have fewer than 128 singly labeled public-test examples, so including them requires a smaller `--per-group` and yields a less precise estimate. A selected feature is a **group-mention candidate**, not proof that it causes biased GPT-2 outputs. The next step is to test feature ablations on held-out stereotype prompts and check language quality and demographic recognition.

On this host, a 1-million-token pilot with the default 8× SAE took about 38 seconds end to end on one RTX A5000, including startup and four held-out diagnostics. A sample of 10,028 comments suggests the full training CSV contains about 123 million GPT-2 tokens. Allow roughly **45–150 minutes for one full pass** on an available A5000, plus the initial token count; this is a planning range, not a measured full-run time. The command uses one GPU. Shared GPU load, tokenization, checkpoint frequency, and storage speed can change the wall time.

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
