# Project report and reproduction

The main report is a [Google Doc](https://docs.google.com/document/d/1Sj-v1rQRxX2DgRNOBbDTIXUlVXF3R8lRBZMJ31ji8YY/edit). It focuses on the completed **Qwen3-1.7B standard ReLU SAE**. That report is the earlier standard-SAE snapshot. A Matryoshka SAE subsequently completed on 2026-12-12; its [comparison and website update](../../qwen3_civilcomments/MATRYOSHKA_ANALYSIS.md) and [saved evidence](matryoshka_evidence.json) are recorded separately here. The Google Doc has not been revised in this update. GPT-2 is an initial pilot: it struggled to understand the comments and give nuanced answers, with near-chance toxicity scores.

## Code source and project work

The team reports that this code was written from scratch with ChatGPT assistance. There is no external starter repository. The methodological starting point is [DeBiasLens, section 3](https://arxiv.org/html/2602.24014#S3), adapted from vision-language models to an autoregressive text model. The original report follows its feature-probing logic with a standard SAE; the new follow-up also tests a Matryoshka training objective.

Repository: [WazzaPd/SaeInterpret](https://github.com/WazzaPd/SaeInterpret). Libraries and model sources:

- [SAE Lens](https://github.com/decoderesearch/SAELens): SAE training, inference, and checkpoint format.
- [Transformers](https://github.com/huggingface/transformers) and [PyTorch](https://github.com/pytorch/pytorch): Qwen model loading and hooks.
- [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens): GPT-2 pilot.
- [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) and [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507): frozen pretrained language models.
- [CivilComments / Jigsaw Kaggle data](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification/data): comment text and annotations. Obtain the original CSVs and follow the provider's download instructions.

These are dependencies and methodological sources, not claims that the team wrote those libraries. Personal contribution credits in the report are a proposed equal allocation and must be confirmed before submission.

## Files and functions implemented for the project

Because the project started from scratch, this is an implementation map, not a diff against an external starter.

| File | Main functions/classes and role |
| --- | --- |
| `qwen3_civilcomments/baseline.py` | `messages_for`, `parse_answer`, `summarize`, `run`, `main`: versioned prompts and baseline scoring |
| `qwen3_civilcomments/train.py` | `packed_rows`, `count_tokens`, `wait_for_gpu`, `parser`, `main`: prompt-formatted streaming, full-corpus count, SAE training |
| `qwen3_civilcomments/model.py` | `prompt_tokens`, `QwenSAE.forward`, `hook`, `reconstruct`, `generate`, `analyze`, `feature_overview`, `compare_many`: comment alignment, activation capture, ablation and answer comparisons |
| `qwen3_civilcomments/eval.py` | `feature_matrix`, `reconstruction_sweep`, `main`: comment features and reconstruction quality |
| `qwen3_civilcomments/all_labels.py` | `main`: Qwen feature extraction with shared per-label discovery/validation logic |
| `sae_interpret/civilcomments_all_labels.py` | `sample_all_labels`, `unique_comments`, `analyze_label`, `write_csv_reports`: balanced sampling, ranking statistics and report files |
| `sae_interpret/civilcomments_debiaslens.py` | `select_social_features`: effectiveness, set difference, and mean-activation ranking |
| `qwen3_civilcomments/interventions.py` | `evaluate`, `main`: true/false score changes against matched controls |
| `qwen3_civilcomments/feature_map.py` | `compact_feature_map`, `main`: top-candidate demo map and severe-toxicity override |
| `qwen3_civilcomments/find_flips.py` | `toxic_sample`, `search`, `main`: bounded score screening and full-answer verification |
| `qwen3_civilcomments/merge_flips.py` | `merge`, `main`: deduplicate verified examples from saved searches |
| `qwen3_civilcomments/comment_index.py` | `ensure_index`, `counts`, `list_comments`, `get_comment`: local SQLite comment lookup |
| `qwen3_civilcomments/web_app.py`, `web/` | `create_app`, `main`, browser controls: local interactive demo |
| `qwen3_civilcomments/wait_and_train.py`, `monitor_full_1_7b.py` | GPU availability/launch and training status helpers |
| `sae_interpret/train_civilcomments.py` | `iter_comments`, `shuffled_comments`, training entry point: reusable text streaming and GPT-2 SAE training |
| `sae_interpret/civilcomments_eval.py` | `sample_labeled_comments`, reconstruction/discovery entry points: shared samples and GPT-2 evaluation |
| `sae_interpret/civilcomments_interventions.py` | `selected_features`, `evaluate`, `main`: shared feature selection and GPT-2 intervention pilot |
| `docs/report/build_evidence.py` | `main`: saved-run summaries, source checksums, exact prompt exports, observed dependency versions |
| `docs/report/run_manual_analysis.py` | `main`: three public-comment wording checks with generated controls |
| `tests/` | Model-free checks of scoring, hooks, feature maps, indexing, flip merging and demo routes |

## Environment

Use Python 3.11 and a CUDA-compatible PyTorch installation for GPU work. The observed analysis environment is recorded in [requirements-observed.txt](requirements-observed.txt): Python 3.11.16, torch 2.15.0, Transformers 5.24.1, SAE Lens 6.56.5, TransformerLens 3.9.0, datasets 4.8.5, Flask 3.1.3, accelerate 1.16.0, safetensors 0.8.0, and NumPy 2.4.6. This is an observed version record, not a universal CUDA installation lock. Use the appropriate PyTorch build for your GPU and driver.

From the cloned repository root:

```bash
python -m pip install -e '.[research,web]'
python -m pip install 'transformers==5.24.1' 'accelerate==1.16.0'
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
python -m unittest discover -s tests -v
export QWEN_RESULTS="$PWD/results/qwen3_civilcomments"
```

The original compute host uses `/home/josewu/sae_interpret/.venv/bin/python` and stores Hugging Face weights under `/data/add_disk0/josewu/.cache/sae-qwen17-hf`. Elsewhere, use your own environment/cache. A training run used one RTX A5000. The completed loop took 9 h 47 min, excluding token counting and startup. The base Qwen weights download separately; this project trained only the SAE.

## Data and split roles

Put `train.csv` and `test_public_expanded.csv` in `civil_comments_data/`. Keep `test_private_expanded.csv` reserved. Do not replace public paths below with the private path: current experiments chose prompts and thresholds using public data and are exploratory.

Training uses all 1,804,874 training comments without labels. The public CSV has 97,320 comments. Baselines use 32 toxic and 32 non-toxic examples per seed; reconstruction uses 64 comments; mapping samples up to 128 present/128 absent examples per label. Missing annotation scores are excluded for that label. A score of 0.5 is the usual label cutoff. The severe-toxicity follow-up uses 0.3, which changes the label definition and must be reported separately.

## Train and evaluate

### Baselines (no model fine-tuning)

```bash
python -m qwen3_civilcomments.baseline \
  --model Qwen/Qwen3-1.7B --prompt-version v2 \
  --csv civil_comments_data/test_public_expanded.csv \
  --per-class 32 --seed 42 --device cuda:0 \
  --output "$QWEN_RESULTS/baseline-1.7b-public-v2.json"
```

Repeat with seed 43 and a different output filename. For the other baseline runs, set `--prompt-version v1` or `v3`; to compare model size, set `--model Qwen/Qwen3-4B-Instruct-2507`. Generation is greedy; the seed selects comments.

### Full standard SAE training

Choose a new output directory; training refuses to overwrite an existing SAE.

```bash
python -m qwen3_civilcomments.train \
  --csv civil_comments_data/train.csv --output "$QWEN_RESULTS/sae-new" \
  --model Qwen/Qwen3-1.7B --prompt-version v2 \
  --training-tokens all --l1-coefficient 10 --device auto
```

The saved run used layer 13, 2,048 input dimensions, 16,384 features, 512-token contexts, 1,024 tokens/batch, Adam with learning rate 0.0003, seed 42, and a 447,596,544-token budget. See the checkpoint's `runner_cfg.json` for every setting. `--resume-from-checkpoint PATH` resumes with matching arguments. The 4B sparsity pilots used `--model Qwen/Qwen3-4B-Instruct-2507 --training-tokens 256000` and L1 coefficients 5, 10, and 20; they are not the completed 1.7B SAE's quality measurements.

Set `--sae` to the downloaded/saved checkpoint for the following commands (the documented run uses `$QWEN_RESULTS/sae`).

```bash
python -m qwen3_civilcomments.eval \
  --sae "$QWEN_RESULTS/sae" \
  --csv civil_comments_data/test_public_expanded.csv \
  --per-class 32 --seed 42 --alphas 0,0.25,0.5,0.75,1 \
  --output "$QWEN_RESULTS/reconstruction-public.json"

python -m qwen3_civilcomments.all_labels \
  --sae "$QWEN_RESULTS/sae" \
  --discovery-csv civil_comments_data/train.csv \
  --validation-csv civil_comments_data/test_public_expanded.csv \
  --per-class 128 --min-class 16 --tau 0.9 \
  --output "$QWEN_RESULTS/debiaslens-all-labels.json"

python -m qwen3_civilcomments.all_labels \
  --sae "$QWEN_RESULTS/sae" \
  --discovery-csv civil_comments_data/train.csv \
  --validation-csv civil_comments_data/test_public_expanded.csv \
  --tau 0.5 --tau 0.1 \
  --output "$QWEN_RESULTS/debiaslens-lower-threshold.json"

python -m qwen3_civilcomments.all_labels \
  --sae "$QWEN_RESULTS/sae" \
  --discovery-csv civil_comments_data/train.csv \
  --validation-csv civil_comments_data/test_public_expanded.csv \
  --labels severe_toxicity --label-threshold 0.3 --tau 0.5 --tau 0.1 \
  --output "$QWEN_RESULTS/debiaslens-severe-score-0.3.json"

python -m qwen3_civilcomments.feature_map \
  --primary "$QWEN_RESULTS/debiaslens-lower-threshold-tau-0.1.json" \
  --override severe_toxicity "$QWEN_RESULTS/debiaslens-severe-score-0.3-tau-0.5.json" \
  --output qwen3_civilcomments/feature_map.json
```

### Intervention scores and full-answer examples

```bash
python -m qwen3_civilcomments.interventions \
  --sae "$QWEN_RESULTS/sae" \
  --manifest "$QWEN_RESULTS/debiaslens-all-labels.json" \
  --csv civil_comments_data/test_public_expanded.csv \
  --all-validated --per-class 256 --top-k 8 --alphas 0.5,1 \
  --output "$QWEN_RESULTS/interventions-public-expanded.json"

python -m qwen3_civilcomments.interventions \
  --sae "$QWEN_RESULTS/sae" \
  --manifest qwen3_civilcomments/feature_map.json \
  --csv civil_comments_data/test_public_expanded.csv \
  --labels toxicity,severe_toxicity --per-class 64 --top-k 16 \
  --prompt-version v2 --alphas 0.5,1 \
  --output "$QWEN_RESULTS/interventions-lower-threshold-v2.json"
```

Repeat the second command with v1 and v3 and distinct output paths for the prompt comparison. Scores compare feature-off against the same-alpha reconstruction. They are not calibrated probabilities and do not necessarily match full generated answers.

Start the demo once to build the comment index:

```bash
python -m qwen3_civilcomments.web_app \
  --sae "$QWEN_RESULTS/sae" \
  --manifest qwen3_civilcomments/feature_map.json
```

Open the local URL printed by the server. The picker is a curated list of verified flips, not a random evaluation set. A bounded public search can be repeated with:

```bash
python -m qwen3_civilcomments.find_flips \
  --sae "$QWEN_RESULTS/sae" \
  --manifest qwen3_civilcomments/feature_map.json \
  --index "$QWEN_RESULTS/web-comments.sqlite" \
  --split public --sample 512 --seed 42 \
  --output "$QWEN_RESULTS/verified-public-flips.json"
```

The 23-example snapshot came from six searches, not just this command. Their split, seed, requested sample size and screening thresholds are recorded in `qwen3_civilcomments/verified_flips.json` and `evidence.json`. Search totals count examined entries across searches, which may overlap. `merge_flips` deduplicates saved examples. Changing a dataset-toxic example to non-toxic is not evidence of better classification.

### Reproduce the report's wording checks

```bash
PYTHONPATH=. python docs/report/run_manual_analysis.py \
  --sae "$QWEN_RESULTS/sae" \
  --index "$QWEN_RESULTS/web-comments.sqlite" \
  --device cuda:0 --output docs/report/manual_analysis.json

python docs/report/build_evidence.py
```

The first command loads the model once and tests three public comments and three edited versions. It never reads private data. The second summarizes existing raw results and exports prompts/version information; it requires the local saved runs. `evidence.json` is included so a reader can inspect the report's evidence without rerunning all GPU experiments.

The GPT-2 training and evaluation commands are in the [GPT-2 pilot guide](../gpt2-pilot.md). They are supporting pilot work, not the main report comparison.

## Prompts, checkpoints, and artifacts

Exact Qwen v1/v2/v3 system prompts and the shared user template are in [`prompts/`](../../prompts/). The inference chat template comes from the relevant Qwen tokenizer; Qwen3-1.7B disables thinking. Baseline output is capped at 128 new tokens, demo/manual comparisons at 192. The manual records also save the rendered prompt. The GPT-2 few-shot prompt is included for the pilot.

The trained SAE package contains `sae_weights.safetensors`, `cfg.json`, `runner_cfg.json`, `civilcomments_manifest.json`, and `sparsity.safetensors`. It excludes base Qwen weights, optimizer recovery files, and dataset CSVs. Package checksums are in [checkpoint_manifest.json](checkpoint_manifest.json). Extract its `sae/` directory beneath `results/qwen3_civilcomments/` to use the commands above. The original archive is under `results/report-artifacts/` on the compute host; its Drive download link is recorded in `checkpoint_manifest.json` once uploaded.

[evidence.json](evidence.json) stores baseline metrics, mapping summaries, intervention records and SHA-256 hashes of their raw source files. [manual_analysis.json](manual_analysis.json) stores the new wording checks. [requirements-observed.txt](requirements-observed.txt) records the environment. All results are exploratory; the private split remains reserved. The report has draft author names and a proposed contribution split to confirm before submission.
