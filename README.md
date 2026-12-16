# SAE Interpret

## Run the website demo

Use Python 3.11 and Git on a computer or server. From a fresh clone:

```bash
git clone https://github.com/WazzaPd/SaeInterpret.git
cd SaeInterpret
python -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[demo]"
python -m qwen3_civilcomments.download_demo_sae
python -m qwen3_civilcomments.web_app
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1` instead. Open **http://localhost:8766/**. Choose a comment, check features, and click **Compare**. Stop the server with `Ctrl+C`. On a remote server, forward port 8766 to your computer or run with `--host 0.0.0.0` and open the server's address.

The default device is a CUDA GPU if available, otherwise CPU (slower). Use `--device cpu` to force CPU. The first model request downloads `Qwen/Qwen3-1.7B` from Hugging Face, so an internet connection is needed. The download command gets the [trained demo SAE weights](https://github.com/WazzaPd/SaeInterpret/releases/tag/demo-matryoshka-v1) and checks their SHA-256 hashes. The [23 demo comments](qwen3_civilcomments/demo/matryoshka/comments.json) and [website source](qwen3_civilcomments/web/) are included in the clone; the full CivilComments CSVs are unnecessary for the demo.

## Current local model

The completed **Matryoshka SAE** is now the preferred local model when its weights
and matching demo bundle are installed. It reduced reconstruction error by 54%
and full-strength prediction divergence by 88% on the matched public-data check.
See the [analysis](qwen3_civilcomments/MATRYOSHKA_ANALYSIS.md). The page identifies
the loaded SAE and distinguishes feature-score changes from answer flips.

Use `python -m qwen3_civilcomments.web_app --profile standard` to run the earlier
demo after downloading it with `python -m qwen3_civilcomments.download_demo_sae --profile standard`.
The default downloader installs the Matryoshka checkpoint (about 257 MiB), providing
**2,048 / 4,096 / 8,192 / 16,384** features from one set of weights, with **4,096**
selected initially. Launch with `--profile matryoshka` to require it.

If an earlier installation only shows 16,384 features, stop the server and run:

```bash
git pull origin main
python -m qwen3_civilcomments.download_demo_sae --profile matryoshka
python -m qwen3_civilcomments.web_app --profile matryoshka
```

Refresh the page after restarting. The header should say **Matryoshka SAE**.

## About the project

This repository studies how sparse autoencoder (SAE) features affect toxicity judgments. The main experiment uses a frozen Qwen3-1.7B model and a trained **standard ReLU SAE** on CivilComments. The completed Matryoshka follow-up is now preferred for local reconstruction fidelity. GPT-2 was an earlier pilot.

## Start here

| Goal | Where to go |
| --- | --- |
| Reproduce the Qwen experiment | [Qwen guide](qwen3_civilcomments/README.md) |
| Read results and limitations | [Qwen analysis](qwen3_civilcomments/ANALYSIS.md) |
| Inspect the course report and saved evidence | [Report guide](docs/report/README.md) · [Google Doc](https://docs.google.com/document/d/1Sj-v1rQRxX2DgRNOBbDTIXUlVXF3R8lRBZMJ31ji8YY/edit) |
| Understand the reusable tools and GPT-2 pilot | [GPT-2 guide](docs/gpt2-pilot.md) |

## Repository map

| Path | Contents |
| --- | --- |
| `qwen3_civilcomments/` | Qwen training, evaluation, feature mapping, interventions, verified examples, and demo |
| `sae_interpret/` | Shared SAE tools and the GPT-2 pilot |
| `docs/report/` | Report reproduction guide, scripts, and saved evidence |
| `docs/plans/` | Earlier research proposals, kept for context |
| `docs/reference/` | Unused upstream CivilComments dataset builder, kept as a reference |
| `prompts/` | Exact prompt text used in the experiments |
| `examples/` | Small configuration examples |
| `tests/` | Model-free checks |

## Main Qwen workflow

| Step | Code |
| --- | --- |
| Prompt and baseline answers | [`baseline.py`](qwen3_civilcomments/baseline.py) |
| Train the SAE | [`train.py`](qwen3_civilcomments/train.py) |
| Train the Matryoshka follow-up | [`train_matryoshka.py`](qwen3_civilcomments/train_matryoshka.py) |
| Measure reconstruction quality | [`eval.py`](qwen3_civilcomments/eval.py) |
| Find label-associated features | [`all_labels.py`](qwen3_civilcomments/all_labels.py) and [`feature_map.py`](qwen3_civilcomments/feature_map.py) |
| Test interventions and save examples | [`interventions.py`](qwen3_civilcomments/interventions.py), [`find_flips.py`](qwen3_civilcomments/find_flips.py), and [`verified_flips.json`](qwen3_civilcomments/verified_flips.json) |
| Run the demo | [`web_app.py`](qwen3_civilcomments/web_app.py) and [`web/`](qwen3_civilcomments/web/) |

## Run checks

From the repository root, run the checks:

```bash
python -m unittest discover -s tests -q
```

See the [Qwen guide](qwen3_civilcomments/README.md) for training and analysis commands. The demo's saved examples show selected Qwen answer changes; they are not an accuracy estimate.
