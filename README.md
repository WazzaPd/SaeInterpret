# SAE Interpret

## Run the website demo

On `bigrod`, paste this into a terminal:

```bash
cd /data/add_disk0/josewu/SaeInterpret
HF_HOME=/data/add_disk0/josewu/.cache/sae-qwen17-hf \
  /home/josewu/sae_interpret/.venv/bin/python -m qwen3_civilcomments.web_app \
  --host 127.0.0.1 --port 8766 --device cuda:0
```

Open `http://localhost:8766/`. Choose a comment, check the features to turn off, then click **Compare**. Press `Ctrl+C` in the terminal to stop the server.

The [website source](qwen3_civilcomments/web/) and [server](qwen3_civilcomments/web_app.py) are in this repository. The demo uses the completed standard SAE. It needs `civil_comments_data/train.csv`, `civil_comments_data/test_public_expanded.csv`, and `results/qwen3_civilcomments/sae/` on the server; those data and weight files are excluded from Git. A fresh clone must supply them before the demo can run.

## About the project

This repository studies how sparse autoencoder (SAE) features affect toxicity judgments. The main experiment uses a frozen Qwen3-1.7B model and a trained **standard ReLU SAE** on CivilComments. A separate Matryoshka follow-up is included. GPT-2 was an earlier pilot.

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
