# SAE Interpret

## Website demo

The [website source](qwen3_civilcomments/web/) and [server](qwen3_civilcomments/web_app.py) are in this repository. This is a local GPU demo, not a GitHub Pages site.

The CivilComments CSVs and trained SAE weights are excluded from Git. To run the demo, place them in `civil_comments_data/` and `results/qwen3_civilcomments/sae/`.

On a machine with those files, from the repository root:

```bash
python -m pip install -e '.[research,web]' 'transformers==5.24.1' 'accelerate==1.16.0'
python -m qwen3_civilcomments.web_app
```

Open `http://localhost:8766/`. The demo uses the completed standard SAE.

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
