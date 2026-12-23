# Automated Essay Scoring Based on Multi-Layer Encoders

Joonyoung Jo, Sangwoo Han, Ingyu Lee, and Byung-Won On

**mrES** (multi-layered representation-based essay scoring) predicts holistic and trait scores for essays. It fine-tunes a language model for each rubric trait, then combines the resulting embeddings within and across three dimensions of writing — expression, organization, and content.

| Step | Code | Input | Output |
| --- | --- | --- | --- |
| 1. Train trait encoders | [trait_encoders/](trait_encoders/training.py) | Essay text and trait labels | A classifier per trait and frozen CLS embeddings for each fold |
| 2. Train mrES | [mres/](mres/training.py) | Frozen embeddings, the same fold assignments and score labels | A scoring model, test predictions and QWK for each target |

[Training commands](#train-and-evaluate) · [Benchmark data](#benchmark-data) · [Scoring model](mres/model.py) · [Configuration](configs/hierarchical.json)

## Installation

Run these commands from the repository root with Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Benchmark data

Obtain [ASAP essays](https://www.kaggle.com/competitions/asap-aes/data), [ASAP++ trait scores](https://lwsam.github.io/ASAP%2B%2B/lrec2018.html) and [AIHUB essay evaluation data](https://www.aihub.or.kr/aihubdata/data/view.do?aihubDataSe=ty&dataSetSn=545) from the providers. See the [ASAP competition rules](https://www.kaggle.com/competitions/asap-aes/rules) and [AI Hub usage policy](https://www.aihub.or.kr/intrcn/guid/usagepolicy.do?currMenu=151&topMenu=105). Store the training files locally in `data/`. Git ignores this directory.

Provide a UTF-8 CSV with one essay per row, a unique `ID`, `text`, `total_score` and the following integer trait scores. Include `prompt` for a combined ASAP table and `category` (C1–C5) for AIHUB.

| Dataset | Holistic score | Trait score | Trait columns |
| --- | --- | --- | --- |
| P1–P2 | 2–12 (P1), 1–6 (P2) | 1–6 | content, organization, word_choice, sentence_fluency, conventions |
| P3–P6 | 0–3 (P3–P4), 0–4 (P5–P6) | Same as holistic | content, prompt_adherence, language, narrativity |
| P7 | 2–24 | 0–6 | content, organization, style, conventions |
| P8 | 10–60 | 2–12 | content, organization, voice, word_choice, sentence_fluency, conventions |
| AIHUB | 0–3 | 0–3 | org1–org4, cont1–cont4, exp1–exp3 |

For P1–P6, [the converter](mres/prepare.py) joins the ASAP TSV and the prompt's ASAP++ score file by essay ID. Each ID must occur once in each source. For P7–P8 it sums the two raters' scores for each trait directly from the TSV. If IDs differ between editions, use a matched pair of files or a complete normalized CSV. For AIHUB, supply a normalized table with precomputed holistic labels.

```bash
python -m mres.prepare --raw data/training_set_rel3.tsv --prompt 3 \
  --traits data/Prompt-3.csv --out data/p3.csv
python -m mres.prepare --raw data/training_set_rel3.tsv --prompt 8 --out data/p8.csv
```

## Train and evaluate

Use `data/p1.csv` through `data/p8.csv` for ASAP or `data/aihub.csv` for AIHUB. Each command writes to a new directory.

### 1. Train trait encoders

```bash
python -m trait_encoders --dataset p3 --csv data/p3.csv --out runs/p3-encoders
```

Each fold uses approximately 60% of the essays for training, 20% for validation and 20% for testing. The [encoder training loop](trait_encoders/training.py) fine-tunes a separate language model for each trait on the training partition. It selects checkpoints by validation quadratic weighted kappa (QWK) and saves each fold's frozen vectors in `fold-*/embeddings.pt`.

For a single encoder experiment, add `--trait content`. Use the default `--trait all` to prepare every embedding required by mrES. Add `--check` to validate the CSV and write the split manifest without training.

### 2. Train the mrES scorer

```bash
python -m mres --encoders runs/p3-encoders --csv data/p3.csv \
  --target total_score --out runs/p3-holistic
python -m mres --encoders runs/p3-encoders --csv data/p3.csv \
  --target content --out runs/p3-content
```

Both commands reuse the same frozen embeddings. The first predicts the overall essay score. The second trains an mrES head to predict the content score. **`--trait` selects a language model to fine-tune in step 1. `--target` selects the score to predict in step 2.**

Keep the original CSV, `run.json`, `splits.csv` and the fold embeddings together with the experiment records. The scorer verifies the input and fold assignments before training. It inherits the encoder run's dataset, rubric, folds and configuration. Use `--config` to change scorer settings or `--fold` to select one available fold. The scorer can run without the language model checkpoints.

The [scorer training loop](mres/training.py) selects checkpoints by validation QWK. The summary in `summary.json` reports mean test QWK, its population standard deviation and the number of valid folds. AIHUB runs also report results by category.

### End-to-end training

To train encoders and score all targets in a single run, pass `--dataset` to mrES. This keeps the vectors in memory for the current fold.

```bash
python -m mres --dataset p3 --csv data/p3.csv --target all --out runs/p3
```

| Option | Choices |
| --- | --- |
| `--dataset` | `p1`–`p8` or `aihub` |
| `--backbone` | Defaults to `roberta-base` for ASAP and `klue/roberta-base` for AIHUB. For Longformer, use `--backbone allenai/longformer-base-4096 --max-length 4096` |
| `--trait` | Encoder training only. A trait column such as `content` or `all` (default) |
| `--target` | mrES only. `total_score` (default), a trait column such as `content`, or `all` |
| `--stage` | `m1` uses traits, `m2` adds dimensions, `m3` adds dimension pairs, and `m4` (default) adds [contrastive loss](mres/loss.py). Use `all` to compare all four |
| `--rubric` | `experiment` (default) or `appendix`. The [group assignments](mres/data.py) differ, including six traits versus four on P8 |
| `--fold` | A fold number from 1 to 5 or `all` (default) |

The generated folds and checkpoints have not been matched to the paper's reported scores. For comparisons, record the dataset edition, sample count, rubric, backbone and split manifest.

## Offline example

The [English P3 example](tests/fixtures/synthetic_p3.csv) and [Korean AIHUB example](tests/fixtures/synthetic_aihub.csv) each contain 50 synthetic texts with artificial scores. They illustrate the input formats and support offline testing. The public repository excludes student essays, original annotations and trained checkpoints.

Run all four ablations on one fold with a small, randomly initialized RoBERTa model.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
python -m mres.demo runs/example --dataset p3
python -m trait_encoders --dataset p3 --csv runs/example/p3.csv \
  --backbone runs/example/backbone --max-length 64 \
  --config configs/smoke.json --device cpu --fold 1 --out runs/example-encoders
python -m mres --encoders runs/example-encoders --csv runs/example/p3.csv \
  --device cpu --stage all --out runs/example-results
```

For the Korean example, replace `--dataset p3` with `--dataset aihub` and use `runs/example/aihub.csv` for both CSV arguments. The synthetic scores serve only to test the pipeline.

## Tests

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python -m pytest -q
```
