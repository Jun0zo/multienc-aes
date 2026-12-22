# Automated Essay Scoring Based on Multi-Layer Encoders

Joonyoung Jo, Sangwoo Han, Ingyu Lee, and Byung-Won On

**mrES** (multi-layered representation-based essay scoring) predicts holistic and trait scores for essays. It fine-tunes a language model for each rubric trait, then combines the resulting embeddings within and across three dimensions of writing — expression, organization, and content.

[Benchmark data](#benchmark-data) · [Trait encoders](mres/encoders.py) · [Scoring model](mres/model.py) · [Training configuration](configs/hierarchical.json)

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

Use `data/p1.csv` through `data/p8.csv` for the individual ASAP prompts or `data/aihub.csv` for AIHUB. The following commands validate P3, save its five folds, and train the full model for the holistic score and each trait.

```bash
python -m mres --dataset p3 --csv data/p3.csv --check --out runs/p3-folds
python -m mres --dataset p3 --csv data/p3.csv \
  --manifest runs/p3-folds/splits.csv --target all --out runs/p3
```

Each fold uses approximately 60% training, 20% validation and 20% test data. The [training loop](mres/training.py) reuses frozen trait embeddings across scoring heads and selects checkpoints by validation quadratic weighted kappa (QWK). The summary in `summary.json` reports mean test QWK, its population standard deviation and the number of valid folds. AIHUB runs also report results by category.

| Option | Choices |
| --- | --- |
| `--dataset` | `p1`–`p8` or `aihub` |
| `--backbone` | Defaults to `roberta-base` for ASAP and `klue/roberta-base` for AIHUB. For Longformer, use `--backbone allenai/longformer-base-4096 --max-length 4096` |
| `--target` | `total_score` (default), a trait column such as `content`, or `all` |
| `--stage` | `m1` uses traits, `m2` adds dimensions, `m3` adds dimension pairs, and `m4` (default) adds [contrastive loss](mres/loss.py). Use `all` to compare all four |
| `--rubric` | `experiment` (default) or `appendix`. The [group assignments](mres/data.py) differ, including six traits versus four on P8 |
| `--fold` | A fold number from 1 to 5 or `all` (default) |

The generated folds and checkpoints have not been matched to the paper's reported scores. For comparisons, record the dataset edition, sample count, rubric, backbone and split manifest.

## Offline example

The [English P3 example](tests/fixtures/synthetic_p3.csv) and [Korean AIHUB example](tests/fixtures/synthetic_aihub.csv) each contain 50 synthetic texts with artificial scores. They illustrate the input formats and support offline testing. The public repository excludes student essays, original annotations and trained checkpoints.

Run all four ablations on one fold with a small, randomly initialized RoBERTa model.

```bash
python -m mres.demo runs/example --dataset p3
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python -m mres \
  --dataset p3 --csv runs/example/p3.csv \
  --backbone runs/example/backbone --max-length 64 \
  --config configs/smoke.json --device cpu \
  --fold 1 --stage all --out runs/example-results
```

For the Korean example, use `--dataset aihub` in both commands and `--csv runs/example/aihub.csv` in the second. Use fresh directories for each run. The synthetic scores serve only to test the pipeline.

## Tests

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python -m pytest -q
```
