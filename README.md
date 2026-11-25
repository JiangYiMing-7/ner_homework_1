# Chinese Named Entity Recognition with Transformers + CRF

[中文说明 (Chinese version)](README_zh.md)

An NLP **course project** on Chinese named entity recognition (NER). The dataset is **Chinese text** provided by the course, labelled character by character with BIO tags over four entity types: `LOC` (location), `ORG` (organization), `PER` (person), and `T` (time). All variants share one data pipeline, training loop, and prediction code, and use `hfl/chinese-roberta-wwm-ext` as the pre-trained encoder.

Four experiments were completed and compared:

| Variant | Model |
| --- | --- |
| Baseline | RoBERTa + Linear |
| Baseline + LowFreqDrop | Baseline + low-frequency character dropout on the input (training only) |
| Stage2 CRF | RoBERTa + Linear + linear-chain CRF (CRF implemented by hand in `crf.py`) |
| Stage3 Refine+CRF | RoBERTa + lightweight self-written refinement encoder (`model_refine.py`) + CRF |

The code also contains an experimental route that trains a Transformer encoder + CRF from scratch without any pre-trained model (`model_scratch.py`, `train_scratch.py`, `--mode train_stage5`); its results are not reported here.

## Data

`data/` contains the course-provided files: `train.txt` / `train_TAG.txt` (230,039 sentences), `dev.txt` / `dev_TAG.txt` (29,965 sentences), and `test.txt` (26,264 sentences, no labels). Each line is one sentence with space-separated characters; the tag file has one tag per character (e.g. `B_LOC`, `I_LOC`, `O`). Because test labels are not provided, all reported metrics are on the dev set. `data/data_report.json` and `data/label_stats.json` contain length and label statistics.

## Results (dev set)

All four runs used the `cloud_train` profile (`max_len=384`) on a single NVIDIA A100-SXM4-80GB GPU. Entity-level scores require an exact match of both span and type (79,957 gold entities in the dev set).

| Variant | Best epoch | Token accuracy | Entity precision | Entity recall | Entity F1 | Training time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 6 | 0.996747 | 0.965525 | 0.971647 | **0.968576** | 03:34:08 |
| Baseline + LowFreqDrop | 5 | 0.996654 | 0.963059 | 0.971635 | 0.967328 | 02:33:33 |
| Stage2 CRF | 1 | 0.994703 | 0.951614 | 0.956089 | 0.953846 | 04:11:31 |
| Stage3 Refine+CRF | 3 | 0.995732 | 0.962756 | 0.962467 | 0.962612 | 04:16:10 |

The plain RoBERTa + Linear baseline was the best of the four on the dev set; adding a CRF or the refinement encoder did not improve entity F1 in this setting. The first Stage3 run diverged (NaN loss early in epoch 1); it was fixed with lower learning rates for the new layers, a numerically stable attention softmax, an output LayerNorm, and a fail-fast check on non-finite loss. Details are in the course report, [实验报告.md](实验报告.md) (Chinese).

Trained checkpoints and the `outputs/` experiment directories are not included in this repository because of their size.

## Implementation notes

- Character-to-token alignment uses the fast tokenizer's `word_ids()` (`data.py`), so labels stay aligned when digits or Latin letters are split into several tokens.
- A `valid_mask` restricts loss and metrics to positions that correspond to real characters.
- For the CRF variants, `compress_for_crf` (`model_backbone.py`) packs the sparse valid positions into a contiguous sequence before the CRF.
- Long sentences are predicted with a token-aware sliding window, and overlapping windows are merged with a `center_priority` strategy (`predict.py`).
- `BucketBatchSampler` (`data.py`) groups sentences of similar length to reduce padding.
- LowFreqDrop replaces low-frequency characters with `UNK` with a given probability, on the training input only.
- After prediction, the output file is checked automatically (line count, blank-line positions, number of tags per line).
- The training data does not strictly satisfy all BIO constraints, so all reported experiments use `bio_constraint_mode="none"`.

## Setup

Python 3.10 or 3.11. A Linux + CUDA machine is recommended for full training.

```bash
pip install -r requirements.txt
```

Two profiles are provided: `local_debug` (`max_len=128`, for local testing) and `cloud_train` (`max_len=384`, used for all reported results).

## Usage

```bash
# Data analysis (writes data/data_report.json and data/label_stats.json)
python main.py --mode analyze --profile cloud_train --variant baseline

# Training
python main.py --mode train_baseline --profile cloud_train
python main.py --mode train_final --profile cloud_train --variant final_stage2
python main.py --mode train_final --profile cloud_train --variant final_stage3
python main.py --mode train_baseline --profile cloud_train \
  --use_low_freq_char_dropout --low_freq_char_threshold 1 --low_freq_char_dropout_prob 0.5

# Resume training
python main.py --mode resume --profile cloud_train --resume_from outputs/<experiment_dir>

# Predict on dev/test and validate the output format
python main.py --mode predict --profile cloud_train --variant baseline \
  --experiment_dir outputs/<experiment_dir> --output_filename <name>.txt

# Re-draw training curves and summary figures
python main.py --mode plot --profile cloud_train --variant baseline \
  --experiment_dir outputs/<experiment_dir>
```

Each experiment directory contains `checkpoints/`, `predictions/` (dev predictions and the test submission file), `results/` (logs, prediction metrics, format-check results), and `figures/`.

## Code structure

```text
.
├── config.py          # configuration: profiles and variants
├── data.py            # data loading, alignment, statistics, DataLoaders
├── crf.py             # hand-written linear-chain CRF
├── model_refine.py    # hand-written lightweight refinement encoder
├── model_backbone.py  # unified NER model wrapper
├── evaluate.py        # token accuracy and entity-level P/R/F1
├── train.py           # training, checkpointing, resume
├── predict.py         # dev/test prediction and format check
├── plot_curves.py     # per-experiment and project-level figures
├── main.py            # command-line entry point
├── data_scratch.py, model_scratch.py, train_scratch.py  # from-scratch Transformer route (experimental)
├── data/              # course-provided data and statistics
└── 实验报告.md         # full course report (Chinese)
```

## Note on AI assistance

ChatGPT was used during development and writing, mainly for language polishing, document organization, and reference formatting. Task breakdown, experiment design, code implementation, result checking, and the final submission decision were done by the author.
