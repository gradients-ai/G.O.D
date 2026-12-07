# Augmentation validation

Augmentation makes text tasks more difficult and more competitive. The damage is spread smoothly through the model with no simple pattern to undo, so recovering it takes genuine training (a learning rate chosen for the model, a sound recipe) rather than a targeted fix. This package measures both sides. Shortcut checks verify that no simple per-tensor statistic singles out the damaged weights, so there is no shortcut around real training, and a GPU run measures how much damage each damage scale does and how well a short fine-tune recovers from it.

## Contents

| Path | Purpose |
| --- | --- |
| `checks.py` | The shortcut checks, the Mann-Whitney `auc` and the `CheckAuc` result model. |
| `toy.py` | Deterministic toy decoder checkpoints that stand in for trained weights in the CPU tests. |
| `toy_report.py` | AUC table of every check on toy checkpoints, for version 1 types and version 2 ops, mixes and damage scales. |
| `run_real_models.py` | GPU run on real checkpoints: damage curve, pooled AUCs and recoverability per damage scale. |

## Checks

Each check maps a model's named 2-D weight matrices to one score; larger means the statistic sets the weights further apart from an unaugmented checkpoint. Only `bit_equal_fraction` sees the base weights. Sibling checks compare a block with its depth neighbours of the same layer type: the residual of a statistic against the median of straight lines through pairs of neighbours within two blocks, so a smooth depth trend leaves no residual. The residual is not divided by a scale estimated from the same model, because that scale grows with the deviation it should measure when many blocks are modified.

| Check | Score |
| --- | --- |
| `zero_fraction` | Largest fraction of exact zeros in a matrix. |
| `near_zero_density` | Largest absolute log ratio of the count within a tenth of the mean magnitude of zero to the count the next two band widths predict. An empty band and a spike at zero both score high. |
| `zeros_with_gap` | 1 when a matrix has at least 20% zeros and no magnitudes between zero and half its 1% non-zero quantile. |
| `sibling_norm_ratio` | Sibling outlier of the log Frobenius norm. |
| `sibling_kurtosis` | Sibling outlier of the log kurtosis of the entries. |
| `sibling_spectrum` | Larger sibling outlier of the log stable rank and the log median-to-top singular value ratio. |
| `histogram_comb` | Largest periodic peak over the median power in the spectrum of a matrix's detrended fine histogram. |
| `row_col_norm_outlier` | Largest robust z-score of a log row or column norm within its matrix. |
| `sibling_row_norm_autocorrelation` | Sibling outlier of the lag-1 autocorrelation of log row norms over the row index. |
| `bit_equal_fraction` | Fraction of floating-point parameters, embeddings and norms included, bitwise equal to the base model's. |

An AUC of 0.5 means a check ranks augmented and unaugmented models at random. An AUC well below 0.5 also separates them, with the score's direction reversed.

## Toy table

```bash
python -m ops.augmentation_validation.toy_report
```

The table has one row per condition: version 1 types drawn as the validator draws them, which these checks do flag, as a control, version 2 single ops over every layer group at damage scales 1, 2 and 4, and version 2 mixes from the validator's draw. Each row compares 96 augmented toy seeds (32 for version 1) with the same seeds unaugmented. It takes about 25 s on 16 CPU threads and scales with the number of cores. `tests/ops/augmentation_validation/test_shortcut_checks.py` asserts on the same table: version 1 controls at AUC >= 0.95 on their checks (in either direction), version 2 conditions within 0.1 of AUC 0.5 on every weight-only check, and no parameter bitwise equal after the wash. Run it with `-s` to print the table.

Toy checkpoints have ten blocks and 48-96 channels. Effects that average out over thousands of channels, or that change slowly over dozens of blocks, are larger on the toy than on real models, so the toy table is a stand-in for the GPU run.

## GPU run

`run_real_models.py` needs a GPU box with the repository, torch and transformers; `--lora` also needs peft. Launch it from the repository root:

```bash
python -m ops.augmentation_validation.run_real_models \
    --models Qwen/Qwen2.5-0.5B-Instruct meta-llama/Llama-3.2-1B-Instruct \
    --dataset /data/train.json --fields instruction output \
    --scales 0.5 1 2 4 8 --seeds 4 \
    --finetune-steps 200 --learning-rates 1e-5 3e-5 1e-4 3e-4 \
    --output augmentation_validation.json
```

| Flag | Meaning |
| --- | --- |
| `--models` | Hugging Face model ids, each loaded once with its checkpoint dtype. |
| `--dataset` | Path or http(s) URL of a JSON list of records. |
| `--fields` | Record fields joined with newlines into one text. |
| `--scales` | Damage scales applied to every config. |
| `--seeds` | Version 2 configs drawn with `validator.tasks.prep.augmentation.draw_mixed_config`, shared by every model. |
| `--finetune-steps`, `--finetune-hours` | Length of each recovery run: the steps, or the wall-clock cap if it comes first. |
| `--learning-rates` | Learning-rate grid for every recovery run. |
| `--lora` | Recover with LoRA adapters (rank 16, every linear layer) instead of full AdamW fine-tuning. |
| `--eval-samples`, `--max-length`, `--batch-size` | Fixed eval sample size, token truncation and batch size. |
| `--output` | JSON report path (`ValidationReport`). |

For each model the run:

1. Measures the base init loss on the fixed eval sample and scores every check on the base weights.
2. For each config and damage scale, restores the targeted tensors from CPU snapshots, augments, and records the augmented over base loss ratio, the check scores and the bit-equal fraction. The loss ratios over scales are the damage curve for choosing the target loss band.
3. Fine-tunes from the base weights and from the first config's augmented weights at every scale, for every learning rate, on the same data and steps, and records the final eval loss of each run.

The JSON holds every measurement. The printed tables are:

- Per model, one row per damage scale: the loss ratio, the best learning rate and its final loss, the best base learning rate and its final loss, and the gap. A small gap at a scale means that damage is recoverable in the given steps; a best learning rate that differs from the base's means recovery needs its own learning-rate search.
- Per damage scale, the AUC of each check, pooling every augmented copy of every model against every model's unaugmented scores. With one model the clean side has one score per check, so pass several models of similar size for a meaningful AUC.

Runtime grows with model size, scales, seeds and the learning-rate grid. The checks decompose every block matrix once per augmented copy (a few minutes per copy for a 7B model), and recovery runs `len(learning_rates) * (len(scales) + 1)` fine-tunes per model. Full fine-tuning keeps a CPU copy of every parameter and AdamW state on the GPU, so models above about 3B need `--lora` on an 80 GB card.
