# Augmentation validation tests

Tests for `ops/augmentation_validation/`. They need torch and run on CPU.

## Contents

| Path | Covers |
| --- | --- |
| `test_shortcut_checks.py` | The checks on toy checkpoints: version 1 types, which these checks do flag, separate at AUC >= 0.95 on their checks as a control, version 2 ops and mixes stay within 0.1 of AUC 0.5 on every weight-only check, and the wash leaves no parameter bit-equal. Builds the toy AUC table once in parallel processes (about 25 s on 16 CPU threads); `-s` prints it. |
| `test_run_real_models.py` | Helpers of the GPU run on toy inputs: arguments, data split, padding, loss and a short fine-tune on a tiny randomly initialised model, snapshot and restore, recovery summary, pooled AUCs and tables. |
