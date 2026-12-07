# Augmentation validation tests

Tests for `ops/augmentation_validation/`. They need torch and run on CPU.

## Contents

| Path | Covers |
| --- | --- |
| `test_indistinguishability.py` | The checks on toy checkpoints: version 1 positive controls reach AUC >= 0.95 on their checks, version 2 ops and mixes stay at AUC <= 0.6 on every weight-only check, and the wash leaves no parameter bit-equal. Builds the toy AUC table once in parallel processes (about 25 s on 16 CPU threads); `-s` prints it. |
| `test_run_real_models.py` | Helpers of the GPU run on toy inputs: arguments, data split, padding, loss and a short fine-tune on a tiny randomly initialised model, snapshot and restore, recovery summary, pooled AUCs and tables. |
