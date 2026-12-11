# Trainer model prep tests

Tests for the trainer's model-prep container code.

## Contents

| Path | Covers |
| --- | --- |
| `test_augment_for_publish.py` | An already-published augmented model is still augmented in memory, without a second upload. |
| `test_augmentation_ops.py` | Version 2 augmentation ops: determinism, order independence, monotone damage in the scale, shuffle invariants, closed-form sizes and targeting. |
| `test_augmentation_v1_golden.py` | Version 1 configs reproduce fixed reference weights bit for bit. |
| `test_calibration.py` | Damage calibration lands in its loss band, leaves the weights of one augmentation at the returned scale, and handles non-finite losses, unreachable targets and a preset scale. |
| `test_comprehensive_stats.py` | Baseline statistics on a small model. Marked `gpu`. |
| `test_merged_repo_name.py` | Merged-repo naming and publish target. |
| `test_publish_layout.py` | The published snapshot keeps the base file set, shard layout, dtypes and headers, and is not written when the layout cannot be mirrored. |
| `test_quant_device_probes_gpu.py` | Compression device probes on a tiny in-memory model. Marked `gpu`. |
| `test_quant_device_probes_host.py` | Host probes (CPU, identity) and the `DeviceProbeStats` round trip. |
| `test_reward_probe.py` | The GRPO baseline reward probe: per-row extra data reaches the functions that accept it. |
| `test_roundtrip.py` | Augmentation config, baseline statistics and the model-prep response survive JSON round trips. |

Tests marked `gpu` run only with `--run-gpu`.
