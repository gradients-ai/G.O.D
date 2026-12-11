# Trainer model prep

Code that runs in the model-prep container before selected training jobs: adapter merge, augmentation, baseline statistics and upload.

## Contents

| Path | Purpose |
| --- | --- |
| `augmentation.py` | Deterministic weight modification: version 2 ops (noise, shuffle, gain, low-rank, wash) under a depth profile and damage scale, and dispatch of version 1 configs. |
| `augmentation_v1.py` | Version 1 augmentation: one type, scope and intensity on seed-selected layers. |
| `calibration.py` | Damage calibration for version 2 configs: searches the damage scale whose init loss on a seeded sample of the training data meets the config's target. |
| `device_probes.py` | Small fixed workloads that time the prep device for compression tasks. A failed probe never fails prep. |
| `entrypoint.py` | Container entrypoint. Prints its JSON result on the last line of stdout. |
| `layer_groups.py` | Layer type of a parameter name (attention, FFN, embedding, norm), shared by the weight stats and augmentation. |
| `publish.py` | Publishes an augmented model in the same layout as the base repo (files, shard names, tensor layout and headers), so every task starts from a standard checkpoint. |
| `reward_probe.py` | GRPO baseline reward probe: each reward function scored on short base-model completions, with each row's extra data for functions that accept `extra_data`. A failing function scores 0.0. |
| `stats.py` | Dataset, weight-structure and training-dynamics statistics per task type. |

## Compression tasks

Compression tasks carry instruct or chat data. `text_extractor_for` in `stats.py` picks the chat extractor when the first record has a `conversations` column, and the instruct extractor otherwise.

## Adapter bases

When a task's base model is a LoRA adapter repo, model prep publishes a flat full-weight copy and returns it as `augmented_model_id`.

- The copy goes to a deterministic `merged-<hash>` repo.
- The hash is keyed on the source Hugging Face repo id (`--source-model-id`), not on the local cache path, so retries reuse one target.
- Training and evaluation use that flat base.
