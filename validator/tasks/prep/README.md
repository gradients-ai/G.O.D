# Task prep

Preparation that runs before miners are assigned to a task.

## Contents

| Path | Purpose |
| --- | --- |
| `augmentation.py` | Pure functions that decide a task's augmentation config: a version 1 single op, or a version 2 mix of ops (with a loss target) for text tasks when mixed augmentation is enabled. |
| `constants.py` | Prep and augmentation switches and probabilities, the version 2 op weights, intensity ranges and loss-target bounds, and the compression eval-set bounds. |
| `model.py` | Dispatches model prep (augmentation and baseline stats) to a trainer with a GPU. |
| `yarn.py` | YaRN context-length extension helpers. |

## See also

- [Model prep](../../../trainer/model_prep/README.md): the model prep job a trainer runs.
