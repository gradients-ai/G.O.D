# Validator tasks

Task models, dataset preparation, model prep, reward functions and synthetic task creation.

## Contents

| Path | Purpose |
| --- | --- |
| `datasets/` | Dataset column mapping, validation, splitting and the calibration carve. |
| `prep/` | Augmentation, model prep dispatch and YaRN helpers. |
| `rewards/` | Reward function validation, built-in reward functions and templates. |
| `synthetics/` | Synthetic task creation and training-hours budgets. |
| `config.py` | Per-task-type config models and `get_task_config`. |
| `details.py` | Conversion of a task to its public details, with sensitive fields hidden until it finishes. |
| `models.py` | Validator task models, one per task type, and the `Backend` enum. |
| `quant_eval_set.py` | Tokenises a compression task's held-out split into the scorer's test set. |
| `quant_input_repo.py` | `full_model_rejection`: whether a hub repo is a full model a compression task can take as input. |
| `quant_shapes.py` | Which base models a compression task may use, per kind, read from the validator's download of `config.json`. The shared quant pool (`filter_quant_compatible` with no kind: drawn quant tasks and the boss instruct seed) takes `QUANT_SUPPORTED_MODEL_TYPES` only, fitting free, fixed and mixed. Text round and input seeds, which a compression task later compresses, take any model at least one kind of the draw fits (`filter_some_kind_supported` over `COMPRESSION_LINKED_KINDS`: `quant_kind_supported` per kind, the kind's `QUANT_KIND_MODEL_TYPES` and the MLX and GGUF checks included). General slots take their own kind's fit (`filter_quant_compatible` with the kind, then `filter_mlx_supported` or `filter_gguf_supported`). Free skips the 128 rule. A chained task whose text model does not fit its drawn kind (`check_quant_kind_fit`) takes another kind that fits (`validator/tournament/quant_kind_draw.py`); a `config.json` that cannot be downloaded raises `QuantConfigUnavailable`, never read as a fit. |
| `quant_tokenizer.py` | The task's base tokenizer for compression prep, and its context length read from config.json as JSON (no AutoConfig, so a model_type the installed transformers does not know still preps). The only compression prep module that imports transformers. |
| `requests.py` | Model parameter lookup, task prep for each task type and train-request construction. |

## Compression eval sets

`quant_eval_set.py` writes one JSONL line per example: `{"input_ids": [...], "labels": [...]}`.

| Data | How labels are set |
| --- | --- |
| Instruct | Prompt and completion are tokenised apart. Only completion tokens are labelled. |
| Chat | `validator/evaluation/axolotl_chat_labels`: the tokens the text eval scores; the rule is in the [miner guide](../../docs/miner_compression.md#evaluation). |

Empty, over-long and unrenderable rows are skipped and counted. An out-of-vocabulary id raises. `validator/evaluation/quant_loss.quant_eval_set_fingerprint` hashes ids and labels, so sets built under different tokenisation never compare as equal. A prep that yields fewer than `QUANT_EVAL_MIN_EXAMPLES` examples fails.

## See also

- [Evaluation](../../docs/miner_compression.md#evaluation): the miner-facing description.
- [Evaluation internals](../evaluation/README.md): evaluation internals and failure classes.
