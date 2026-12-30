# Validator evaluation tests

Tests for `validator/evaluation`: evaluators, the compression scorer, remote backends and deployment reconciliation.

## Contents

| Path | Purpose |
| --- | --- |
| `fake_engine_shard.py` | Stand-in engine process for `run_engine_shards`: answers, fails, crashes or hangs on cue. |
| `fake_vllm.py` | CPU stand-ins for the vLLM and kernel surface that `quant_vllm` touches. |
| `fixtures/quant_configs/` | Model configs used by the config check tests. See its README. |
| `fixtures/quant_headers/` | Safetensors headers (dtype and shape, no weights) used by the structure tests. See its README. |
| `test_basilica_deployment_tracking.py` | Basilica deployment name resolution, readiness and deletion. |
| `test_chat_labels.py` | The chat labelling rule on fake templates. Imports only `chat_labels`. |
| `test_chat_labels_pin.py` | `chat_labels.py` matches its pinned bytes. |
| `test_chat_labels_templates.py` | The chat labelling rule on real tokenizers. Skipped without transformers. |
| `test_chat_templates.py` | Chat template resolution by name, the bundled ChatML bytes and the tokenizer adapter. |
| `test_eval_errors.py` | Whose fault a failure is: the infra predicate, error descriptions and the evaluator and backend channels. |
| `test_eval_reconcile.py` | Deployment reconciler: orphan and ghost grace. |
| `test_eval_progress.py` | The progress and model line formats, `EvalProgress` rate limiting and ETA, and the Trainer progress callback's total and running loss. |
| `test_grpo_absolute_dispatch.py` | GRPO dispatch with and without absolute scoring, on Basilica, Runpod and local Docker. |
| `test_grpo_absolute_scoring.py` | GRPO absolute scoring with generation mocked: samples, score, vector, report and failures. |
| `test_grpo_fingerprint.py` | What the GRPO eval-set fingerprint changes with. |
| `test_grpo_generation.py` | Prompt rendering, seeds, test rows and sample grouping. |
| `test_grpo_image_imports.py` | The GRPO scorer imports without torch or vLLM. |
| `test_grpo_loops.py` | The loop rule on token ids, and the split and merge of requests between data-parallel engines. |
| `test_grpo_reasoning_split.py` | The text after the reasoning block that reward functions grade. |
| `test_grpo_rewards.py` | Reward function plumbing, grading in worker processes and the TRL wrappers. |
| `test_grpo_vllm.py` | The GRPO vLLM sampler on stand-ins: pinned engine inputs, streaming, loop aborts and progress lines. |
| `test_model_checks_text_only.py` | A text-only save of a multimodal original's language model passes the fine-tune check. |
| `test_quant_artifacts.py` | Decoded model materialisation checks and artifact byte counting. |
| `test_quant_config_check.py` | `quantization_config` against the fixed-track spec, and config drift from the input model. |
| `test_quant_eval_dispatch.py` | Compression evaluator dispatch, per-repo scoring, scored fails and the same-deployment bf16 reference. |
| `test_quant_image_imports.py` | The scorer imports without torch, axolotl, peft or fiber. |
| `test_quant_loss.py` | Per-example loss from prompt logprobs and the flat mean over examples. |
| `gguf_files.py` | Builds GGUF headers and files for the GGUF tests. |
| `test_quant_gguf.py` | GGUF tasks: the header reader, the port of llama.cpp's tensor type rule against llama.cpp's own snapshots (`gguf_snapshots/`), the layout check on files built by `gguf_files.py` (including conversions of the real configs in `gguf_conversions/`), the llama.cpp engine against a fake `llama_cpp`, and the evaluator's dispatch by kind. |
| `test_quant_mlx.py` | MLX tasks: the layout check, unpacking and dequantising against a numpy reimplementation of MLX's quantize (`mlx_reference.py`) and, where installed, mlx itself, and the evaluator's dispatch by kind. |
| `test_quant_runpod_backend.py` | GPU models and instance types passed to the Runpod backend, and transient dstack errors. |
| `test_quant_structure.py` | The expected fixed-track tensor set, and submissions that deviate from it. |
| `test_quant_vllm.py` | Per-layer spec and kernel check, the deterministic kernel patch and the pinned engine inputs. |
| `test_runpod_backend.py` | Runpod evaluation backend. |
| `test_single_grpo_absolute.py` | GRPO generation for one repo on stand-ins: what is downloaded and served, the structural and context checks, and whose fault each failure is. |

## See also

- [Evaluation internals](../../../validator/evaluation/README.md): evaluation internals and failure classes.
