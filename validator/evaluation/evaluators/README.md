# Evaluators

Evaluator entrypoints, one per task type. They run inside the evaluator images.

## Contents

| Path | Purpose |
| --- | --- |
| `diffusion.py` | Image evaluation: prediction error on shared test cases, with captioned and empty-caption losses. |
| `dpo.py` | DPO evaluation. |
| `grpo.py` | GRPO within-batch evaluation: TRL generation, scores normalised across the repos of a batch. |
| `grpo_absolute.py` | GRPO absolute scoring: the self-test, generation in a subprocess under a timeout, grading in worker processes and each repo's result. No torch or vLLM. |
| `grpo_engine_shard.py` | One data-parallel vLLM engine of a GRPO absolute-scoring generation, on the one GPU its process sees. |
| `instruct_text.py` | Instruct and chat text evaluation. Each result carries the eval-set fingerprint and, with CUDA, the GPU it ran on. |
| `quant.py` | Compression task evaluation: checks the GPU, scores each repo and records scored fails. |
| `quant_grade.py` | Grade mode of `quant.py` for an Affine compression task: graded generations instead of test loss, `eval_loss` = 1 - pass rate. No torch or vLLM. |
| `quant_grade_llamacpp_shard.py` | One data-parallel llama.cpp engine of a grade-mode generation from a checked GGUF file, with its GPU-fault mirror. |
| `quant_grade_shard.py` | One data-parallel vLLM engine of a grade-mode generation, held to the compression layer and kernel checks. |
| `single_dpo.py` | Single-repo DPO evaluation CLI. |
| `single_grpo.py` | Single-repo GRPO evaluation CLI. |
| `single_grpo_absolute.py` | Generation for one repo of a GRPO absolute-scoring run: merges a LoRA, serves the model in vLLM and writes the samples. |
| `single_instruct_text.py` | Single-repo instruct text evaluation CLI. |
| `single_kl_divergence.py` | KL divergence evaluation CLI. |
| `single_quant.py` | Single-repo compression evaluation CLI. Wires the vLLM engine into `quant.evaluate_repo`. |
| `single_quant_grade.py` | Generation for one repo of a grade-mode run: the config check, one checked engine per GPU (llama.cpp for a GGUF file), the samples. |

## See also

- [Evaluation internals](../README.md): evaluation internals and failure classes.
- [Compression scoring](../../scoring/README.md#compression-scoring): how compression losses are normalised and ranked.
