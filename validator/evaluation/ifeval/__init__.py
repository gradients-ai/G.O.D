"""IFEval for the Affine task's GRPO evaluation: google/IFEval's 541 prompts and lm-eval's grader, vendored.

- ifeval_input_data.jsonl: google/IFEval at revision IFEVAL_DATA_REVISION (validator/evaluation/constants.py), checked
  against IFEVAL_DATA_SHA256 when loaded. Apache-2.0.
- instructions.py, instructions_registry.py, instructions_util.py (Google Research, Apache-2.0) and utils.py (EleutherAI,
  MIT): lm-eval 0.4.13's lm_eval/tasks/ifeval, with local imports, langdetect seeded and punkt_tab never downloaded.
- grading.py: ours. Loads the data, grades answers in worker processes and summarises the scores.
"""
