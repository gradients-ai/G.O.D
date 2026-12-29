# Task datasets

Dataset validation, column mapping, splitting and upload for validator tasks.

## Contents

| Path | Purpose |
| --- | --- |
| `calibration.py` | The calibration carve: pure functions over row hashes and character counts, shared by the split code and the tests. |
| `columns.py` | Column inspection of a dataset per task type. |
| `constants.py` | Dataset preparation and training-hours constants. |
| `hub_safety.py` | Admits only Hugging Face datasets without loading scripts, pinned to the checked commit. |
| `affine_grpo_data.py` | The Affine GRPO build a task was created from, fetched again by its build id at fresh presigned urls with its file hashes, and `AffineGrpoBuildGone` for a build the content service no longer has. |
| `verifiable_grpo_data.py` | The verifiable maths GRPO build a task was created from, fetched again by its build id at fresh presigned urls with its file hashes, `VerifiableGrpoBuildGone`, and the rewrite of its rows' answers into the extra data. |
| `fetch.py` | Data downloads of prep and `DataFetchError`, the error that marks a prep failure as a failure to reach the data (retried, never charged to the task). |
| `mapping.py` | Maps source columns to the standard task columns and merges datasets. |
| `models.py` | Dataset payload models. |
| `preparation.py` | Download, train/test split, duplicate and near-duplicate checks, and upload. |

## Calibration invariants

| Invariant | Where |
| --- | --- |
| The test split is drawn first and does not depend on the carve. | `preparation.py` |
| Calibration rows come only from the train side and never equal a test row. | `calibration.py` |
| For a task that splits its dataset, carved row hashes are recorded per dataset, and later splits keep those rows out of the test pool. | `validator/db/sql/calibration.py` |
| A task flagged to carve (a compression task, or a text task whose model is compressed later) fails data prep when its train side cannot give up a calibration set. | `preparation.py` |
| A compression task with a given split carves its calibration set from the given train file only on its own continuous chunk, whose train rows its input model did not train on; any other given split without calibration rows fails data prep. | `preparation.py` |
| Every compression task publishes a calibration set: prep fails when none can be carved or published. | `preparation.py`, `validator/tasks/requests.py` |

## GRPO rollout columns

A GRPO task may name a rollout column and an SFT column (`field_rollouts`, `field_sft`). Prep keeps both in the train file as lists of objects, under their own names, and writes them to the test file only when the test split has them. A GRPO task with a given split and a rollout column is not held to `MINIMUM_DATASET_ROWS` or to the near-duplicate gate: its rows are fixed by the build that made it, so a redraw would give the same rows. Its test file is a pool of eligible test prompts, and prep keeps a sample of `GRPO_ROLLOUT_TEST_SAMPLE_ROWS` (500) rows of it, or the whole pool when it is no larger, in the file's order (`sample_rollout_test_rows`). The sample is seeded by `GRPO_ROLLOUT_TEST_SAMPLE_SEED_LABEL` and the task id, a random uuid the database assigns when the task is stored, so it is fixed for the task and cannot be known before the task exists. It is drawn before any check or upload; train rows are not touched.

An Affine GRPO task's stored urls are presigned and expire, so every prep of it (a retry after a failed fetch included) asks the content service for the task's recorded build (`affine_grpo_task_builds`) by its id and downloads from the fresh urls in the answer (`affine_grpo_data.py`). Each downloaded file must have the sha256 the answer gives; a file with another hash is a `DataFetchError`, fetched again on the next prep. A build the service no longer has (404 or 410) fails the task, and its round creates the task again from the current build. An unreachable service is a `DataFetchError` like any other fetch.

A verifiable maths GRPO task (graded by the verifiable maths reward) preps the same way from its recorded build (`verifiable_grpo_task_builds`, `verifiable_grpo_data.py`): fresh urls, the sha256 checked on each file as served, a gone build failing the task. Its test file is a pool too, sampled like the Affine task's, and it is not held to `MINIMUM_DATASET_ROWS` or the near-duplicate gate. After the hash check each row's `answer` (a string or a list of parts) is rewritten as the JSON string `{"answer": ...}`, so a file mixing both kinds loads as one string column; a row without a prompt or a gold answer fails prep.

## See also

- [The calibration set](../../../docs/miner_compression.md#the-calibration-set): the miner-facing contract.
