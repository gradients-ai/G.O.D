# Trainer tests

Tests for the trainer service: job runtime, containers, cleanup, model prep and the compression upload and decode path.

## Contents

| Path | Covers |
| --- | --- |
| `model_prep/` | Model-prep statistics, device probes, merged-repo naming and round trips. |
| `test_build_context_review.py` | Large build-context files are flagged for review, `.git` excluded, and never fail a build. |
| `conftest.py` | Gives every trainer test a fake 40-CPU, 2-GPU host split. |
| `test_container_resources.py` | Per-GPU CPU and memory shares on fake hosts: fair disjoint core sets, NUMA, fallbacks, thread env. |
| `test_dataset_and_anonymizer_flow.py` | Requested-dataset whitelist validation, field propagation and model anonymisation. |
| `test_downloader_image_cache.py` | Image-model cache classification, validation and atomic replacement, without network. |
| `test_gpu_blacklist.py` | Withdrawn GPUs stay out of availability and job starts for the life of the process. |
| `test_gpu_dcgm.py` | Parsing of `dcgmi health` output. |
| `test_gpu_health.py` | NVML fallback checks: ECC, NVLink and Xid. |
| `test_gpu_monitor_startup.py` | The GPU monitor starts with the trainer app. |
| `test_gpu_throttle.py` | Clock-throttle rules and the fault marker in training logs. |
| `test_image_build_cache.py` | Miner image builds reuse the layer cache unless `TRAINER_IMAGE_BUILD_NO_CACHE` is set. A build on a too-old layer is stopped and run again without the cache. The cache is kept between jobs and emptied by age or disk use. The build timeout default and override. |
| `test_image_build_cleanup.py` | With the cache off, builds use no cache and leave no intermediate containers. Cleanup waits for builds in progress. The build-cache prune follows `TRAINER_PRUNE_BUILD_CACHE`. |
| `test_job_checkpoints_isolation.py` | Training, reclaim and upload containers mount only their job's checkpoints directory, and the cache read-only. Path-like task ids and hotkeys are refused. Checkpoints cleanup keeps live and recently written task directories. |
| `test_job_state_started_at.py` | `started_at` is refreshed when a training container starts. |
| `test_model_prep_quant_extractor.py` | Model-prep extractor choice for compression tasks. Marked `gpu`. |
| `test_output_reclaim.py` | Output reclaim and job-directory clear container specs and runner against a fake Docker client. |
| `test_output_reclaim_docker.py` | Output reclaim against real containers. Skipped without Docker or the images. |
| `test_quant_calibration.py` | The calibration file is written for the miner, and a job that cannot write it fails without starting a container. |
| `test_quant_decode_job.py` | Freeform decode job against fake snapshot, Hugging Face, Docker and storage backends. |
| `test_quant_decode_output_check.py` | Decoded-output check on hand-built safetensors files. |
| `test_quant_decode_rerun.py` | Decode re-run CLI: stored outcome and exit codes. |
| `test_quant_decode_upload_retry.py` | Background retry of a decoded upload: resume, retry window, ownership, restart and the startup sweep. |
| `test_quant_decode_job_lock.py` | Per-job decode lock: one holder at a time, in one process and across processes. |
| `test_quant_decode_sandbox.py` | Decoder sandbox container specs and phase runner against a fake Docker client. |
| `test_quant_decode_workdir_docker.py` | Sandbox phases against real containers: ownership, mounts and cleanup. Skipped without Docker or the images. |
| `test_quant_train_contract.py` | Compression inputs reach the miner container, and the check, upload and decode sequence holds. |
| `test_quant_upload_check.py` | Pre-upload manifest check: identity, sizes, symlinks, size cap and pruning. |
| `test_startup_whole_volume_containers.py` | On startup, training containers that mount the whole checkpoints volume are removed and their jobs failed. |
| `test_telemetry_vector_handler.py` | The Vector log handler never raises when its sink is absent. |
| `test_trainer_cleanup_scope.py` | Stale-container cleanup removes only the trainer's prefixed containers. |
| `test_trainer_env_load_order.py` | `.trainer.env` is loaded before settings are read, and the process environment wins. |
| `test_trainer_get_task_type.py` | Task-type routing for text, image and compression requests, including a GRPO dataset type with rollout fields. |
| `test_uploader_tokenizer_sanitize.py` | The uploader pushes outputs with a loadable tokenizer config. |
| `test_uploader_verbatim.py` | `UPLOAD_VERBATIM=1` uploads the root unpatched. Without it, subfolder detection and patching run. |

## See also

- [Trainer](../../trainer/README.md): the module under test.
- [Testing and linting](../../docs/developer.md#testing-and-linting): how to run the tests.
