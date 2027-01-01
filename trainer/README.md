# Trainer

The service that takes jobs from the validator, clones miner repositories, pulls their prebuilt images, runs them on GPUs, tracks job state and uploads the results.

## Contents

| Path | Purpose |
| --- | --- |
| `asgi.py` | FastAPI app factory, startup cleanup, GPU monitor start and service entrypoint. Loads `.trainer.env` before any project import. |
| `cleanup.py` | Background loop that fails overdue jobs, runs the cache cleaner and removes the trainer's stale containers. |
| `constants.py` | Docker images, volumes, resource defaults, container paths and compression-task limits. |
| `containers/` | Downloader, uploader, cache cleanup and requested-dataset cache. |
| `dataset_adapters.py` | Column adapters for text datasets. |
| `diffusion_dataset.py` | Arranges image datasets for diffusion training. |
| `auth.py` | Access check on every route: source IP in `ORCHESTRATOR_IPS` and the `X-Trainer-Auth` header equal to `TRAINER_API_KEY`. Both required. |
| `endpoints.py` | API routes the validator calls, including `POST /v1/trainer/cancel_training`, which stops a running training the validator no longer needs (a boss-round task cancelled once the crown is out of reach). |
| `host.py` | GPU inspection, repository cloning and Docker host helpers. |
| `host_resources.py` | Splits the host's cores and RAM into one equal share per GPU; every job container gets its GPUs' shares. |
| `image_prepull.py` | Background pre-pull of the prebuilt images the validator sends before a tournament starts. |
| `job_state.py` | Persisted job and model-prep state (`task_history.json`). |
| `model_artifacts.py` | Anonymous model directory names and identity scrubbing. |
| `model_prep/` | Model preparation and baseline statistics. |
| `monitoring/` | GPU monitor started with the trainer. `monitor.py` posts Discord alerts, fails trainings on the bad GPU and withdraws that GPU. `blacklist.py` keeps withdrawn GPUs out for the life of the process. `fault.py` stops their containers (and the containers of trainings the validator cancels). `health.py` is the NVML ECC, NVLink and Xid fallback. `dcgm.py` parses `dcgmi health` after `ops/trainer_ops/install_dcgm.sh` installs DCGM. `throttle.py` holds the clock-throttle rules. |
| `output_reclaim.py` | Gives a finished job's output directory to the trainer user before it is checked. |
| `job_checkpoints.py` | Each job's own directory on the checkpoints volume, the only part of it the job's containers mount. |
| `job_answers.py` | A side tournament job's own answers directory: written by its downloader, mounted read-only at `/answers` in its training container only (`ANSWERS_PATH=/answers/answers.json`). Used only when the request has `answers_url`. A request with `side_stage` also sets `SIDE_STAGE` (`if`, `maths` or `code`) in the training container's env, never as a flag. Miner rules: `docs/miner_cascade.md`. |
| `path_names.py` | The check that a task id or hotkey is one plain directory name. |
| `quant_calibration.py` | Fetches a task's calibration set and writes it into the cache volume for the miner. |
| `quant_decode/` | Sandbox that runs a freeform decoder, the decoded-output check and the re-run CLI. |
| `quant_upload_check.py` | Checks a compression task's output against its `quant_manifest.json` before upload. |
| `runtime.py` | Docker orchestration: download, model prep, image pull, training, upload, decode. |
| `telemetry.py` | Logging setup. |
| `training_config.py` | Writes training config files and reward function files. |
| `training_paths.py` | Paths used inside training containers. |

## Images

- The trainer never builds an image. Every job carries `prebuilt_image`, built before training on the image build box ([ops/image_builder/README.md](../ops/image_builder/README.md)), as `registry/repo@sha256:digest`.
- The trainer pulls it by digest while the job's data downloads, with the `IMAGE_REGISTRY_USERNAME` and `IMAGE_REGISTRY_PASSWORD` login. Layers come straight from the registry's bucket. A failed pull fails the job at the image stage with `Image pull failed: ...`.
- The image stays after the job, so the next job with the same image skips the pull.
- Before a text or compression tournament starts, the validator sends its ready images to `POST /v1/trainer/prepull_images` every prebuild cycle. `image_prepull.py` pulls each new ref in the background, `PREPULL_CONCURRENCY` at a time, and the request returns at once with each ref's state (`queued`, `pulling`, `pulled`, `failed`, `skipped_disk`). A pull is skipped while the Docker root has less than `PREPULL_MIN_FREE_DISK_GB` free, and no pre-pull starts while a job is pulling its own image (one already running finishes; a job never waits for a pre-pull). A failed or skipped ref is tried again when a later request names it. State is in memory; it never touches job state, and a job whose image is still being pre-pulled pulls it itself as usual.
- The trainer never prunes pre-pulled images. Once the Docker root falls below `PREPULL_MIN_FREE_DISK_GB` free, pre-pull is in effect off on that host, and the validator logs a warning once per trainer per tournament. Ops should prune old `god/trainers` images on each trainer between tournaments.
- Before every compression job, files over `QUANT_LARGE_FILE_REVIEW_BYTES` in the clone are logged as `[REVIEW] ...`. This never fails the job.

## CPU and memory shares

`host_resources.py` reads the host once per trainer process: the CPUs the trainer may use, their hyperthread siblings, RAM, and each GPU's local CPUs (`nvidia-smi` bus id, then `/sys/bus/pci/devices/<bdf>/local_cpulist`). If `nvidia-smi` fails, the GPU count comes from `/proc/driver/nvidia/gpus` and the split is even.

- Each GPU owns an equal set of whole physical cores. GPUs on separate NUMA domains take cores from their own domain; when the affinity is missing, overlapping or too uneven for equal shares, the cores are split evenly in order.
- `HOST_CPU_RESERVE_FRACTION` of the cores (at least one) and `HOST_MEMORY_RESERVE_FRACTION` of RAM (at least `HOST_MEMORY_RESERVE_MIN_GB`) stay with the host. The lowest cores are the ones kept.
- A job with N GPUs gets N shares: `cpuset_cpus` for the union of their cores, N memory shares as `mem_limit`, and the thread-pool variables (`THREAD_ENV_VARS`) set to one GPU's share (one process per GPU). A pinned job has no CFS quota on top.
- Training, image training and model prep get the full share. The job's downloader, requested-dataset download, uploader and freeform decode run on the same cores, inside the job's GPU reservation (decode keeps its `DECODE_CPUS` quota). Cache cleanup and output reclaim are not pinned.
- The host reserve is only cores no job is given: the trainer, dockerd and the unpinned containers may still run on any core.
- When the GPUs' NUMA domains cannot give equal local shares (e.g. both GPUs on one socket of a two-socket host), the even split is fair but not local.
- A host with fewer physical cores than GPUs is shared by quota (`nano_cpus`) instead.

The split is logged once at the first job (`Host split: ...`) and per container (`Allocating GPUs [...]`).

## Cleanup

Every 10 minutes `cleanup.py` removes created or exited containers older than `STALE_CONTAINER_MAX_AGE_HOURS`, with their anonymous volumes. It touches only containers whose names start with one of `TRAINER_CONTAINER_NAME_PREFIXES`. Other containers and all named volumes are left alone.

A training job's stale timeout runs from `started_at`, which is set when the job is accepted and refreshed when its container starts.

## Compression jobs

A compression job runs a `QuantFixedTask` or a `QuantFreeformTask`. Its uploaded bytes are its score (freeform) or its served model (fixed). The trainer uploads exactly the files the miner declared and changes none of them. The miner-facing contract is in the [compression guide](../docs/miner_compression.md).

| Step | What happens |
| --- | --- |
| Inputs | Fixed tasks get `--quant-spec` and `QUANT_SPEC`. `QUANT_TARGET` and `QUANT_CALIBRATION_PATH` are set on every compression job; the calibration file carries the reference losses. |
| Reclaim | `reclaim_output_dir` chowns the output directory to the trainer user. |
| Check | `check_quant_output` validates the manifest, sizes and file types, and deletes unlisted files. |
| Upload | The uploader runs with `UPLOAD_VERBATIM=1` and uploads the output root unmodified. |
| Decode | Freeform only: `quant_decode/job.py` runs after the upload, inside the job's GPU slot. |

Any rejection by the check (`quant output rejected: ...`) is a training failure with no upload and no decode. The size cap is `QUANT_ARTIFACT_MAX_BYTES_MULTIPLIER` x the base model's bf16 bytes. It is skipped, with a warning, when the base model is unreadable.

The decode outcome is stored on `TrainerTaskLog.quant_decode` and never changes training success. When the network keeps failing the upload of the decoded files, the job still finishes: the outcome is `upload_pending` and the trainer retries the upload in the background, also across a restart. `cleanup.py` extends the stale deadline of such jobs by `QUANT_DECODE_GRACE_MINUTES`. See [`quant_decode/README.md`](quant_decode/README.md).

<details>
<summary>Output ownership</summary>

The miner's container runs as root with every capability dropped, so its output is root-owned and a non-root trainer cannot prune it.

- `reclaim_output_dir` runs one container from the uploader image as root, with only `CHOWN`, `DAC_READ_SEARCH` and `FOWNER`, no network and a read-only root.
- Its fixed command is `chown -R -P` to the trainer's uid:gid, then `chmod -R u+rwX`. Symlinks are never followed, and chown clears setuid and setgid bits.
- Only the job's own directory of the checkpoints volume is mounted. An output or task directory that is a symlink is rejected.
- Before a job's training container starts, `clear_job_checkpoints` empties that directory with one container of the same kind (`DAC_OVERRIDE` and `FOWNER` only), so a new attempt never meets files of an earlier one.
- On startup the trainer removes any training container that mounts the whole checkpoints volume and fails its job.
- A reclaim that cannot run (image missing, or a timeout after `OUTPUT_RECLAIM_TIMEOUT_SECONDS`) fails the job without upload.
- A file the trainer cannot reach after the reclaim makes the check reject the output (`output not accessible to the trainer`).

</details>

## See also

- [Running a trainer](../docs/developer.md#running-a-trainer): setup and configuration.
- [How your code runs](../docs/miner.md#how-your-code-runs): the container contract miners see.
