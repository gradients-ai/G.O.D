# Image build box

Builds the image of every training job before training and serves it to the trainers, which never build. Images for a text or compression tournament are prebuilt before it starts (see Prebuild); participants' images not prebuilt are built when the tournament starts; any other training row (a benchmark) gets its image built the first time it is scheduled.

## Contents

| Path | Purpose |
| --- | --- |
| `docker-compose.yml` | Zot (the registry) and Woodpecker (server and agent). |
| `zot-config.template.json` | Zot settings: bucket storage (128 MB upload parts: Zot uploads a layer over one connection, and bigger parts make it faster), pull redirects, users, retention. `setup.sh` fills it in from `.env`. |
| `buildkitd.toml` | BuildKit settings for the `god` builder: build cache limits. |
| `woodpecker.yml` | The build recipe. `setup.sh configure-repo` commits it to the snapshot repo as `.woodpecker.yml`. |
| `setup.sh` | Sets up or updates the box, renews its certificate, configures the snapshot repo. |
| `configure_repo.py` | The `configure-repo` step: Woodpecker repo settings and secret, and the recipe commit. |
| `env.example` | Every setting the box reads. |

## Pipeline

```
validator (validator/tournament/image_builds.py)     image build box
  tournament active: one row per participant's code    Woodpecker: queue, runs, logs
  and Dockerfile variant (tournament_images); other    BuildKit "god": builds, layer cache
  training rows add theirs when first scheduled
  snapshot the commit to t/<tournament>/<source>       Zot: registry on a bucket
  in the snapshot repo (deleted once built)
  start a Woodpecker build  ----------------------->   clone snapshot, buildx build, push
  poll, then read the digest from Zot  <------------   god/trainers:<tournament>-<source>-<variant>
  failed: classify, rebuild from the same snapshot  ->   (up to 2 more pipelines)
scheduler: ready -> prebuilt_image, building -> hold the row, failed -> hold or fail the row
trainer: pull <registry>/god/trainers@sha256:..., layers straight from the bucket
```

- Text and compression build the text Dockerfile. Image tournaments build both image Dockerfiles when present.
- All images share one registry repository, so layers participants have in common are uploaded and stored once.
- The box has no GPU: build steps cannot reach one, so a Dockerfile step that needs a GPU fails the build ([docs/miner.md](../../docs/miner.md#how-your-code-runs)).
- The same code is built once per tournament, whoever it is for. Another tournament (or a prebuild) with the same repo, commit and variant within 24 hours reuses that image (`tournament_images.reused_from_scope`); code without a pinned commit is never reused, and a donor being rebuilt after a failure is not waited on (this scope builds its own). The recipe tries the build three times, and a failed build can be rebuilt (see [Failed builds](#failed-builds)); images are deleted `IMAGE_RETENTION_HOURS` after push (default 192, so a prebuilt image outlives its tournament); a build still running 4 hours after it started is handled as a failed build (see below), so it does not hold a build slot; a snapshot branch is deleted once its images are built.
- Builds start boss first, then tournament rows, then prebuild rows, oldest first, and only while fewer than the validator's `IMAGE_BUILD_MAX_OUTSTANDING` (default 3, match `IMAGE_BUILD_CONCURRENCY`) are building. Woodpecker holds no queue, so a boss image queued later still goes next.

## Prebuild

`validator/tournament/image_prebuild.py` queues images in the scope `pre-<type>-<YYYYMMDD>` before each text and compression tournament (not for a paused type, nor while one of the type is pending or active):

- the boss, from 12 hours before the start (rechecked hourly; skipped while its commit is unknown);
- the entrants of the last 4 completed tournaments of the type, asked once for their repository and commit from 1 hour before the start. Only GitHub repository URLs with 40-hex commits; at most 2 sources per hotkey and 25 per scope, newest tournament's entrants first.

They build behind every tournament row, except one a running tournament's row is waiting on, which builds with the tournament rows. At the start the tournament reuses them. A commit changed at enrolment is built then as usual, and the validator logs `Prebuilt image not used for <hotkey>: commit changed <old>-><new>`.

## Failed builds

The validator classifies each failed pipeline from its status, its failing step and the tail of that step's log (`classify_build_failure` in `validator/tournament/image_builds.py`, where the log patterns are listed):

| Class | Meaning | Rebuilt | Training rows |
| --- | --- | --- | --- |
| `infra` | Our side: pipeline killed, cancelled or errored, no step started, network, DNS or registry errors (also inside a `RUN` step), a full disk, the validator's 4-hour deadline (the old pipeline is cancelled before the rebuild), a successful build whose tag the registry does not serve. | Up to 2 times, from the same snapshot and Dockerfile. | Held (pending) for 2 hours, then failed. |
| `unknown` | No known signature, a `RUN` killed with exit code 137 (out of memory, or the submission), or the log could not be read. | Up to 2 times. | Held for 2 hours, then failed. |
| `code` | The submission: a missing Dockerfile, a Dockerfile that does not parse, a `COPY` of a path the repo does not have, a `RUN` step that fails with no network error in the same attempt, a missing base image. | Never. | Held for 2 hours, then failed (a person checks first: a `code` failure can still be ours, e.g. a check that needs a GPU, which the build box has none of). |

While it is rebuilt the row stays `building`, with `rebuild_attempts` counting the new pipelines and `error` holding the failure that caused the rebuild. A failed row has `failure_class` set; the first line of `error` is the summary (`[infra] build #358 ended: failure (step build-and-push, exit 1); matched "i/o timeout"; rebuilt 2 times`), followed by the last lines of the log.

Control characters are removed from the stored log tail. If the row cannot be written with the tail, it is written with the summary line only.

The 2-hour hold runs from the moment the image failed (the row's `updated_at`), not from when a training row first needs it. A training row that reaches a failed image more than 2 hours after the failure (a later task of the same tournament with the same repo and commit, including the boss's) is failed on its first pass, whatever the class. So a failure that nobody retried keeps failing that participant's later rows at once, until its image row is deleted.

To retry a failed image, delete its `tournament_images` row while its training rows are held. The scheduler queues a fresh build from the participant's registered repo and commit on its next pass.

## Setup

1. Create a private snapshot repo on GitHub with a read-write token, a GitHub OAuth app (callback `https://<BUILD_BOX_HOST>/authorize`), and a bucket with a key limited to it.
2. On a box with Docker (ports 80, 443, 5000 open), copy this directory, fill `.env` from `env.example` and run `./setup.sh` as root.
3. Log in at `https://<BUILD_BOX_HOST>`, create an API token (User settings, CLI & API), set `WOODPECKER_TOKEN` in `.env` and run `./setup.sh configure-repo`. It prints the repo id.
4. Validator: apply the migrations (`task dbup`) before deploying a validator version that needs them (the image gate reads the new `tournament_images` columns, so on the old schema nothing is scheduled), and set the `IMAGE_BUILD_*` settings ([developer guide](../../docs/developer.md#validator-valienv)). Trainers: set `IMAGE_REGISTRY_USERNAME` and `IMAGE_REGISTRY_PASSWORD` (`trainer` and `state/trainer.pass`).
