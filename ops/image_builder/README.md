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
scheduler: ready -> prebuilt_image, building -> hold the row, failed -> fail the row
trainer: pull <registry>/god/trainers@sha256:..., layers straight from the bucket
```

- Text and compression build the text Dockerfile. Image tournaments build both image Dockerfiles when present.
- All images share one registry repository, so layers participants have in common are uploaded and stored once.
- The box has no GPU: build steps cannot reach one, so a Dockerfile step that needs a GPU fails the build ([docs/miner.md](../../docs/miner.md#how-your-code-runs)).
- The same code is built once per tournament, whoever it is for. Another tournament (or a prebuild) with the same repo, commit and variant within 24 hours reuses that image (`tournament_images.reused_from_scope`); code without a pinned commit is never reused. A build is retried three times; images are deleted `IMAGE_RETENTION_HOURS` after push (default 192, so a prebuilt image outlives its tournament); a build still running 4 hours after it started is failed, so it does not hold a build slot; a snapshot branch is deleted once its images are built.
- Builds start boss first, then tournament rows, then prebuild rows, oldest first, and only while fewer than the validator's `IMAGE_BUILD_MAX_OUTSTANDING` (default 3, match `IMAGE_BUILD_CONCURRENCY`) are building. Woodpecker holds no queue, so a boss image queued later still goes next.

## Prebuild

`validator/tournament/image_prebuild.py` queues images in the scope `pre-<type>-<YYYYMMDD>` before each text and compression tournament (not for a paused type, nor while one of the type is pending or active):

- the boss, from 12 hours before the start (rechecked hourly; skipped while its commit is unknown);
- the entrants of the last 4 completed tournaments of the type, asked once for their repository and commit from 1 hour before the start. Only GitHub repository URLs with 40-hex commits; at most 2 sources per hotkey and 25 per scope, newest tournament's entrants first.

They build behind every tournament row, except one a running tournament's row is waiting on, which builds with the tournament rows. At the start the tournament reuses them. A commit changed at enrolment is built then as usual, and the validator logs `Prebuilt image not used for <hotkey>: commit changed <old>-><new>`.

## Setup

1. Create a private snapshot repo on GitHub with a read-write token, a GitHub OAuth app (callback `https://<BUILD_BOX_HOST>/authorize`), and a bucket with a key limited to it.
2. On a box with Docker (ports 80, 443, 5000 open), copy this directory, fill `.env` from `env.example` and run `./setup.sh` as root.
3. Log in at `https://<BUILD_BOX_HOST>`, create an API token (User settings, CLI & API), set `WOODPECKER_TOKEN` in `.env` and run `./setup.sh configure-repo`. It prints the repo id.
4. Validator: apply the migrations (`task dbup`) and set the `IMAGE_BUILD_*` settings ([developer guide](../../docs/developer.md#validator-valienv)). Trainers: set `IMAGE_REGISTRY_USERNAME` and `IMAGE_REGISTRY_PASSWORD` (`trainer` and `state/trainer.pass`).
