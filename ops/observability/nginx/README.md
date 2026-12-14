# Observability nginx

`nginx.conf` runs as `loki-gateway`, the only way in to the training Loki (port `3101`):

- `POST /loki/api/v1/push` needs the trainers' `LOKI_USERNAME`/`LOKI_PASSWORD`. `.htpasswd` is written from `.vali.env` by `task loki-htpasswd` (`ops/observability/write_loki_htpasswd.sh`), which every task that starts the gateway runs first. `LOKI_PASSWORD` in `.vali.env` is the source of truth: trainers' `.trainer.env` must carry the same value.
- The public may only `GET` the query endpoints: `query`, `query_range`, `labels`, `label/<name>/values`, `series`, `index/stats` and `tail`.
- Everything else returns `403`.

`.htpasswd` is generated and git-ignored. The gateway mounts it with `create_host_path: false`, so `docker compose up` fails if it is missing rather than creating a directory in its place.
