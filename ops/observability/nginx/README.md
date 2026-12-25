# Observability nginx

`nginx.conf` runs as `loki-gateway`, the only way in to the training Loki (port `3101`):

- `POST /loki/api/v1/push` needs the trainers' `LOKI_USERNAME`/`LOKI_PASSWORD` (`.htpasswd`, written by `task deploy-observability-server` from `.vali.env`).
- The public may only `GET` the query endpoints: `query`, `query_range`, `labels`, `label/<name>/values`, `series`, `index/stats` and `tail`.
- Everything else returns `403`.

A second listener on port `3102` is not published and serves only the training Grafana's Loki datasource: `GET` on
the read endpoints Grafana uses, with no rate limit. Grafana's anonymous viewers reach Loki through the datasource
proxy, so the datasource must point here and never at `loki-training:3100`.

`task deploy-observability-server` runs `nginx -t` on the new config first, then restarts `loki-gateway` and
`grafana-training` so changes to their mounted config files take effect.

`.htpasswd` is generated and git-ignored.
