# Validator infrastructure

Clients for the external systems the validator uses, and the repository review and duplicate detection that call them.

## Contents

| Path | Purpose |
| --- | --- |
| `cache.py` | Local Hugging Face cache and temp file cleanup. |
| `cache_policy.py` | Cache size limits, lookup windows and the cleanup interval. |
| `claude_sandbox.py` | Limits for the Claude review agents (code review, duplicate detection, diff report): a minimal environment, a hook that denies any tool call outside the checkout, and, on transient API errors or a 400 rejected request, a move to the next model in `LLM_REVIEW_FALLBACK_MODELS` (transient errors also retry with backoff). Failed queries raise `ReviewQueryError` with the model, API error and CLI stderr tail. |
| `challenger_code_review.py` | Code review of a round 2 entrant's repository. Image entrants get the `image_rules` of the configuration as well. |
| `challenger_code_review_config.json` | Configuration of that review. |
| `challenger_dependency_review.py` | Collects an entrant's third-party dependencies for the code review. |
| `content_service.py` | Signed requests to the content and inference services. |
| `dstack_client.py` | Async client for the dstack HTTP API, used by training and evaluation. |
| `fal_client.py` | Fal image generation client. |
| `llm.py` | Chat completion helpers, including reasoning removal. |
| `minio_client.py` | S3-compatible storage client. `parse_s3_url` reads virtual-host and path-style URLs. |
| `models.py` | Chat message models. |
| `organic_dstack.py` | Chain-free dstack helpers for organic training. |
| `repo_dedup.py` | Detects functionally equivalent tournament submissions. |
| `repo_dedup_config.json` | Configuration of the duplicate detection. |
| `retries.py` | Retry decorators. |
| `service_constants.py` | Service endpoints, bucket names and shared field names. |
| `trainer_auth.py` | The `X-Trainer-Auth` header (from `TRAINER_API_KEY`) sent on every request to a trainer. |
| `substrate.py` | Substrate query helper. |

## See also

- [Fair play and review](../../docs/miner.md#fair-play-and-review): the review and duplicate rules as a miner sees them.
- [Setup](../../docs/developer.md#setup): installation and env files.
