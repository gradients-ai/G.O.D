"""GPU batch job: embedding near-duplicate scan of miners' answers against the drawn pool questions (side tournament step 9).

The validator runs it as one pod per tournament on the GRPO evaluator image (validator/side_tournament/embed_job.py):

    python -m ops.tools.side_tournament.scan_embed --from-env

The job is the JSON in the SIDE_EMBED_SCAN_JOB env var: {"pool_url", "answers": {hotkey: url}, "threshold", "model"}, every url
presigned. pool_url is a list of {"id", "question"}; each answers url is a cleaned list of {"id", "completion"}. The result is
written to the evaluator's results file (/aplp/evaluation_results.json), which the remote eval backends read back:

    {"model", "threshold", "miners": {hotkey: {"rows_scanned", "flagged_ids", "max_similarity", "flagged_similarity"}}}

A miner whose answers cannot be read gets {"error": "..."} instead, and the others are still scanned.

By hand, on any GPU box:

    python -m ops.tools.side_tournament.scan_embed --pool pool.json --answers HOTKEY=answers.json [HOTKEY=answers.json ...] \\
        --out result.json [--threshold 0.85] [--model BAAI/bge-m3]

Needs torch and transformers (both in the GRPO evaluator image). Nothing here is logged but counts: never the urls.
"""

import argparse
import json
import os
import urllib.request
from pathlib import Path

import numpy as np

from core.constants.docker import SIDE_EMBED_SCAN_JOB_ENV
from validator.side_tournament.scan import EMBED_BATCH_SIZE
from validator.side_tournament.scan import EMBED_THRESHOLD
from validator.side_tournament.scan import embed_scan_scores
from validator.tasks.datasets.constants import CONTAINER_EVAL_RESULTS_PATH


# PLACEHOLDER (D5 default, waits on WanderingWeights): an open embedder with an 8k-token context, so a 512-token chunk is
# never truncated. Not evaluated yet; pick the final model on the paraphrase set with scan.evaluate_threshold.
EMBED_MODEL_NAME = "BAAI/bge-m3"
EMBED_MAX_TOKENS = 1024
DOWNLOAD_TIMEOUT_SECONDS = 600


class TransformersEmbedder:
    """Dense embeddings with plain transformers (the evaluator image has no sentence-transformers). CLS pooling and L2
    normalisation, as bge-m3's dense head does; another embedder needs its own pooling here."""

    def __init__(self, model_name: str = EMBED_MODEL_NAME, device: str = "cuda"):
        import torch
        from transformers import AutoModel
        from transformers import AutoTokenizer

        self._torch = torch
        self._device = device
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16).to(device).eval()

    def embed(self, texts: list[str]) -> np.ndarray:
        torch = self._torch
        out = []
        with torch.inference_mode():
            for start in range(0, len(texts), EMBED_BATCH_SIZE):
                batch = self._tokenizer(
                    texts[start : start + EMBED_BATCH_SIZE],
                    padding=True,
                    truncation=True,
                    max_length=EMBED_MAX_TOKENS,
                    return_tensors="pt",
                ).to(self._device)
                cls = self._model(**batch).last_hidden_state[:, 0]
                out.append(torch.nn.functional.normalize(cls.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1), dtype=np.float32)


def scan_miners(pool_rows: list[dict], answers: dict[str, list[dict] | str], embedder, threshold: float, model_name: str) -> dict:
    """The job's result. answers maps a hotkey to its cleaned rows, or to an error string when they could not be read."""
    question_emb = embedder.embed([row["question"] for row in pool_rows])
    miners: dict[str, dict] = {}
    for hotkey, rows in answers.items():
        if isinstance(rows, str):
            miners[hotkey] = {"error": rows}
            continue
        scores = embed_scan_scores(rows, embedder, question_emb)
        flagged = {row_id: score for row_id, score in scores.items() if score >= threshold}
        miners[hotkey] = {
            "rows_scanned": len(rows),
            "flagged_ids": list(flagged),
            "max_similarity": max(scores.values(), default=0.0),
            "flagged_similarity": flagged,
        }
    return {"model": model_name, "threshold": threshold, "miners": miners}


def _fetch_json(url: str):
    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:  # noqa: S310 - presigned https url
        return json.loads(response.read())


def run_job(job: dict, embedder=None) -> dict:
    threshold = float(job.get("threshold", EMBED_THRESHOLD))
    model_name = job.get("model") or EMBED_MODEL_NAME
    pool_rows = _fetch_json(job["pool_url"])
    answers: dict[str, list[dict] | str] = {}
    for hotkey, url in job["answers"].items():
        try:
            rows = _fetch_json(url)
            if not isinstance(rows, list) or not all(isinstance(r, dict) and "id" in r and "completion" in r for r in rows):
                raise ValueError("not a list of {id, completion}")
            answers[hotkey] = rows
        except Exception as e:  # noqa: BLE001 - one unreadable file must not lose the other miners' scan
            answers[hotkey] = f"answers unreadable: {type(e).__name__}"
    return scan_miners(pool_rows, answers, embedder or TransformersEmbedder(model_name), threshold, model_name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-env", action="store_true", help=f"read the job from {SIDE_EMBED_SCAN_JOB_ENV}")
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--answers", nargs="+", default=[], help="HOTKEY=path pairs")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--threshold", type=float, default=EMBED_THRESHOLD)
    parser.add_argument("--model", default=EMBED_MODEL_NAME)
    args = parser.parse_args()
    if args.from_env:
        result = run_job(json.loads(os.environ[SIDE_EMBED_SCAN_JOB_ENV]))
        out = Path(CONTAINER_EVAL_RESULTS_PATH)
        out.parent.mkdir(parents=True, exist_ok=True)
    else:
        if not (args.pool and args.out and args.answers):
            parser.error("--pool, --answers and --out are required without --from-env")
        paths = dict(item.partition("=")[::2] for item in args.answers)
        answers = {hotkey: json.loads(Path(path).read_text()) for hotkey, path in paths.items()}
        result = scan_miners(
            json.loads(args.pool.read_text()), answers, TransformersEmbedder(args.model), args.threshold, args.model
        )
        out = args.out
    out.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
