"""GPU batch job: embedding near-duplicate scan of miners' answers against the drawn pool questions (side tournament step 9).

Usage:
    python -m ops.tools.side_tournament.scan_embed --pool pool.json --answers HOTKEY=answers.json [HOTKEY=answers.json ...] \
        --out flagged.json [--threshold 0.85] [--model BAAI/bge-m3]

pool.json is a list of {"id", "question"}; each answers file is a cleaned list of {"id", "completion"}.
Writes {hotkey: {"flagged_ids": [...], "max_cosine_threshold": t}} . Run on a GPU box; needs sentence-transformers.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from validator.side_tournament.scan import EMBED_BATCH_SIZE
from validator.side_tournament.scan import EMBED_THRESHOLD
from validator.side_tournament.scan import embed_scan


# PLACEHOLDER (D5): an open embedder with an 8k-token context, so a 512-token chunk is never truncated. Not evaluated yet;
# pick the final model on the paraphrase set with scan.evaluate_threshold.
EMBED_MODEL_NAME = "BAAI/bge-m3"


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = EMBED_MODEL_NAME, device: str = "cuda"):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, device=device)
        self._model.max_seq_length = 1024

    def embed(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(texts, batch_size=EMBED_BATCH_SIZE, normalize_embeddings=True, convert_to_numpy=True)


def run(pool_path: Path, answers: dict[str, Path], out_path: Path, threshold: float, model_name: str) -> dict:
    questions = [row["question"] for row in json.loads(pool_path.read_text())]
    embedder = SentenceTransformerEmbedder(model_name)
    question_emb = embedder.embed(questions)
    result = {}
    for hotkey, path in answers.items():
        rows = json.loads(path.read_text())
        flagged = embed_scan(rows, embedder, question_emb, threshold)
        result[hotkey] = {"rows_scanned": len(rows), "flagged_ids": flagged, "threshold": threshold, "model": model_name}
    out_path.write_text(json.dumps(result))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--answers", nargs="+", required=True, help="HOTKEY=path pairs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=EMBED_THRESHOLD)
    parser.add_argument("--model", default=EMBED_MODEL_NAME)
    args = parser.parse_args()
    answers = {}
    for item in args.answers:
        hotkey, _, path = item.partition("=")
        answers[hotkey] = Path(path)
    run(args.pool, answers, args.out, args.threshold, args.model)


if __name__ == "__main__":
    main()
