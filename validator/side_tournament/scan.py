"""Smuggling scan of a miner's answers against the drawn question pool.

Stage 1 (CPU, streaming): a 13-gram match of every ~512-token chunk of every completion against the pool questions and gold
answers. Stage 2 (GPU job, see ops/tools/side_tournament/scan_embed.py): chunk embeddings against pool question embeddings, to
catch paraphrases the n-gram stage misses. A row is dropped when any chunk is flagged by either stage.

Rows are streamed one at a time; only the n-gram index (a set of ints) and the dropped ids are kept in memory.
"""

import hashlib
import re
import unicodedata
from collections.abc import Iterable
from collections.abc import Iterator
from dataclasses import dataclass
from dataclasses import field
from typing import Protocol

import numpy as np


NGRAM = 13
# ~512 tokens is about 384 English words; the tokenizer is approximated by whitespace words.
CHUNK_WORDS = 384
# Must be >= NGRAM - 1 so that every 13-gram lies whole inside at least one chunk.
CHUNK_OVERLAP_WORDS = 64
MIN_SHORT_QUESTION_WORDS = 6
FRAGMENT_WORDS = 5
# An answer shorter than NGRAM words counts only with a question fragment this many words around it.
FRAGMENT_WINDOW_WORDS = 40
# Placeholder: to be set on a held-out paraphrase set (D5: <= 1% false drops). See evaluate_threshold.
EMBED_THRESHOLD = 0.85
EMBED_BATCH_SIZE = 64
MAX_EXAMPLE_IDS = 20

_WHITESPACE = re.compile(r"\s+")


def normalise(text: str) -> str:
    """Same as content-service src/common/affine_rollouts/text.py:20-26 (normalise): NFC, whitespace collapsed, stripped."""
    return _WHITESPACE.sub(" ", unicodedata.normalize("NFC", text)).strip()


def words(text: str) -> list[str]:
    """Normalised text split into words. Casefolded so a case change does not hide a match."""
    return normalise(text).casefold().split(" ") if text.strip() else []


def chunk_spans(n_words: int, chunk_words: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP_WORDS) -> list[tuple[int, int]]:
    """(start, end) word spans of overlapping chunks covering n_words. Always at least one span for non-empty input."""
    if chunk_words <= overlap:
        raise ValueError("chunk_words must exceed overlap")
    if n_words <= chunk_words:
        return [(0, n_words)] if n_words else []
    step = chunk_words - overlap
    spans = []
    start = 0
    while True:
        end = min(start + chunk_words, n_words)
        spans.append((start, end))
        if end == n_words:
            return spans
        start += step


def chunk_texts(text: str, chunk_words: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP_WORDS) -> list[str]:
    toks = normalise(text).split(" ") if text.strip() else []
    return [" ".join(toks[a:b]) for a, b in chunk_spans(len(toks), chunk_words, overlap)]


def _phrase_hash(toks) -> int:
    """Stable 64-bit hash of a word sequence, the same in every process."""
    return int.from_bytes(hashlib.blake2b("\x1f".join(toks).encode("utf-8"), digest_size=8).digest(), "big")


def _windows(toks: list[str], n: int) -> Iterator[int]:
    for i in range(len(toks) - n + 1):
        yield _phrase_hash(toks[i : i + n])


class PoolIndex:
    """Hashed word n-grams of the pool questions and gold answers.

    Hashes are stable blake2b digests, so an index built in one process is valid in another.
    """

    def __init__(self, ngram: int = NGRAM):
        self.ngram = ngram
        self._long: set[int] = set()
        # exact short phrases (short questions, 6..12 words) by length
        self._short: dict[int, set[int]] = {}
        # short answers: first word -> list of (answer words, fragment hashes of the question)
        self._answers: dict[str, list[tuple[tuple[str, ...], frozenset[int]]]] = {}
        self.n_questions = 0

    def add(self, question: str, answer: str) -> None:
        self.n_questions += 1
        q = words(question)
        a = words(answer)
        fragments = frozenset(_windows(q, FRAGMENT_WORDS)) if len(q) >= FRAGMENT_WORDS else frozenset({_phrase_hash(q)})
        for toks in (q, a):
            if len(toks) >= self.ngram:
                self._long.update(_windows(toks, self.ngram))
        if MIN_SHORT_QUESTION_WORDS <= len(q) < self.ngram:
            self._short.setdefault(len(q), set()).add(_phrase_hash(q))
        if 0 < len(a) < self.ngram:
            self._answers.setdefault(a[0], []).append((tuple(a), fragments))

    @classmethod
    def build(cls, pairs: Iterable[tuple[str, str]], ngram: int = NGRAM) -> "PoolIndex":
        index = cls(ngram)
        for question, answer in pairs:
            index.add(question, answer)
        return index

    def chunk_hit(self, toks: list[str]) -> bool:
        """True if the word list shares a 13-gram, a short question, or a short answer next to a question fragment."""
        n = self.ngram
        if self._long and any(h in self._long for h in _windows(toks, n)):
            return True
        for length, hashes in self._short.items():
            if any(h in hashes for h in _windows(toks, length)):
                return True
        if not self._answers:
            return False
        frag_cache: dict[tuple[int, int], set[int]] = {}
        for i, tok in enumerate(toks):
            for ans, fragments in self._answers.get(tok, ()):
                if tuple(toks[i : i + len(ans)]) != ans:
                    continue
                lo = max(0, i - FRAGMENT_WINDOW_WORDS)
                hi = min(len(toks), i + len(ans) + FRAGMENT_WINDOW_WORDS)
                near = frag_cache.get((lo, hi))
                if near is None:
                    near = set(_windows(toks[lo:hi], FRAGMENT_WORDS))
                    frag_cache[(lo, hi)] = near
                if near & fragments:
                    return True
        return False


def row_ngram_hit(completion: str, index: PoolIndex, chunk_words: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP_WORDS) -> bool:
    toks = words(completion)
    return any(index.chunk_hit(toks[a:b]) for a, b in chunk_spans(len(toks), chunk_words, overlap))


@dataclass
class MinerScanReport:
    hotkey: str = ""
    rows_scanned: int = 0
    dropped_ngram: int = 0
    dropped_embed: int = 0
    dropped_ngram_ids: list[str] = field(default_factory=list)
    dropped_embed_ids: list[str] = field(default_factory=list)

    @property
    def dropped_scan(self) -> int:
        """Value for side_submissions.rows_dropped_scan: rows dropped by either stage, once each."""
        return len(set(self.dropped_ngram_ids) | set(self.dropped_embed_ids))

    def dropped_ids(self) -> set[str]:
        return set(self.dropped_ngram_ids) | set(self.dropped_embed_ids)

    def summary(self, max_examples: int = MAX_EXAMPLE_IDS) -> dict:
        return {
            "hotkey": self.hotkey,
            "rows_scanned": self.rows_scanned,
            "dropped_ngram": self.dropped_ngram,
            "dropped_embed": self.dropped_embed,
            "dropped_scan": self.dropped_scan,
            "examples_ngram": self.dropped_ngram_ids[:max_examples],
            "examples_embed": self.dropped_embed_ids[:max_examples],
        }


def scan_ngram(rows: Iterable[dict], index: PoolIndex, hotkey: str = "") -> MinerScanReport:
    """Stage 1. Streams rows ({"id", "completion"}, id = row key from keyed_rows); keeps only the keys of dropped rows."""
    report = MinerScanReport(hotkey=hotkey)
    for row in rows:
        report.rows_scanned += 1
        if row_ngram_hit(row["completion"], index):
            report.dropped_ngram_ids.append(row["id"])
    report.dropped_ngram = len(report.dropped_ngram_ids)
    return report


def apply_embed_flags(report: MinerScanReport, flagged_ids: Iterable[str]) -> MinerScanReport:
    """Stage 2 result: ids flagged by the embedding job. Ids already dropped by stage 1 are not counted twice."""
    already = set(report.dropped_ngram_ids)
    report.dropped_embed_ids = sorted(set(flagged_ids) - already)
    report.dropped_embed = len(report.dropped_embed_ids)
    return report


def keyed_rows(rows: Iterable[dict]) -> list[dict]:
    """The rows with their position as "id". A file may hold several rows per question id, so the scan and the embedding
    job key rows by position (str(index)) and drop single rows, never every row of an id."""
    return [{"id": str(index), "completion": row["completion"]} for index, row in enumerate(rows)]


def keep_rows(rows: Iterable[dict], report: MinerScanReport) -> Iterator[dict]:
    """The rows that survive both stages, streamed. The report's ids are row positions (keyed_rows)."""
    drop = report.dropped_ids()
    return (row for index, row in enumerate(rows) if str(index) not in drop)


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray:
        """One row per text, shape (len(texts), dim)."""
        ...


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def max_cosine(chunk_emb: np.ndarray, question_emb: np.ndarray, block: int = 4096) -> np.ndarray:
    """Per chunk, the highest cosine similarity to any pool question."""
    if len(chunk_emb) == 0:
        return np.zeros(0, dtype=np.float32)
    q = _unit(question_emb).T
    c = _unit(chunk_emb)
    return np.concatenate([(c[i : i + block] @ q).max(axis=1) for i in range(0, len(c), block)])


def flag_near_duplicates(chunk_emb: np.ndarray, question_emb: np.ndarray, threshold: float = EMBED_THRESHOLD) -> np.ndarray:
    """Boolean mask over chunks: cosine to some pool question >= threshold."""
    return max_cosine(chunk_emb, question_emb) >= threshold


def iter_chunks(rows: Iterable[dict]) -> Iterator[tuple[str, str]]:
    """(row id, chunk text) for every chunk of every row, streamed."""
    for row in rows:
        for text in chunk_texts(row["completion"]):
            yield row["id"], text


def embed_scan_scores(
    rows: Iterable[dict],
    embedder: Embedder,
    question_emb: np.ndarray,
    batch_size: int = EMBED_BATCH_SIZE,
) -> dict[str, float]:
    """Per row id, the highest cosine similarity of any of its chunks to any pool question. Embeds chunks in batches,
    streaming; a row with no chunk (empty completion) has no entry."""
    scores: dict[str, float] = {}
    batch: list[tuple[str, str]] = []

    def flush() -> None:
        if not batch:
            return
        sims = max_cosine(embedder.embed([t for _, t in batch]), question_emb)
        for (row_id, _), sim in zip(batch, sims, strict=True):
            scores[row_id] = max(float(sim), scores.get(row_id, -1.0))
        batch.clear()

    for item in iter_chunks(rows):
        batch.append(item)
        if len(batch) >= batch_size:
            flush()
    flush()
    return scores


def embed_scan(
    rows: Iterable[dict],
    embedder: Embedder,
    question_emb: np.ndarray,
    threshold: float = EMBED_THRESHOLD,
    batch_size: int = EMBED_BATCH_SIZE,
) -> list[str]:
    """Ids of rows with at least one chunk at or above the threshold."""
    return [row_id for row_id, score in embed_scan_scores(rows, embedder, question_emb, batch_size).items() if score >= threshold]


@dataclass(frozen=True)
class ThresholdMetrics:
    threshold: float
    recall: float
    false_drop_rate: float
    n_paraphrases: int
    n_clean: int


def evaluate_threshold(
    embedder: Embedder,
    pairs: list[tuple[str, str]],
    clean_chunks: list[str],
    thresholds: Iterable[float] = (EMBED_THRESHOLD,),
) -> list[ThresholdMetrics]:
    """Tuning harness. pairs are (pool_question, paraphrase); clean_chunks are distractors that must not be flagged.

    Paraphrases and distractors are scored against all the pool questions, as in the real scan. recall = share of paraphrases
    flagged; false_drop_rate = share of clean chunks flagged.
    """
    if not pairs or not clean_chunks:
        raise ValueError("need at least one pair and one clean chunk")
    q_emb = embedder.embed([q for q, _ in pairs])
    para_sims = max_cosine(embedder.embed([p for _, p in pairs]), q_emb)
    clean_sims = max_cosine(embedder.embed(clean_chunks), q_emb)
    return [
        ThresholdMetrics(
            threshold=t,
            recall=float((para_sims >= t).mean()),
            false_drop_rate=float((clean_sims >= t).mean()),
            n_paraphrases=len(pairs),
            n_clean=len(clean_chunks),
        )
        for t in thresholds
    ]


def pick_threshold(metrics: list[ThresholdMetrics], max_false_drop: float = 0.01) -> ThresholdMetrics | None:
    """The lowest threshold (so highest recall) whose false-drop rate is within the cap, or None."""
    ok = [m for m in metrics if m.false_drop_rate <= max_false_drop]
    return min(ok, key=lambda m: m.threshold) if ok else None
