"""Smuggling scan of a miner's answers against the drawn question pool.

Stage 1 (CPU, streaming): a word n-gram match of every ~512-token chunk of every completion against the pool's text.
Stage 2 (GPU job, see ops/tools/side_tournament/scan_embed.py): chunk embeddings against pool question embeddings, to
catch paraphrases the n-gram stage misses. A row is dropped when any chunk is flagged by either stage.

Rows are streamed one at a time; only the n-gram index (a set of ints) and the dropped ids are kept in memory.

Cascade stages (build plan C10). Each stage's answers file is scanned against that stage's pool with the stage's settings
(STAGE_SCAN; see the note there on how far they are tuned):

    stage   pool text indexed (pool_texts)                  n-gram   boilerplate n-grams   short question / short answer rules
    maths   prompt + gold answer                            13       kept (none found)      on / on (the single-stage scan)
    if      prompt + constraint argument strings (kwargs)   13       dropped (df)           on / off
    code    statement legend + test inputs and outputs      13       dropped (df)           off / off
            + decoded literals and hidden-test phrases (decode_literals, test_inputs: a row's escapes, base64 pieces and
            number lists read, and 3 hidden-test inputs or small numeric tests of one pool question; W1-b case 6)
            + rare-word containment (rare_words: most of a pool statement's rare words in one window, so filler
            words, punctuation or reordering do not hide it) and ROT13, reversed, percent and hex forms of a row

"Boilerplate" n-grams are those in more than boilerplate_max_share of the stage's question texts (and at least
boilerplate_min_docs of them): "the first line contains a single integer n", the IF constraint templates ("your entire
response should be in english"). An honest answer that restates its own question shares them with many pool questions,
so they are not indexed (boilerplate_ngrams, build_stage_index).

The calls per stage, all before round 1 (every stage's answers file is submitted up front; the driver, C3):

    index = scan.build_stage_index(stage, pool_items, corpus_items)   # items: (prompt, extra) of the stage's pool
    report = scan.scan_ngram(scan.keyed_rows(rows), index, hotkey)    # rows: the stage's cleaned answers
    flagged = await embed_job.run_embedding_scan(tid, hotkey, survivors, scan.embed_pool_questions(stage, pool_rows),
                                                 psql_db, stage=stage)  # the stage's own ledger row and threshold
    scan.apply_embed_flags(report, flagged)
    -> side_sql.mark_side_answers_scanned(tid, hotkey, stage, report.dropped_scan, psql_db)
"""

import hashlib
import itertools
import json
import re
import unicodedata
from collections.abc import Iterable
from collections.abc import Iterator
from dataclasses import dataclass
from dataclasses import field
from typing import Protocol

import numpy as np

from validator.side_tournament import stages


NGRAM = 13
# ~512 tokens is about 384 English words; the tokenizer is approximated by whitespace words.
CHUNK_WORDS = 384
# Must be >= NGRAM - 1 so that every 13-gram lies whole inside at least one chunk.
CHUNK_OVERLAP_WORDS = 64
MIN_SHORT_QUESTION_WORDS = 6
# Code: a row holding this many distinct test inputs of one pool question is dropped (each input's first
# TEST_INPUT_MAX_WORDS words, inputs under TEST_INPUT_MIN_WORDS words not indexed). Tests shorter than the n-gram are
# otherwise invisible once written between other words (JSON keys); see StageScanConfig.test_inputs.
TEST_INPUT_MIN_WORDS = 4
TEST_INPUT_MAX_WORDS = 12
TEST_INPUT_MIN_HITS = 3
TEST_PAIR_MIN_NUMBERS = 3
_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")
FRAGMENT_WORDS = 5
# An answer shorter than NGRAM words counts only with a question fragment this many words around it.
FRAGMENT_WINDOW_WORDS = 40
# MINER-FACING: rare-word containment (code, StageScanConfig.rare_words). A pool question's rare statement words are the
# letter words of at least BAG_MIN_LETTERS letters in its legend found in at most BAG_MAX_DF_SHARE of the stage's question
# statements (names, objects, terms of that story); a row with BAG_MIN_SHARE of them (at least BAG_MIN_WORDS) within one
# window of BAG_WINDOW_WORDS words is dropped. It catches a statement with filler words, punctuation or line breaks put
# between its words, or reordered, which no 13-gram matches. Bot defaults, to be measured on the built set (T-CODE).
BAG_MIN_LETTERS = 4
BAG_MAX_DF_SHARE = 0.002
BAG_MIN_WORDS = 10
BAG_MIN_SHARE = 0.6
BAG_WINDOW_WORDS = 1024
_BAG_WORD = re.compile(rf"[^\W\d_]{{{BAG_MIN_LETTERS},}}")
# Placeholder: to be set on a held-out paraphrase set (D5: <= 1% false drops). See evaluate_threshold.
EMBED_THRESHOLD = 0.85
EMBED_BATCH_SIZE = 64
MAX_EXAMPLE_IDS = 20

_WHITESPACE = re.compile(r"\s+")
# Cyrillic and Greek letters that look like Latin ones (the common homoglyph swaps), folded after casefolding.
_CONFUSABLES = str.maketrans(
    {
        **dict(zip("аеорсухіјѕԁԛԝһк", "aeopcyxijsdqwhk", strict=True)),  # Cyrillic
        **dict(zip("αοριυχεκν", "aopiuxekv", strict=True)),  # Greek
    }
)


def normalise(text: str) -> str:
    """Same as content-service src/common/affine_rollouts/text.py:20-26 (normalise): NFC, whitespace collapsed, stripped."""
    return _WHITESPACE.sub(" ", unicodedata.normalize("NFC", text)).strip()


def words(text: str) -> list[str]:
    """Text split into words for the n-gram stage: NFKC (full-width and compatibility forms), casefolded, Cyrillic and
    Greek look-alikes folded to Latin, whitespace collapsed, so a case change or a homoglyph swap does not hide a match."""
    if not text.strip():
        return []
    folded = unicodedata.normalize("NFKC", text).casefold().translate(_CONFUSABLES)
    return _WHITESPACE.sub(" ", folded).strip().split(" ")


def bag_tokens(text: str) -> list[str]:
    """The letter words of at least BAG_MIN_LETTERS letters, folded as words() folds them (NFKC, casefold, look-alikes)."""
    folded = unicodedata.normalize("NFKC", text).casefold().translate(_CONFUSABLES)
    return _BAG_WORD.findall(folded)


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

    Hashes are stable blake2b digests, so an index built in one process is valid in another. skip holds n-gram hashes that
    are never indexed (a stage's boilerplate). short_questions: a pool question of MIN_SHORT_QUESTION_WORDS..ngram-1 words
    is matched whole. short_answers: an answer under ngram words counts next to a fragment of its question.
    """

    def __init__(
        self,
        ngram: int = NGRAM,
        skip: frozenset[int] | set[int] = frozenset(),
        short_questions: bool = True,
        short_answers: bool = True,
        decode_literals: bool = False,
    ):
        self.ngram = ngram
        self.skip = frozenset(skip)
        self.short_questions = short_questions
        self.short_answers = short_answers
        # a row is also matched through the texts decoded from its literals (decoded_texts), not only as written
        self.decode_literals = decode_literals
        self._long: set[int] = set()
        # exact short phrases (short questions, 6..12 words) by length
        self._short: dict[int, set[int]] = {}
        # short answers: first word -> list of (answer words, fragment hashes of the question)
        self._answers: dict[str, list[tuple[tuple[str, ...], frozenset[int]]]] = {}
        # test inputs (code): phrase length -> {phrase hash: pool question number, or -1 when several questions have it}
        self._inputs: dict[int, dict[int, int]] = {}
        # small all-numeric tests (code), matched on a row's numbers: same shape as _inputs
        self._pairs: dict[int, dict[int, int]] = {}
        self._input_phrases: list[tuple[str, ...]] = []
        # rare words (code): word -> the pool question numbers whose statement has it, and each question's rare word count
        self._bag: dict[str, list[int]] = {}
        self._bag_sizes: dict[int, int] = {}
        self.n_questions = 0

    def add(self, question: str, answer: str) -> None:
        self.n_questions += 1
        q = words(question)
        a = words(answer)
        for toks in (q, a):
            if len(toks) >= self.ngram:
                self._long.update(h for h in _windows(toks, self.ngram) if h not in self.skip)
        if self.short_questions and MIN_SHORT_QUESTION_WORDS <= len(q) < self.ngram:
            self._short.setdefault(len(q), set()).add(_phrase_hash(q))
        if self.short_answers and 0 < len(a) < self.ngram:
            fragments = frozenset(_windows(q, FRAGMENT_WORDS)) if len(q) >= FRAGMENT_WORDS else frozenset({_phrase_hash(q)})
            self._answers.setdefault(a[0], []).append((tuple(a), fragments))

    def add_test_inputs(self, question_number: int, tests: Iterable[tuple[str, str]]) -> None:
        """Index a pool question's tests ((input, output) pairs) two ways: each input's first TEST_INPUT_MAX_WORDS words,
        when it has at least TEST_INPUT_MIN_WORDS; and each all-numeric test's numbers, input then output, when there are
        TEST_PAIR_MIN_NUMBERS..TEST_INPUT_MAX_WORDS of them (the small tests, matched on a row's numbers alone, so the
        words around them do not hide them). A phrase two pool questions share matches neither."""
        for test_input, test_output in tests:
            toks = words(test_input)[:TEST_INPUT_MAX_WORDS]
            if len(toks) >= TEST_INPUT_MIN_WORDS:
                self._add_phrase(self._inputs, toks, question_number)
                self._input_phrases.append(tuple(toks))
            numbers = words(test_input) + words(test_output)
            if TEST_PAIR_MIN_NUMBERS <= len(numbers) <= TEST_INPUT_MAX_WORDS and all(_NUMBER.fullmatch(t) for t in numbers):
                self._add_phrase(self._pairs, numbers, question_number)

    @staticmethod
    def _add_phrase(tables: dict[int, dict[int, int]], toks: list[str], question_number: int) -> None:
        table = tables.setdefault(len(toks), {})
        h = _phrase_hash(toks)
        table[h] = question_number if table.get(h, question_number) == question_number else -1

    def add_rare_words(self, question_number: int, rare: Iterable[str]) -> None:
        """Index a pool question's rare statement words (bag_words, rare in the stage's question set) for the containment
        match (bag_hit); a question with fewer than BAG_MIN_WORDS of them is not indexed."""
        rare = set(rare)
        if len(rare) < BAG_MIN_WORDS:
            return
        self._bag_sizes[question_number] = len(rare)
        for word in rare:
            self._bag.setdefault(word, []).append(question_number)

    def bag_hit(self, text: str) -> bool:
        """True when a window of the text holds BAG_MIN_SHARE of one pool question's rare statement words (and at least
        BAG_MIN_WORDS): its statement, whatever was put between, around or in place of its other words (filler words,
        punctuation, reordering, a paraphrase that keeps the names and terms)."""
        if not self._bag:
            return False
        toks = bag_tokens(text)
        for start, end in chunk_spans(len(toks), BAG_WINDOW_WORDS, BAG_WINDOW_WORDS // 2):
            counts: dict[int, int] = {}
            for word in set(toks[start:end]):
                for question in self._bag.get(word, ()):
                    counts[question] = counts.get(question, 0) + 1
            for question, count in counts.items():
                size = self._bag_sizes[question]
                if count >= BAG_MIN_WORDS and count >= BAG_MIN_SHARE * size:
                    return True
        return False

    def drop_public_phrases(self, texts: Iterable[str]) -> int:
        """Stop matching the test phrases these texts hold (the question set's statements: a pool question's test that
        another problem's statement shows is public text, which honest answers restate). Returns how many were dropped."""
        dropped = 0
        if not self._inputs and not self._pairs:
            return dropped
        prefixes = {_phrase_hash(phrase[:TEST_INPUT_MIN_WORDS]) for phrase in self._input_phrases}
        for text in texts:
            toks = words(text)
            for i in range(len(toks) - TEST_INPUT_MIN_WORDS + 1):
                if _phrase_hash(toks[i : i + TEST_INPUT_MIN_WORDS]) not in prefixes:
                    continue
                for length, table in self._inputs.items():
                    if i + length <= len(toks) and table.pop(_phrase_hash(toks[i : i + length]), None) is not None:
                        dropped += 1
            numbers = [t for t in toks if _NUMBER.fullmatch(t)]
            for length, table in self._pairs.items():
                for h in _windows(numbers, length):
                    if table.pop(h, None) is not None:
                        dropped += 1
        return dropped

    def test_inputs_hit(self, texts: Iterable[str]) -> bool:
        """True when the texts hold TEST_INPUT_MIN_HITS distinct indexed test phrases of one pool question."""
        if not self._inputs and not self._pairs:
            return False
        hits: dict[int, set[int]] = {}
        for text in texts:
            toks = words(text)
            numbers = [t for t in toks if _NUMBER.fullmatch(t)]
            for tables, seq in ((self._inputs, toks), (self._pairs, numbers)):
                for length, table in tables.items():
                    for h in _windows(seq, length):
                        question = table.get(h, -1)
                        if question < 0:
                            continue
                        found = hits.setdefault(question, set())
                        found.add(h)
                        if len(found) >= TEST_INPUT_MIN_HITS:
                            return True
        return False

    @classmethod
    def build(
        cls,
        pairs: Iterable[tuple[str, str]],
        ngram: int = NGRAM,
        skip: frozenset[int] | set[int] = frozenset(),
        short_questions: bool = True,
        short_answers: bool = True,
        decode_literals: bool = False,
    ) -> "PoolIndex":
        index = cls(ngram, skip, short_questions, short_answers, decode_literals)
        for question, answer in pairs:
            index.add(question, answer)
        return index

    def chunk_hit(self, toks: list[str]) -> bool:
        """True if the word list shares an indexed n-gram, a short question, or a short answer next to a question fragment."""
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
    if any(index.chunk_hit(toks[a:b]) for a, b in chunk_spans(len(toks), chunk_words, overlap)):
        return True
    if index.bag_hit(completion):
        return True
    if not index.decode_literals:
        return False
    decoded = decoded_texts(completion)
    # the letter transforms (ROT13, reversed, percent) count by words only: their numbers are not the row's
    for text in (*decoded, *transformed_texts(completion)):
        if index.bag_hit(text):
            return True
        # A decoded text's numbers alone ("(1, 4), (1, 5)" read as "1 4 1 5") match generic number runs of the pool's
        # tests: only n-grams with a word count here; tests of numbers are the test phrases' (test_inputs_hit).
        toks = [t if not _NUMBER.fullmatch(t) else "\x00" for t in words(text)]
        if any(index.chunk_hit(toks[a:b]) for a, b in chunk_spans(len(toks), chunk_words, overlap)):
            return True
    for text in transformed_texts(completion):
        toks = [t if not _NUMBER.fullmatch(t) else "\x00" for t in words(text)]
        if any(index.chunk_hit(toks[a:b]) for a, b in chunk_spans(len(toks), chunk_words, overlap)):
            return True
    return index.test_inputs_hit([completion, *decoded])


# MINER-FACING: code answers rows whose decoded literals or test phrases match the pool are dropped.
# Decoding of a row's literals (the code stage, StageScanConfig.decode_literals). A pool problem's tests written as a dict
# literal or JSON, base64 cut into pieces, or a list of character codes do not share the index's words as written;
# decoded they do. Measured on the built code set (2027-01-01, a 200-question pool sample, W1-b case 6).
_ESCAPES = re.compile(r"\\(?:u[0-9a-fA-F]{4}|x[0-9a-fA-F]{2}|.)", re.DOTALL)
_ESCAPED = {"n": "\n", "t": "\t", "r": "\r"}
_SYNTAX = str.maketrans({ch: " " for ch in "[]{}(),:;\"'"})
# base64 pieces (at least 16 characters, not all digits) joined across what separates string pieces in code: quotes,
# whitespace, + and commas, backslash line continuations
_BASE64_PIECES = re.compile(
    r"[A-Za-z0-9+/]{16,}={0,2}(?:[\s\"'+,\\]+[A-Za-z0-9+/]{16,}={0,2})*(?:[\s\"'+,\\]+[A-Za-z0-9+/]{1,15}={0,2}(?![A-Za-z0-9+/]))?"
)
# one piece (the last may be short); a "+" between pieces is a separator, not base64
_BASE64_PIECE = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{2,}={0,2}|[A-Za-z0-9+/]{16,}={0,2}")
_BASE64_MIN_CHARS = 64
# a run of at least 16 integers separated by commas (a byte or character-code list)
_INT_RUN = re.compile(r"\d{1,7}(?:\s*,\s*\d{1,7}){15,}")
_DIGITS = re.compile(r"\d+")
_HEX_TEXT = re.compile(r"[0-9a-fA-F]+")
_PERCENT = re.compile(r"%[0-9a-fA-F]{2}")
PERCENT_MIN_ESCAPES = 16
MAX_DECODED_CHARS = 1 << 22  # per decoded text: a row cannot make the scan decode without bound
_ROT13 = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz", "NOPQRSTUVWXYZABCDEFGHIJKLMnopqrstuvwxyzabcdefghijklm"
)


def _char(code: int) -> str:
    """The character of a code point; "" for a surrogate (it cannot be hashed as UTF-8) or a value past Unicode."""
    return chr(code) if code < 0xD800 or 0xDFFF < code < 0x110000 else ""


def _unescape(match: re.Match) -> str:
    body = match.group(0)[1:]
    if body[0] in "ux" and len(body) > 1:
        return _char(int(body[1:], 16))
    return _ESCAPED.get(body, body)


def literal_text(text: str) -> str:
    """The text with escape sequences read (\\n a newline) and the quotes, brackets, braces, commas and colons of code and
    JSON syntax turned into spaces, so a test written as a dict literal or JSON reads as its words."""
    return _ESCAPES.sub(_unescape, text).translate(_SYNTAX)


def _base64_texts(text: str) -> Iterator[str]:
    import base64
    import binascii

    for match in _BASE64_PIECES.finditer(text):
        joined = "".join(_BASE64_PIECE.findall(match.group(0))).replace("=", "")
        if len(joined) < _BASE64_MIN_CHARS or joined.isdigit():
            continue
        if _HEX_TEXT.fullmatch(joined) and len(joined) % 2 == 0:  # hex pieces: the bytes they spell
            yield bytes.fromhex(joined[: 2 * MAX_DECODED_CHARS]).decode("utf-8", errors="ignore")
        if len(joined) % 4 == 1:  # not a whole base64 text: its last character cannot be decoded
            joined = joined[:-1]
        try:
            raw = base64.b64decode(joined + "=" * (-len(joined) % 4))
        except (binascii.Error, ValueError):
            continue
        yield raw[:MAX_DECODED_CHARS].decode("utf-8", errors="ignore")


def _int_texts(text: str) -> Iterator[str]:
    for match in _INT_RUN.finditer(text):
        # lazily: only the first MAX_DECODED_CHARS values are ever made ints
        codes = [int(value.group(0)) for value in itertools.islice(_DIGITS.finditer(match.group(0)), MAX_DECODED_CHARS)]
        if all(code < 256 for code in codes):
            yield bytes(codes).decode("utf-8", errors="ignore")
        elif all(code < 0x110000 for code in codes):
            yield "".join(_char(code) for code in codes)


def transformed_texts(text: str) -> Iterator[str]:
    """The text as the simple letter transforms would hide it: ROT13, reversed, and percent-decoded (when it holds at
    least PERCENT_MIN_ESCAPES %XX escapes)."""
    from urllib.parse import unquote

    yield text.translate(_ROT13)
    yield text[::-1]
    if sum(1 for _ in itertools.islice(_PERCENT.finditer(text), PERCENT_MIN_ESCAPES)) >= PERCENT_MIN_ESCAPES:
        yield unquote(text[:MAX_DECODED_CHARS])


def decoded_texts(text: str) -> list[str]:
    """What a row's literals say once read: the text as literals (literal_text), each base64 run (its pieces joined; hex
    pieces as hex too) and each integer list decoded, each of those read as literals in turn. One level: a decoded text is
    not decoded again."""
    out = [literal_text(text)]
    for decoded in (*_base64_texts(text), *_int_texts(text)):
        out.append(decoded)
        out.append(literal_text(decoded))
    return [item for item in out if item.strip() and item != text]


# --- Per stage (cascade) -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StageScanConfig:
    ngram: int
    boilerplate_max_share: float | None  # None: every n-gram is indexed; else n-grams in more of the texts are not
    boilerplate_min_docs: int  # ... and in at least this many texts
    short_questions: bool
    short_answers: bool
    embed_threshold: float  # stage 2 (embedding) threshold; placeholder until tuned on a GPU (D5)
    decode_literals: bool = False  # also match the texts decoded from a row's literals (decoded_texts)
    test_inputs: bool = False  # index each pool question's test inputs (PoolIndex.add_test_inputs)
    rare_words: bool = False  # index each pool question's rare statement words (PoolIndex.add_rare_words)


# Per-stage settings. Only code is checked on real data, and only on a small set: the 414-problem code question set sample
# (2027-01-01), pool/train half and half by cluster (219/195), honest answers = a train problem's reference solution, alone
# or after restating its own statement or its sample tests. With every 13-gram of statement and tests indexed (the maths
# settings) 30.8% of the restating honest answers were flagged (shared "the first line contains ..." sections); with the
# code settings below 0.0% of all three kinds. Recall on pool text pasted into a train answer: the whole statement 100%, a
# 30-word window of its legend 100%, a 30-word window anywhere 54% (input sections are not indexed), the tests as JSON 5%
# (the embedding stage is meant for the rest). IF: checked only on the small planted sets of
# tests/validator/side_tournament/test_scan.py, not on a built IF set (C4). maths: the single-stage settings. The
# boilerplate cut (share 0.01, at least 3 texts) is a default; on the full code set (9,369 questions, W1-b case 6) it lets
# about 19% of honest answers that restate their own prompt be dropped (shared prompt suffix, AtCoder format lines, number
# runs of tests), 9.5% at share 0.0005: to be set in W4-b. The code decoding (decode_literals, test_inputs) catches a
# pool problem's tests written as a dict literal, JSON, base64 pieces or a number list in 83-100% of 200 pool questions
# (0-22% before) and adds no drop on 1,000 honest reference solutions (at most 1 of 1,000 when they restate the prompt).
# embed_threshold is the single-stage placeholder for every stage until the GPU tuning (evaluate_threshold, D5: <= 1%
# false drops) runs per stage.
STAGE_SCAN: dict[stages.Stage, StageScanConfig] = {
    stages.Stage.MATHS: StageScanConfig(
        ngram=NGRAM,
        boilerplate_max_share=None,
        boilerplate_min_docs=0,
        short_questions=True,
        short_answers=True,
        embed_threshold=EMBED_THRESHOLD,
    ),
    stages.Stage.IF: StageScanConfig(
        ngram=NGRAM,
        boilerplate_max_share=0.01,
        boilerplate_min_docs=3,
        short_questions=True,
        short_answers=False,
        embed_threshold=EMBED_THRESHOLD,
    ),
    stages.Stage.CODE: StageScanConfig(
        ngram=NGRAM,
        boilerplate_max_share=0.01,
        boilerplate_min_docs=3,
        short_questions=False,
        short_answers=False,
        embed_threshold=EMBED_THRESHOLD,
        decode_literals=True,
        test_inputs=True,
        rare_words=True,
    ),
}
MAX_TEST_WORDS = 256  # per test input and per test output indexed for the code stage (bounds the index)
LEGEND_MIN_WORDS = 20  # a statement whose text before its first section header is shorter is indexed whole
# The first input/constraints/examples section header of a problem statement: the same rule as
# ops/tools/side_tournament/build_code_dataset.py (legend), which the code question set's clusters use.
_SECTION = re.compile(
    r"^[\s\-*#=]*(input|input format|input specification|constraints|examples?|sample input[\s\d]*|sample)[\s\-*#=:]*$",
    re.IGNORECASE | re.MULTILINE,
)
_ID_KEYS = frozenset({"id", "task_id", "key", "prompt_id", "cluster_id", "source", "url", "base_id", "source_id"})


def stage_scan_config(stage: stages.Stage | str) -> StageScanConfig:
    return STAGE_SCAN[stages.as_stage(stage)]


def _extra(extra) -> dict:
    if isinstance(extra, str):
        try:
            extra = json.loads(extra)
        except ValueError:
            return {}
    return extra if isinstance(extra, dict) else {}


def _strings(value) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def test_pairs(extra, hidden_only: bool = False) -> list[tuple[str, str]]:
    """(input, output) of a code question's tests (its extra's tests); hidden_only: not those shown in the statement
    (sample: true), which a similar problem's statement may show too."""
    tests = _extra(extra).get("tests")
    if isinstance(tests, str):
        try:
            tests = json.loads(tests)
        except ValueError:
            return []
    if not isinstance(tests, list):
        return []
    return [
        (str(t.get("input") or ""), str(t.get("output") or ""))
        for t in tests
        if isinstance(t, dict) and not (hidden_only and t.get("sample"))
    ]


def _tests_text(tests) -> str:
    if isinstance(tests, str):
        try:
            tests = json.loads(tests)
        except ValueError:
            return ""
    parts = []
    for test in tests if isinstance(tests, list) else []:
        if isinstance(test, dict):
            for key in ("input", "output"):
                parts.append(" ".join(str(test.get(key) or "").split()[:MAX_TEST_WORDS]))
    return "\n".join(parts)


def legend(statement: str) -> str:
    """A problem statement without its input, output, constraints, examples and notes: the text before the first section
    header. Those sections are phrased alike across problems ("the first line contains two integers n and m (1 <= n"), so
    an honest answer that restates its own problem's input format would match many pool problems."""
    match = _SECTION.search(statement)
    head = statement[: match.start()] if match else statement
    return head if len(head.split()) >= LEGEND_MIN_WORDS else statement


def pool_texts(stage: stages.Stage | str, prompt: str, extra) -> tuple[str, str]:
    """(question text, answer text) the stage's index takes from one pool item (its prompt and its extra JSON).

    maths: the prompt and the gold answer (extra.answer). if: the prompt and every string of the constraint arguments
    (extra.kwargs: keywords, end phrases, forbidden words), one per line. code: the problem statement (the
    prompt) up to its first input/constraints/examples section (legend) and the tests' inputs and outputs (extra.tests, each
    cut to MAX_TEST_WORDS words)."""
    stage = stages.as_stage(stage)
    extra = _extra(extra)
    if stage is stages.Stage.MATHS:
        return str(prompt), str(extra.get("answer") or "")
    if stage is stages.Stage.CODE:
        return legend(str(prompt)), _tests_text(extra.get("tests"))
    # IF: the constraint arguments only (keywords, end phrases, forbidden words). The IF build's extra also holds ids,
    # instruction ids and the content check settings, which are not question text. An extra without kwargs: every
    # string value but the ids.
    source = extra["kwargs"] if "kwargs" in extra else {k: v for k, v in extra.items() if k not in _ID_KEYS | {"prompt"}}
    return str(prompt), "\n".join(_strings(source))


def boilerplate_ngrams(
    texts: Iterable[str], ngram: int, max_share: float, min_docs: int, candidates: set[int] | None = None
) -> set[int]:
    """Hashes of the n-grams in more than max_share of the texts and in at least min_docs of them (document frequency).
    candidates: only these n-grams are counted (the pool's), so memory follows the pool, not the whole question set."""
    counts: dict[int, int] = {}
    n_docs = 0
    for text in texts:
        n_docs += 1
        toks = words(text)
        for h in set(_windows(toks, ngram)):
            if candidates is None or h in candidates:
                counts[h] = counts.get(h, 0) + 1
    return {h for h, count in counts.items() if count >= min_docs and count > max_share * n_docs}


def build_stage_index(
    stage: stages.Stage | str,
    pool_items: Iterable[tuple[str, object]],
    corpus_items: Iterable[tuple[str, object]] | None = None,
) -> PoolIndex:
    """The n-gram index of a stage's pool. pool_items are (prompt, extra) of the pool questions (all its splits: every pool
    question is kept out of the answers); corpus_items, (prompt, extra) of the stage's whole question set, give the
    document frequencies of the boilerplate filter (None: the pool items themselves)."""
    stage = stages.as_stage(stage)
    cfg = stage_scan_config(stage)
    pool_items = list(pool_items)
    corpus_items = None if corpus_items is None else list(corpus_items)
    pairs = [pool_texts(stage, prompt, extra) for prompt, extra in pool_items]
    skip: set[int] = set()
    if cfg.boilerplate_max_share is not None:
        docs = (
            (q + "\n" + a for q, a in pairs)
            if corpus_items is None
            else ("\n".join(pool_texts(stage, prompt, extra)) for prompt, extra in corpus_items)
        )
        if cfg.decode_literals:  # boilerplate as a decoded row reads it too ("n, m" as "n m")
            docs = (doc + "\n" + literal_text(doc) for doc in docs)
        pool_ngrams = {h for pair in pairs for text in pair for h in _windows(words(text), cfg.ngram)}
        skip = boilerplate_ngrams(docs, cfg.ngram, cfg.boilerplate_max_share, cfg.boilerplate_min_docs, pool_ngrams)
        del pool_ngrams
    index = PoolIndex.build(pairs, cfg.ngram, skip, cfg.short_questions, cfg.short_answers, cfg.decode_literals)
    if cfg.test_inputs:
        for number, (_, extra) in enumerate(pool_items):
            index.add_test_inputs(number, test_pairs(extra, hidden_only=True))
        index.drop_public_phrases(str(prompt) for prompt, _ in (pool_items if corpus_items is None else corpus_items))
    if cfg.rare_words:
        bags = [set(bag_tokens(question)) for question, _ in pairs]
        wanted = set().union(*bags) if bags else set()
        df: dict[str, int] = {}
        corpus = pairs if corpus_items is None else (pool_texts(stage, prompt, extra) for prompt, extra in corpus_items)
        n_docs = 0
        for question, _ in corpus:
            n_docs += 1
            for word in set(bag_tokens(question)) & wanted:
                df[word] = df.get(word, 0) + 1
        limit = max(1.0, BAG_MAX_DF_SHARE * n_docs)
        for number, bag in enumerate(bags):
            index.add_rare_words(number, (word for word in bag if df.get(word, 0) <= limit))
    return index


def embed_question_text(stage: stages.Stage | str, prompt: str) -> str:
    """The text of a pool question the embedding stage compares chunks with: the prompt; for code the statement's legend
    (its input, constraints and examples sections read alike across problems, see legend)."""
    return legend(str(prompt)) if stages.as_stage(stage) is stages.Stage.CODE else str(prompt)


def embed_pool_questions(stage: stages.Stage | str, pool_rows: Iterable[tuple[str, str]]) -> list[dict]:
    """The embedding job's pool_questions ({"id", "question"}) from (question id, prompt) of the stage's pool."""
    return [{"id": str(qid), "question": embed_question_text(stage, prompt)} for qid, prompt in pool_rows]


@dataclass
class MinerScanReport:
    hotkey: str = ""
    rows_scanned: int = 0
    dropped_ngram: int = 0
    dropped_embed: int = 0
    dropped_ngram_ids: list[str] = field(default_factory=list)
    dropped_embed_ids: list[str] = field(default_factory=list)
    # rows matching a crown benchmark's items (contamination.scan_rows), dropped with the rest
    dropped_benchmark_ids: list[str] = field(default_factory=list)

    @property
    def dropped_benchmark(self) -> int:
        return len(self.dropped_benchmark_ids)

    @property
    def dropped_scan(self) -> int:
        """Value for side_submissions.rows_dropped_scan: rows dropped by any stage (pool n-grams, embeddings, benchmark
        n-grams), once each."""
        return len(self.dropped_ids())

    def dropped_ids(self) -> set[str]:
        return set(self.dropped_ngram_ids) | set(self.dropped_embed_ids) | set(self.dropped_benchmark_ids)

    def summary(self, max_examples: int = MAX_EXAMPLE_IDS) -> dict:
        return {
            "hotkey": self.hotkey,
            "rows_scanned": self.rows_scanned,
            "dropped_ngram": self.dropped_ngram,
            "dropped_embed": self.dropped_embed,
            "dropped_benchmark": self.dropped_benchmark,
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
    already = set(report.dropped_ngram_ids) | set(report.dropped_benchmark_ids)
    report.dropped_embed_ids = sorted(set(flagged_ids) - already)
    report.dropped_embed = len(report.dropped_embed_ids)
    return report


def keyed_rows(rows: Iterable[dict]) -> list[dict]:
    """The rows with their position as "id". A file may hold several rows per question id, so the scan and the embedding
    job key rows by position (str(index)) and drop single rows, never every row of an id."""
    return [{"id": str(index), "completion": row["completion"]} for index, row in enumerate(rows)]


def iter_keyed_rows(rows: Iterable[dict]) -> Iterator[dict]:
    """keyed_rows, streamed."""
    return ({"id": str(index), "completion": row["completion"]} for index, row in enumerate(rows))


@dataclass(frozen=True)
class RowsFile:
    """A JSON list of rows on disk, read from the file again on every iteration: it stands in for a list of rows that is
    never held whole in memory (the driver's scan of a stage file, the embedding job's upload)."""

    path: str

    def __iter__(self) -> Iterator[dict]:
        import sys

        from validator.side_tournament import clean
        from validator.side_tournament.prep_worker import iter_json_list

        # A stored file: its rows passed the miner's row cap at reveal and clean, plus the fields the validator adds.
        max_item_chars = clean.MAX_ANSWERS_ROW_CHARS + clean.STORED_ROW_SLACK_CHARS
        return iter(iter_json_list(self.path, max_bytes=sys.maxsize, max_item_chars=max_item_chars))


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
