"""Benchmark contamination checks of the Cascade tournament: the crown benchmarks' item text against our own question sets
and against what a miner submits.

One index (benchmark_index): word n-grams of every item of every crown benchmark and of GPQA and SuperGPQA,
the two harder sources of round 1's MCQ term (SCAN_BENCHMARKS: IFEval, maths, BeyondAIME, LiveCodeBench, MMLU-Pro, TB2,
IFBench, GPQA, SuperGPQA; the whole item pools, every SuperGPQA difficulty, not only the drawn gate sets). Hashes are
stable blake2b digests (scan._phrase_hash) kept as one sorted uint64 array. The repo holds them, never the text, in HASHES_PATH
(built by ops/tools/side_tournament/benchmark_hashes.py, TB2 from a clone of its task repo); without that file the index
is built once per process from gates.GATE_LOADERS (no TB2). N-grams in BOILERPLATE_MIN_DOCS or more
benchmark items are prompt boilerplate ("think step by step, then finish with ...") and are not indexed. A text matches
when it holds MIN_NGRAMS distinct indexed n-grams.

Three uses:
  question sets  check_question_set, when a stage's question set is loaded for the pool draw (driver.
                 load_stage_manifest_source): IF and maths questions overlapping IFEval, maths, BeyondAIME, MMLU-Pro,
                 IFBench, GPQA or SuperGPQA (POOL_BENCHMARKS) are never drawn into a pool (they stay in the public questions file,
                 trainable). Benchmark n-grams in more than COMMON_MAX_DOCS of the set's questions are our own template
                 phrases, ignored here and by the answers scan of that stage.
  answers rows   scan_rows, in the driver's scan step: a row matching any benchmark is dropped (counted in
                 rows_dropped_scan, scan.MinerScanReport.dropped_benchmark); the per-benchmark counts are stored in
                 side_submission_answers.benchmark_scan.
  repo files     scan_repo, at the reveal: every text file of the miner's repo at its commit outside answers/ (scripts,
                 data files; parquet string columns too) is streamed through the index; the matches are stored in
                 side_submissions.benchmark_scan. A file with a NUL byte is read as text (the NULs ignored) unless its
                 suffix is a known binary one: small images and fonts (SKIPPED_BINARY_SUFFIXES, at most
                 SKIPPED_BINARY_MAX_BYTES, whose first bytes are that format's) are skipped and listed; any other binary
                 file (an archive, a pickle, weights, a large image, a file named as an image that is not one, and
                 compressed or pickled data by its first bytes whatever its name) and any file past the byte caps is
                 listed as not scanned.
A heavy match (HOLD_MIN_ROWS matched answers rows over the entry's stage files, or HOLD_MIN_REPO_FILES matching repo
files), or a repo file that could not be scanned, holds the entry like the copy check does (apply_benchmark_holds, after
the code review: code_review = needs_review with a "benchmark scan:" reason, only where the review passed it), until
`python -m ops.tools.tournament.code_review --side agree|skip` resolves it.
"""

import codecs
import json
import lzma
import math
import os
import re
import struct
import unicodedata
import zlib
from collections import Counter
from collections.abc import Callable
from collections.abc import Collection
from collections.abc import Iterable
from collections.abc import Iterator
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path

import numpy as np

from core.logging import get_logger
from validator.side_tournament import scan
from validator.side_tournament import stages


logger = get_logger(__name__)

NGRAM = 13
# A text matches a benchmark when it holds this many distinct indexed n-grams: a shared run of NGRAM + 1 words.
MIN_NGRAMS = 2
# N-grams in this many benchmark items (any benchmark) are prompt boilerplate and not indexed.
BOILERPLATE_MIN_DOCS = 3
# Benchmark n-grams in more than this many questions of a stage's own set are our template phrases (IF constraint
# wording, maths instructions): ignored for that stage.
COMMON_MAX_DOCS = 10
# Bot default (2027-01-01), to be tuned on a real field: an entry is held when its stage files hold this many matched rows
# in total, or this many of its repo files match.
HOLD_MIN_ROWS = 10
HOLD_MIN_REPO_FILES = 1
HOLD_PREFIX = "benchmark scan:"
# The crown benchmarks ("maths" is AIME 2026, HMMT Feb 2026 and HMMT Nov 2025, bcst.MATHS_SOURCES).
# TB2's task instructions are in its git repo, not in a loader: its n-grams come only from the hash file.
# GPQA and SuperGPQA are not crown benchmarks but round 1's MCQ term sources (bcst.MCQ_TERM_HARD_SOURCE picks one):
# neither may be in training data.
SCAN_BENCHMARKS = ("ifeval", "maths", "beyond_aime", "lcb", "mmlu_pro", "tb2", "ifbench", "gpqa", "supergpqa")
# The committed hash file of every crown benchmark's n-grams (save_index; built by
# ops/tools/side_tournament/benchmark_hashes.py). Hashes only: no benchmark text is stored in the repo.
HASHES_PATH: Path | None = Path(__file__).with_name("benchmark_ngrams.npz")
# The benchmarks our IF and maths question sets are decontaminated against at the pool draw.
POOL_BENCHMARKS: dict[stages.Stage, tuple[str, ...]] = {
    stages.Stage.IF: ("ifeval", "maths", "beyond_aime", "mmlu_pro", "ifbench", "gpqa", "supergpqa"),
    stages.Stage.MATHS: ("ifeval", "maths", "beyond_aime", "mmlu_pro", "ifbench", "gpqa", "supergpqa"),
}
# Repo scan bounds: a file over the per-file cap, or past the total, is listed as not scanned.
REPO_MAX_FILE_BYTES = 256 * 1024 * 1024
REPO_MAX_TOTAL_BYTES = 1024 * 1024 * 1024
REPO_READ_CHARS = 1 << 20
REPO_SKIP_DIRS = frozenset({".git", "answers"})  # at the repo root (answers/ is scanned as rows); .git anywhere
MAX_LISTED = 50
_BINARY_PROBE = 8192
# MINER-FACING: binary files the repo scan skips without holding the entry (they cannot carry readable item text).
SKIPPED_BINARY_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".ico", ".webp", ".bmp", ".woff", ".woff2", ".ttf", ".otf"})
SKIPPED_BINARY_MAX_BYTES = 1024 * 1024
# Compressed or serialized data by its first bytes, whatever the file's name (a gzip named data.dat): not scanned.
_SERIALIZED_MAGIC = (
    b"\x1f\x8b",  # gzip
    b"PK\x03\x04",  # zip (and npz, docx, ...)
    b"\xfd7zXZ\x00",  # xz
    b"\x28\xb5\x2f\xfd",  # zstd
    b"7z\xbc\xaf\x27\x1c",  # 7z
    b"\x04\x22\x4d\x18",  # lz4
    b"\x93NUMPY",  # npy
    b"\x80\x02",  # pickle protocol 2
    b"\x80\x03",
    b"\x80\x04",
    b"\x80\x05",
)
# bzip2 and rar have short magics a text file could start with: their fuller signatures are checked in _is_serialized.
_RAR_SIGNATURES = (b"Rar!\x1a\x07\x00", b"Rar!\x1a\x07\x01\x00")
_BZIP2_BLOCK = b"1AY&SY"  # 0x314159265359, the first block; an empty stream starts with 0x177245385090
_BZIP2_EMPTY = b"\x17rE8P\x90"
# Formats with no cheap structural check (and a stream with no magic at all) are skipped only up to this size each, and
# only up to UNVERIFIED_IMAGE_MAX_TOTAL_BYTES per repo together: past that they are listed as not scanned (the entry is
# held), so many small files cannot carry data between them.
UNVERIFIED_IMAGE_MAX_BYTES = 256 * 1024
UNVERIFIED_IMAGE_MAX_TOTAL_BYTES = 1024 * 1024
UNVERIFIED_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".gif", ".ico", ".ttf", ".otf"})
_SAMPLE_BYTES = 64 * 1024
# A sample is binary when its Shannon entropy is above this (bits per byte; compressed and encrypted data sit near 8,
# text near 4.5), or when more than _NONTEXT_SHARE of its characters are control bytes or invalid UTF-8 (XORed text).
_ENTROPY_BITS = 7.2
_ENTROPY_MIN_BYTES = 1024
_NONTEXT_SHARE = 0.10
# Binary files no text read can vet: listed as not scanned (the entry is held), whatever their size.
_SERIALIZED_SUFFIXES = frozenset(
    {".gz", ".tgz", ".zip", ".bz2", ".xz", ".zst", ".7z", ".tar", ".rar", ".lz4", ".pkl", ".pickle", ".npy", ".npz", ".pt",
     ".pth", ".bin", ".safetensors", ".ckpt", ".h5", ".onnx", ".gguf", ".arrow", ".feather", ".db", ".sqlite"}
)  # fmt: skip

# benchmark -> loader of its item pool; None: validator.side_tournament.gates.GATE_LOADERS. Tests replace it.
LOADERS: dict[str, Callable[[], list]] | None = None

_TOKEN = re.compile(r"\w+")


def tokens(text: str) -> list[str]:
    """Word tokens for the benchmark index: escapes read and code syntax dropped (scan.literal_text), NFKC, casefolded,
    look-alike letters folded, then runs of letters and digits only, so JSON quoting or punctuation does not hide a match."""
    folded = unicodedata.normalize("NFKC", scan.literal_text(text)).casefold().translate(scan._CONFUSABLES)
    return _TOKEN.findall(folded)


def _hashes(toks: list[str], n: int = NGRAM) -> np.ndarray:
    if len(toks) < n:
        return np.zeros(0, dtype=np.uint64)
    return np.unique(np.fromiter(scan._windows(toks, n), dtype=np.uint64, count=len(toks) - n + 1))


@dataclass(frozen=True)
class BenchmarkIndex:
    hashes: np.ndarray  # sorted unique uint64 n-gram hashes
    owners: np.ndarray  # per hash, the index in names of the (first) benchmark holding it
    names: tuple[str, ...]
    items: dict[str, int] = field(default_factory=dict)  # items indexed per benchmark

    def __len__(self) -> int:
        return len(self.hashes)

    def match_hashes(self, hs: np.ndarray) -> dict[int, str]:
        """Indexed hash -> benchmark, of the given hashes."""
        if not len(self.hashes) or not len(hs):
            return {}
        pos = np.minimum(np.searchsorted(self.hashes, hs), len(self.hashes) - 1)
        found = self.hashes[pos] == hs
        return {int(h): self.names[int(o)] for h, o in zip(hs[found], self.owners[pos[found]], strict=True)}

    def match(self, text: str) -> dict[int, str]:
        return self.match_hashes(_hashes(tokens(text))) if len(self.hashes) else {}

    def without(self, drop: Collection[int]) -> "BenchmarkIndex":
        if not drop:
            return self
        keep = ~np.isin(self.hashes, np.fromiter(drop, dtype=np.uint64, count=len(drop)))
        return BenchmarkIndex(self.hashes[keep], self.owners[keep], self.names, self.items)


def build_index(items_by_benchmark: dict[str, Iterable]) -> BenchmarkIndex:
    """The index of these benchmarks' items (anything with a .prompt)."""
    names = tuple(items_by_benchmark)
    parts, owners, counts = [], [], {}
    for code, name in enumerate(names):
        n = 0
        for item in items_by_benchmark[name]:
            hs = _hashes(tokens(str(item.prompt)))
            parts.append(hs)
            owners.append(np.full(len(hs), code, dtype=np.uint8))
            n += 1
        counts[name] = n
    if not parts:
        return BenchmarkIndex(np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.uint8), names, counts)
    every = np.concatenate(parts)
    owner = np.concatenate(owners)
    del parts, owners
    unique, first, docs = np.unique(every, return_index=True, return_counts=True)
    keep = docs < BOILERPLATE_MIN_DOCS
    return BenchmarkIndex(unique[keep], owner[first[keep]], names, counts)


def save_index(index: BenchmarkIndex, path: str | Path) -> None:
    """Write the index as HASHES_PATH holds it: the n-gram hashes, their owners and the benchmark names and item counts,
    never any benchmark text."""
    np.savez_compressed(
        path,
        hashes=index.hashes.astype(np.uint64),
        owners=index.owners.astype(np.uint8),
        names=np.array(json.dumps(list(index.names))),
        items=np.array(json.dumps(index.items)),
    )


def load_index(path: str | Path, names: Collection[str] | None = None) -> BenchmarkIndex:
    """An index written by save_index; names: keep only these benchmarks' n-grams."""
    with np.load(path, allow_pickle=False) as data:
        hashes, owners = data["hashes"], data["owners"]
        stored = tuple(json.loads(str(data["names"])))
        items = {name: int(count) for name, count in json.loads(str(data["items"])).items()}
    if names is not None:
        keep = np.isin(owners, [code for code, name in enumerate(stored) if name in set(names)])
        hashes, owners = hashes[keep], owners[keep]
        items = {name: count for name, count in items.items() if name in set(names)}
    return BenchmarkIndex(hashes, owners, stored, items)


_INDEX_CACHE: dict[tuple, BenchmarkIndex] = {}


def benchmark_index(names: tuple[str, ...] = SCAN_BENCHMARKS) -> BenchmarkIndex:
    """The index of the named benchmarks' whole item pools, built once per process: from the committed hash file
    (HASHES_PATH, ops/tools/side_tournament/benchmark_hashes.py) when it is there, else from the loaders (no TB2).
    Raises when a pool cannot be loaded (the caller retries: no check runs on a partial index)."""
    if LOADERS is None:
        from validator.side_tournament import gates

        loaders = gates.GATE_LOADERS
    else:
        loaders = LOADERS
    from_file = HASHES_PATH is not None and Path(HASHES_PATH).is_file()
    key = (names, str(HASHES_PATH) if from_file else id(loaders))
    if key not in _INDEX_CACHE:
        if from_file:
            index = load_index(HASHES_PATH, names)
        else:
            logger.warning(f"No benchmark hash file at {HASHES_PATH}: the index is built from the loaders, without TB2")
            available = tuple(name for name in names if name in loaders)
            index = build_index({name: loaders[name]() for name in available})
        logger.info(f"Benchmark contamination index: {len(index)} n-grams of {index.items}")
        _INDEX_CACHE.clear()
        _INDEX_CACHE[key] = index
    return _INDEX_CACHE[key]


# --- Our own question sets (the pool draw) ------------------------------------------------------------------------------


@dataclass(frozen=True)
class QuestionSetCheck:
    pool_excluded: frozenset[str]  # question ids never drawn into a pool
    common: frozenset[int]  # benchmark n-grams common in the set: ignored for the stage
    matches: dict[str, dict[str, int]] = field(default_factory=dict)  # excluded id -> benchmark -> n-grams


def check_question_set(
    stage: stages.Stage | str, questions: Iterable[tuple[str, str]], index: BenchmarkIndex | None = None
) -> QuestionSetCheck:
    """questions: (id, text) of a stage's whole set. The ids overlapping the stage's POOL_BENCHMARKS (MIN_NGRAMS distinct
    n-grams, the set's common ones not counted) and the set's common benchmark n-grams (in more than COMMON_MAX_DOCS
    questions). Streams the questions; keeps only matched hashes."""
    stage = stages.as_stage(stage)
    index = benchmark_index() if index is None else index
    matched: dict[str, dict[int, str]] = {}
    docs: Counter = Counter()
    for qid, text in questions:
        hit = index.match(text)
        if hit:
            matched[str(qid)] = hit
            docs.update(hit.keys())  # per hash, the questions holding it
    common = frozenset(h for h, count in docs.items() if count > COMMON_MAX_DOCS)
    wanted = set(POOL_BENCHMARKS.get(stage, ()))
    excluded: dict[str, dict[str, int]] = {}
    for qid, hit in matched.items():
        by_benchmark = Counter(name for h, name in hit.items() if h not in common and name in wanted)
        if sum(by_benchmark.values()) >= MIN_NGRAMS:
            excluded[qid] = dict(by_benchmark)
    return QuestionSetCheck(frozenset(excluded), common, excluded)


_SET_CACHE: dict[tuple, QuestionSetCheck] = {}


def question_set_check(
    stage: stages.Stage | str, questions: Iterable[tuple[str, str]], source_ref: str | None
) -> QuestionSetCheck:
    """check_question_set on the full index, cached per (stage, source_ref): a pinned set is checked once per process."""
    stage = stages.as_stage(stage)
    index = benchmark_index()
    key = (stage, source_ref, id(index))
    if source_ref is None or key not in _SET_CACHE:
        check = check_question_set(stage, questions, index)
        if check.pool_excluded:
            logger.warning(
                f"The {stage.value} question set ({source_ref}) has {len(check.pool_excluded)} questions overlapping crown "
                "benchmarks: they are kept out of every pool"
            )
        if source_ref is None:
            return check
        _SET_CACHE[key] = check
    return _SET_CACHE[key]


# --- A miner's answers rows ----------------------------------------------------------------------------------------------


@dataclass
class RowsReport:
    rows_scanned: int = 0
    dropped_ids: list[str] = field(default_factory=list)
    by_benchmark: Counter = field(default_factory=Counter)  # benchmark -> rows matching it

    def record(self) -> dict:
        """side_submission_answers.benchmark_scan."""
        return {
            "rows_scanned": self.rows_scanned,
            "rows_matched": len(self.dropped_ids),
            "benchmarks": dict(self.by_benchmark),
            "examples": self.dropped_ids[:MAX_LISTED],
        }


def text_matches(text: str, index: BenchmarkIndex) -> dict[str, int]:
    """benchmark -> distinct indexed n-grams of the text, only when they reach MIN_NGRAMS in total."""
    hit = index.match(text)
    if len(hit) < MIN_NGRAMS:
        return {}
    return dict(Counter(hit.values()))


def scan_rows(rows: Iterable[dict], index: BenchmarkIndex) -> RowsReport:
    """Rows ({"id", "completion"}, id = the row key, scan.keyed_rows) matching a benchmark, streamed."""
    report = RowsReport()
    for row in rows:
        report.rows_scanned += 1
        hit = text_matches(str(row.get("completion") or ""), index) if len(index) else {}
        if hit:
            report.dropped_ids.append(row["id"])
            report.by_benchmark.update(hit.keys())
    return report


# --- A miner's repo files ------------------------------------------------------------------------------------------------


def _is_binary(path: Path) -> bool:
    with open(path, "rb") as handle:
        return b"\0" in handle.read(_BINARY_PROBE)


def _sample(path: Path) -> bytes:
    with open(path, "rb") as handle:
        return handle.read(_SAMPLE_BYTES)


def _png_is_whole(data: bytes) -> bool:
    """IHDR first, well-formed chunks up to IEND, nothing after IEND."""
    pos, size, first = 8, len(data), True
    while pos + 12 <= size:
        length, kind = struct.unpack(">I4s", data[pos : pos + 8])
        if not kind.isalpha() or (first and kind != b"IHDR"):
            return False
        first = False
        pos += 12 + length
        if kind == b"IEND":
            return pos == size
    return False


def _is_image(path: Path, suffix: str) -> bool:
    """The file is the image or font its suffix says, checked by structure, so a real header with other data after the
    image is not one: PNG chunks walked to IEND with nothing after, WEBP, BMP and WOFF by their length field. JPEG (ending
    in EOI), GIF (in its trailer), ICO and TrueType/OpenType fonts have no such cheap check: they are skipped only up to
    UNVERIFIED_IMAGE_MAX_BYTES (and UNVERIFIED_IMAGE_MAX_TOTAL_BYTES per repo, scan_repo)."""
    data = path.read_bytes()
    size = len(data)
    if suffix == ".png":
        return data.startswith(b"\x89PNG\r\n\x1a\n") and _png_is_whole(data)
    if suffix == ".webp":
        return data[:4] == b"RIFF" and data[8:12] == b"WEBP" and size >= 12 and struct.unpack("<I", data[4:8])[0] + 8 == size
    if suffix == ".bmp":
        return data[:2] == b"BM" and size >= 6 and struct.unpack("<I", data[2:6])[0] == size
    if suffix in (".woff", ".woff2"):
        magic = b"wOFF" if suffix == ".woff" else b"wOF2"
        return data[:4] == magic and size >= 12 and struct.unpack(">I", data[8:12])[0] == size
    if size > UNVERIFIED_IMAGE_MAX_BYTES:
        return False
    if suffix in (".jpg", ".jpeg"):
        return data.startswith(b"\xff\xd8\xff") and data.rstrip(b"\0").endswith(b"\xff\xd9")
    if suffix == ".gif":
        return data.startswith((b"GIF87a", b"GIF89a")) and data.endswith(b";")
    magic = {".ico": (b"\x00\x00\x01\x00",), ".ttf": (b"\x00\x01\x00\x00", b"true"), ".otf": (b"OTTO",)}
    return data.startswith(magic[suffix])


def _is_zlib(head: bytes) -> bool:
    """A zlib stream (RFC 1950 header, and the start of it inflates)."""
    if len(head) < 6 or head[0] & 0x0F != 8 or head[0] >> 4 > 7 or (head[0] * 256 + head[1]) % 31:
        return False
    try:
        inflater = zlib.decompressobj()
        out = inflater.decompress(head)
    except zlib.error:
        return False
    return bool(out) or inflater.eof


def _is_lzma_alone(head: bytes) -> bool:
    """A .lzma stream: properties byte, dictionary size, uncompressed size, then a range coder starting with 0."""
    if len(head) < 14 or head[0] >= 225 or head[13] != 0:
        return False
    try:
        return bool(lzma.LZMADecompressor(format=lzma.FORMAT_ALONE).decompress(head))
    except lzma.LZMAError:
        return False


def _looks_binary(sample: bytes) -> bool:
    """High entropy (compressed, encrypted), or mostly control bytes and invalid UTF-8 (brotli, XORed text). NULs are left
    out: the scan reads a file with NULs as text, and they cannot hide item text. Text XORed with a key that keeps it
    printable reads as text and matches nothing: that is the Claude review's to see (the script must decode it)."""
    sample = sample.replace(b"\0", b"")
    if not sample:
        return False
    if len(sample) >= _ENTROPY_MIN_BYTES:
        entropy = -sum(n / len(sample) * math.log2(n / len(sample)) for n in Counter(sample).values())
        if entropy > _ENTROPY_BITS:
            return True
    text = codecs.getincrementaldecoder("utf-8")("replace").decode(sample)
    bad = sum(1 for c in text if c == "\ufffd" or (c < " " and c not in "\t\n\r\f\v\b") or c == "\x7f")
    return bad > _NONTEXT_SHARE * max(len(text), 1)


def _is_serialized(path: Path) -> bool:
    """Compressed, serialized or otherwise unreadable data, whatever the file's name: by magic bytes (bzip2 and rar by
    their fuller signatures), a zlib or lzma-alone stream, or binary-looking content (brotli and XORed data have no magic)."""
    sample = _sample(path)
    head = sample[:16]
    if head.startswith(_SERIALIZED_MAGIC) or head.startswith(_RAR_SIGNATURES):
        return True
    if (
        head[:3] == b"BZh"
        and head[3:4] in (b"1", b"2", b"3", b"4", b"5", b"6", b"7", b"8", b"9")
        and sample[4:10] in (_BZIP2_BLOCK, _BZIP2_EMPTY)
    ):
        return True
    return _is_zlib(sample) or _is_lzma_alone(sample) or _looks_binary(sample)


def _text_pieces(path: Path) -> Iterator[str]:
    """A file's text in pieces cut at whitespace; a parquet file's string cells."""
    if path.suffix == ".parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches(batch_size=1000):
            for column in batch.columns:
                if pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
                    for value in column.to_pylist():
                        if value:
                            yield value + "\n"
        return
    with open(path, encoding="utf-8", errors="ignore") as handle:
        carry = ""
        while chunk := handle.read(REPO_READ_CHARS):
            text = carry + chunk.replace("\0", "")  # NULs between letters would split every word
            cut = max(text.rfind(" "), text.rfind("\n"))
            if cut <= 0:
                carry = text
                continue
            yield text[:cut]
            carry = text[cut:]
        if carry:
            yield carry


def file_matches(path: Path, index: BenchmarkIndex) -> dict[str, int]:
    """benchmark -> distinct n-grams of the file, streamed piece by piece (the last NGRAM - 1 tokens carried over)."""
    hit: dict[int, str] = {}
    tail: list[str] = []
    for piece in _text_pieces(path):
        toks = tail + tokens(piece)
        hit.update(index.match_hashes(_hashes(toks)))
        tail = toks[-(NGRAM - 1) :]
    return dict(Counter(hit.values())) if len(hit) >= MIN_NGRAMS else {}


def scan_repo(root: str | Path, index: BenchmarkIndex | None = None) -> dict:
    """side_submissions.benchmark_scan of a repo checkout: every regular file outside .git and answers/ (symlinks not
    followed), binary files skipped (parquet read), files past the byte caps listed as not scanned."""
    index = benchmark_index() if index is None else index
    root = Path(root)
    out = {
        "files_scanned": 0,
        "bytes_scanned": 0,
        "matched_files": [],
        "not_scanned": [],
        "binary_skipped": [],
        "benchmarks": list(index.names),
    }
    unverified_bytes = 0
    if not len(index):
        return out
    for folder, dirs, files in os.walk(root, followlinks=False):
        rel_folder = Path(folder).relative_to(root)
        dirs[:] = sorted(d for d in dirs if not (rel_folder == Path(".") and d in REPO_SKIP_DIRS) and d != ".git")
        for name in sorted(files):
            path = Path(folder) / name
            rel = str(path.relative_to(root))
            if path.is_symlink() or not path.is_file():
                continue
            size = path.stat().st_size
            if size > REPO_MAX_FILE_BYTES or out["bytes_scanned"] + size > REPO_MAX_TOTAL_BYTES:
                if len(out["not_scanned"]) < MAX_LISTED:
                    out["not_scanned"].append(rel)
                continue
            try:
                suffix = path.suffix.lower()
                if suffix in SKIPPED_BINARY_SUFFIXES and size <= SKIPPED_BINARY_MAX_BYTES and _is_image(path, suffix):
                    if suffix in UNVERIFIED_IMAGE_SUFFIXES:
                        unverified_bytes += size
                        if unverified_bytes > UNVERIFIED_IMAGE_MAX_TOTAL_BYTES:
                            if len(out["not_scanned"]) < MAX_LISTED:
                                out["not_scanned"].append(f"{rel} (over the repo's unverified image budget: not scanned)")
                            continue
                    if len(out["binary_skipped"]) < MAX_LISTED:
                        out["binary_skipped"].append(rel)
                    continue
                serialized = suffix in _SERIALIZED_SUFFIXES or (suffix != ".parquet" and _is_serialized(path))
                if suffix != ".parquet" and (serialized or _is_binary(path)):
                    if serialized or suffix in SKIPPED_BINARY_SUFFIXES:
                        if len(out["not_scanned"]) < MAX_LISTED:
                            out["not_scanned"].append(f"{rel} (binary: not scanned)")
                        continue
                    # any other file with a NUL byte: read as text, the NULs ignored (a NUL cannot hide item text)
                hit = file_matches(path, index)
            except Exception as e:  # noqa: BLE001 - an unreadable file (a broken parquet) is listed, never a crash
                if len(out["not_scanned"]) < MAX_LISTED:
                    out["not_scanned"].append(f"{rel} ({type(e).__name__})")
                continue
            out["files_scanned"] += 1
            out["bytes_scanned"] += size
            if hit:
                out["matched_files"].append({"path": rel, "benchmarks": hit})
    return out


# --- Holds ---------------------------------------------------------------------------------------------------------------


def _json(value) -> dict:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def hold_reason(entry: dict, files: list[dict]) -> str | None:
    """Why the entry is held for its benchmark matches (HOLD_MIN_ROWS rows over its open stage files, HOLD_MIN_REPO_FILES
    repo files) or for repo files the scan could not read (not_scanned), or None."""
    reasons = []
    repo = _json(entry.get("benchmark_scan"))
    matched_files = repo.get("matched_files") or []
    if matched_files and len(matched_files) >= HOLD_MIN_REPO_FILES:
        shown = ", ".join(f"{m['path']} ({', '.join(sorted(m.get('benchmarks') or {}))})" for m in matched_files[:3])
        reasons.append(f"{len(matched_files)} repo files hold crown benchmark item text: {shown}")
    not_scanned = repo.get("not_scanned") or []
    if not_scanned:
        reasons.append(f"{len(not_scanned)} repo files could not be scanned for benchmark text: {', '.join(not_scanned[:3])}")
    rows = 0
    by_benchmark: Counter = Counter()
    for row in files:
        if row.get("hotkey") != entry.get("hotkey") or row.get("rejected_at"):
            continue
        record = _json(row.get("benchmark_scan"))
        rows += int(record.get("rows_matched") or 0)
        by_benchmark.update(record.get("benchmarks") or {})
    if rows >= HOLD_MIN_ROWS:
        named = ", ".join(f"{name} {count}" for name, count in by_benchmark.most_common())
        reasons.append(f"{rows} answers rows match crown benchmark items ({named})")
    return f"{HOLD_PREFIX} {'; '.join(reasons)}" if reasons else None


async def apply_benchmark_holds(
    tournament_id: str, entries: dict[str, dict], files: list[dict], psql_db, discord_url=None
) -> dict:
    """Hold (code_review = needs_review) every entry with a heavy benchmark match that has no review status yet (the code
    review runs after round 1) or a clean one: copy_stage.HOLDABLE, like the copy check, which runs just before it. A hold
    or an operator's decision is never overwritten. Returns the holds placed (hotkey -> reason)."""
    import validator.db.sql.side_tournament as side_sql
    from validator.side_tournament import copy_stage
    from validator.side_tournament import review

    placed = {}
    for hotkey, entry in entries.items():
        if entry.get("code_review") not in copy_stage.HOLDABLE:
            continue
        reason = hold_reason(entry, files)
        if reason is None:
            continue
        if await side_sql.hold_clean_side_submission(tournament_id, hotkey, reason[:500], psql_db):
            placed[hotkey] = reason
            logger.warning(f"Side tournament {tournament_id}: {hotkey} is held: {reason}")
            await review._notify(tournament_id, hotkey, "needs_review", reason, discord_url, "Side tournament benchmark scan")
    return placed
