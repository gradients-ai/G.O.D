"""The crown benchmark contamination checks (validator/side_tournament/contamination.py) on invented benchmark items."""

import json
from types import SimpleNamespace

import pytest

from ops.tools.benchmarks.common import BenchmarkItem
from ops.tools.side_tournament import benchmark_hashes
from validator.side_tournament import contamination


IFEVAL_ITEM = (
    "Write a limerick about a purple walrus who collects antique brass telescopes on the northern coast, and "
    "do not use any commas in your entire reply."
)
AIME_ITEM = (
    "Let N be the number of ordered triples of positive integers a b c with a times b times c equal to 2025 "
    "such that a divides b and b divides c. Find the remainder when N is divided by 1000."
)
MMLU_ITEM = (
    "Which of the following best explains why the quarterly yield of the fictional Zanthor bond rose sharply "
    "after the central bank of Veltria lowered its overnight lending rate? Options: A B C D E F G H I J"
)
LCB_ITEM = (
    "You are given a string S of length N consisting of lowercase letters. Count the number of indices i such "
    "that the substring starting at i reads the same forwards and backwards for exactly three characters."
)
TB2_ITEM = (
    "Configure the nginx server in the container so that requests to the /metrics path are proxied to the local "
    "exporter on port 9100 and every other path returns a static page reading hello terminal."
)
IFBENCH_ITEM = (
    "Describe the migration of the silver lantern moths across the salt flats in exactly three sentences where each "
    "sentence has the same number of characters and no word repeats."
)
OTHER = "An honest answer about something else entirely: the sum is 42 because six times seven is forty two, done."


def _items(*texts):
    return [BenchmarkItem(id=f"x{n}", prompt=text) for n, text in enumerate(texts)]


POOLS = {
    "ifeval": _items(IFEVAL_ITEM),
    "maths": _items(AIME_ITEM),
    "beyond_aime": [],
    "lcb": _items(LCB_ITEM),
    "mmlu_pro": _items(MMLU_ITEM),
    "ifbench": _items(IFBENCH_ITEM),
}


@pytest.fixture
def index():
    return contamination.build_index({**POOLS, "tb2": _items(TB2_ITEM)})


def test_a_row_reproducing_a_benchmark_item_is_dropped_whatever_its_punctuation(index):
    disguised = '"' + AIME_ITEM.upper().replace(" ", "  ").replace("Find", "\\nFind") + '"'
    rows = [
        {"id": "r0", "completion": f"Sure. {disguised} The answer is 17."},
        {"id": "r1", "completion": OTHER},
        {"id": "r2", "completion": " ".join(AIME_ITEM.split()[:12])},  # under one n-gram: too short to call
        {"id": "r3", "completion": f"Task: {TB2_ITEM}"},
    ]
    report = contamination.scan_rows(rows, index)
    assert report.dropped_ids == ["r0", "r3"]
    assert report.record() == {
        "rows_scanned": 4,
        "rows_matched": 2,
        "benchmarks": {"maths": 1, "tb2": 1},
        "examples": ["r0", "r3"],
    }


def test_boilerplate_shared_by_several_benchmark_items_is_not_indexed():
    shared = "think step by step and then give your final answer on its own line after the word answer please"
    items = _items(*(f"{shared} question number {n} about {word}" for n, word in enumerate(("cats", "dogs", "owls"))))
    index = contamination.build_index({"maths": items})
    assert contamination.text_matches(f"Reminder: {shared}.", index) == {}
    assert contamination.text_matches(f"{shared} question number 1 about dogs", index) == {"maths": 3}  # the windows holding "1"


def test_the_if_and_maths_pools_drop_questions_overlapping_ifeval_aime_beyondaime_mmlu_pro_and_ifbench(index):
    questions = [
        ("q-ifeval", f"{IFEVAL_ITEM} Also add a title."),
        ("q-aime", f"Solve: {AIME_ITEM}"),
        ("q-mmlu", MMLU_ITEM),
        ("q-ifbench", f"{IFBENCH_ITEM} Use British spelling."),
        ("q-lcb", LCB_ITEM),  # LiveCodeBench is not one of the IF and maths pools' benchmarks
        ("q-ok", OTHER),
    ]
    for stage in ("if", "maths"):
        check = contamination.check_question_set(stage, questions, index)
        assert check.pool_excluded == {"q-ifeval", "q-aime", "q-mmlu", "q-ifbench"}
        assert check.matches["q-aime"] == {"maths": pytest.approx(len(AIME_ITEM.split()) - 12, abs=2)}
    assert contamination.check_question_set("code", questions, index).pool_excluded == frozenset()


def test_benchmark_ngrams_common_in_our_own_set_are_template_phrases(index):
    template = " ".join(IFEVAL_ITEM.split()[-16:])  # our IF set's constraint wording happens to be IFEval's
    questions = [(f"q{n}", f"Write about topic {n}. {template}") for n in range(contamination.COMMON_MAX_DOCS + 1)]
    check = contamination.check_question_set("if", questions + [("q-copy", IFEVAL_ITEM)], index)
    assert check.common and not {f"q{n}" for n in range(len(questions))} & check.pool_excluded
    assert check.pool_excluded == {"q-copy"}  # the rest of the item still matches
    stage_index = index.without(check.common)
    assert contamination.text_matches(f"Honest: {template}", stage_index) == {}


def test_the_hash_file_holds_no_benchmark_text_and_round_trips(index, tmp_path, monkeypatch):
    path = tmp_path / "ngrams.npz"
    contamination.save_index(index, path)
    import zipfile

    with zipfile.ZipFile(path) as archive:
        raw = b"".join(archive.read(name) for name in archive.namelist())
    for word in (b"walrus", b"telescopes", b"Zanthor", b"nginx", b"divides"):
        assert word not in raw
    loaded = contamination.load_index(path)
    assert loaded.names == index.names and (loaded.hashes == index.hashes).all()
    assert contamination.text_matches(TB2_ITEM, loaded) == {"tb2": len(TB2_ITEM.split()) - 12}
    only_maths = contamination.load_index(path, names=("maths",))
    assert contamination.text_matches(IFEVAL_ITEM, only_maths) == {} and contamination.text_matches(AIME_ITEM, only_maths)

    monkeypatch.setattr(contamination, "HASHES_PATH", path)
    monkeypatch.setattr(contamination, "LOADERS", {"maths": lambda: pytest.fail("the hash file is read, not the loaders")})
    assert contamination.text_matches(TB2_ITEM, contamination.benchmark_index()) == {"tb2": len(TB2_ITEM.split()) - 12}


def test_without_a_hash_file_the_index_comes_from_the_loaders(monkeypatch):
    calls = []
    loaders = {name: (lambda name=name: calls.append(name) or POOLS[name]) for name in POOLS}
    monkeypatch.setattr(contamination, "LOADERS", loaders)
    index = contamination.benchmark_index()
    assert contamination.text_matches(MMLU_ITEM, index) and contamination.benchmark_index() is index
    assert sorted(calls) == sorted(POOLS)  # once per process


def test_the_repo_scan_reads_every_text_file_but_answers_and_git(index, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    (tmp_path / "answers" / "maths").mkdir(parents=True)
    (tmp_path / "answers" / "maths" / "a.json").write_text(json.dumps([{"id": "1", "completion": AIME_ITEM}]))
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "packed").write_text(AIME_ITEM)
    (tmp_path / "train.py").write_text(f"PROMPTS = [{json.dumps(MMLU_ITEM)}]\n")
    (tmp_path / "data").mkdir()
    pq.write_table(pa.table({"text": [OTHER, LCB_ITEM], "n": [1, 2]}), tmp_path / "data" / "extra.parquet")
    (tmp_path / "weights.bin").write_bytes(b"\0" + AIME_ITEM.encode())
    (tmp_path / "README.md").write_text(OTHER)
    (tmp_path / "broken.parquet").write_bytes(b"not parquet")
    out = contamination.scan_repo(tmp_path, index)
    assert sorted(out["matched_files"], key=lambda m: m["path"]) == [
        {"path": "data/extra.parquet", "benchmarks": {"lcb": len(LCB_ITEM.split()) - 12}},
        {"path": "train.py", "benchmarks": {"mmlu_pro": len(MMLU_ITEM.split()) - 12}},
    ]
    assert out["files_scanned"] == 3
    assert out["not_scanned"] == ["broken.parquet (ArrowInvalid)", "weights.bin (binary: not scanned)"]


def test_binary_looking_files_are_read_as_text_or_listed_and_hold_the_entry(index, tmp_path):
    """Review M5 (red team R13): a text file with a NUL near its start, NULs between its letters, an archive or weights
    are no longer skipped silently; only small images and fonts are."""
    import gzip

    (tmp_path / "items.txt").write_bytes(b"\0" + AIME_ITEM.encode())
    (tmp_path / "spread.txt").write_bytes("\0".join(LCB_ITEM).encode())
    (tmp_path / "items.txt.gz").write_bytes(gzip.compress(AIME_ITEM.encode()))
    (tmp_path / "adapter.safetensors").write_bytes(b"{}" + b"\0" * 64)
    (tmp_path / "logo.png").write_bytes(_png())
    out = contamination.scan_repo(tmp_path, index)
    assert sorted(m["path"] for m in out["matched_files"]) == ["items.txt", "spread.txt"]
    assert sorted(out["not_scanned"]) == ["adapter.safetensors (binary: not scanned)", "items.txt.gz (binary: not scanned)"]
    assert out["binary_skipped"] == ["logo.png"]
    unscanned = {"hotkey": "a", "benchmark_scan": json.dumps({"matched_files": [], "not_scanned": out["not_scanned"]})}
    assert "could not be scanned" in contamination.hold_reason(unscanned, [])
    skipped_only = {"hotkey": "a", "benchmark_scan": json.dumps({"matched_files": [], "binary_skipped": ["logo.png"]})}
    assert contamination.hold_reason(skipped_only, []) is None


def test_compressed_data_under_any_name_and_a_fake_image_hold_the_entry(index, tmp_path):
    """Review M6: the scan's hold went by suffix; a gzip named data.dat or with no suffix, and a zip named .png, were read
    as text (or skipped) and matched nothing."""
    import gzip
    import io
    import zipfile

    (tmp_path / "data.dat").write_bytes(gzip.compress(AIME_ITEM.encode()))
    (tmp_path / "blob").write_bytes(gzip.compress(LCB_ITEM.encode()))
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("items.txt", AIME_ITEM)
    (tmp_path / "logo.png").write_bytes(archive.getvalue())
    (tmp_path / "real.png").write_bytes(_png())
    out = contamination.scan_repo(tmp_path, index)
    assert sorted(out["not_scanned"]) == [
        "blob (binary: not scanned)",
        "data.dat (binary: not scanned)",
        "logo.png (binary: not scanned)",
    ]
    assert out["binary_skipped"] == ["real.png"]


def _png(extra: bytes = b"") -> bytes:
    import struct
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"\0\0")) + chunk(b"IEND", b"") + extra


def test_zlib_xored_high_entropy_data_and_data_after_an_image_hold_the_entry(index, tmp_path):
    """Review M3 (f040663b): a zlib stream, XORed text, random-looking bytes with no magic, and compressed text behind a
    real PNG were read as text (matching nothing) or skipped as an image."""
    import os
    import zlib

    text = (AIME_ITEM + " ") * 40
    (tmp_path / "data.dat").write_bytes(zlib.compress(text.encode()))
    (tmp_path / "xored.bin2").write_bytes(bytes(b ^ 0xA5 for b in text.encode()))
    (tmp_path / "noise").write_bytes(os.urandom(8192))
    (tmp_path / "logo.png").write_bytes(_png(zlib.compress(text.encode())))
    (tmp_path / "photo.jpg").write_bytes(b"\xff\xd8\xff" + os.urandom(2000) + b"\xff\xd9")
    (tmp_path / "big.jpg").write_bytes(b"\xff\xd8\xff" + os.urandom(contamination.UNVERIFIED_IMAGE_MAX_BYTES) + b"\xff\xd9")
    (tmp_path / "notes.md").write_text("Plain notes, BZh and Rar! at the start are fine.\n" * 50)
    out = contamination.scan_repo(tmp_path, index)
    assert sorted(out["not_scanned"]) == [
        "big.jpg (binary: not scanned)",
        "data.dat (binary: not scanned)",
        "logo.png (binary: not scanned)",
        "noise (binary: not scanned)",
        "xored.bin2 (binary: not scanned)",
    ]
    assert out["binary_skipped"] == ["photo.jpg"]
    assert out["files_scanned"] == 1


def test_many_small_unverified_images_past_the_repo_budget_hold_the_entry(index, tmp_path, monkeypatch):
    """JPEG, GIF, ICO and font files are checked by their ends only, so they are skipped up to a total
    per repo; the rest are not scanned (held). Verified formats (PNG) do not count."""
    import os

    monkeypatch.setattr(contamination, "UNVERIFIED_IMAGE_MAX_TOTAL_BYTES", 5000)
    for n in range(3):
        (tmp_path / f"p{n}.jpg").write_bytes(b"\xff\xd8\xff" + os.urandom(2000) + b"\xff\xd9")
    (tmp_path / "f.gif").write_bytes(b"GIF89a" + os.urandom(100) + b";")
    (tmp_path / "logo.png").write_bytes(_png())
    out = contamination.scan_repo(tmp_path, index)
    assert out["binary_skipped"] == ["f.gif", "logo.png", "p0.jpg", "p1.jpg"]
    assert out["not_scanned"] == ["p2.jpg (over the repo's unverified image budget: not scanned)"]


def test_a_long_file_is_matched_across_read_pieces(index, tmp_path, monkeypatch):
    monkeypatch.setattr(contamination, "REPO_READ_CHARS", 64)  # the item spans many pieces
    (tmp_path / "notes.txt").write_text(("filler " * 50) + IFEVAL_ITEM + (" filler" * 50))
    assert contamination.scan_repo(tmp_path, index)["matched_files"][0]["benchmarks"] == {"ifeval": len(IFEVAL_ITEM.split()) - 12}


def _file(hotkey, matched, rejected=False):
    return {"hotkey": hotkey, "rejected_at": "t" if rejected else None, "benchmark_scan": json.dumps({"rows_matched": matched})}


def test_heavy_matches_hold_an_entry():
    rows = contamination.HOLD_MIN_ROWS
    entry = {"hotkey": "a", "benchmark_scan": {"matched_files": []}}
    assert contamination.hold_reason(entry, [_file("a", rows - 1), _file("b", rows)]) is None  # light; b is not a's
    assert contamination.hold_reason(entry, [_file("a", rows - 1), _file("a", 5, rejected=True)]) is None
    assert contamination.hold_reason(entry, [_file("a", rows - 2), _file("a", 2)]).startswith(contamination.HOLD_PREFIX)
    repo = {"hotkey": "a", "benchmark_scan": json.dumps({"matched_files": [{"path": "x.py", "benchmarks": {"lcb": 3}}]})}
    assert "x.py (lcb)" in contamination.hold_reason(repo, [])


@pytest.mark.asyncio
async def test_a_hold_replaces_no_review_yet_or_a_passing_one(monkeypatch):
    import validator.db.sql.side_tournament as side_sql
    from validator.side_tournament import review

    held, told = [], []

    async def hold(tid, hotkey, reason, db):
        held.append(hotkey)
        return True

    async def notify(tid, hotkey, status, reason, url, title):
        told.append((hotkey, status))

    monkeypatch.setattr(side_sql, "hold_clean_side_submission", hold)
    monkeypatch.setattr(review, "_notify", notify)
    heavy = json.dumps({"matched_files": [{"path": "data.txt", "benchmarks": {"maths": 9}}]})
    entries = {
        "a": {"hotkey": "a", "code_review": "clean", "benchmark_scan": heavy},
        "b": {"hotkey": "b", "code_review": "accepted", "benchmark_scan": heavy},  # an operator already decided
        "c": {"hotkey": "c", "code_review": "pending", "benchmark_scan": heavy},  # held once its review passes
        "d": {"hotkey": "d", "code_review": "clean", "benchmark_scan": None},
        "e": {"hotkey": "e", "code_review": None, "benchmark_scan": heavy},  # before round 1: no code review yet
    }
    placed = await contamination.apply_benchmark_holds("t", entries, [], SimpleNamespace())
    assert list(placed) == held == ["a", "e"] and told == [("a", "needs_review"), ("e", "needs_review")]


def test_the_hash_builder_reads_tb2_instructions_and_solutions(tmp_path):
    task = tmp_path / "nginx-metrics"
    (task / "solution").mkdir(parents=True)
    (task / "instruction.md").write_text(TB2_ITEM)
    (task / "solution" / "solve.sh").write_text("echo configured")
    old = tmp_path / "old-style"
    old.mkdir()
    (old / "task.yaml").write_text(f"instruction: {json.dumps(OTHER)}\n")
    (tmp_path / "README.md").write_text("not a task")
    items = benchmark_hashes.tb2_items(tmp_path)
    assert [(i.id, i.prompt) for i in items] == [("nginx-metrics", f"{TB2_ITEM}\n\necho configured"), ("old-style", OTHER)]
    index = benchmark_hashes.build(str(tmp_path), loaders={name: (lambda p=p: p) for name, p in POOLS.items()})
    assert contamination.text_matches(TB2_ITEM, index) == {"tb2": len(TB2_ITEM.split()) - 12}
    assert contamination.text_matches(MMLU_ITEM, index) == {"mmlu_pro": len(MMLU_ITEM.split()) - 12}
    assert set(index.names) == set(contamination.SCAN_BENCHMARKS) - {"gpqa", "supergpqa"}  # no fixture pool for them


SUPERGPQA_ROW = {
    "uuid": "0f0f",
    "question": "Which invented alloy of the fictional Korvath foundry keeps its tensile strength above the melting point of "
    "ordinary bronze when quenched in the brine of the Ossarian sea?",
    "options": ["the grey one", "the blue one", "the red one", "the green one"],
    "answer_letter": "B",
    "field": "Metallurgy",
    "difficulty": "hard",
}


def test_a_row_quoting_a_supergpqa_question_is_dropped_and_the_pools_are_checked_against_it():
    from ops.tools.benchmarks import supergpqa

    assert "supergpqa" in contamination.SCAN_BENCHMARKS and "gpqa" in contamination.SCAN_BENCHMARKS
    for stage in ("if", "maths"):
        assert {"gpqa", "supergpqa"} <= set(contamination.POOL_BENCHMARKS[contamination.stages.as_stage(stage)])
    index = contamination.build_index({**POOLS, "supergpqa": [supergpqa.item_from_row(SUPERGPQA_ROW)]})
    rows = [
        {"id": "r0", "completion": f"Q: {SUPERGPQA_ROW['question']} The answer is (B)."},
        {"id": "r1", "completion": OTHER},
    ]
    report = contamination.scan_rows(rows, index)
    assert report.dropped_ids == ["r0"] and report.record()["benchmarks"] == {"supergpqa": 1}
    check = contamination.check_question_set("maths", [("m1", SUPERGPQA_ROW["question"]), ("m2", OTHER)], index)
    assert check.pool_excluded == {"m1"}


def test_the_committed_hash_file_indexes_every_supergpqa_item_beside_gpqa():
    from pathlib import Path

    index = contamination.load_index(Path(contamination.__file__).with_name("benchmark_ngrams.npz"))  # HASHES_PATH is off here
    assert index.items["supergpqa"] == 26_529 and index.items["gpqa"] == 542
    assert set(index.names) == set(contamination.SCAN_BENCHMARKS)
