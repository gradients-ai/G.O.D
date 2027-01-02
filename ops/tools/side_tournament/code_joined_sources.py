"""Code sources of build_code_dataset.py whose rows need a join before they can be adapted.

    rstar_synthetic    microsoft/rStar-Coder: synthetic_rl_testcase (question_id, question, inputs, outputs) joined by
                       question_id to synthetic_rl (seed_question, seed_source) and by question text to synthetic_sft
                       (code; few RL problems have one). Model-written problems, so a train-only tier (never drawn
                       into a pool).
    openr1_codeforces  open-r1/codeforces verifiable_tests (official and generated tests, checker) joined by problem id to
                       the accepted Python 3 / PyPy 3 submissions of open-r1/codeforces-submissions (data config).

The reader does the join and yields rows that already hold their references ("solutions"); the adapters here only map
a joined row to a Problem, so the tests feed joined jsonl rows through build_code_dataset.local_reader. Each join index
is a sqlite file in the build's work dir, built once by streaming the other dataset's parquet shards (only the needed
columns).
"""

import hashlib
import json
import os
import sqlite3
import sys
import time
import urllib.parse
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from ops.tools.side_tournament import build_code_dataset as b


RSTAR = "microsoft/rStar-Coder"
OPENR1 = "open-r1/codeforces"
OPENR1_SUBMISSIONS = "open-r1/codeforces-submissions"
OPENR1_MAX_YEAR = 2022  # LiveCodeBench starts in May 2023: later contests are never read
PYTHON_LANGUAGES = ("Python 3", "PyPy 3", "PyPy 3-64")  # in order of preference: the grader runs CPython
MAX_REFERENCES = 3


def question_hash(text: str) -> str:
    return hashlib.sha256(b.norm_ws(text).encode()).hexdigest()[:24]


def _json_list(value) -> list | None:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            data = json.loads(value)
        except json.JSONDecodeError:
            return None
        return data if isinstance(data, list) else None
    return None


# ---- adapters (joined rows -> Problem)


def adapt_rstar(row: dict) -> b.Problem | str:
    inputs, outputs = _json_list(row.get("inputs")), _json_list(row.get("outputs"))
    if inputs is None or outputs is None or len(inputs) != len(outputs):
        return "unparseable"
    if not all(isinstance(x, str) for x in inputs + outputs):
        return "unparseable"
    solutions = [code for code in (b._code(s) for s in row.get("solutions") or []) if code]
    return b.Problem(
        source="rstar_synthetic",
        source_id=str(row.get("question_id")),
        statement=str(row.get("question") or ""),
        tests=[{"input": i, "output": o} for i, o in zip(inputs, outputs)],
        solutions=solutions,
        meta={"seed_source": row.get("seed_source")},
        tier=b.TIER_TRAIN_ONLY,
        seed_statement=str(row.get("seed_question") or "") or None,
    )


def openr1_statement(row: dict) -> str:
    """A Codeforces statement in TACO's layout (legend, input, output, examples, note)."""
    parts = [str(row.get("description") or "").strip()]
    for name, column in (("Input", "input_format"), ("Output", "output_format")):
        if row.get(column):
            parts.append(f"-----{name}-----\n\n{str(row[column]).strip()}")
    examples = row.get("examples") or []
    if examples:
        parts.append("-----Examples-----\n" + "\n".join(f"Input\n{e['input']}\nOutput\n{e['output']}" for e in examples))
    if row.get("note"):
        parts.append(f"-----Note-----\n\n{str(row['note']).strip()}")
    return "\n\n".join(p for p in parts if p)


def _truncated(test: dict) -> bool:
    return str(test.get("input", "")).rstrip().endswith("...") or str(test.get("output", "")).rstrip().endswith("...")


def adapt_openr1(row: dict, max_year: int = OPENR1_MAX_YEAR) -> b.Problem | str:
    try:
        year = int(row.get("contest_start_year") or 0)
    except (TypeError, ValueError):
        return "unparseable"
    if not year or year > max_year:
        return "too_recent"
    if row.get("interaction_format"):
        return "interactive"
    if (row.get("input_mode") or "stdio") != "stdio":
        return "not_stdio"
    if row.get("generated_checker"):
        return "special_judge"  # open-r1 wrote a checker: more than one output is accepted
    pid = str(row.get("id") or "")
    if "/" not in pid:
        return "unparseable"
    contest, index = pid.split("/", 1)
    tests = []
    for column in ("examples", "official_tests", "generated_tests"):
        for test in row.get(column) or []:
            if isinstance(test, dict) and isinstance(test.get("input"), str) and isinstance(test.get("output"), str):
                if not _truncated(test):
                    tests.append({"input": test["input"], "output": test["output"]})
    if not tests:
        return "no_tests"
    solutions = [code for code in row.get("solutions") or [] if isinstance(code, str) and code.strip()]
    return b.Problem(
        source="openr1_codeforces",
        source_id=pid,
        statement=openr1_statement(row),
        tests=tests,
        solutions=solutions,
        url=f"https://codeforces.com/problemset/problem/{contest}/{index}",
        title=row.get("title") or None,
        key=f"codeforces/{contest}/{index.upper()}",
        meta={"year": year, "rating": row.get("rating"), "official_tests_complete": row.get("official_tests_complete")},
    )


# ---- join indexes


def _index(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(str(path), check_same_thread=False)
    db.execute("CREATE TABLE IF NOT EXISTS ref (k TEXT, rank REAL, code TEXT, seed TEXT, seed_source TEXT, shard TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS done (name TEXT PRIMARY KEY)")
    return db


def build_rstar_index(db: sqlite3.Connection, sft_urls: list[str], rl_urls: list[str]) -> Counter:
    """question hash -> synthetic_sft solutions (code), and question_id -> synthetic_rl seed problem, one shard at a
    time (resumable). synthetic_sft and synthetic_rl are mostly different problems (a 500-row check matched 2 by
    text), so most RL problems get no reference: the build keeps them only with train_only_without_reference."""
    stats: Counter = Counter()
    db.execute("CREATE TABLE IF NOT EXISTS seed (id TEXT PRIMARY KEY, seed TEXT, seed_source TEXT)")
    done = {name for (name,) in db.execute("SELECT name FROM done")}
    for url in sft_urls + rl_urls:
        if url in done:
            continue
        is_rl = url in rl_urls
        columns = ("question_id", "seed_question", "seed_source") if is_rl else ("question", "code")
        db.execute("DELETE FROM ref WHERE shard = ?", (url,))  # a shard cut off by a kill is read again
        rows = []
        for row, _ in b.iter_parquet_rows([url], columns, None, batch_rows=256):
            stats["rl_rows" if is_rl else "sft_rows"] += 1
            if is_rl:
                rows.append((row["question_id"], row.get("seed_question"), row.get("seed_source")))
            elif row.get("code") and row.get("question"):
                rows.append((question_hash(row["question"]), 0.0, row["code"], None, None, url))
            if len(rows) >= 2000:
                db.executemany(
                    "INSERT OR REPLACE INTO seed VALUES (?,?,?)" if is_rl else "INSERT INTO ref VALUES (?,?,?,?,?,?)", rows
                )
                rows = []
        db.executemany("INSERT OR REPLACE INTO seed VALUES (?,?,?)" if is_rl else "INSERT INTO ref VALUES (?,?,?,?,?,?)", rows)
        db.execute("INSERT INTO done VALUES (?)", (url,))
        db.commit()
        print(f"[rstar] indexed {url.rsplit('/', 1)[-1]}: {dict(stats)}", file=sys.stderr)
    db.execute("CREATE INDEX IF NOT EXISTS ref_k ON ref (k)")
    db.commit()
    return stats


def rstar_reader(testcase_urls: list[str], sft_urls: list[str], rl_urls: list[str], work: Path) -> b.RowReader:
    def read(cursor: dict | None) -> Iterator[tuple[dict, dict]]:
        db = _index(work / "rstar_index.sqlite")
        build_rstar_index(db, sft_urls, rl_urls)
        columns = ("question_id", "question", "inputs", "outputs")
        for row, cur in b.iter_parquet_rows(testcase_urls, columns, cursor, batch_rows=4):
            found = db.execute(
                "SELECT code FROM ref WHERE k = ? LIMIT ?", (question_hash(row["question"] or ""), MAX_REFERENCES)
            ).fetchall()
            seed = db.execute("SELECT seed, seed_source FROM seed WHERE id = ?", (str(row["question_id"]),)).fetchone()
            row["solutions"] = [code for (code,) in found]
            row["seed_question"], row["seed_source"] = seed if seed else (None, None)
            yield row, cur

    return read


def _hf_fsspec_open(url: str, block_size: int):
    """fsspec open of a parquet URL; Hugging Face requests carry HF_TOKEN when it is set (anonymous ones are rate
    limited)."""
    import fsspec

    kwargs = {}
    token = os.environ.get("HF_TOKEN")
    if token and urllib.parse.urlparse(url).hostname == urllib.parse.urlparse(b.HF).hostname:
        kwargs["headers"] = {"Authorization": f"Bearer {token}"}
    return fsspec.open(url, "rb", block_size=block_size, **kwargs)


def _retry_rate_limited(fn, what: str, attempts: int = b.HTTP_RATE_LIMIT_ATTEMPTS):
    """Run fn(); a 429 or 5xx from the server is retried from scratch with backoff."""
    from aiohttp.client_exceptions import ClientResponseError

    for attempt in range(attempts):
        try:
            return fn()
        except ClientResponseError as err:
            if (err.status != 429 and err.status < 500) or attempt == attempts - 1:
                raise
            wait = min(300.0, 10.0 * 2**attempt)
            print(f"HTTP {err.status} reading {what}; retry in {wait:.0f}s", file=sys.stderr)
            time.sleep(wait)


def _row_group_ranges(url: str) -> list[tuple[int, str, str]]:
    return _retry_rate_limited(lambda: _row_group_ranges_once(url), url.rsplit("/", 1)[-1])


def _row_group_ranges_once(url: str) -> list[tuple[int, str, str]]:
    import pyarrow.parquet as pq

    with _hf_fsspec_open(url, 1 << 16) as f:
        md = pq.ParquetFile(f).metadata
        names = [md.schema.column(c).name for c in range(md.num_columns)]
        col = names.index("problem_id")
        out = []
        for g in range(md.num_row_groups):
            st = md.row_group(g).column(col).statistics
            out.append((g, st.min if st and st.has_min_max else "", st.max if st and st.has_min_max else "￿"))
        return out


def build_openr1_index(db: sqlite3.Connection, submission_urls: list[str], wanted: set[str] | None) -> Counter:
    """problem id -> accepted Python 3 / PyPy 3 submissions (Python 3 first, then by time used). With wanted (a sample
    build), only the row groups whose problem_id range can hold a wanted id are read."""
    import pyarrow.parquet as pq

    stats: Counter = Counter()
    done = {name for (name,) in db.execute("SELECT name FROM done")}
    columns = ["problem_id", "programmingLanguage", "verdict", "timeConsumedMillis", "source"]
    tag = "all" if wanted is None else hashlib.sha256("\n".join(sorted(wanted)).encode()).hexdigest()[:12]
    for url in submission_urls:
        name = f"{url}#{tag}"
        if name in done or (wanted is not None and f"{url}#all" in done):
            continue
        db.execute("DELETE FROM ref WHERE shard = ?", (name,))
        groups = [g for g, lo, hi in _row_group_ranges(url) if wanted is None or any(lo <= w <= hi for w in wanted)]

        def read_shard(url=url, groups=groups, name=name) -> tuple[list, int]:
            rows, read = [], 0
            if not groups:
                return rows, read
            with _hf_fsspec_open(url, 4 << 20) as f:
                pf = pq.ParquetFile(f, pre_buffer=False, buffer_size=1 << 20)
                for batch in pf.iter_batches(batch_size=512, row_groups=groups, columns=columns):
                    for r in batch.to_pylist():
                        read += 1
                        lang = r.get("programmingLanguage")
                        if r.get("verdict") != "OK" or lang not in PYTHON_LANGUAGES or not r.get("source"):
                            continue
                        if wanted is not None and r["problem_id"] not in wanted:
                            continue
                        rank = PYTHON_LANGUAGES.index(lang) * 1e9 + float(r.get("timeConsumedMillis") or 0)
                        rows.append((r["problem_id"], rank, r["source"], None, lang, name))
            return rows, read

        rows, read = _retry_rate_limited(read_shard, url.rsplit("/", 1)[-1])
        stats["submissions_read"] += read
        db.executemany("INSERT INTO ref VALUES (?,?,?,?,?,?)", rows)
        db.execute("INSERT INTO done VALUES (?)", (name,))
        db.commit()
        stats["python_accepted"] += len(rows)
        print(f"[openr1] {url.rsplit('/', 1)[-1]}: {len(groups)} row groups, {len(rows)} python accepted", file=sys.stderr)
    db.execute("CREATE INDEX IF NOT EXISTS ref_k ON ref (k)")
    db.commit()
    return stats


OPENR1_COLUMNS = (
    "id",
    "contest_start_year",
    "interaction_format",
    "input_mode",
    "generated_checker",
    "title",
    "description",
    "input_format",
    "output_format",
    "note",
    "examples",
    "official_tests",
    "official_tests_complete",
    "generated_tests",
    "rating",
)


def openr1_wanted(problem_urls: list[str], limit: int, max_year: int) -> set[str]:
    """The ids among the first `limit` problem rows that the adapter can keep (year and checker), read from the small
    columns only: the sample build's reference join reads just their submissions."""
    wanted: set[str] = set()
    n = 0
    for row, _ in b.iter_parquet_rows(problem_urls, ("id", "contest_start_year", "generated_checker"), None, batch_rows=256):
        n += 1
        if n > limit:
            break
        try:
            year = int(row.get("contest_start_year") or 0)
        except (TypeError, ValueError):
            continue
        if 0 < year <= max_year and not row.get("generated_checker"):
            wanted.add(str(row["id"]))
    return wanted


def openr1_reader(problem_urls: list[str], submission_urls: list[str], work: Path, limit: int | None) -> b.RowReader:
    def read(cursor: dict | None) -> Iterator[tuple[dict, dict]]:
        db = _index(work / "openr1_submissions.sqlite")
        wanted = openr1_wanted(problem_urls, limit, OPENR1_MAX_YEAR) if limit is not None else None
        build_openr1_index(db, submission_urls, wanted)
        for row, cur in b.iter_parquet_rows(problem_urls, OPENR1_COLUMNS, cursor, batch_rows=1):
            found = db.execute(
                "SELECT code FROM ref WHERE k = ? ORDER BY rank LIMIT ?", (str(row.get("id")), MAX_REFERENCES)
            ).fetchall()
            row["solutions"] = list(dict.fromkeys(code for (code,) in found))
            yield row, cur

    return read


def remote_reader(spec: "b.SourceSpec", revision: str, work: Path, limit: int | None) -> b.RowReader:
    if spec.kind == "rstar":
        testcase = b.hf_files(spec.dataset, revision, spec.path)
        sft, rl = b.hf_files(spec.dataset, revision, "synthetic_sft"), b.hf_files(spec.dataset, revision, "synthetic_rl")
        return rstar_reader(testcase, sft, rl, work)
    if spec.kind == "openr1":
        problems = b.hf_files(spec.dataset, revision, spec.path)
        problems = [u for u in problems if "/train-" in u] + [u for u in problems if "/train-" not in u]
        subs_revision = b.hf_revision(OPENR1_SUBMISSIONS)
        return openr1_reader(problems, b.hf_files(OPENR1_SUBMISSIONS, subs_revision, "data"), work, limit)
    raise ValueError(f"not a joined source: {spec.name}")
