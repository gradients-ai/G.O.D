"""Build the public code question set of the Cascade tournament (cascade stage 3, build plan C5).

Sources are public Hugging Face datasets, streamed and pinned to a revision (never downloaded whole):

    taco_verified             likaixin/TACO-verified (one JSON array, read as a stream and resumed by byte offset)
    deepcoder_primeintellect  agentica-org/DeepCoder-Preview-Dataset, config primeintellect (SYNTHETIC-1 verified slice)
    deepcoder_taco            agentica-org/DeepCoder-Preview-Dataset, config taco
    primeintellect            PrimeIntellect/verifiable-coding-problems (python rows only; has problem URLs)
    ccplus, ccplus_2x..5x     ByteDance-Seed/Code-Contests-Plus, ccplus_1x..5x (tests, checker, TPR/TNR; the same
                              problems with 1x..5x generated tests)
    openr1_codeforces         open-r1/codeforces verifiable_tests (contests up to 2022, standard checker only) joined to
                              accepted Python submissions of open-r1/codeforces-submissions (code_joined_sources.py)
    rstar_synthetic           microsoft/rStar-Coder synthetic RL problems, a train-only tier (opt-in; code_joined_sources.py)

DeepCoder's lcbv5 and codeforces configs are LiveCodeBench-era problems and are never read.

Steps (each resumable from --work):
  1. ingest: stream each source in chunks; keep stdin/stdout problems with a Python reference solution (or a canonical
     key, so a copy can lend one); drop interactive, special-judge (multiple valid outputs, float tolerance) and
     weak-test problems; store up to stored_tests hidden tests per row (the largest first) and the samples (tests whose
     input is shown in the statement).
  2. merge: the copies of one problem (the same statement, or the same canonical key) pool their tests and references
     (a copy whose tests contradict is skipped); the kept tests are chosen large-first (samples, the large_tests
     largest, the rest spread), and the primary copy's own tests as before are kept as a fallback.
  3. verify (--verify): run up to verify_solutions references with the eval grader itself (code_tests_reward: its time,
     memory and output limits and its compare) on the merged tests, within reference_budget_s, else on the own tests;
     a problem none passes is dropped. Each question is tagged test_strength strong (largest kept test input >=
     strong_input_chars) or weak, and tier main or train_only.
  4. cluster: union-find over edges from the canonical problem key (URL or judge/contest/index), a long title, a shared
     non-trivial sample (input, output) pair, statement similarity (input/output sections stripped, boilerplate shingles
     removed, MinHash LSH), a train-only problem's seed statement and, with --cross-exec, "the verified reference
     solution of A passes every test of B" on candidates from statement top-k and a shared I/O signature (never all
     pairs). A train-only problem clustered with a main one is dropped.
  5. decontaminate against LiveCodeBench (all releases) by canonical key, title and statement 9-grams (and a
     train-only problem's seed); a matched problem's whole cluster is dropped.
  6. write questions.jsonl, clusters.json (to be published), decontamination.jsonl and manifest.json (with strong/weak
     counts by tier and source, and pool_draw: pool.stage_draw_check on the singleton main questions with the production
     split sizes, an upper bound of the audit's; a full build that fails it exits 3, as such a set cannot be pinned).

Reference solutions (verify and cross-exec) run in the eval grader's sandbox (code_tests_reward: an empty environment,
network and pid namespaces where unshare works) with --grader-verify (the default), else in a child `python -I` with an
empty environment, a temp cwd and CPU, memory, output-size and wall-clock limits, which is not network or filesystem
isolation. The build itself streams from the hub (HF_TOKEN when set), so it cannot run with networking off: run it where
nothing else private is reachable.
Keep --workers x --memory-bytes under the box's RAM.

    python -m ops.tools.side_tournament.build_code_dataset --out /data/code_stage --verify --cross-exec --workers 16
    python -m ops.tools.side_tournament.build_code_dataset --out /tmp/code_sample --limit 300 --lcb-limit 200
    python -m ops.tools.side_tournament.build_code_dataset --out /tmp/code_aligned --sample-mod 20 --sample-bucket 7 --verify

Memory: CodeContests+ parquet column chunks decode to up to ~0.85 GB each, so one build peaks at ~2.3 GB RSS even at one
row per batch (measured); run one build at a time on a 5 GB box.

Needs pyarrow and fsspec (both come with `datasets`) for the parquet sources; everything else is stdlib.
"""

import argparse
import ast
import codecs
import dataclasses
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections import defaultdict
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
HF = "https://huggingface.co"
HTTP_TIMEOUT_S = 120
HTTP_RATE_LIMIT_ATTEMPTS = 6
PROMPT_SUFFIX = (
    "\n\nWrite a Python 3 program that reads from standard input and writes to standard output. "
    "Put the whole program in one ```python code block."
)
# Function-call problems (function_call): graded as stdin/stdout like every other row (code_tests.py unchanged), the
# call convention stated in the prompt, so the program holds its own driver.
CALL_SUFFIX = (
    "\n\nWrite a Python 3 program that defines the function `{fn}` described above, then reads one line from standard "
    "input, a JSON array holding the function's arguments, calls `{fn}` with them and prints the result with "
    "`print(json.dumps(result))`. Put the whole program in one ```python code block."
)
CALL_DRIVER = (
    "\n\nimport json as _cascade_json, sys as _cascade_sys\n"
    "_cascade_args = _cascade_json.loads(_cascade_sys.stdin.readline())\n"
    "_cascade_fn = {fn} if '{fn}' in globals() else getattr(Solution(), '{fn}')\n"
    "print(_cascade_json.dumps(_cascade_fn(*_cascade_args)))\n"
)
LCB_DATASET = "livecodebench/code_generation_lite"
LCB_FILES = ("test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl")

OTHER_LANGUAGE = "skipped_other_language"
NOT_SAMPLED = "skipped_not_sampled"
DROP_REASONS = (
    "unparseable",
    "functional",
    "interactive",
    "special_judge",
    "unvalidated_tests",
    "no_tests",
    "weak_tests",
    "constant_output",
    "no_python_reference",
    "too_recent",
    "not_stdio",
)
TIER_MAIN = "main"  # human problems: pool (test) questions and training
TIER_TRAIN_ONLY = "train_only"  # synthetic problems: training only, never drawn into a pool (pool.py)


@dataclass
class BuildConfig:
    """Every threshold of the build; all of it goes into the manifest."""

    # tests
    min_hidden_tests: int = 5  # non-sample tests a problem needs after the size filter
    max_tests: int = 10  # tests kept per problem, samples first
    max_test_bytes: int = 200_000  # input + output of one test; larger tests are not kept
    stored_tests: int = 30  # hidden tests stored per source row (half the largest, half spread), chosen from after merging
    large_tests: int = 3  # the largest hidden tests (by input size) always in a problem's kept tests
    strong_input_chars: int = 10_000  # test_strength "strong": the largest kept test input has at least this many chars
    merge_max_group: int = 8  # copies of one problem (same statement or canonical key) pooling tests and references
    max_stored_bytes: int = 1_000_000  # tests stored per source row (the largest first, then spread) fit in this
    # an aligned sample build: only problems whose statement id or canonical key hashes to sample_bucket of sample_mod,
    # so the copies of one problem in different sources are sampled together (0: every problem)
    sample_mod: int = 0
    sample_bucket: int = 0
    drop_constant_output: bool = True  # drop problems whose kept tests all expect the same output
    statement_special_judge: bool = True  # drop "print any of them" / float-tolerance statements (sources without checker)
    function_call: bool = False  # keep TACO-style function-call problems as JSON-args stdin tasks (call_tests)
    ccplus_min_rate: float = 0.9  # CodeContests+ TPR and TNR floor (the authors' Verified subset uses 0.9)
    max_reference_solutions: int = 3
    # execution
    verify: bool = False
    grader_verify: bool = True  # verify with the eval grader itself (code_tests_reward, its time and memory limits)
    verify_solutions: int = 2  # reference solutions tried per problem
    reference_budget_s: float = 6.0  # large tests are kept only if a reference passes them within this wall time
    # train-only problems with no reference (rStar-Coder's RL problems: tests by the authors' mutual verification, no
    # solution published) are kept unverified; off, they are dropped as no_python_reference
    train_only_without_reference: bool = False
    cross_exec: bool = False
    workers: int = 4
    timeout_s: float = 6.0  # CPU seconds per test; the wall limit is twice that
    memory_bytes: int = 1 << 30
    max_output_bytes: int = 16 << 20
    # clustering
    sample_min_chars: int = 16  # a shared sample (input, output) links two problems only when the input is this long
    shingle_words: int = 5
    sketch_bins: int = 64
    lsh_bands: int = 16  # statement-edge LSH: 16 bands x 4 rows
    statement_threshold: float = 0.6  # estimated Jaccard of the stripped statements for an edge
    boilerplate_df: float = 0.02  # shingles in more than this share of the df sample are dropped
    df_sample: int = 5000
    title_min_words: int = 4  # a title edge needs a normalised title of at least this many words; 0 turns it off
    max_bucket: int = 200  # LSH / sample / key buckets bigger than this are not linked (reported)
    cross_exec_top_k: int = 5  # statement neighbours per solver
    cross_exec_signature_k: int = 5  # same-I/O-signature candidates per solver
    cross_exec_signature_scan: int = 200  # signature-bucket members scored per solver
    cross_exec_min_similarity: float = 0.15
    cross_exec_lsh_bands: int = 32  # 32 bands x 2 rows: a low-threshold candidate index
    cluster_warn_share: float = 0.01
    cluster_fail_share: float = 0.05
    # decontamination
    decontam_ngram: int = 9
    decontam_min_shared: int = 3  # shared LCB 9-grams for a match, and at least
    decontam_min_share: float = 0.2  # this share of the LCB statement's 9-grams (boilerplate links old problems with a few)
    decontam_max_df: int = 3  # LCB 9-grams in more LCB problems than this are boilerplate and ignored
    decontam_title_min_chars: int = 8
    decontam_max_source_clusters: int = 2  # 9-grams also in more source clusters are ignored


# ---- text helpers


_WORD = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def norm_ws(text: str) -> str:
    return " ".join(text.split())


def stable_hash(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")


def normalise_title(title: str | None) -> str:
    if not title:
        return ""
    title = re.sub(r"^\s*[A-Za-z]\d?\.\s+", "", title)  # "A. Short Sort" (Codeforces titles in LCB)
    return " ".join(words(title))


def ngram_hashes(text: str, n: int) -> set[int]:
    tokens = words(text)
    return {stable_hash(" ".join(tokens[i : i + n])) for i in range(len(tokens) - n + 1)}


_SECTION = re.compile(
    r"^[\s\-*#=]*(input|input format|input specification|constraints|examples?|sample input[\s\d]*|sample)[\s\-*#=:]*$",
    re.IGNORECASE | re.MULTILINE,
)


def legend(statement: str) -> str:
    """The statement without its input, output, constraints and example sections (they are shared boilerplate)."""
    match = _SECTION.search(statement)
    head = statement[: match.start()] if match else statement
    return head if len(words(head)) >= 20 else statement


_INTERACTIVE = re.compile(
    r"this is an interactive|interactive (problem|task)|\bfflush\b|flush the output|stdout\.flush|\bcout\.flush", re.I
)
_SPECIAL_JUDGE = re.compile(
    r"(if there are|there may be|there might be|in case of) (several|multiple|many|more than one)[\w\s,]{0,40}"
    r"(answers?|solutions?|outputs?|ways)"
    r"|(print|output|return|find) any( one)? of them|any of (them|these|those) (is|are|will be) (accepted|correct|fine)"
    r"|you (can|may) (print|output) any|print any (valid|correct|possible|suitable)|output any (valid|correct|possible|suitable)"
    r"|(absolute|relative) (or (absolute|relative) )?error|within an? (absolute|relative)|error (of|less than|not exceeding)",
    re.I,
)


# ---- canonical problem keys


_KEY_PATTERNS: list[tuple[re.Pattern, Callable[[re.Match], str]]] = [
    (
        re.compile(r"codeforces\.(?:com|ru)/(?:problemset/problem|contest|gym)/(\d+)/(?:problem/)?(\w+)", re.I),
        lambda m: f"codeforces/{m[1]}/{m[2].upper()}",
    ),
    (re.compile(r"atcoder\.jp/contests/[\w-]+/tasks/([\w-]+)", re.I), lambda m: f"atcoder/{m[1].lower()}"),
    (re.compile(r"codechef\.com/(?:[\w-]+/)?problems/([\w-]+)", re.I), lambda m: f"codechef/{m[1].upper()}"),
    (re.compile(r"leetcode\.com/problems/([\w-]+)", re.I), lambda m: f"leetcode/{m[1].lower()}"),
    (re.compile(r"kattis\.com/problems/(\w+)", re.I), lambda m: f"kattis/{m[1].lower()}"),
    (re.compile(r"u-aizu\.ac\.jp/.*?id=(\w+)", re.I), lambda m: f"aizu/{m[1].upper()}"),
    (re.compile(r"hackerrank\.com/(?:contests/[\w-]+/)?challenges/([\w-]+)", re.I), lambda m: f"hackerrank/{m[1].lower()}"),
    (re.compile(r"geeksforgeeks\.org/problems/([\w-]+)", re.I), lambda m: f"gfg/{m[1].lower()}"),
]


def canonical_key(url: str | None) -> str | None:
    """A judge-level id for a problem URL ("codeforces/1873/A"), else the URL without scheme and trailing slash."""
    if not url:
        return None
    for pattern, key in _KEY_PATTERNS:
        match = pattern.search(url)
        if match:
            return key(match)
    return re.sub(r"^https?://(www\.)?", "", url.strip().lower()).rstrip("/") or None


def lcb_key(row: dict) -> str | None:
    platform = str(row.get("platform") or "").lower()
    qid = str(row.get("question_id") or "")
    if platform == "codeforces" and "_" in qid:
        contest, index = qid.split("_", 1)
        return f"codeforces/{contest}/{index.upper()}"
    if platform == "atcoder" and qid:
        return f"atcoder/{qid.lower()}"
    if platform == "leetcode" and row.get("question_title"):
        return "leetcode/" + "-".join(words(str(row["question_title"])))
    return None


def ccplus_key(source: str, problem_id: str) -> str | None:
    source = source.lower()
    if source == "codeforces" and "_" in problem_id:
        contest, index = problem_id.split("_", 1)
        return f"codeforces/{contest}/{index.upper()}"
    if source == "codechef" and problem_id:
        return f"codechef/{problem_id.upper()}"
    if problem_id:
        return f"codenet/{problem_id.lower()}"  # AtCoder and AIZU rows carry Project CodeNet ids (p02197)
    return None


# ---- source adapters: raw row -> Problem, or a drop reason


@dataclass
class Problem:
    source: str
    source_id: str
    statement: str
    tests: list[dict[str, str]]
    solutions: list[str]
    url: str | None = None
    title: str | None = None
    key: str | None = None
    has_checker: bool = False  # the source decided special judge itself (CodeContests+)
    meta: dict[str, Any] = field(default_factory=dict)
    tier: str = TIER_MAIN
    seed_statement: str | None = None  # a synthetic problem's seed (rStar-Coder): decontaminated and clustered too


def _loads(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(value)  # PrimeIntellect stores Python reprs
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            return None


_FENCE = re.compile(r"\x60{3}(?:python3?|py)?\s*\n(.*?)\x60{3}", re.DOTALL)


def _code(text: Any) -> str | None:
    if not isinstance(text, str) or not text.strip() or text.strip() == "null":
        return None
    blocks = _FENCE.findall(text)
    return (blocks[-1] if blocks else text).strip() or None


def _io_tests(value: Any) -> list[dict[str, str]] | str:
    """Tests from the TACO/APPS dict of inputs and outputs lists, or from a list of input/output dicts (optionally typed
    stdin_stdout); a drop reason otherwise."""
    data = _loads(value)
    if isinstance(data, dict) and isinstance(data.get("test_cases"), list):
        data = data["test_cases"]
    if isinstance(data, dict):
        if data.get("fn_name"):
            return "functional"
        inputs, outputs = data.get("inputs"), data.get("outputs")
        if not isinstance(inputs, list) or not isinstance(outputs, list) or len(inputs) != len(outputs):
            return "unparseable"
        data = [dict(input=i, output=o) for i, o in zip(inputs, outputs)]
    if not isinstance(data, list):
        return "unparseable"
    tests = []
    for test in data:
        if not isinstance(test, dict):
            return "unparseable"
        if test.get("type", "stdin_stdout") not in ("stdin_stdout", "stdin") or test.get("testtype", "stdin") != "stdin":
            return "functional"
        inp, out = test.get("input"), test.get("output")
        if isinstance(out, list) and all(isinstance(x, str) for x in out):
            out = "\n".join(out)
        if not isinstance(inp, str) or not isinstance(out, str):
            return "functional"
        tests.append(dict(input=inp, output=out))
    return tests


_PI_PREFIX = re.compile(r"^\s*Solve the following coding problem using the programming language \w+:\s*", re.I)
_PI_SUFFIX = re.compile(r"\s*The input will be (?:given via )?stdin.*$", re.I | re.DOTALL)


def _strip_prompt(prompt: str) -> str:
    text = _PI_PREFIX.sub("", prompt)
    tail = _PI_SUFFIX.search(text, max(0, len(text) - 400))
    return (text[: tail.start()] if tail else text).strip()


def _solutions(value: Any) -> list[str]:
    items = _loads(value) or []
    return [code for code in (_code(s) for s in (items if isinstance(items, list) else [])) if code]


_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_ANY_ORDER = re.compile(r"any order|in any sequence|order (does not|doesn't) matter", re.I)


def _has_float(value: Any) -> bool:
    if isinstance(value, float):
        return True
    if isinstance(value, (list, tuple)):
        return any(_has_float(v) for v in value)
    if isinstance(value, dict):
        return any(_has_float(v) for v in value.values())
    return False


def call_tests(value: Any) -> tuple[str, list[dict[str, str]]] | str:
    """(fn_name, tests) of a TACO-style function-call problem ({"fn_name", "inputs": [[args]], "outputs": [[result]]}) as
    stdin/stdout tests: the input a JSON array of the arguments, the output json.dumps of the result (what the
    CALL_SUFFIX convention prints). A float result (needs a tolerance) or a value JSON cannot hold is "functional"."""
    data = _loads(value)
    if not isinstance(data, dict) or not isinstance(data.get("fn_name"), str) or not _IDENT.match(data["fn_name"]):
        return "functional"
    inputs, outputs = data.get("inputs"), data.get("outputs")
    if not isinstance(inputs, list) or not isinstance(outputs, list) or len(inputs) != len(outputs):
        return "unparseable"
    tests = []
    for args, out in zip(inputs, outputs):
        if isinstance(out, list) and len(out) == 1:
            out = out[0]
        if not isinstance(args, list) or _has_float(out):
            return "functional"
        try:
            tests.append({"input": json.dumps(args) + "\n", "output": json.dumps(out) + "\n"})
        except (TypeError, ValueError):
            return "functional"
    return data["fn_name"], tests


def _call_problem(tests_value: Any, statement: str, solutions: list[str], cfg: "BuildConfig | None") -> tuple | str:
    """(tests, references with the driver appended, meta) of a function-call problem, or the drop reason."""
    if cfg is None or not cfg.function_call:
        return "functional"
    if _ANY_ORDER.search(statement):
        return "special_judge"
    result = call_tests(tests_value)
    if isinstance(result, str):
        return result
    fn, tests = result
    driver = CALL_DRIVER.format(fn=fn)
    return tests, [code + driver for code in solutions], {"fn_name": fn, "prompt_suffix": CALL_SUFFIX.format(fn=fn)}


def adapt_taco(row: dict, cfg: "BuildConfig | None" = None) -> Problem | str:
    meta = {"difficulty": row.get("difficulty"), "judge": row.get("source"), "date": row.get("date")}
    statement, solutions = str(row.get("question") or ""), _solutions(row.get("solutions"))
    if row.get("starter_code") or (
        isinstance(_loads(row.get("input_output")), dict) and "fn_name" in _loads(row["input_output"])
    ):
        call = _call_problem(row.get("input_output"), statement, solutions, cfg)
        if isinstance(call, str):
            return call
        tests, solutions, extra = call
        starter = str(row.get("starter_code") or "").strip()
        if starter and "\x60\x60\x60" not in starter:
            extra["prompt_suffix"] = f"\n\nStarter code:\n\x60\x60\x60python\n{starter}\n\x60\x60\x60" + extra["prompt_suffix"]
        meta.update(extra)
    else:
        tests = _io_tests(row.get("input_output"))
        if isinstance(tests, str):
            return tests
    return Problem(
        source="taco_verified",
        source_id=str(row.get("id")),
        statement=statement,
        tests=tests,
        solutions=solutions,
        url=row.get("url") or None,
        title=row.get("name") or None,
        meta=meta,
    )


def adapt_deepcoder(row: dict, source: str, cfg: "BuildConfig | None" = None) -> Problem | str:
    statement, solutions = _strip_prompt(str(row.get("problem") or "")), _solutions(row.get("solutions"))
    data = _loads(row.get("tests"))
    meta: dict[str, Any] = {}
    if row.get("starter_code") or (isinstance(data, dict) and data.get("fn_name")):
        call = _call_problem(data, statement, solutions, cfg)
        if isinstance(call, str):
            return call
        tests, solutions, meta = call
    else:
        tests = _io_tests(row.get("tests"))
        if isinstance(tests, str):
            return tests
    return Problem(
        source=source,
        source_id=hashlib.sha256(statement.encode()).hexdigest()[:16],  # the dataset has no id column
        statement=statement,
        tests=tests,
        solutions=solutions,
        meta=meta,
    )


def adapt_primeintellect(row: dict) -> Problem | str:
    info = _loads(row.get("verification_info"))
    if not isinstance(info, dict):
        return "unparseable"
    if str(info.get("language", "python")).lower() != "python":
        return OTHER_LANGUAGE
    tests = _io_tests(info)
    if isinstance(tests, str):
        return tests
    meta = _loads(row.get("metadata")) or {}
    meta = meta if isinstance(meta, dict) else {}
    in_source = str(row.get("in_source_id") or "")
    title = in_source.split(" ", 1)[1] if row.get("source") == "code_contests" and " " in in_source else None
    solution = _code(row.get("gold_standard_solution"))
    return Problem(
        source="primeintellect",
        source_id=str(row.get("problem_id")),
        statement=_strip_prompt(str(row.get("prompt") or "")),
        tests=tests,
        solutions=[solution] if solution else [],
        url=meta.get("problem_url") or None,
        title=title,
        meta={"difficulty": meta.get("difficulty"), "origin": row.get("source")},
    )


# testlib's standard exact-match checkers (ncmp, wcmp, lcmp, hcmp); anything else is a special judge.
CCPLUS_STANDARD_CHECKERS = (
    "compare ordered sequences of signed int",
    "compare ordered sequences of unsigned int",
    "compare sequences of tokens",
    "compare files as sequence of lines",
    "compare two signed huge integers",
    "single or more int64",
)


def ccplus_standard_checker(checker: str | None) -> bool:
    if not checker:
        return True
    match = re.search(r'setName\(\s*"([^"]*)"', checker)
    return bool(match) and any(match.group(1).startswith(name) for name in CCPLUS_STANDARD_CHECKERS)


def adapt_ccplus(row: dict, min_rate: float) -> Problem | str:
    if not ccplus_standard_checker(row.get("checker")):
        return "special_judge"
    tpr, tnr = row.get("true_positive_rate"), row.get("true_negative_rate")
    if tpr is None or tnr is None or tpr < min_rate or tnr < min_rate:
        return "unvalidated_tests"
    tests = _io_tests(row.get("test_cases") or [])
    if isinstance(tests, str):
        return tests
    solutions = [s["code"] for s in row.get("correct_submissions") or [] if s.get("language") == "py3" and s.get("code")]
    source, problem_id = str(row.get("source") or ""), str(row.get("id") or "")
    key = ccplus_key(source, problem_id)
    url = None
    if key and key.startswith("codeforces/"):
        _, contest, index = key.split("/")
        url = f"https://codeforces.com/problemset/problem/{contest}/{index}"
    return Problem(
        source="ccplus",
        source_id=f"{source}/{problem_id}",
        statement=str(row.get("description") or ""),
        tests=tests,
        solutions=solutions,
        url=url,
        title=row.get("title") or None,
        key=key,
        has_checker=True,
        meta={"judge": source, "tpr": tpr, "tnr": tnr},
    )


# ---- filtering and test selection


def is_sample(test: dict[str, str], statement_ws: str) -> bool:
    """The test is shown in the statement: its whole input as tokens, and for a short input ("5") also its output
    shortly after it, so a small hidden test is not taken for a sample because its number occurs in the text."""
    inp, out = norm_ws(test["input"]), norm_ws(test["output"])
    if not inp:
        return False
    if len(inp) >= 16:
        return f" {inp} " in f" {statement_ws} "
    pattern = rf"(?<!\S){re.escape(inp)}(?!\S).{{0,60}}?(?<!\S){re.escape(out)}(?!\S)"
    return re.search(pattern, statement_ws) is not None


def spread(items: list, k: int) -> list:
    """k items evenly spaced over the list (generated tests are often ordered small to large)."""
    if k <= 0:
        return []
    if len(items) <= k:
        return list(items)
    if k == 1:
        return [items[-1]]
    return [items[round(i * (len(items) - 1) / (k - 1))] for i in range(k)]


def pick_hidden(hidden: list[dict], k: int, large: int) -> list[dict]:
    """k hidden tests: the `large` ones with the longest inputs, then the rest spread evenly; in their original order."""
    if len(hidden) <= k:
        return list(hidden)
    large = max(0, min(large, k))
    by_size = sorted(range(len(hidden)), key=lambda i: (-len(hidden[i]["input"]), i))[:large]
    chosen = set(by_size)
    rest = [i for i in range(len(hidden)) if i not in chosen]
    chosen |= set(spread(rest, k - len(chosen)))
    return [hidden[i] for i in sorted(chosen)]


def select_tests(tests: list[dict], cfg: BuildConfig, large: int) -> list[dict]:
    """The kept tests of a problem: its samples first (at most max_tests - min_hidden_tests), then hidden tests up to
    max_tests with the `large` largest among them (pick_hidden)."""
    samples = [t for t in tests if t["sample"]][: max(0, cfg.max_tests - cfg.min_hidden_tests)]
    hidden = [t for t in tests if not t["sample"]]
    return samples + pick_hidden(hidden, cfg.max_tests - len(samples), large)


def max_input_chars(tests: list[dict]) -> int:
    return max((len(t["input"]) for t in tests), default=0)


def test_strength(tests: list[dict], cfg: BuildConfig) -> str:
    """ "strong" when the largest kept test input has at least strong_input_chars characters (a large generated test that
    a brute-force program is unlikely to pass in the time limit), else "weak"."""
    return "strong" if max_input_chars(tests) >= cfg.strong_input_chars else "weak"


def stored_hidden(hidden: list[dict], cfg: BuildConfig) -> list[dict]:
    """The hidden tests a source row stores: up to stored_tests of them, half the largest and half spread
    (pick_hidden), within max_stored_bytes (the largest are kept first, a test that does not fit is skipped, never fewer
    than min_hidden_tests); in their original order."""
    stored = max(cfg.stored_tests, cfg.max_tests)
    picked = pick_hidden(hidden, stored, stored // 2)
    size = lambda t: len(t["input"]) + len(t["output"])  # noqa: E731
    order = sorted(range(len(picked)), key=lambda i: (-len(picked[i]["input"]), i))
    large = set(order[: stored // 2])
    priority = [i for i in order if i in large] + [i for i in range(len(picked)) if i not in large]
    keep, total = set(), 0
    for i in priority:
        if total + size(picked[i]) <= cfg.max_stored_bytes or len(keep) < cfg.min_hidden_tests:
            keep.add(i)
            total += size(picked[i])
    return [picked[i] for i in sorted(keep)]


def sampled(problem: "Problem", cfg: BuildConfig) -> bool:
    """In the aligned sample (sample_mod): the statement id's or the canonical key's hash falls in sample_bucket."""
    if cfg.sample_mod <= 0:
        return True
    names = [question_id(problem.statement.strip())]
    key = problem.key or canonical_key(problem.url)
    if key:
        names.append(key)
    return any(stable_hash(name) % cfg.sample_mod == cfg.sample_bucket for name in names)


def question_id(statement: str) -> str:
    return "code_" + hashlib.sha256(norm_ws(statement).encode()).hexdigest()[:16]


def finalize(problem: Problem, cfg: BuildConfig) -> dict | str:
    """The stored record of a problem that passes every filter, else the drop reason. It stores up to stored_tests hidden
    tests (the kept ones are chosen after merging copies, select_tests). A problem without a Python reference is kept
    when it has a canonical key, so a copy of the same problem can lend it one (merge_copies); else it is dropped."""
    statement = problem.statement.strip()
    if not statement:
        return "unparseable"
    if _INTERACTIVE.search(statement):
        return "interactive"
    if cfg.statement_special_judge and not problem.has_checker and _SPECIAL_JUDGE.search(statement):
        return "special_judge"
    if not problem.tests:
        return "no_tests"
    statement_ws = norm_ws(statement)
    seen: set[tuple[str, str]] = set()
    samples, hidden = [], []
    for test in problem.tests:
        pair = (norm_ws(test["input"]), norm_ws(test["output"]))
        if pair in seen or not pair[1] or len(test["input"]) + len(test["output"]) > cfg.max_test_bytes:
            continue  # the grader cannot grade a test that expects no output
        seen.add(pair)
        (samples if is_sample(test, statement_ws) else hidden).append(test)
    if len(hidden) < cfg.min_hidden_tests:
        return "weak_tests"
    kept_samples = samples[: max(0, cfg.max_tests - cfg.min_hidden_tests)]
    tests = [{**t, "sample": True} for t in kept_samples]
    tests += [{**t, "sample": False} for t in stored_hidden(hidden, cfg)]
    if cfg.drop_constant_output and len({norm_ws(t["output"]) for t in tests}) <= 1:
        return "constant_output"
    key = problem.key or canonical_key(problem.url)
    unverified_ok = problem.tier == TIER_TRAIN_ONLY and cfg.train_only_without_reference
    if not problem.solutions and not key and not unverified_ok:
        return "no_python_reference"
    record = {
        "id": question_id(statement),
        "source": problem.source,
        "source_id": problem.source_id,
        "title": problem.title,
        "url": problem.url,
        "key": key,
        "statement": statement,
        "tests": tests,
        "solutions": problem.solutions[: cfg.max_reference_solutions],
        "meta": problem.meta,
        "tier": problem.tier,
    }
    if problem.seed_statement:
        record["seed_statement"] = problem.seed_statement
    return record


# ---- streaming readers (each yields (row, cursor); resuming from a cursor continues after that row)


def _http_open(url: str, offset: int = 0, attempts: int = HTTP_RATE_LIMIT_ATTEMPTS):
    """Open a URL. Hugging Face requests carry HF_TOKEN when it is set (anonymous requests are rate limited); a 429 or a
    5xx is retried with backoff, honouring Retry-After."""
    headers = {"User-Agent": "code-dataset-builder"}
    token = os.environ.get("HF_TOKEN")
    if token and urllib.parse.urlparse(url).hostname == urllib.parse.urlparse(HF).hostname:
        headers["Authorization"] = f"Bearer {token}"
    if offset:
        headers["Range"] = f"bytes={offset}-"
    for attempt in range(attempts):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=HTTP_TIMEOUT_S)
        except urllib.error.HTTPError as err:
            if (err.code != 429 and err.code < 500) or attempt == attempts - 1:
                raise
            retry_after = err.headers.get("Retry-After", "") if err.headers else ""
            wait = float(retry_after) if retry_after.isdigit() else min(300.0, 10.0 * 2**attempt)
            print(f"HTTP {err.code} from {urllib.parse.urlparse(url).hostname}; retry in {wait:.0f}s", file=sys.stderr)
            time.sleep(wait)


def iter_json_array(stream, start_offset: int = 0, read_bytes: int = 1 << 20) -> Iterator[tuple[dict, dict]]:
    """Elements of a top-level JSON array read from a binary stream; the cursor is the byte offset after each element.
    With start_offset > 0 the stream must already be positioned there (just after an element)."""
    decoder = json.JSONDecoder()
    text = codecs.getincrementaldecoder("utf-8")()
    buf, offset, started, eof = "", start_offset, start_offset > 0, False
    while True:
        i = 0
        while i < len(buf) and (buf[i].isspace() or buf[i] == "," or (buf[i] == "[" and not started)):
            started = started or buf[i] == "["
            i += 1
        if i:
            offset += len(buf[:i].encode())
            buf = buf[i:]
        if buf[:1] == "]":
            return
        if buf:
            try:
                obj, end = decoder.raw_decode(buf)
            except json.JSONDecodeError:
                if eof:
                    raise
            else:
                offset += len(buf[:end].encode())
                buf = buf[end:]
                yield obj, {"offset": offset}
                continue
        elif eof:
            return
        chunk = stream.read(read_bytes)
        eof = not chunk
        buf += text.decode(chunk, final=eof)


def iter_json_array_source(path_or_url: str, cursor: dict | None) -> Iterator[tuple[dict, dict]]:
    offset = (cursor or {}).get("offset", 0)
    if path_or_url.startswith("http"):
        stream = _http_open(path_or_url, offset)
    else:
        stream = open(path_or_url, "rb")
        stream.seek(offset)
    with stream:
        yield from iter_json_array(stream, offset)


def prune_lists(batch, prune: dict[str, Callable]):
    """The batch with the elements of some list-of-struct columns filtered in Arrow, before any becomes a Python object:
    prune maps a column to a function of its struct values giving a boolean keep mask (tests over the size cap,
    submissions in other languages), so a row's hundreds of MB of tests never reach Python whole."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc

    columns = []
    for name in batch.schema.names:
        col = batch.column(name)
        keep_fn = prune.get(name)
        if keep_fn is None or not pa.types.is_list(col.type) or not pa.types.is_struct(col.type.value_type):
            columns.append(col)
            continue
        col = pc.fill_null(col, pa.scalar([], type=col.type))
        values = col.flatten()
        parents = pc.list_parent_indices(col).to_numpy(zero_copy_only=False)
        keep = keep_fn(values).to_numpy(zero_copy_only=False).astype(bool)
        counts = np.bincount(parents[keep], minlength=len(col)) if len(parents) else np.zeros(len(col), dtype=np.int64)
        offsets = pa.array(np.concatenate([[0], np.cumsum(counts)]).astype(np.int32))
        columns.append(pa.ListArray.from_arrays(offsets, values.filter(pa.array(keep))))
    return pa.RecordBatch.from_arrays(columns, names=batch.schema.names)


def test_size_under(max_bytes: int) -> Callable:
    """prune_lists keep mask: input plus output of a test within max_bytes."""

    def keep(values):
        import pyarrow.compute as pc

        size = pc.add(pc.binary_length(values.field("input")), pc.binary_length(values.field("output")))
        return pc.fill_null(pc.less_equal(size, max_bytes), False)

    return keep


def language_is(language: str) -> Callable:
    def keep(values):
        import pyarrow.compute as pc

        return pc.fill_null(pc.equal(values.field("language"), language), False)

    return keep


def _hf_fsspec_open(url: str, block_size: int):
    """fsspec open of a parquet URL; Hugging Face requests carry HF_TOKEN when it is set (anonymous ones are rate
    limited)."""
    import fsspec

    kwargs = {}
    token = os.environ.get("HF_TOKEN")
    if token and urllib.parse.urlparse(url).hostname == urllib.parse.urlparse(HF).hostname:
        kwargs["headers"] = {"Authorization": f"Bearer {token}"}
    return fsspec.open(url, "rb", block_size=block_size, **kwargs)


def _retry_rate_limited(fn, what: str, attempts: int = HTTP_RATE_LIMIT_ATTEMPTS):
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


def iter_parquet_rows(
    urls: list[str], columns: tuple[str, ...], cursor: dict | None, batch_rows: int = 8, prune: dict | None = None
):
    """Rows of parquet files, a small batch at a time and only the needed columns (CodeContests+ row groups hold hundreds
    of MB of tests; pre_buffer off keeps the reader from loading whole column chunks ahead); prune: prune_lists. Hub
    reads carry HF_TOKEN when it is set (_hf_fsspec_open); a 429 or 5xx is retried with backoff from the last row given."""
    try:
        from aiohttp.client_exceptions import ClientResponseError
    except ImportError:  # no HTTP filesystem: only local files can be read, and nothing is retried
        ClientResponseError = ()  # noqa: N806

    attempt = 0
    while True:
        try:
            for record, cursor in _iter_parquet_rows_once(urls, columns, cursor, batch_rows, prune):
                attempt = 0
                yield record, cursor
            return
        except ClientResponseError as err:
            if (err.status != 429 and err.status < 500) or attempt == HTTP_RATE_LIMIT_ATTEMPTS - 1:
                raise
            wait = min(300.0, 10.0 * 2**attempt)
            print(f"HTTP {err.status} reading parquet rows; retry in {wait:.0f}s", file=sys.stderr)
            time.sleep(wait)
            attempt += 1


def _iter_parquet_rows_once(
    urls: list[str], columns: tuple[str, ...], cursor: dict | None, batch_rows: int = 8, prune: dict | None = None
):
    import pyarrow.parquet as pq

    start_file, start_row = (cursor or {}).get("file", 0), (cursor or {}).get("row", 0)
    for file_index in range(start_file, len(urls)):
        skip = start_row if file_index == start_file else 0
        with _hf_fsspec_open(urls[file_index], 4 << 20) as f:
            pf = pq.ParquetFile(f, pre_buffer=False, buffer_size=1 << 20)
            wanted = [c for c in columns if c in pf.schema_arrow.names] if columns else None
            groups, row = [], 0
            for g in range(pf.num_row_groups):
                n = pf.metadata.row_group(g).num_rows
                if not groups and row + n <= skip:
                    row += n
                    continue
                groups.append(g)
            if not groups:
                continue
            for batch in pf.iter_batches(batch_size=batch_rows, row_groups=groups, columns=wanted):
                if prune:
                    batch = prune_lists(batch, prune)
                for record in batch.to_pylist():
                    row += 1
                    if row > skip:
                        yield record, {"file": file_index, "row": row}


def iter_jsonl_rows(paths: list[str], cursor: dict | None) -> Iterator[tuple[dict, dict]]:
    start_file, start_row = (cursor or {}).get("file", 0), (cursor or {}).get("row", 0)
    for file_index in range(start_file, len(paths)):
        with open(paths[file_index]) as f:
            for row, line in enumerate(f, 1):
                if file_index == start_file and row <= start_row:
                    continue
                if line.strip():
                    yield json.loads(line), {"file": file_index, "row": row}


def hf_revision(dataset: str, revision: str = "main") -> str:
    with _http_open(f"{HF}/api/datasets/{dataset}/revision/{revision}") as resp:
        return json.load(resp)["sha"]


def hf_license(dataset: str) -> str | None:
    """The licence tag on the dataset's hub card (recorded in the manifest), None when it has none."""
    with _http_open(f"{HF}/api/datasets/{dataset}") as resp:
        card = json.load(resp).get("cardData") or {}
    value = card.get("license")
    return ",".join(value) if isinstance(value, list) else value


def hf_files(dataset: str, revision: str, directory: str) -> list[str]:
    with _http_open(f"{HF}/api/datasets/{dataset}/tree/{revision}/{directory}") as resp:
        entries = json.load(resp)
    paths = sorted(e["path"] for e in entries if e.get("type") == "file" and e["path"].endswith(".parquet"))
    return [f"{HF}/datasets/{dataset}/resolve/{revision}/{p}" for p in paths]


@dataclass(frozen=True)
class SourceSpec:
    name: str
    dataset: str
    kind: str  # "json_array" (one file) or "parquet" (a directory of shards)
    path: str
    columns: tuple[str, ...] = ()
    batch_rows: int = 8  # parquet rows decoded at once (CodeContests+ rows hold up to hundreds of MB of tests: 1)
    prune_tests: bool = False  # drop oversized tests and non-py3 submissions in Arrow (prune_lists; CodeContests+)

    def prune(self, cfg: BuildConfig) -> dict | None:
        if not self.prune_tests:
            return None
        return {"test_cases": test_size_under(cfg.max_test_bytes), "correct_submissions": language_is("py3")}

    def adapt(self, row: dict, cfg: BuildConfig) -> Problem | str:
        if self.name == "taco_verified":
            return adapt_taco(row, cfg)
        if self.name == "primeintellect":
            return adapt_primeintellect(row)
        if self.name.startswith("ccplus"):
            return adapt_ccplus(row, cfg.ccplus_min_rate)
        if self.kind in ("rstar", "openr1"):
            from ops.tools.side_tournament import code_joined_sources as joined

            return joined.adapt_rstar(row) if self.kind == "rstar" else joined.adapt_openr1(row)
        return adapt_deepcoder(row, self.name, cfg)


_PI_COLUMNS = ("source", "in_source_id", "prompt", "gold_standard_solution", "verification_info", "metadata", "problem_id")
_CCPLUS_COLUMNS = ("source", "id", "title", "description", "checker", "correct_submissions", "test_cases")
SOURCES: dict[str, SourceSpec] = {
    s.name: s
    for s in (
        SourceSpec("taco_verified", "likaixin/TACO-verified", "json_array", "taco_verified.json"),
        SourceSpec("deepcoder_primeintellect", "agentica-org/DeepCoder-Preview-Dataset", "parquet", "primeintellect"),
        SourceSpec("deepcoder_taco", "agentica-org/DeepCoder-Preview-Dataset", "parquet", "taco"),
        SourceSpec("primeintellect", "PrimeIntellect/verifiable-coding-problems", "parquet", "data", _PI_COLUMNS),
        *(
            SourceSpec(
                "ccplus" if size == 1 else f"ccplus_{size}x",
                "ByteDance-Seed/Code-Contests-Plus",
                "parquet",
                f"ccplus_{size}x",
                _CCPLUS_COLUMNS + ("true_positive_rate", "true_negative_rate"),
                batch_rows=1,
                prune_tests=True,
            )
            for size in (1, 2, 3, 4, 5)
        ),
        SourceSpec("openr1_codeforces", "open-r1/codeforces", "openr1", "verifiable_tests"),
        SourceSpec("rstar_synthetic", "microsoft/rStar-Coder", "rstar", "synthetic_rl_testcase"),
    )
}
# Source order matters: a later source's problem with an earlier one's statement is an exact duplicate (its tests and
# references are merged into the first copy, merge_copies). ccplus_2x holds the same problems as ccplus with twice the
# generated tests and its own TPR/TNR: it adds tests and rescues problems whose 1x tests were not validated.
# rstar_synthetic (train-only) is opt-in: --sources ...,rstar_synthetic.
DEFAULT_SOURCES = (
    "taco_verified",
    "deepcoder_primeintellect",
    "deepcoder_taco",
    "primeintellect",
    "ccplus",
    "ccplus_2x",
    "openr1_codeforces",
)


RowReader = Callable[[dict | None], Iterator[tuple[dict, dict]]]


def remote_reader(
    spec: SourceSpec, revision: str, work: Path | None = None, limit: int | None = None, cfg: BuildConfig | None = None
) -> RowReader:
    if spec.kind in ("rstar", "openr1"):
        from ops.tools.side_tournament import code_joined_sources as joined

        if work is None:
            raise ValueError(f"{spec.name} needs a work dir for its join index")
        work.mkdir(parents=True, exist_ok=True)
        return joined.remote_reader(spec, revision, work, limit)
    if spec.kind == "json_array":
        url = f"{HF}/datasets/{spec.dataset}/resolve/{revision}/{spec.path}"
        return lambda cursor: iter_json_array_source(url, cursor)
    urls = hf_files(spec.dataset, revision, spec.path)
    prune = spec.prune(cfg or BuildConfig())
    return lambda cursor: iter_parquet_rows(urls, spec.columns, cursor, batch_rows=spec.batch_rows, prune=prune)


def local_reader(spec: SourceSpec, path: str) -> RowReader:
    """A local copy of a source: the JSON array file, parquet shards (a file or a directory) or jsonl rows."""
    if spec.kind == "json_array" and not path.endswith(".jsonl"):
        return lambda cursor: iter_json_array_source(path, cursor)
    p = Path(path)
    files = sorted(str(f) for f in p.iterdir()) if p.is_dir() else [path]
    if files[0].endswith(".jsonl"):
        return lambda cursor: iter_jsonl_rows(files, cursor)
    prune = spec.prune(BuildConfig())
    return lambda cursor: iter_parquet_rows(files, spec.columns, cursor, batch_rows=spec.batch_rows, prune=prune)


# ---- step 1: chunked, resumable ingestion


def ingest_source(spec: SourceSpec, reader: RowReader, cfg: BuildConfig, work: Path, limit: int | None, chunk_rows: int) -> dict:
    """Stream a source into work/normalized/<name>/chunk-NNNNN.jsonl; a chunk counts once its .done.json exists, so a
    killed build resumes after the last finished chunk (the reader restarts from that chunk's cursor)."""
    directory = work / "normalized" / spec.name
    directory.mkdir(parents=True, exist_ok=True)
    counts: Counter = Counter()
    rows_read, cursor, exhausted, chunk = 0, None, False, 0
    for done in sorted(directory.glob("chunk-*.done.json")):
        stats = json.loads(done.read_text())
        counts.update(stats["counts"])
        rows_read += stats["rows"]
        cursor, exhausted, chunk = stats["cursor"], stats["exhausted"], chunk + 1
    rows = reader(cursor) if not exhausted and (limit is None or rows_read < limit) else iter(())
    while not exhausted and (limit is None or rows_read < limit):
        chunk_counts: Counter = Counter()
        n = 0
        with open(directory / f"chunk-{chunk:05d}.jsonl", "w") as out:
            for row, cursor in rows:
                n += 1
                try:
                    problem = spec.adapt(row, cfg)
                    if isinstance(problem, str):
                        result = problem
                    else:
                        result = finalize(problem, cfg) if sampled(problem, cfg) else NOT_SAMPLED
                except (KeyError, TypeError, ValueError, AttributeError):
                    result = "unparseable"
                if isinstance(result, str):
                    chunk_counts[result] += 1
                else:
                    chunk_counts["kept"] += 1
                    out.write(json.dumps(result) + "\n")
                if n >= chunk_rows or (limit is not None and rows_read + n >= limit):
                    break
            else:
                exhausted = True
        stats = {"rows": n, "counts": dict(chunk_counts), "cursor": cursor, "exhausted": exhausted}
        (directory / f"chunk-{chunk:05d}.done.json").write_text(json.dumps(stats))
        counts.update(chunk_counts)
        rows_read += n
        chunk += 1
        print(f"[ingest] {spec.name}: {rows_read} rows, kept {counts['kept']}", file=sys.stderr)
    return {"rows_read": rows_read, "exhausted": exhausted, "counts": dict(counts)}


@dataclass
class Meta:
    """What the cluster and decontamination steps keep in memory per problem; tests and statements are re-read lazily."""

    id: str
    source: str
    path: str
    offset: int
    keys: set[str]
    titles: set[str]
    urls: list[str]
    sample_pairs: set[int]
    signature: str
    aliases: list[str] = field(default_factory=list)
    copies: list[tuple[str, int]] = field(default_factory=list)  # (path, offset) of every source row with this statement
    tier: str = TIER_MAIN
    fallback: bool = False  # verify kept the problem's own tests (fallback_tests), not the merged large ones
    verified: bool | None = None  # a reference passed its kept tests; None: not verified (no --verify, or no reference)


def read_line(path: str, offset: int) -> dict:
    with open(path, "rb") as f:
        f.seek(offset)
        return json.loads(f.readline())


def load_record(meta: Meta) -> dict:
    """The problem's record with its kept tests (after merge_copies: the merged selection, or the fallback verify chose)."""
    rec = read_line(meta.path, meta.offset)
    fallback = rec.pop("fallback_tests", None)
    if meta.fallback and fallback:
        rec["tests"] = fallback
        if rec.get("merge"):
            rec["merge"]["tests_from"] = [rec["source"]]
    return rec


def io_signature(test: dict[str, str]) -> str:
    """Shape of a test: line count and per-line token counts/kinds of the input, and of the output's first line."""

    def kind(token: str) -> str:
        if re.fullmatch(r"-?\d+", token):
            return "i"
        if re.fullmatch(r"-?\d*\.\d+(e-?\d+)?", token):
            return "f"
        return "s"

    def shape(line: str) -> str:
        tokens = line.split()
        return f"{min(len(tokens), 4)}{''.join(sorted({kind(t) for t in tokens}))}"

    inp = test["input"].strip().split("\n")
    out = test["output"].strip().split("\n")
    return f"{min(len(inp), 5)}:{','.join(shape(line) for line in inp[:3])}->{min(len(out), 3)}:{shape(out[0])}"


def load_metas(work: Path, source_names: list[str], cfg: BuildConfig) -> tuple[dict[str, Meta], int]:
    """Problems of every source in source order; a repeated id (same statement) is merged into the first."""
    metas: dict[str, Meta] = {}
    duplicates = 0
    for name in source_names:
        for path in sorted((work / "normalized" / name).glob("chunk-*.jsonl")):
            if not path.with_suffix(".done.json").exists():
                continue
            with open(path, "rb") as f:
                while True:
                    offset = f.tell()
                    line = f.readline()
                    if not line:
                        break
                    rec = json.loads(line)
                    keys = {rec["key"]} if rec.get("key") else set()
                    title = normalise_title(rec.get("title"))
                    titles = {title} if title else set()
                    urls = [rec["url"]] if rec.get("url") else []
                    if rec["id"] in metas:
                        meta = metas[rec["id"]]
                        meta.keys |= keys
                        meta.titles |= titles
                        meta.urls += urls
                        meta.aliases.append(f"{rec['source']}:{rec['source_id']}")
                        meta.copies.append((str(path), offset))
                        duplicates += 1
                        continue
                    pairs = {
                        stable_hash(norm_ws(t["input"]) + "\0" + norm_ws(t["output"]))
                        for t in rec["tests"]
                        if t["sample"] and len(norm_ws(t["input"])) >= cfg.sample_min_chars and t["output"].strip()
                    }
                    first = next((t for t in rec["tests"] if t["sample"]), rec["tests"][0])
                    metas[rec["id"]] = Meta(
                        id=rec["id"],
                        source=rec["source"],
                        path=str(path),
                        offset=offset,
                        keys=keys,
                        titles=titles,
                        urls=urls,
                        sample_pairs=pairs,
                        signature=io_signature(first),
                        copies=[(str(path), offset)],
                        tier=rec.get("tier", TIER_MAIN),
                    )
    return metas, duplicates


# ---- step 2a: merge the copies of a problem (strong tests, borrowed references)


def _test_index(tests: list[dict]) -> dict[str, str]:
    return {norm_ws(t["input"]): norm_ws(t["output"]) for t in tests}


def _conflicts(index: dict[str, str], tests: list[dict]) -> bool:
    """Some test has an input of index with another expected output: the copies disagree (not the same problem, or a
    special judge), so none of its tests are taken."""
    return any(index.get(norm_ws(t["input"]), norm_ws(t["output"])) != norm_ws(t["output"]) for t in tests)


def merge_groups(metas: dict[str, Meta], cfg: BuildConfig) -> list[list[str]]:
    """Problems that are one problem: the same canonical key (codeforces/1873/A). A key shared by more than
    merge_max_group problems, or a chain growing a group past it, is not merged (each problem keeps its own copies)."""
    uf = UnionFind(metas)
    by_key: dict[str, list[str]] = defaultdict(list)
    for meta in metas.values():
        for key in meta.keys:
            by_key[key].append(meta.id)
    for members in by_key.values():
        if 1 < len(members) <= cfg.merge_max_group:
            for other in members[1:]:
                uf.union(members[0], other)
    out = []
    for members in uf.groups().values():
        out += [members] if len(members) <= cfg.merge_max_group else [[qid] for qid in members]
    return out


def merge_problem(qid: str, own: list[dict], donors: list[dict], cfg: BuildConfig) -> tuple[dict | None, Counter]:
    """The merged record of one problem from its own copies (the same statement, source order: own[0] is the primary) and
    its donors (copies of same-key problems): tests pooled (the primary's first; a copy whose tests contradict the pool is
    skipped), the kept tests chosen large-first (select_tests), the primary's own tests chosen as before as fallback_tests
    when they differ, references own first then borrowed. None when no copy has a reference."""
    stats: Counter = Counter()
    primary = own[0]
    statement_ws = norm_ws(primary["statement"])
    pooled = [{**t, "_src": primary["source"]} for t in primary["tests"]]
    index = _test_index(primary["tests"])
    solutions: list[str] = []
    reference_from = None
    kind = (primary.get("meta") or {}).get("fn_name")
    for n, rec in enumerate(own + donors):
        borrowed = n >= len(own)
        if n and (rec.get("meta") or {}).get("fn_name") != kind:
            stats["merge_kind_mismatch"] += 1  # a function-call copy and a stdin copy test different programs
            continue
        if n and _conflicts(index, rec["tests"]):
            stats["merge_conflicts"] += 1
            continue
        if n:
            added = [t for t in rec["tests"] if norm_ws(t["input"]) not in index]
            if added:
                stats["merged_test_donors" if borrowed else "merged_copies"] += 1
            for t in added:
                index[norm_ws(t["input"])] = norm_ws(t["output"])
                pooled.append({**t, "sample": is_sample(t, statement_ws), "_src": rec["source"]})
        for code in rec["solutions"]:
            if code not in solutions:
                if not solutions:
                    reference_from = rec["source"] if borrowed else None
                solutions.append(code)
    if not solutions and not (primary.get("tier") == TIER_TRAIN_ONLY and cfg.train_only_without_reference):
        return None, stats
    if reference_from:
        stats["borrowed_reference"] += 1
    kept = select_tests(pooled, cfg, cfg.large_tests)
    fallback = select_tests(primary["tests"], cfg, 0)
    plain = [{k: v for k, v in t.items() if k != "_src"} for t in kept]
    record = {
        **primary,
        "tests": plain,
        "fallback_tests": fallback if fallback != plain else None,
        "solutions": solutions[: cfg.max_reference_solutions],
        "merge": {
            "copies": len(own),
            "donors": sorted({d["id"] for d in donors}),
            "tests_from": sorted({t["_src"] for t in kept}),
            "reference_from": reference_from,
        },
    }
    return record, stats


def merge_copies(metas: dict[str, Meta], cfg: BuildConfig, work: Path) -> tuple[dict[str, Meta], Counter]:
    """Write every problem's merged record (merge_problem) to work/merged.jsonl and point its meta there. Problems left
    without a reference are dropped (counted as no_reference_after_merge)."""
    stats: Counter = Counter()
    kept: dict[str, Meta] = {}
    with open(work / "merged.jsonl", "wb") as out:
        for group in merge_groups(metas, cfg):
            copies = {qid: [read_line(p, o) for p, o in metas[qid].copies] for qid in group}
            for qid in group:
                donors = [rec for other in group if other != qid for rec in copies[other]]
                record, counts = merge_problem(qid, copies[qid], donors, cfg)
                stats.update(counts)
                if record is None:
                    stats["no_reference_after_merge"] += 1
                    continue
                meta = metas[qid]
                meta.path, meta.offset = str(work / "merged.jsonl"), out.tell()
                out.write(json.dumps(record).encode() + b"\n")
                kept[qid] = meta
    return kept, stats


# ---- execution of reference solutions


_BOOT = (
    "import os,resource,sys\n"
    "cpu,mem,fsz=(int(x) for x in sys.argv[1:4])\n"
    "for lim,val in ((resource.RLIMIT_CPU,cpu),(resource.RLIMIT_AS,mem),(resource.RLIMIT_FSIZE,fsz),(resource.RLIMIT_CORE,0)):\n"
    "    resource.setrlimit(lim,(val,val))\n"
    "os.execv(sys.executable,[sys.executable,'-I','solution.py'])\n"
)


def output_lines(text: str) -> list[str]:
    return [line.rstrip() for line in text.strip().splitlines()]


def run_tests(code: str, tests: list[dict], cfg: BuildConfig) -> bool:
    """True only if the program prints the expected output (lines compared after trimming) for every test.

    The child is `python -I` with an empty environment in a fresh temp dir; a tiny bootstrap sets the CPU, memory,
    file-size and core limits (soft = hard) and execs the solution, so no preexec_fn runs in a threaded parent. Stdout
    goes to a file capped by RLIMIT_FSIZE, the expected output never touches the disk, and the child's process group is
    killed after every test.
    """
    if not tests:
        return False
    cpu = max(1, int(cfg.timeout_s + 0.999))
    with tempfile.TemporaryDirectory(prefix="cascade-code-") as tmp:
        Path(tmp, "solution.py").write_text(code)
        in_path, out_path = Path(tmp, "input.txt"), Path(tmp, "output.txt")
        for test in tests:
            in_path.write_text(test["input"])
            with open(in_path, "rb") as fin, open(out_path, "wb") as fout:
                proc = subprocess.Popen(
                    [sys.executable, "-I", "-c", _BOOT, str(cpu), str(cfg.memory_bytes), str(cfg.max_output_bytes)],
                    stdin=fin,
                    stdout=fout,
                    stderr=subprocess.DEVNULL,
                    cwd=tmp,
                    env={},
                    start_new_session=True,
                    close_fds=True,
                )
                try:
                    returncode = proc.wait(timeout=cfg.timeout_s * 2)
                except subprocess.TimeoutExpired:
                    returncode = None
                finally:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass
                    proc.wait()
            if returncode != 0:
                return False
            with open(out_path, "rb") as f:
                stdout = f.read(cfg.max_output_bytes + 1).decode("utf-8", errors="replace")
            if output_lines(stdout) != output_lines(test["output"]):
                return False
    return True


def _read_cache(path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if path.exists():
        with open(path) as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line cut off by a kill
                out[row["key"]] = row["value"]
    return out


def _exec_fingerprint(cfg: BuildConfig) -> str:
    fields = (cfg.max_tests, cfg.min_hidden_tests, cfg.max_test_bytes, cfg.timeout_s, cfg.memory_bytes)
    return hashlib.sha256(repr(fields).encode()).hexdigest()[:10]


def run_cached(jobs: dict[str, Callable[[], Any]], cache_path: Path, workers: int, label: str) -> dict[str, Any]:
    """Run each job once: results are appended to cache_path as they finish, so a killed build resumes where it stopped."""
    results = _read_cache(cache_path)
    todo = [key for key in jobs if key not in results]
    if todo:
        with open(cache_path, "a") as cache, ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for done, (key, value) in enumerate(pool.map(lambda k: (k, jobs[k]()), todo), 1):
                results[key] = value
                cache.write(json.dumps({"key": key, "value": value}) + "\n")
                if done % 200 == 0:
                    cache.flush()
                    print(f"[{label}] {done}/{len(todo)}", file=sys.stderr)
    return {key: results[key] for key in jobs}


def _grader_passes(code: str, tests: list[dict]) -> tuple[bool, float]:
    """Whether the eval grader itself (code_tests_reward, with its per-test and per-sample time limits, memory and output
    caps and token compare) scores the program 1.0 on the tests, and the wall time it took."""
    from validator.tasks.rewards.code_tests import code_tests_reward

    if "\x60\x60\x60" in code:
        return False, 0.0  # the grader takes the last fenced block of an answer: a fence inside the code breaks it
    started = time.monotonic()
    score = code_tests_reward(["\x60\x60\x60python\n" + code + "\n\x60\x60\x60"], [{"tests": tests}])[0]
    return score == 1.0, round(time.monotonic() - started, 3)


def _verify_record(rec: dict, cfg: BuildConfig) -> dict | None:
    """The first (tests, reference) that passes: the merged large tests with each of the first verify_solutions
    references within reference_budget_s (also when they are the only tests: the eval grader's time limit must hold with
    a margin under load), then the own tests (fallback_tests) when there are any."""
    attempts = [("merged", rec["tests"])]
    if rec.get("fallback_tests"):
        attempts.append(("own", rec["fallback_tests"]))
    for level, tests in attempts:
        for i, code in enumerate(rec["solutions"][: cfg.verify_solutions]):
            if cfg.grader_verify:
                passed, seconds = _grader_passes(code, tests)
            else:
                started = time.monotonic()
                passed, seconds = run_tests(code, tests, cfg), round(time.monotonic() - started, 3)
            if passed and (level == "own" or seconds <= cfg.reference_budget_s):
                return {"solver": i, "tests": level, "seconds": seconds}
    return None


def verify_references(metas: dict[str, Meta], cfg: BuildConfig, work: Path) -> dict[str, dict | None]:
    """Per problem: how its reference passed (_verify_record: solver index, which tests, seconds), None when none did.
    The cache is keyed by the problem's tests and references, so a changed merge is verified again."""
    if cfg.grader_verify:
        # one program per grader call: the build runs cfg.workers calls at once
        os.environ.setdefault("SIDE_CODE_PARALLEL", "1")

    def job(meta: Meta) -> Callable[[], dict | None]:
        return lambda: _verify_record(read_line(meta.path, meta.offset), cfg)

    def key(meta: Meta) -> str:
        rec = read_line(meta.path, meta.offset)
        blob = json.dumps([rec["tests"], rec.get("fallback_tests"), rec["solutions"][: cfg.verify_solutions]])
        return f"{meta.id}:{hashlib.sha256(blob.encode()).hexdigest()[:16]}"

    keyed = {key(m): m for m in metas.values() if read_line(m.path, m.offset)["solutions"]}
    fields = (cfg.grader_verify, cfg.reference_budget_s, cfg.timeout_s, cfg.memory_bytes, "budget-on-merged-only-tests")
    cache = work / f"verify-{hashlib.sha256(repr(fields).encode()).hexdigest()[:10]}.jsonl"
    results = run_cached({k: job(m) for k, m in keyed.items()}, cache, cfg.workers, "verify")
    return {keyed[k].id: value for k, value in results.items()}


# ---- step 3: clustering


class UnionFind:
    def __init__(self, items: Iterable[str]):
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, a: str, b: str) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.parent[max(ra, rb)] = min(ra, rb)
        return True

    def groups(self) -> dict[str, list[str]]:
        """Cluster id (smallest member id) -> sorted members."""
        out: dict[str, list[str]] = defaultdict(list)
        for item in self.parent:
            out[self.find(item)].append(item)
        return {min(members): sorted(members) for members in out.values()}


def sketch(hashes: set[int], bins: int) -> tuple[int, ...] | None:
    """One-permutation MinHash with rotation densification: one hash per shingle, pure Python, usable for LSH."""
    if not hashes:
        return None
    mins: list[int | None] = [None] * bins
    for h in hashes:
        b, v = h % bins, h // bins
        current = mins[b]
        if current is None or v < current:
            mins[b] = v
    out = []
    for i in range(bins):
        j, d = i, 0
        while mins[j] is None:
            j, d = (j + 1) % bins, d + 1
        out.append(mins[j] * 131 + d)
    return tuple(out)


def similarity(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    return sum(x == y for x, y in zip(a, b)) / len(a)


def statement_sketches(metas: dict[str, Meta], cfg: BuildConfig) -> dict[str, tuple[int, ...]]:
    """Sketch of each statement's legend (input/output sections stripped) without boilerplate shingles: those in at
    least boilerplate_df of a df sample of the problems (and in at least 3 of them)."""

    def shingles(meta: Meta) -> set[int]:
        tokens = words(legend(load_record(meta)["statement"]))
        n = cfg.shingle_words
        return {stable_hash(" ".join(tokens[i : i + n])) for i in range(max(1, len(tokens) - n + 1))} if tokens else set()

    ids = list(metas)
    df: Counter = Counter()
    for qid in ids[: cfg.df_sample]:
        df.update(shingles(metas[qid]))
    n_df = min(len(ids), cfg.df_sample)
    boilerplate = {h for h, c in df.items() if c >= max(3, cfg.boilerplate_df * n_df)}
    out = {}
    for qid in ids:
        sig = sketch(shingles(metas[qid]) - boilerplate, cfg.sketch_bins)
        if sig is not None:
            out[qid] = sig
    return out


def seed_sketches(metas: dict[str, Meta], cfg: BuildConfig) -> dict[str, tuple[int, ...]]:
    """Sketches of the seed statements of synthetic (train-only) problems, for seed edges to the problems they rewrite."""
    out = {}
    for meta in metas.values():
        if meta.tier == TIER_MAIN:
            continue
        seed = load_record(meta).get("seed_statement")
        tokens = words(legend(seed)) if seed else []
        n = cfg.shingle_words
        sig = sketch({stable_hash(" ".join(tokens[i : i + n])) for i in range(max(1, len(tokens) - n + 1))}, cfg.sketch_bins)
        if tokens and sig is not None:
            out[meta.id] = sig
    return out


def lsh_buckets(sketches: dict[str, tuple[int, ...]], bands: int) -> list[list[str]]:
    if not sketches:
        return []
    rows = max(1, len(next(iter(sketches.values()))) // bands)
    buckets: dict[tuple, list[str]] = defaultdict(list)
    for qid, sig in sketches.items():
        for band in range(bands):
            buckets[(band, sig[band * rows : (band + 1) * rows])].append(qid)
    return [members for members in buckets.values() if len(members) > 1]


@dataclass
class Edges:
    uf: UnionFind
    edges: list[dict] = field(default_factory=list)
    skipped_buckets: Counter = field(default_factory=Counter)

    def add(self, a: str, b: str, kind: str, **detail) -> None:
        """Records only edges that join two clusters (a spanning forest of the cluster map)."""
        if a != b and self.uf.union(a, b):
            self.edges.append({"a": a, "b": b, "kind": kind, **detail})


def link_groups(edges: Edges, groups: dict[Any, list[str]], kind: str, max_bucket: int) -> None:
    for members in groups.values():
        if len(members) < 2:
            continue
        if len(members) > max_bucket:
            edges.skipped_buckets[kind] += 1
            continue
        for other in members[1:]:
            edges.add(members[0], other, kind)


def cheap_edges(
    metas: dict[str, Meta],
    sketches: dict[str, tuple[int, ...]],
    cfg: BuildConfig,
    seeds: dict[str, tuple[int, ...]] | None = None,
) -> Edges:
    edges = Edges(UnionFind(metas))
    by_key: dict[str, list[str]] = defaultdict(list)
    by_title: dict[str, list[str]] = defaultdict(list)
    by_pair: dict[int, list[str]] = defaultdict(list)
    for meta in metas.values():
        for key in meta.keys:
            by_key[key].append(meta.id)
        for title in meta.titles:
            if cfg.title_min_words and len(title.split()) >= cfg.title_min_words:
                by_title[title].append(meta.id)
        for pair in meta.sample_pairs:
            by_pair[pair].append(meta.id)
    link_groups(edges, by_key, "key", cfg.max_bucket)
    link_groups(edges, by_title, "title", cfg.max_bucket)
    link_groups(edges, by_pair, "sample_pair", cfg.max_bucket)
    for members in lsh_buckets(sketches, cfg.lsh_bands):
        if len(members) > cfg.max_bucket:
            edges.skipped_buckets["statement_lsh"] += 1
            continue
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                if edges.uf.find(a) != edges.uf.find(b):
                    sim = similarity(sketches[a], sketches[b])
                    if sim >= cfg.statement_threshold:
                        edges.add(a, b, "statement", similarity=round(sim, 3))
    if seeds:  # a synthetic problem's seed statement against every statement (and every other seed)
        combined = {**sketches, **{f"{qid}#seed": sig for qid, sig in seeds.items()}}
        for members in lsh_buckets(combined, cfg.lsh_bands):
            if len(members) > cfg.max_bucket:
                edges.skipped_buckets["seed_lsh"] += 1
                continue
            for s in (m for m in members if m.endswith("#seed")):
                a = s[: -len("#seed")]
                for m in members:
                    b = m.split("#", 1)[0]
                    if b != a and edges.uf.find(a) != edges.uf.find(b):
                        sim = similarity(combined[s], combined[m])
                        if sim >= cfg.statement_threshold:
                            edges.add(a, b, "seed", similarity=round(sim, 3))
    return edges


def cross_exec_pairs(
    metas: dict[str, Meta], sketches: dict[str, tuple[int, ...]], solvers: dict[str, int], uf: UnionFind, cfg: BuildConfig
) -> list[tuple[str, str]]:
    """(solver, target) candidates: each solver's top-k statement neighbours (low-threshold LSH) plus the top-k of a
    bounded scan of its I/O-signature bucket; pairs already in one cluster are skipped. Never all pairs."""
    neighbours: dict[str, set[str]] = defaultdict(set)
    for members in lsh_buckets(sketches, cfg.cross_exec_lsh_bands):
        if len(members) <= cfg.max_bucket:
            for a in members:
                neighbours[a].update(members)
    by_signature: dict[str, list[str]] = defaultdict(list)
    for meta in metas.values():
        by_signature[meta.signature].append(meta.id)
    pairs = []
    for a in sorted(solvers):
        sig_a = sketches.get(a)

        def score(b: str) -> float:
            return similarity(sig_a, sketches[b]) if sig_a is not None and b in sketches else 0.0

        ranked = sorted(((score(b), b) for b in neighbours.get(a, ()) if b != a), reverse=True)
        chosen = [b for s, b in ranked if s >= cfg.cross_exec_min_similarity][: cfg.cross_exec_top_k]
        bucket = [b for b in by_signature[metas[a].signature] if b != a and b not in chosen]
        if len(bucket) > cfg.cross_exec_signature_scan:
            bucket = sorted(bucket, key=lambda b: stable_hash(a + b))[: cfg.cross_exec_signature_scan]
        chosen += [b for _, b in sorted(((score(b), b) for b in bucket), reverse=True)[: cfg.cross_exec_signature_k]]
        pairs += [(a, b) for b in chosen if uf.find(a) != uf.find(b)]
    return pairs


def cross_exec_edges(
    metas: dict[str, Meta], sketches: dict, solvers: dict[str, int], edges: Edges, cfg: BuildConfig, work: Path
) -> int:
    """Runs each candidate pair's solver on the target's tests; a pass on all of them is a (directed) same-problem edge.
    With grader_verify the programs (third-party code) run in the eval grader's sandbox (_grader_passes: network and pid
    namespaces where unshare works, so no program reads the builder's environment, HF_TOKEN included), else in run_tests.
    The cache is keyed by the solver's code and the target's tests, so a changed merge or source is run again."""
    pairs = cross_exec_pairs(metas, sketches, solvers, edges.uf, cfg)
    digests: dict[tuple[str, str], str] = {}

    def digest(kind: str, qid: str) -> str:
        if (kind, qid) not in digests:
            rec = load_record(metas[qid])
            value = rec["solutions"][solvers[qid]] if kind == "code" else rec["tests"]
            digests[kind, qid] = hashlib.sha256(json.dumps(value).encode()).hexdigest()[:16]
        return digests[kind, qid]

    def job(a: str, b: str) -> Callable[[], bool]:
        def run() -> bool:
            code, tests = load_record(metas[a])["solutions"][solvers[a]], load_record(metas[b])["tests"]
            return _grader_passes(code, tests)[0] if cfg.grader_verify else run_tests(code, tests, cfg)

        return run

    keyed = {f"{a}>{b}:{digest('code', a)}:{digest('tests', b)}": (a, b) for a, b in pairs}
    fingerprint = hashlib.sha256(repr((_exec_fingerprint(cfg), cfg.grader_verify)).encode()).hexdigest()[:10]
    cache = work / f"cross_exec-{fingerprint}.jsonl"
    results = run_cached({key: job(a, b) for key, (a, b) in keyed.items()}, cache, cfg.workers, "cross-exec")
    for key, passed in sorted(results.items()):
        if passed:
            a, b = keyed[key]
            edges.add(a, b, "cross_exec", solver=a)  # a's solution solves b (also the easy side of easy/hard pairs)
    return len(pairs)


# ---- step 4: LiveCodeBench decontamination


def lcb_index_rows(rows: Iterable[dict], file_name: str) -> Iterator[dict]:
    for row in rows:
        yield {
            "question_id": str(row.get("question_id")),
            "platform": row.get("platform"),
            "title": row.get("question_title"),
            "contest_date": str(row.get("contest_date") or "")[:10],
            "key": lcb_key(row),
            "file": file_name,
            "statement": row.get("question_content") or "",
        }


def _lcb_row(line: bytes) -> dict:
    """An LCB line without its private tests (most of its bytes): the fields before them are parsed alone when the
    line has the released key order, else the whole line."""
    cut = line.find(b', "private_test_cases"')
    if cut > 0:
        try:
            head = json.loads(line[:cut] + b"}")
        except json.JSONDecodeError:
            head = {}
        if isinstance(head, dict) and "question_id" in head and "question_content" in head:
            return head
    row = json.loads(line)
    row.pop("private_test_cases", None)
    return row


def load_lcb(work: Path, local_paths: list[str], limit: int | None, revision: str) -> tuple[list[dict], dict]:
    """LCB problems of every release (test.jsonl .. test6.jsonl) with only ids, keys, titles and statements, cached in
    work/lcb_index.jsonl. Each line also holds the private tests, so the first remote read is long, but it streams."""
    cache, info_path = work / "lcb_index.jsonl", work / "lcb_index.json"
    if cache.exists() and info_path.exists():
        info = json.loads(info_path.read_text())
        if info.get("limit") == limit and info.get("local") == local_paths:
            with open(cache) as f:
                return [json.loads(line) for line in f], info
    sources = local_paths or [f"{HF}/datasets/{LCB_DATASET}/resolve/{revision}/{name}" for name in LCB_FILES]
    out: list[dict] = []
    for source in sources:
        stream = _http_open(source) if source.startswith("http") else open(source, "rb")
        with stream:
            rows = []
            for n, line in enumerate(stream):
                if limit is not None and n >= limit:
                    break
                if line.strip():
                    rows.append(_lcb_row(line))
            out += list(lcb_index_rows(rows, source.rsplit("/", 1)[-1]))
        print(f"[lcb] {source.rsplit('/', 1)[-1]}: {len(out)} problems", file=sys.stderr)
    with open(cache, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in out)
    info = {
        "dataset": LCB_DATASET,
        "revision": None if local_paths else revision,
        "files": [s.rsplit("/", 1)[-1] for s in sources],
        "local": local_paths,
        "limit": limit,
        "problems": len(out),
    }
    info_path.write_text(json.dumps(info))
    return out, info


def lcb_matches(metas: dict[str, Meta], lcb: list[dict], cfg: BuildConfig, cluster_of: dict[str, str]) -> dict[str, list[dict]]:
    """Per matched problem id: the LCB problems it matches and how (key, title, ngram)."""
    by_key = {r["key"]: r for r in lcb if r["key"]}
    by_title: dict[str, list[dict]] = defaultdict(list)
    for r in lcb:
        title = normalise_title(r["title"])
        if len(title) >= cfg.decontam_title_min_chars:
            by_title[title].append(r)
    gram_index: dict[int, list[int]] = defaultdict(list)
    lcb_sizes: list[int] = []
    for i, r in enumerate(lcb):
        lcb_grams = ngram_hashes(r["statement"], cfg.decontam_ngram)
        lcb_sizes.append(max(1, len(lcb_grams)))
        for h in lcb_grams:
            gram_index[h].append(i)
    grams = {h: idx for h, idx in gram_index.items() if len(idx) <= cfg.decontam_max_df}
    # A 9-gram shared with LCB that also occurs in many source clusters is boilerplate ("the first line contains a
    # single integer t"), not a copied statement: only LCB 9-grams are counted, so this stays small.
    hits: dict[str, set[int]] = {}
    gram_clusters: dict[int, set[str]] = defaultdict(set)
    for meta in metas.values():
        rec = load_record(meta)
        text = rec["statement"] + ("\n" + rec["seed_statement"] if rec.get("seed_statement") else "")
        hits[meta.id] = ngram_hashes(text, cfg.decontam_ngram) & grams.keys()
        for h in hits[meta.id]:
            gram_clusters[h].add(cluster_of.get(meta.id, meta.id))
    matches: dict[str, list[dict]] = defaultdict(list)
    for meta in metas.values():
        for key in sorted(meta.keys):
            if key in by_key:
                matches[meta.id].append({"how": "key", "lcb": by_key[key]["question_id"], "detail": key})
        for title in sorted(meta.titles):
            for r in by_title.get(title, []):
                matches[meta.id].append({"how": "title", "lcb": r["question_id"], "detail": title})
        shared: Counter = Counter()
        for h in hits.get(meta.id, ()):
            if len(gram_clusters[h]) <= cfg.decontam_max_source_clusters:
                shared.update(grams[h])
        for i, count in sorted(shared.items()):
            if count >= max(cfg.decontam_min_shared, cfg.decontam_min_share * lcb_sizes[i]):
                detail = {"shared": count, "share": round(count / lcb_sizes[i], 3)}
                matches[meta.id].append({"how": "ngram", "lcb": lcb[i]["question_id"], "detail": detail})
    return dict(matches)


# ---- step 5: outputs


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def question_row(rec: dict, cluster_id: str, cluster_size: int, representative: bool, cfg: BuildConfig | None = None) -> dict:
    """A questions.jsonl row: the prompt and an `extra` JSON string whose task_id is the question id (the key the side
    pool code reads, round_test_set.QUESTION_ID_KEY) and whose tests (sample flag included) the code reward grades.
    test_strength (test_strength: strong or weak) and tier (main, or train_only: never drawn into a pool) are in both,
    for the pool draw (pool.py) to read from the extra."""
    tests = [{"input": t["input"], "output": t["output"], "sample": t["sample"]} for t in rec["tests"]]
    strength, tier = test_strength(tests, cfg or BuildConfig()), rec.get("tier", TIER_MAIN)
    extra = {
        "task_id": rec["id"],
        "id": rec["id"],
        "cluster_id": cluster_id,
        "source": rec["source"],
        "url": rec["url"],
        "test_strength": strength,
        "tier": tier,
        "tests": tests,
    }
    return {
        "id": rec["id"],
        "prompt": rec["statement"] + ((rec.get("meta") or {}).get("prompt_suffix") or PROMPT_SUFFIX),
        "statement": rec["statement"],
        "title": rec["title"],
        "source": rec["source"],
        "source_id": rec["source_id"],
        "url": rec["url"],
        "cluster_id": cluster_id,
        "cluster_size": cluster_size,
        "cluster_representative": representative,
        "num_tests": len(tests),
        "num_sample_tests": sum(t["sample"] for t in tests),
        "max_test_input_chars": max_input_chars(tests),
        "test_strength": strength,
        "tier": tier,
        "task_kind": "function_call" if (rec.get("meta") or {}).get("fn_name") else "stdin",
        "tests_from": (rec.get("merge") or {}).get("tests_from", [rec["source"]]),
        "reference_from": (rec.get("merge") or {}).get("reference_from"),
        "extra": json.dumps(extra),
    }


def strength_summary(counts: Counter) -> dict:
    """Strong/weak counts of the written questions: all, by tier, by source, and of singleton clusters (the questions the
    audit lets into a pool)."""
    out: dict[str, Any] = {"strong": 0, "weak": 0, "by_tier": {}, "by_source": {}, "singleton_main": {"strong": 0, "weak": 0}}
    for (tier, source, strength, singleton), n in sorted(counts.items()):
        out[strength] += n
        out["by_tier"].setdefault(tier, {"strong": 0, "weak": 0})[strength] += n
        out["by_source"].setdefault(source, {"strong": 0, "weak": 0})[strength] += n
        if singleton and tier == TIER_MAIN:
            out["singleton_main"][strength] += n
    return out


def pool_draw_bound(tags: dict[str, dict]) -> dict:
    """The code pool draw check (pool.stage_draw_check, the production split sizes) on the singleton-cluster questions
    ({id: test_strength and tier}): an upper bound, as the audit's cheatable exclusions come on top, so a set that fails
    it cannot be pinned."""
    from validator.side_tournament import pool as side_pool
    from validator.side_tournament import stages

    candidates = [side_pool.Candidate(id=qid, prompt="", answer="", **tag) for qid, tag in tags.items()]
    return side_pool.stage_draw_check(candidates, stages.Stage.CODE)


def _cluster_check(sizes: dict[str, int], final: int, cfg: BuildConfig) -> tuple[str, float, list[str]]:
    if not final:
        return "ok", 0.0, []
    cid, size = max(sizes.items(), key=lambda kv: (kv[1], kv[0]))
    share = size / final
    if share > cfg.cluster_fail_share:
        return "fail", share, [f"largest cluster {cid} holds {share:.1%} of the set (fail above {cfg.cluster_fail_share:.1%})"]
    if share > cfg.cluster_warn_share:
        return "warn", share, [f"largest cluster {cid} holds {share:.1%} of the set (warn above {cfg.cluster_warn_share:.1%})"]
    return "ok", share, []


def build(
    out: Path,
    work: Path,
    cfg: BuildConfig,
    readers: dict[str, RowReader],
    source_info: dict[str, dict],
    limit: int | None = None,
    chunk_rows: int = 500,
    lcb_paths: list[str] | None = None,
    lcb_limit: int | None = None,
    lcb_revision: str = "main",
) -> dict:
    """Run every step and write the outputs; returns the manifest."""
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    started = time.time()
    sources = {}
    for name, reader in readers.items():
        stats = ingest_source(SOURCES[name], reader, cfg, work, limit, chunk_rows)
        sources[name] = {**source_info.get(name, {}), **stats}

    metas, exact_duplicates = load_metas(work, list(readers), cfg)
    metas, merge_stats = merge_copies(metas, cfg, work)
    reference_failed: set[str] = set()
    solvers: dict[str, int] = {}
    verify_stats: Counter = Counter()
    if cfg.verify:
        verified = verify_references(metas, cfg, work)  # problems without a reference (train-only) are not in it
        solvers = {qid: v["solver"] for qid, v in verified.items() if v is not None}
        reference_failed = set(verified) - set(solvers)
        verify_stats["train_only_unverified"] = len(metas) - len(verified)
        for qid, v in verified.items():
            metas[qid].verified = v is not None
            if v is not None:
                metas[qid].fallback = v["tests"] == "own"
                verify_stats[f"passed_with_{v['tests']}_tests"] += 1
                verify_stats[f"passed_by_reference_{v['solver']}"] += 1
        metas = {qid: m for qid, m in metas.items() if qid not in reference_failed}
    after_verify = len(metas)

    sketches = statement_sketches(metas, cfg)
    edges = cheap_edges(metas, sketches, cfg, seed_sketches(metas, cfg))
    cross_exec_candidates = cross_exec_edges(metas, sketches, solvers, edges, cfg, work) if cfg.cross_exec else 0
    clusters = edges.uf.groups()
    cluster_of = {qid: cid for cid, members in clusters.items() for qid in members}

    lcb, lcb_info = load_lcb(work, lcb_paths or [], lcb_limit, lcb_revision)
    matches = lcb_matches(metas, lcb, cfg, cluster_of)
    dropped_clusters = {cluster_of[qid] for qid in matches}
    decontam = []
    for cid in sorted(dropped_clusters):
        for qid in clusters[cid]:
            entry = {"id": qid, "cluster_id": cid, "source": metas[qid].source, "urls": metas[qid].urls}
            if qid in matches:
                decontam.append({**entry, "reason": "lcb_match", "matches": matches[qid]})
            else:
                via = sorted(q for q in clusters[cid] if q in matches)
                decontam.append({**entry, "reason": "cluster_of_lcb_match", "via": via})
    dropped = {row["id"] for row in decontam}

    # A synthetic (train-only) problem in one cluster with a human problem (its seed, or a near copy) is dropped: the
    # human problem may be drawn into a pool, and its cluster-mate would be in the training set.
    near_main: set[str] = set()
    for cid, members in clusters.items():
        if cid not in dropped_clusters and any(metas[q].tier == TIER_MAIN for q in members):
            near_main |= {q for q in members if metas[q].tier != TIER_MAIN}
    kept = {}
    for cid, members in clusters.items():
        left = [q for q in members if q not in near_main]
        if cid not in dropped_clusters and left:
            kept[min(left)] = left
    final = sum(len(members) for members in kept.values())
    kept_ids = {qid for members in kept.values() for qid in members}
    strength: Counter = Counter()
    draw_tags: dict[str, dict] = {}  # the questions of singleton clusters: what the audit can let into a pool
    with open(out / "questions.jsonl", "w") as f:
        for cid in sorted(kept):
            members = kept[cid]
            representative = min(members, key=stable_hash)
            for qid in members:
                row = question_row(load_record(metas[qid]), cid, len(members), qid == representative, cfg)
                row["reference_verified"] = metas[qid].verified
                strength[(row["tier"], row["source"], row["test_strength"], len(members) == 1)] += 1
                if len(members) == 1:
                    draw_tags[qid] = {"test_strength": row["test_strength"], "tier": row["tier"]}
                f.write(json.dumps(row) + "\n")
    cluster_map = {
        "schema_version": SCHEMA_VERSION,
        "clusters": dict(sorted(kept.items())),
        "edges": [e for e in edges.edges if e["a"] in kept_ids and e["b"] in kept_ids],
        "aliases": {qid: metas[qid].aliases for qid in sorted(kept_ids) if metas[qid].aliases},
    }
    (out / "clusters.json").write_text(json.dumps(cluster_map, indent=1))
    with open(out / "decontamination.jsonl", "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in decontam)

    check, largest_share, warnings = _cluster_check({cid: len(m) for cid, m in kept.items()}, final, cfg)
    for kind, n in edges.skipped_buckets.items():
        warnings.append(f"{n} {kind} buckets over {cfg.max_bucket} members were not linked")
    pool_draw = pool_draw_bound(draw_tags)
    if not pool_draw["ok"]:
        warnings.append(f"the code pool cannot be drawn from this set even before the audit's exclusions: {pool_draw['error']}")
    filter_counts: Counter = Counter()
    for s in sources.values():
        filter_counts.update(s["counts"])
    rows_read = sum(s["rows_read"] for s in sources.values())
    after_filters = filter_counts.get("kept", 0)
    counts = {
        "rows_read": rows_read,
        OTHER_LANGUAGE: filter_counts.get(OTHER_LANGUAGE, 0),
        NOT_SAMPLED: filter_counts.get(NOT_SAMPLED, 0),
        "dropped_by_filter": {reason: filter_counts.get(reason, 0) for reason in DROP_REASONS},
        "after_filters": after_filters,
        "exact_duplicates": exact_duplicates,
        "no_reference_after_merge": merge_stats["no_reference_after_merge"],
        "reference_failed": len(reference_failed),
        "after_verify": after_verify,
        "decontam_lcb_match": len(matches),
        "decontam_cluster": len(dropped) - len(matches),
        "train_only_near_main": len(near_main - dropped),
        "final": final,
        "final_clusters": len(kept),
    }
    accounting_ok = (
        rows_read == counts[OTHER_LANGUAGE] + counts[NOT_SAMPLED] + sum(counts["dropped_by_filter"].values()) + after_filters
        and after_filters == exact_duplicates + counts["no_reference_after_merge"] + len(reference_failed) + after_verify
        and after_verify == len(dropped) + counts["train_only_near_main"] + final
    )
    sizes = Counter(len(members) for members in kept.values())
    largest = sorted(kept.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:10]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seconds": round(time.time() - started, 1),
        "config": dataclasses.asdict(cfg),
        "limit_per_source": limit,
        "sources": sources,
        "lcb": {**lcb_info, "matched_lcb_problems": len({m["lcb"] for ms in matches.values() for m in ms})},
        "counts": counts,
        "accounting_ok": accounting_ok,
        "merge": {k: v for k, v in sorted(merge_stats.items()) if k != "no_reference_after_merge"},
        "verify": dict(sorted(verify_stats.items())),
        "test_strength": strength_summary(strength),
        "pool_draw": pool_draw,
        "clusters": {
            "count": len(kept),
            "size_distribution": {str(size): n for size, n in sorted(sizes.items())},
            "largest": [{"cluster_id": cid, "size": len(members)} for cid, members in largest],
            "largest_share": round(largest_share, 4),
            "check": check,
            "edges_by_kind": dict(Counter(e["kind"] for e in edges.edges)),
            "cross_exec_candidates": cross_exec_candidates,
            "verified_solvers": len(solvers),
        },
        "warnings": warnings,
        "files": {},
    }
    for name in ("questions.jsonl", "clusters.json", "decontamination.jsonl"):
        manifest["files"][name] = {"sha256": _sha256(out / name), "bytes": (out / name).stat().st_size}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


# ---- CLI


def _add_config_args(parser: argparse.ArgumentParser) -> None:
    for f in dataclasses.fields(BuildConfig):
        flag = "--" + f.name.replace("_", "-")
        if isinstance(f.default, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            parser.add_argument(flag, type=type(f.default), default=f.default)


def _pairs(values: list[str]) -> dict[str, str]:
    out = {}
    for value in values:
        name, _, rest = value.partition("=")
        if not rest:
            raise SystemExit(f"expected NAME=VALUE, got {value!r}")
        out[name] = rest
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--work", type=Path, help="resumable work dir (default OUT/work)")
    parser.add_argument(
        "--sources", default=",".join(DEFAULT_SOURCES), help="comma list in priority order: " + ", ".join(SOURCES)
    )
    parser.add_argument("--limit", type=int, help="raw rows read per source (a sample build)")
    parser.add_argument("--chunk-rows", type=int, default=500)
    parser.add_argument("--revision", action="append", default=[], help="NAME=SHA pins a source (default: main's sha)")
    parser.add_argument("--source-path", action="append", default=[], help="NAME=PATH reads a local copy of a source")
    parser.add_argument("--lcb-path", action="append", default=[], help="local LCB jsonl file(s) instead of the hub")
    parser.add_argument("--lcb-limit", type=int, help="rows read per LCB file (a sample build)")
    parser.add_argument("--lcb-revision", default="main")
    _add_config_args(parser)
    args = parser.parse_args(argv)
    cfg = BuildConfig(**{f.name: getattr(args, f.name) for f in dataclasses.fields(BuildConfig)})
    if cfg.cross_exec and not cfg.verify:
        parser.error("--cross-exec needs --verify (only verified reference solutions are run on other problems)")
    names = [n.strip() for n in args.sources.split(",") if n.strip()]
    unknown = [n for n in names if n not in SOURCES]
    if unknown:
        parser.error(f"unknown sources {unknown}")
    pins, local = _pairs(args.revision), _pairs(args.source_path)
    readers, info = {}, {}
    for name in names:
        spec = SOURCES[name]
        if name in local:
            readers[name] = local_reader(spec, local[name])
            info[name] = {"dataset": spec.dataset, "path": spec.path, "revision": None, "local_path": local[name]}
        else:
            revision = pins.get(name) or hf_revision(spec.dataset)
            readers[name] = remote_reader(spec, revision, args.work or args.out / "work", args.limit, cfg)
            info[name] = {"dataset": spec.dataset, "path": spec.path, "revision": revision, "license": hf_license(spec.dataset)}
    lcb_revision = args.lcb_revision if args.lcb_path else hf_revision(LCB_DATASET, args.lcb_revision)
    manifest = build(
        args.out,
        args.work or args.out / "work",
        cfg,
        readers,
        info,
        limit=args.limit,
        chunk_rows=args.chunk_rows,
        lcb_paths=args.lcb_path,
        lcb_limit=args.lcb_limit,
        lcb_revision=lcb_revision,
    )
    summary = {"counts": manifest["counts"], "clusters": manifest["clusters"], "warnings": manifest["warnings"]}
    print(json.dumps(summary, indent=1))
    if not manifest["accounting_ok"]:
        print("ERROR: manifest counts do not add up", file=sys.stderr)
        return 1
    if manifest["clusters"]["check"] == "fail":
        print(f"ERROR: {manifest['warnings'][0]}", file=sys.stderr)
        return 2
    if not manifest["pool_draw"]["ok"] and args.limit is None:  # a sample build is expected to be too small
        print(f"ERROR: do not pin this set: {manifest['pool_draw']['error']}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
