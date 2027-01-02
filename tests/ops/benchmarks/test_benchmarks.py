import httpx
import pytest

from ops.tools.benchmarks import ifeval
from ops.tools.benchmarks import lcb
from ops.tools.benchmarks import maths
from ops.tools.benchmarks import tb2
from ops.tools.benchmarks.common import BenchmarkConfig
from ops.tools.benchmarks.common import BenchmarkItem
from ops.tools.benchmarks.common import OpenAICompatClient
from ops.tools.benchmarks.common import benchmark_seed
from ops.tools.benchmarks.common import select_items
from ops.tools.benchmarks.gates import aa_noise
from ops.tools.benchmarks.gates import gate_verdict
from ops.tools.benchmarks.gates import run_benchmark_gates
from ops.tools.benchmarks.gates import uplift_rule


# ---- scorers


def test_maths_scorer():
    assert maths.score_completions(["so \\boxed{204}", "\\boxed{205}", "no box"], "204") == pytest.approx(1 / 3)
    assert maths.score_completions(["<think>\\boxed{1}</think> \\boxed{\\frac{1}{2}}"], "0.5") == 1.0
    assert maths.score_completions([], "1") == 0.0


def test_lcb_extract_and_run():
    reply = "<think>x</think>Here:\n```python\nprint(int(input())*2)\n```"
    assert lcb.extract_code(reply) == "print(int(input())*2)"
    assert lcb.extract_code("no code") is None
    tests = [{"input": "2\n", "output": "4\n"}, {"input": "5\n", "output": "10"}]
    assert lcb.score_completion(reply, tests) == 1.0
    assert lcb.score_completion("```python\nprint(1)\n```", tests) == 0.0
    assert lcb.score_completion("```python\nraise SystemExit(1)\n```", tests) == 0.0


def test_lcb_load_items_reads_the_pinned_jsonl_files_and_never_runs_the_repo_script(tmp_path, monkeypatch):
    import json

    import huggingface_hub

    def row(qid, date, tests):
        hidden = [{**t, "input": "7\n", "output": "14\n"} for t in tests]
        return {
            "question_id": qid,
            "contest_date": date,
            "question_content": qid,
            "public_test_cases": json.dumps(tests),
            "private_test_cases": json.dumps(hidden),
        }

    stdin = [{"testtype": "stdin", "input": "1\n", "output": "2\n"}]
    files = {name: [] for name in lcb.cst.LCB_RELEASE_FILES["release_latest"]}
    files["test.jsonl"] = [row("old", "2024-01-01T00:00:00", stdin)]
    files["test6.jsonl"] = [row("new", "2025-03-01T00:00:00", stdin), row("fn", "2025-03-01", [{"testtype": "functional"}])]
    calls = []

    def fake_download(repo_id, filename, repo_type, revision):
        calls.append((repo_id, filename, repo_type, revision))
        path = tmp_path / filename
        path.write_text("".join(json.dumps(r) + "\n" for r in files[filename]))
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    items = lcb.load_items()
    assert [i.id for i in items] == ["new"]
    assert items[0].data == {"tests": [{"input": "7\n", "output": "14\n"}, {"input": "1\n", "output": "2\n"}]}
    assert {c[3] for c in calls} == {lcb.cst.LCB_REVISION} and {c[2] for c in calls} == {"dataset"}
    assert [c[1] for c in calls] == list(lcb.cst.LCB_RELEASE_FILES["release_latest"])
    assert not any(c[1].endswith(".py") for c in calls)


def test_lcb_timeout():
    assert lcb.run_tests("while True: pass", [{"input": "", "output": ""}], timeout_s=1.0) is False


def test_ifeval_scorer():
    ok = ifeval.score_response
    assert ok("hello world", ["punctuation:no_comma"], [{}]) == 1.0
    assert ok("hello, world", ["punctuation:no_comma"], [{}]) == 0.0
    assert ok("a b c d e", ["length_constraints:number_words"], [{"num_words": 5, "relation": "at least"}]) == 1.0
    assert ok("a b c", ["length_constraints:number_words"], [{"num_words": 5, "relation": "at least"}]) == 0.0
    assert ok("HELLO", ["change_case:english_capital"], [{}]) == 1.0
    assert ok("Hello", ["change_case:english_capital"], [{}]) == 0.0
    assert ok("Is it ok?", ["startend:end_checker"], [{"end_phrase": "Is it ok?"}]) == 1.0
    assert ok("- a\n- b", ["detectable_format:number_bullet_lists"], [{"num_bullets": 2}]) == 1.0
    assert ok("<<Title>> x", ["detectable_format:title"], [{}]) == 1.0
    assert ok('{"a": 1}', ["detectable_format:json_format"], [{}]) == 1.0
    assert ok("x\nP.S. y", ["detectable_content:postscript"], [{"postscript_marker": "P.S."}]) == 1.0
    assert ok("has apple", ["keywords:existence", "punctuation:no_comma"], [{"keywords": ["apple"]}, {}]) == 1.0
    assert ok("has apple,", ["keywords:existence", "punctuation:no_comma"], [{"keywords": ["apple"]}, {}]) == 0.0
    assert ok("x", ["keywords:existence"], [{}]) == 0.0  # malformed kwargs fail, never raise
    assert ok("  ", ["punctuation:no_comma"], [{}]) == 0.0


def test_ifeval_supported_filter():
    good = BenchmarkItem("1", "p", {"instruction_ids": ["punctuation:no_comma"], "kwargs": [{}]})
    bad = BenchmarkItem("2", "p", {"instruction_ids": ["language:response_language"], "kwargs": [{}]})
    assert ifeval.supported(good) and not ifeval.supported(bad)


def test_tb2_score_runs():
    assert tb2.score_runs([1.0, 0.0, 1.0, 1.0, 0.0]) == pytest.approx(0.6)
    assert tb2.score_runs([]) == 0.0


# ---- gate math


def test_identical_vectors_pass():
    v = [1.0, 0.0, 1.0, 0.5] * 15
    out = gate_verdict(v, list(v), 0.02)
    assert out["passed"] and out["lower_bound"] == 0.0 and out["n_items"] == 60


def test_clearly_worse_fails():
    boss = [1.0] * 60
    chal = [1.0] * 30 + [0.0] * 30
    out = gate_verdict(chal, boss, 0.03)
    assert not out["passed"] and out["lower_bound"] < -0.03


def test_worse_within_margin_passes():
    boss = [1.0] * 1000
    chal = [1.0] * 995 + [0.0] * 5  # 0.5 point worse, tight bound
    out = gate_verdict(chal, boss, 0.03)
    assert out["passed"] and -0.03 < out["lower_bound"] < 0


def test_empty_and_mismatch():
    assert not gate_verdict([], [], 0.02)["passed"]
    with pytest.raises(ValueError):
        gate_verdict([1.0], [1.0, 0.0], 0.02)


# ---- seeded selection, same items, orchestration


def _pool(n=50):
    return [BenchmarkItem(f"q{i}", f"prompt {i}", {"answer": str(i)}) for i in range(n)]


def test_select_items_seeded():
    pool = _pool()
    a = select_items(pool, 10, benchmark_seed(1, "maths"))
    assert a == select_items(list(reversed(pool)), 10, benchmark_seed(1, "maths"))
    assert a != select_items(pool, 10, benchmark_seed(2, "maths"))
    assert len(select_items(pool, 500, 0)) == 50


class FakeClient:
    """Answers \\boxed{answer} with a model-specific accuracy; records which items each model saw."""

    def __init__(self, accuracy: dict[str, float]):
        self.accuracy = accuracy
        self.seen: dict[str, list[str]] = {}

    async def complete(self, model_repo, prompt, *, n, temperature, max_tokens):
        self.seen.setdefault(model_repo, []).append(prompt)
        idx = int(prompt.split()[1])
        correct = int(n * self.accuracy[model_repo])
        return [f"\\boxed{{{idx}}}" if i < correct else "\\boxed{-1}" for i in range(n)]


def _config(client, **kw):
    pool = [BenchmarkItem(f"q{i}", f"prompt {i}", {"answer": str(i)}) for i in range(50)]
    return BenchmarkConfig(
        client=client,
        loaders={"maths": lambda: pool},
        enabled=("maths",),
        sizes={"maths": 20},
        maths_samples=4,
        **kw,
    )


async def test_gates_same_items_and_a_tie_does_not_pass():
    client = FakeClient({"boss": 1.0, "chal": 1.0})
    result = await run_benchmark_gates("chal", "boss", _config(client, seed=7))
    assert not result.passed and result.rule["reason"] == "the average uplift is not above 0"
    entry = result.per_benchmark["maths"]
    assert entry["n_items"] == 20 and entry["passed"] and entry["margin"] == 0.02 and entry["seed"]
    assert sorted(client.seen["chal"]) == sorted(client.seen["boss"])
    again = await run_benchmark_gates("chal", "boss", _config(FakeClient({"boss": 1.0, "chal": 1.0}), seed=7))
    assert again.per_benchmark["maths"]["items_sha256"] == entry["items_sha256"]
    other = await run_benchmark_gates("chal", "boss", _config(FakeClient({"boss": 1.0, "chal": 1.0}), seed=8))
    assert other.per_benchmark["maths"]["items_sha256"] != entry["items_sha256"]


async def test_gates_better_passes():
    result = await run_benchmark_gates("chal", "boss", _config(FakeClient({"boss": 0.5, "chal": 1.0})))
    assert result.passed and result.rule["uplifts"] == {"maths": 0.5}


async def test_gates_worse_fails():
    result = await run_benchmark_gates("chal", "boss", _config(FakeClient({"boss": 1.0, "chal": 0.5})))
    assert not result.passed and result.per_benchmark["maths"]["lower_bound"] < -0.02


async def test_gates_fail_closed_without_runner_or_loader():
    cfg = BenchmarkConfig(client=None, loaders={"tb2": lambda: _pool(5)}, enabled=("tb2", "lcb"))
    result = await run_benchmark_gates("c", "b", cfg)
    assert not result.passed
    assert "remote runner" in result.per_benchmark["tb2"]["error"]
    assert "no item loader" in result.per_benchmark["lcb"]["error"]


async def test_tb2_run_with_mock_runner():
    class Runner:
        async def run_task(self, model_repo, task_id, run_index):
            return 1.0 if run_index < 2 else 0.0

    cfg = BenchmarkConfig(tb2_runner=Runner(), tb2_runs=5)
    assert await tb2.run("m", tb2.load_items(["a", "b"]), cfg) == [0.4, 0.4]


async def test_lcb_and_ifeval_run_with_mock_client():
    class Client:
        async def complete(self, model_repo, prompt, *, n, temperature, max_tokens):
            return ["```python\nprint(input())\n```"] if "code" in prompt else ["no commas here"]

    cfg = BenchmarkConfig(client=Client())
    code = BenchmarkItem("c", "code", {"tests": [{"input": "hi\n", "output": "hi"}]})
    ife = BenchmarkItem("i", "write", {"instruction_ids": ["punctuation:no_comma"], "kwargs": [{}]})
    assert await lcb.run("m", [code], cfg) == [1.0]
    assert await ifeval.run("m", [ife], cfg) == [1.0]


async def test_openai_compat_client_shape():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = request.read()
        return httpx.Response(200, json={"choices": [{"message": {"content": "a"}}, {"message": {"content": "b"}}]})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = OpenAICompatClient({"org/m": "http://box:8000/"}, http=http)
    assert await client.complete("org/m", "hi", n=2, temperature=0.5, max_tokens=8) == ["a", "b"]
    assert seen["url"] == "http://box:8000/v1/chat/completions" and b'"n":2' in seen["body"].replace(b" ", b"")


# ---- the final gate rule (D6)


def _scores(**uplifts):
    return {name: {"challenger_mean": 0.5 + uplift, "boss_mean": 0.5} for name, uplift in uplifts.items()}


ALLOW = {"tb2": 0.045, "lcb": 0.02, "maths": 0.02, "ifeval": 0.02}


def test_uplift_rule_passes_on_a_positive_average_with_no_regression():
    out = uplift_rule(_scores(tb2=0.01, lcb=0.0, maths=0.03, ifeval=0.01), allowances=ALLOW)
    assert out.passed and out.regressed == [] and out.average_uplift == pytest.approx(0.0125)


def test_uplift_rule_allows_one_regression_within_its_allowance():
    out = uplift_rule(_scores(tb2=-0.04, lcb=0.02, maths=0.05, ifeval=0.01), allowances=ALLOW)
    assert out.passed and out.regressed == ["tb2"]


def test_uplift_rule_fails_one_regression_beyond_its_allowance():
    out = uplift_rule(_scores(tb2=0.2, lcb=0.02, maths=-0.03, ifeval=0.01), allowances=ALLOW)
    assert not out.passed and out.reason == "maths regresses beyond its allowance"


def test_uplift_rule_fails_two_regressions_even_when_small():
    out = uplift_rule(_scores(tb2=0.2, lcb=-0.001, maths=-0.001, ifeval=0.01), allowances=ALLOW)
    assert not out.passed and out.regressed == ["lcb", "maths"]


def test_uplift_rule_fails_a_zero_or_negative_average():
    assert not uplift_rule(_scores(tb2=0.0, lcb=0.0, maths=0.0, ifeval=0.0), allowances=ALLOW).passed
    out = uplift_rule(_scores(tb2=-0.04, lcb=0.01, maths=0.01, ifeval=0.01), allowances=ALLOW)
    assert not out.passed and out.reason == "the average uplift is not above 0"


def test_uplift_rule_fails_closed_on_a_missing_or_errored_benchmark():
    scores = _scores(tb2=0.1, lcb=0.1, maths=0.1)
    assert uplift_rule(scores, allowances=ALLOW).reason == "ifeval has no result"
    scores["ifeval"] = {"error": "boom", "challenger_mean": 1.0, "boss_mean": 0.0}
    assert not uplift_rule(scores, allowances=ALLOW).passed
    assert not uplift_rule({}, benchmarks=(), allowances=ALLOW).passed


def test_uplift_rule_defaults_to_the_four_benchmarks_and_their_allowances():
    out = uplift_rule(_scores(tb2=0.01, lcb=0.01, maths=0.01, ifeval=0.01))
    assert out.passed and set(out.allowances) == {"tb2", "lcb", "maths", "ifeval"}


# ---- A/A noise


def test_aa_noise_reports_spread():
    probs = [0.1, 0.5, 0.9, 0.3] * 15
    out = aa_noise(probs, samples_per_item=16, margin=0.02, trials=30, seed=1)
    assert out["lb_std"] > 0 and out["lb_min"] <= out["lb_p01"] <= out["lb_mean"] < 0.01
    assert 0.0 <= out["false_fail_rate"] <= 1.0
    assert out == aa_noise(probs, samples_per_item=16, margin=0.02, trials=30, seed=1)


# ---- the per-round gate rule (DP4)


@pytest.mark.parametrize(
    "uplifts, passed, reason, regressed",
    [
        (dict(lcb=0.05, maths=0.0, mmlu_pro=0.01), True, "passed", []),  # no drop
        (dict(lcb=-0.02, maths=0.0, mmlu_pro=-0.01), True, "passed", []),  # drops inside (and at) the allowance
        (dict(lcb=-0.03, maths=0.2, mmlu_pro=0.2), False, "lcb regress beyond the allowance", ["lcb"]),  # no averaging
        (dict(lcb=-0.03, maths=-0.05, mmlu_pro=0.0), False, "lcb, maths regress beyond the allowance", ["lcb", "maths"]),
    ],
)
def test_no_regression_rule_table(uplifts, passed, reason, regressed):
    from ops.tools.benchmarks.gates import no_regression_rule

    out = no_regression_rule(_scores(**uplifts), {"lcb": 0.02, "maths": 0.04, "mmlu_pro": 0.02})
    assert (out.passed, out.reason, out.regressed) == (passed, reason, regressed)
    assert out.dropped == sorted(name for name, uplift in uplifts.items() if uplift < 0)


def test_no_regression_rule_fails_closed_on_missing_errored_or_unallowed_benchmarks():
    from ops.tools.benchmarks.gates import no_regression_rule

    allow = {"lcb": 0.02, "mmlu_pro": 0.02}
    assert no_regression_rule(_scores(lcb=0.1), allow).reason == "mmlu_pro has no result"
    errored = {**_scores(lcb=0.1), "mmlu_pro": {"error": "RuntimeError: no pool", "challenger_mean": 0.9, "boss_mean": 0.1}}
    assert no_regression_rule(errored, allow).reason == "mmlu_pro has no result"
    half = {**_scores(lcb=0.1), "mmlu_pro": {"challenger_mean": 0.5, "boss_mean": None}}
    assert not no_regression_rule(half, allow).passed
    assert (
        no_regression_rule(_scores(lcb=0.1, mmlu_pro=0.1), {"lcb": 0.02, "mmlu_pro": None}).reason == "mmlu_pro has no allowance"
    )
    assert no_regression_rule(_scores(lcb=0.1), allow, benchmarks=("lcb", "tb2")).reason == "tb2 has no result"
    assert no_regression_rule({}, {}).reason == "no benchmark"
    assert no_regression_rule(_scores(lcb=0.1), allow, benchmarks=("lcb",)).passed  # only the listed benchmarks


def test_noise_allowance_is_the_binomial_bound_rounded_up():
    from ops.tools.benchmarks.gates import noise_allowance

    assert noise_allowance(500, 4) == pytest.approx(0.02)  # 1.6 points -> 2
    assert noise_allowance(30, 4) == pytest.approx(0.065)  # 6.45 points -> 6.5
    assert noise_allowance(500, 4, sds=2.0) == pytest.approx(0.035)
    with pytest.raises(ValueError):
        noise_allowance(0, 4)


# ---- MMLU-Pro


def _mmlu_row(qid=70, answer="C", n=10, **extra):
    return {
        "question_id": qid,
        "question": " Which is third? ",
        "options": [f"option {i}" for i in range(n)],
        "answer": answer,
        "answer_index": "ABCDEFGHIJ".find(answer),
        "category": "math",
        **extra,
    }


@pytest.mark.parametrize(
    "completion, score",
    [
        ("<think>the answer is (A)? no</think>The answer is (C).", 1.0),  # reasoning before </think> is ignored
        ("<think>The answer is (C)</think>The answer is (B).", 0.0),
        ("Some reasoning. the answer is C", 1.0),  # no think tags: the whole text
        ("the answer is (B) ... wait, the answer is (C)", 1.0),  # last match wins
        ("</think>\\boxed{C}", 1.0),
        ("</think>\\boxed{\\text{(C)}}", 1.0),
        ("</think>Final Answer: C", 1.0),
        ("</think>I think it is C.", 0.0),  # no answer phrase: the pronoun I is never an option, nothing is guessed
        ("</think>The answer is (c)", 0.0),  # the letter must be a capital
        ("</think>", 0.0),
        ("</think>The answer is Clearly wrong", 0.0),  # C followed by letters is a word, not a letter
    ],
)
def test_mmlu_pro_reward_reads_the_letter_after_think(completion, score):
    from ops.tools.benchmarks.mmlu_pro import mmlu_pro_reward

    assert mmlu_pro_reward([completion], extra_data=[{"answer": "C", "n_options": 10}]) == [score]


def test_mmlu_pro_reward_rows_and_options():
    import json

    from ops.tools.benchmarks.mmlu_pro import mmlu_pro_reward

    # a letter past the row's options scores 0; JSON text rows; a row without a gold letter scores 0
    assert mmlu_pro_reward(["The answer is (E)"], extra_data=[{"answer": "E", "n_options": 4}]) == [0.0]
    assert mmlu_pro_reward(["The answer is (E)"], extra_data=[json.dumps({"answer": "E", "n_options": 5})]) == [1.0]
    assert mmlu_pro_reward(["The answer is (E)"], extra_data=[{"n_options": 5}]) == [0.0]
    assert mmlu_pro_reward(["The answer is (A)", "x"], extra_data=None) == [0.0, 0.0]
    chat = [[{"role": "assistant", "content": "The answer is (A)"}]]
    assert mmlu_pro_reward(chat, extra_data=[{"answer": "A"}]) == [1.0]  # one row for every completion, 10 options


def test_mmlu_pro_reward_source_runs_on_its_own():
    """The reward ships as source (the evaluator execs it): it must not need this module's names."""
    from ops.tools.benchmarks.mmlu_pro import mmlu_pro_reward_function

    reward = mmlu_pro_reward_function()
    namespace: dict = {}
    exec(reward.reward_func, namespace)  # noqa: S102 - the repo's own source
    assert namespace["mmlu_pro_reward"](["</think>The answer is (J)"], extra_data=[{"answer": "J"}]) == [1.0]


def test_mmlu_pro_items_from_rows_and_the_scorer():
    from ops.tools.benchmarks import mmlu_pro

    item = mmlu_pro.item_from_row(_mmlu_row())
    assert item.id == "70" and item.data == {"question": "Which is third?", "answer": "C", "n_options": 10, "category": "math"}
    assert "Question: Which is third?" in item.prompt and "J. option 9" in item.prompt and "The answer is (X)" in item.prompt
    assert mmlu_pro.item_from_row(_mmlu_row(answer="E", n=4)) is None  # gold letter outside the options
    assert mmlu_pro.item_from_row(_mmlu_row(question="")) is None
    assert mmlu_pro.item_from_row(_mmlu_row(n=1)) is None
    assert mmlu_pro.score_completions(["The answer is (C)", "The answer is (D)"], "C") == 0.5
    assert mmlu_pro.score_completions([], "C") == 0.0


def test_mmlu_pro_loads_a_local_parquet_fixture(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from ops.tools.benchmarks import mmlu_pro

    rows = [_mmlu_row(qid=i, answer="ABCD"[i % 4], n=4 + i % 7) for i in range(12)] + [_mmlu_row(qid=99, answer="Z")]
    path = tmp_path / "mmlu_pro.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    items = mmlu_pro.load_items_from_parquet(str(path), batch_size=5)
    assert [item.id for item in items] == [str(i) for i in range(12)]  # the malformed row is dropped
    assert items[5].data["n_options"] == 4 + 5 % 7


async def test_mmlu_pro_runner_scores_greedy_completions():
    from ops.tools.benchmarks import mmlu_pro

    class Client:
        async def complete(self, model_repo, prompt, *, n, temperature, max_tokens):
            return ["<think>hmm</think>The answer is (C)." if model_repo == "good" else "The answer is (A)."]

    items = [mmlu_pro.item_from_row(_mmlu_row(qid=i)) for i in range(3)]
    config = BenchmarkConfig(client=Client())
    assert await mmlu_pro.run("good", items, config) == [1.0, 1.0, 1.0]
    assert await mmlu_pro.run("bad", items, config) == [0.0, 0.0, 0.0]
