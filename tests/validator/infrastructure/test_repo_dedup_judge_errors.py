from validator.infrastructure.repo_dedup import MAX_JUDGE_ERRORS_KEPT
from validator.infrastructure.repo_dedup import _keep_judge_error


_ERR = (
    'model claude-opus-5-5; API Error: 400 {"message":"The upstream provider rejected the request as invalid",'
    '"request_id":"%s"}'
)


def test_same_failure_on_many_pairs_is_kept_once():
    kept: list[str] = []
    for i in range(36):
        _keep_judge_error(kept, f"dedup 5A{i:06d} vs 5B{i:06d}: " + _ERR % f"01REQ{i:04d}")
    assert len(kept) == 1


def test_distinct_failures_are_kept_up_to_the_cap():
    kept: list[str] = []
    for i in range(10):
        _keep_judge_error(kept, f"dedup 5A vs 5B: model m; API Error: something {i}")
    assert len(kept) == MAX_JUDGE_ERRORS_KEPT


def test_unparseable_verdict_on_many_pairs_is_kept_once():
    kept: list[str] = []
    for i in range(5):
        a, b = "5" + "ABCDE"[i] * 47, "5" + "FGHJK"[i] * 47
        _keep_judge_error(kept, f"Claude returned no parseable verdict for {a} vs {b}")
    assert len(kept) == 1
