import json

import pytest
from datasets import Dataset

from validator.side_tournament import extensions
from validator.side_tournament import round_test_set
from validator.side_tournament import stages
from validator.side_tournament.embed_job import SCAN_ROUND_NUMBER
from validator.side_tournament.evals import SIDE_FINAL_ROUND_NUMBER
from validator.side_tournament.round_test_set import SideRoundTestSetError
from validator.side_tournament.round_test_set import pool_stage
from validator.side_tournament.round_test_set import side_round_split


@pytest.fixture(autouse=True)
def _no_overrides(monkeypatch):
    for stage in stages.Stage:
        monkeypatch.delenv(f"SIDE_POOL_SPLITS_{stage.value.upper()}", raising=False)
        monkeypatch.delenv(f"SIDE_QUESTION_ID_KEY_{stage.value.upper()}", raising=False)


class TestRegistry:
    def test_the_cascade_is_if_then_maths_then_the_code_final(self):
        assert [(item.round_number, item.stage.value) for item in stages.CASCADE] == [(1, "if"), (2, "maths"), (4, "code")]
        assert stages.CASCADE_ROUND_NUMBERS == (1, 2, SIDE_FINAL_ROUND_NUMBER)
        assert [item.is_final for item in stages.CASCADE] == [False, False, True]
        assert [item.keep_after for item in stages.CASCADE] == [4, 1, None]

    def test_round_to_stage_and_back(self):
        assert [stages.stage_of_round(n) for n in (1, 2, 4)] == [stages.Stage.IF, stages.Stage.MATHS, stages.Stage.CODE]
        with pytest.raises(stages.UnknownStageError):
            stages.stage_of_round(3)  # there is no round 3
        assert stages.next_stage("if") == stages.Stage.MATHS
        assert stages.next_stage(stages.Stage.MATHS) == stages.Stage.CODE
        assert stages.next_stage("code") is None

    def test_each_stage_tests_on_its_rounds_split(self):
        for item in stages.CASCADE:
            assert item.split == stages.round_split_name(item.round_number)
            assert list(item.split_sizes)[0] == item.split
            assert set(item.split_sizes) == {item.split, stages.SPARE_SPLIT}
            assert item.split_sizes[item.split] == 500
            assert set(item.split_sizes) <= set(stages.POOL_SPLITS)

    def test_stage_names(self):
        assert stages.STAGE_NAMES == ("if", "maths", "code")
        assert stages.as_stage(" MATHS ") == stages.Stage.MATHS
        with pytest.raises(stages.UnknownStageError):
            stages.as_stage("r3")
        assert stages.DEFAULT_STAGE == stages.Stage.MATHS

    def test_question_id_keys_per_stage_and_override(self, monkeypatch):
        assert stages.question_id_key(None) == stages.question_id_key("maths") == "task_id"
        assert stages.question_id_key("code") == "task_id"
        assert stages.question_id_key("if") == "id"
        monkeypatch.setenv("SIDE_QUESTION_ID_KEY_IF", "prompt_id")
        assert stages.question_id_key("if") == "prompt_id"
        assert stages.question_id_key("code") == "task_id"

    def test_split_sizes_override(self, monkeypatch):
        assert stages.stage_split_sizes("code") == {"final": 500, "spare": 500}
        monkeypatch.setenv("SIDE_POOL_SPLITS_CODE", "spare=20, final=300")
        assert stages.stage_split_sizes("code") == {"final": 300, "spare": 20}
        monkeypatch.setenv("SIDE_POOL_SPLITS_CODE", "final=300")
        assert stages.stage_split_sizes("code") == {"final": 300, "spare": 0}
        for bad in ("r1=300,spare=5", "final=0", "final=3,final=4", "final", "bogus=1", "final=-1"):
            monkeypatch.setenv("SIDE_POOL_SPLITS_CODE", bad)
            with pytest.raises(ValueError):
                stages.stage_split_sizes("code")
        assert stages.stage_split_sizes("if") == {"r1": 500, "spare": 1500}

    def test_gate_keys_collide_with_no_other_eval_key(self):
        others = {SCAN_ROUND_NUMBER, 1, 2, 3, SIDE_FINAL_ROUND_NUMBER}
        others |= {extensions.extension_key(n, e) for n in extensions.CUT_ROUND_NUMBERS for e in (1, extensions.MAX_EXTENSIONS)}
        others |= set(range(100, 500))  # every extension key round * 100 + 1..99 could take, final included
        gate_keys = {stages.gate_eval_key(n, i) for n in stages.CASCADE_ROUND_NUMBERS for i in range(stages.MAX_GATE_BENCHMARKS)}
        assert len(gate_keys) == len(stages.CASCADE_ROUND_NUMBERS) * stages.MAX_GATE_BENCHMARKS
        assert not gate_keys & others
        with pytest.raises(stages.UnknownStageError):
            stages.gate_eval_key(3, 0)
        with pytest.raises(ValueError):
            stages.gate_eval_key(1, stages.MAX_GATE_BENCHMARKS)

    def test_built_reward_function_factories_resolve(self):
        assert callable(stages.reward_function_factory("maths"))
        assert callable(stages.reward_function_factory("code"))
        assert callable(stages.reward_function_factory("if"))

    def test_stage_holding_split(self):
        rows = [{"split": "r1", "stage": "if"}, {"split": "spare", "stage": "if"}, {"split": "r2", "stage": "maths"}]
        assert stages.stage_holding_split(rows, "r1") == "if"
        assert stages.stage_holding_split([{"split": "r1"}], "r1") == "maths"  # legacy rows have no stage
        with pytest.raises(ValueError):
            stages.stage_holding_split(rows, "final")
        with pytest.raises(ValueError):
            stages.stage_holding_split([*rows, {"split": "r1", "stage": "code"}], "r1")


def _ds(ids, key, tag):
    return Dataset.from_dict({"prompt": [f"{tag} {i}" for i in ids], "extra": [json.dumps({key: f"q{i}"}) for i in ids]})


def _rows(stage, build_id=None, **splits):
    return [
        {"question_id": f"q{i}", "split": split, "build_id": build_id, "stage": stage}
        for split, ids in splits.items()
        for i in ids
    ]


class TestStageRoundSplit:
    """A cascade round reads only its own stage's pool, under its stage's question id key."""

    def test_each_round_reads_only_its_stage_pool(self):
        # The same ids in three stages' pools: each round sees only its own stage's rows.
        pool = _rows("if", r1=[1, 2], spare=[3]) + _rows("maths", build_id=7, r2=[4], spare=[5]) + _rows("code", final=[6])
        assert [pool_stage(n, pool) for n in (1, 2, 4)] == ["if", "maths", "code"]

        train, test = side_round_split(_ds(range(10), "id", "train"), _ds([99], "id", "test"), 1, pool, None)
        assert sorted(round_test_set.test_question_ids(test, "id")) == ["q1", "q2"]
        # IF pool ids (q1-q3) leave the train file; the maths and code pool ids stay (another stage's question set).
        assert {json.loads(e)["id"] for e in train["extra"]} == {f"q{i}" for i in range(10)} - {"q1", "q2", "q3"}

        train, test = side_round_split(_ds(range(10), "task_id", "train"), _ds([4], "task_id", "test"), 2, pool, 7)
        assert test["prompt"] == ["test 4"]
        assert {json.loads(e)["task_id"] for e in train["extra"]} == {f"q{i}" for i in range(10)} - {"q4", "q5"}

        _, test = side_round_split(_ds(range(10), "task_id", "train"), _ds([99], "task_id", "test"), 4, pool, None)
        assert round_test_set.test_question_ids(test, "task_id") == ["q6"]

    def test_the_maths_build_check_ignores_other_stages(self):
        pool = _rows("if", r1=[1]) + _rows("maths", build_id=7, r2=[4])
        side_round_split(_ds(range(5), "task_id", "train"), _ds([99], "task_id", "test"), 2, pool, 7)
        with pytest.raises(SideRoundTestSetError, match="build"):
            side_round_split(_ds(range(5), "task_id", "train"), _ds([99], "task_id", "test"), 2, pool, 8)

    def test_the_if_key_is_configurable(self, monkeypatch):
        monkeypatch.setenv("SIDE_QUESTION_ID_KEY_IF", "prompt_id")
        pool = _rows("if", r1=[1])
        _, test = side_round_split(_ds(range(3), "prompt_id", "train"), _ds([99], "prompt_id", "test"), 1, pool, None)
        assert test["prompt"] == ["train 1"]
        with pytest.raises(SideRoundTestSetError, match="neither build file"):
            side_round_split(_ds(range(3), "id", "train"), _ds([99], "id", "test"), 1, pool, None)

    def test_a_round_no_stage_holds_is_refused(self):
        pool = _rows("if", r1=[1])
        with pytest.raises(SideRoundTestSetError, match="no r2 questions"):
            side_round_split(_ds([1], "id", "train"), _ds([99], "id", "test"), 2, pool, None)
        with pytest.raises(SideRoundTestSetError, match="not exactly one"):
            pool_stage(1, pool + _rows("code", r1=[2]))
