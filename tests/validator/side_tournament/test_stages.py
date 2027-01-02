import json

import pytest
from datasets import Dataset
from datasets import concatenate_datasets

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
        assert [item.keep_after for item in stages.CASCADE] == [9, 3, None]
        assert (stages.R2_FIELD, stages.FINAL_FIELD) == (9, 3)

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
            assert list(item.split_sizes)[0] == item.split and stages.SPARE_SPLIT not in item.split_sizes  # no reserve
            assert set(item.split_sizes) - {item.split} <= set(stages.GATE_SPLITS)
            assert item.split_sizes[item.split] == (stages.R1_IF_QUESTIONS if item.round_number == 1 else 500)
            assert set(item.split_sizes) <= set(stages.POOL_SPLITS)

    def test_gate_splits_per_stage(self):
        # WanderingWeights, 2027-01-01: the IF pool holds R2's and the final's held-out gates, the maths pool the final's
        gates = {item.stage: {k: v for k, v in item.split_sizes.items() if k in stages.GATE_SPLITS} for item in stages.CASCADE}
        assert gates == {
            stages.Stage.IF: {"gate_r2": 200, "gate_final": 200},  # section 12: 200 standard IF questions each
            stages.Stage.MATHS: {"gate_final": 500},
            stages.Stage.CODE: {},
        }
        assert stages.IF_GATE_R2_QUESTIONS == stages.IF_FINAL_GATE_QUESTIONS == 200
        assert stages.FINAL_GATE_QUESTIONS == 500  # WanderingWeights, 2027-01-02

    def test_maths_and_code_carry_rules_on_a_fifth_of_each_split(self):
        assert {item.stage: item.ruled_share for item in stages.CASCADE} == {
            stages.Stage.IF: 0.0,
            stages.Stage.MATHS: 0.2,
            stages.Stage.CODE: 0.2,
        }
        assert stages.gate_split_name(2) == "gate_r2" and stages.gate_split_name(SIDE_FINAL_ROUND_NUMBER) == "gate_final"
        with pytest.raises(stages.UnknownStageError):
            stages.gate_split_name(1)  # R1 is ungated

    def test_each_round_has_its_score_terms_and_no_regression_gate(self):
        # WanderingWeights, 2027-01-02: R1 MMLU-Pro; R2 held-out IF; the final held-out IF and held-out maths (never the
        # public maths benchmark, a crown benchmark only)
        terms = {item.round_number: [t.benchmark for t in item.score_terms] for item in stages.CASCADE}
        assert terms == {1: ["mcq_term"], 2: ["heldout:if"], SIDE_FINAL_ROUND_NUMBER: ["heldout:if", "heldout:maths"]}
        assert not hasattr(stages.STAGES[stages.Stage.IF], "gate_benchmarks")
        assert "maths" in stages.STAGES[stages.Stage.CODE].boss_benchmarks  # the public maths stays a crown benchmark
        # a held-out term reads a split of an earlier stage's pool, drawn for that round
        assert stages.HELDOUT_GATE_INDEX == {"if": 5, "maths": 6}

    def test_held_out_gate_keys_name_their_stage(self):
        for name, index in stages.HELDOUT_GATE_INDEX.items():
            for n in (2, SIDE_FINAL_ROUND_NUMBER):
                assert stages.stage_of_eval_key(stages.gate_eval_key(n, index)) == stages.as_stage(name)
        for index in range(5):  # the public benchmarks' gate sets hold no stage's questions
            assert stages.stage_of_eval_key(stages.gate_eval_key(2, index)) is None
        assert stages.stage_of_eval_key(1) == stages.Stage.IF and stages.stage_of_eval_key(2) == stages.Stage.MATHS
        assert stages.stage_of_eval_key(201) is None  # no key between the rounds and the gate sets holds questions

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
        assert stages.stage_split_sizes("code") == {"final": 500}
        monkeypatch.setenv("SIDE_POOL_SPLITS_CODE", "spare=20, final=300")  # an override may add a reserve
        assert stages.stage_split_sizes("code") == {"final": 300, "spare": 20}
        monkeypatch.setenv("SIDE_POOL_SPLITS_CODE", "final=300")
        assert stages.stage_split_sizes("code") == {"final": 300}
        for bad in ("r1=300,spare=5", "final=0", "final=3,final=4", "final", "bogus=1", "final=-1"):
            monkeypatch.setenv("SIDE_POOL_SPLITS_CODE", bad)
            with pytest.raises(ValueError):
                stages.stage_split_sizes("code")
        assert stages.stage_split_sizes("if") == {"r1": 300, "gate_r2": 200, "gate_final": 200}
        monkeypatch.setenv("SIDE_POOL_SPLITS_IF", "r1=400,gate_final=50")  # a gate split left out keeps its default
        assert stages.stage_split_sizes("if") == {"r1": 400, "gate_r2": 200, "gate_final": 50}
        monkeypatch.setenv("SIDE_POOL_SPLITS_MATHS", "r2=500,spare=10,gate_final=20")
        assert stages.stage_split_sizes("maths") == {"r2": 500, "spare": 10, "gate_final": 20}
        for stage, bad in (("maths", "r2=5,gate_r2=3"), ("code", "final=5,gate_final=3")):  # not a split of that pool
            monkeypatch.setenv(f"SIDE_POOL_SPLITS_{stage.upper()}", bad)
            with pytest.raises(ValueError):
                stages.stage_split_sizes(stage)

    def test_gate_keys_collide_with_no_other_eval_key(self):
        others = {SCAN_ROUND_NUMBER, 1, 2, 3, SIDE_FINAL_ROUND_NUMBER}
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


def _file(*parts):
    """A stage's one questions file: the parts' rows in order."""
    return concatenate_datasets(list(parts))


def _rows(stage, build_id=None, **splits):
    return [
        {"question_id": f"q{i}", "split": split, "build_id": build_id, "stage": stage, "seed": f"{stage}-seed"}
        for split, ids in splits.items()
        for i in ids
    ]


class TestStageRoundSplit:
    """A cascade round reads only its own stage's pool, under its stage's question id key."""

    def test_each_round_reads_only_its_stage_pool(self):
        # The same ids in three stages' pools: each round sees only its own stage's rows.
        pool = _rows("if", r1=[1, 2], spare=[3]) + _rows("maths", build_id=7, r2=[4], spare=[5]) + _rows("code", final=[6])
        assert [pool_stage(n, pool) for n in (1, 2, 4)] == ["if", "maths", "code"]

        train, test = side_round_split(_file(_ds([99], "id", "test"), _ds(range(10), "id", "train")), 1, pool, None)
        assert sorted(round_test_set.test_question_ids(test, "id")) == ["q1", "q2"]
        # IF pool ids (q1-q3) leave the train file; the maths and code pool ids stay (another stage's question set).
        assert {json.loads(e)["id"] for e in train["extra"]} == {f"q{i}" for i in range(10)} - {"q1", "q2", "q3"} | {"q99"}

        train, test = side_round_split(_file(_ds([4], "task_id", "test"), _ds(range(10), "task_id", "train")), 2, pool, 7)
        assert test["prompt"] == ["test 4"]
        assert {json.loads(e)["task_id"] for e in train["extra"]} == {f"q{i}" for i in range(10)} - {"q4", "q5"}

        _, test = side_round_split(_file(_ds([99], "task_id", "test"), _ds(range(10), "task_id", "train")), 4, pool, None)
        assert round_test_set.test_question_ids(test, "task_id") == ["q6"]

    def test_the_maths_build_check_ignores_other_stages(self):
        pool = _rows("if", r1=[1]) + _rows("maths", build_id=7, r2=[4])
        side_round_split(_file(_ds([99], "task_id", "test"), _ds(range(5), "task_id", "train")), 2, pool, 7)
        with pytest.raises(SideRoundTestSetError, match="build"):
            side_round_split(_file(_ds([99], "task_id", "test"), _ds(range(5), "task_id", "train")), 2, pool, 8)

    def test_the_if_key_is_configurable(self, monkeypatch):
        monkeypatch.setenv("SIDE_QUESTION_ID_KEY_IF", "prompt_id")
        pool = _rows("if", r1=[1])
        _, test = side_round_split(_file(_ds([99], "prompt_id", "test"), _ds(range(3), "prompt_id", "train")), 1, pool, None)
        assert test["prompt"] == ["train 1"]
        with pytest.raises(SideRoundTestSetError, match="not in the questions file"):
            side_round_split(_file(_ds([99], "id", "test"), _ds(range(3), "id", "train")), 1, pool, None)

    def test_a_drawn_questions_twins_under_other_ids_leave_the_train_file(self):
        """The same prompt (case and whitespace aside) under another id leaves with the drawn id."""
        pool = _rows("maths", r2=[1])
        twins = Dataset.from_dict(
            {
                "prompt": ["  TRAIN   1 ", "train 1", "train 2", "train 2"],
                "extra": [json.dumps({"task_id": f"q{i}"}) for i in (7, 8, 5, 6)],
            }
        )
        train, _ = side_round_split(_file(_ds(range(4), "task_id", "train"), twins), 2, pool, None)
        assert {json.loads(e)["task_id"] for e in train["extra"]} == {"q0", "q2", "q3", "q5", "q6"}  # q7, q8: twins of q1
        assert round_test_set.prompt_twins([("A  b", "x"), ("a b", "y"), ("a b", "z"), ("c", "w")], {"x"}) == {"y", "z"}

    def test_a_round_no_stage_holds_is_refused(self):
        pool = _rows("if", r1=[1])
        with pytest.raises(SideRoundTestSetError, match="no r2 questions"):
            side_round_split(_file(_ds([99], "id", "test"), _ds([1], "id", "train")), 2, pool, None)
        with pytest.raises(SideRoundTestSetError, match="not exactly one"):
            pool_stage(1, pool + _rows("code", r1=[2]))


class TestHeldOutGateSplits:
    """The held-out gate splits (WanderingWeights, 2027-01-01) are pool questions like any other: drawn disjoint from the
    round's split and the spare, out of every train file and answers file, and never a round's test or spare question."""

    def test_drawn_disjoint_from_the_round_split_and_spare(self, monkeypatch):
        from validator.side_tournament import pool as pool_mod

        for stage in stages.Stage:
            monkeypatch.delenv(f"SIDE_POOL_SPLITS_{stage.value.upper()}", raising=False)
        cands = [
            pool_mod.Candidate(id=f"q{i}", prompt=f"p{i}", answer="", checkable=True if i % 2 else None) for i in range(3000)
        ]
        for stage in ("if", "maths"):
            splits = pool_mod.draw_stage_pool(cands, pool_mod.derive_seed("s", "t", stage), stage)
            gate_names = [name for name in splits if name in stages.GATE_SPLITS]
            assert gate_names and all(len(splits[name]) == stages.spec(stage).split_sizes[name] for name in gate_names)
            ids = [qid for ids in splits.values() for qid in ids]
            assert len(ids) == len(set(ids))  # every split disjoint from every other

    def test_excluded_from_training_and_answers_and_never_tested_or_topped_up(self):
        from validator.side_tournament import clean

        pool = _rows("if", r1=[1, 2], spare=[3], gate_r2=[4, 5], gate_final=[6]) + _rows(
            "maths", build_id=7, r2=[10], spare=[11], gate_final=[12]
        )
        train, test = side_round_split(_file(_ds([99], "id", "test"), _ds(range(15), "id", "train")), 1, pool, None)
        assert sorted(round_test_set.test_question_ids(test, "id")) == ["q1", "q2"]  # the gate splits are not R1's test
        train_ids = {json.loads(e)["id"] for e in train["extra"]}
        assert not train_ids & {"q4", "q5", "q6"} and {"q10", "q12"} <= train_ids  # another stage's pool stays
        train, test = side_round_split(_file(_ds([99], "task_id", "test"), _ds(range(15), "task_id", "train")), 2, pool, 7)
        assert round_test_set.test_question_ids(test, "task_id") == ["q10"]
        assert "q12" not in {json.loads(e)["task_id"] for e in train["extra"]}
        if_rows = [row for row in pool if row["stage"] == "if"]
        pool_ids = {row["question_id"] for row in if_rows}
        answers = [{"id": f"q{i}", "completion": "x"} for i in range(8)]
        cleaned, report = clean.clean_answers(answers, {f"q{i}" for i in range(8)}, pool_ids)
        assert [row["id"] for row in cleaned] == ["q0", "q7"] and report.dropped_pool == 6


def test_only_the_code_stage_pins_a_pool_audit(monkeypatch):
    for name in ("CODE", "IF", "MATHS"):
        monkeypatch.delenv(f"SIDE_DATASET_POOL_AUDIT_FILE_{name}", raising=False)
        monkeypatch.delenv(f"SIDE_DATASET_POOL_AUDIT_SHA256_{name}", raising=False)
        monkeypatch.delenv(f"SIDE_DATASET_PREFIX_{name}", raising=False)
        monkeypatch.delenv(f"SIDE_DATASET_VERSION_{name}", raising=False)
    for name in ("IF", "MATHS"):  # their 2027-01-02 pool.jsonl sets are not pinned yet
        monkeypatch.setenv(f"SIDE_DATASET_MANIFEST_SHA256_{name}", "c" * 64)
    code = stages.stage_dataset("code")
    assert code.pool_audit_key == "side/datasets/code/2027-01-01/cheatable.json"
    assert code.pool_audit_sha256 == "ace3ddff0116422b73dff7b36570c0b73372e51af14bfe6a4a89e696e6f61d42"
    for stage in ("if", "maths"):
        assert stages.stage_dataset(stage).pool_audit_key is None and stages.stage_dataset(stage).pool_audit_sha256 is None
    monkeypatch.setenv("SIDE_DATASET_POOL_AUDIT_FILE_CODE", "cheatable-v2.json")
    monkeypatch.setenv("SIDE_DATASET_POOL_AUDIT_SHA256_CODE", "AB" * 32)
    code = stages.stage_dataset("code")
    assert code.pool_audit_key == "side/datasets/code/2027-01-01/cheatable-v2.json" and code.pool_audit_sha256 == "ab" * 32
    monkeypatch.setenv("SIDE_DATASET_POOL_AUDIT_FILE_IF", "cheatable.json")  # a file without its sha256
    with pytest.raises(stages.StageDatasetNotConfigured):
        stages.stage_dataset("if")


def test_every_stage_has_one_questions_file_and_if_and_maths_are_pinned_to_their_pool_file(monkeypatch):
    """WanderingWeights, 2027-01-02: one pool file per stage, no train/test split."""
    for name in ("CODE", "IF", "MATHS"):
        for env in ("VERSION", "MANIFEST_SHA256", "PREFIX"):
            monkeypatch.delenv(f"SIDE_DATASET_{env}_{name}", raising=False)
    assert {item.stage.value: item.dataset_questions_file for item in stages.CASCADE} == {
        "if": "pool.jsonl",
        "maths": "pool.jsonl",
        "code": "questions.jsonl",
    }
    assert stages.stage_dataset("code").questions_file == "questions.jsonl"
    pinned = {
        "if": "2cdd1eecd1c7dc1659357f2704994876a7a91b269bc475b79b1d6d03643ec30a",
        "maths": "cbd58f58c15637dd034c00bd656c6725cd2da70ca18bd2cea20b1dec5776ba83",
    }
    for stage, sha in pinned.items():
        assert stages.spec(stage).dataset_version == "2027-01-02"
        dataset = stages.stage_dataset(stage)
        assert dataset.prefix == f"side/datasets/{stage}/2027-01-02/" and dataset.questions_file == "pool.jsonl"
        assert dataset.manifest_sha256 == sha
        monkeypatch.setenv(f"SIDE_DATASET_MANIFEST_SHA256_{stage.upper()}", "D" * 64)
        assert stages.stage_dataset(stage).manifest_sha256 == "d" * 64
