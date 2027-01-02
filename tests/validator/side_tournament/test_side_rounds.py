"""Cascade tournament rounds (validator/side_tournament/rounds.py) and the per-miner answers file.

- A task row without an answers url builds the same training request as before; with one, the request carries it freshly
  presigned.
- Cascade relay: round 1 (IF) trains everyone from the task's model; every later round starts every player, the boss
  included, from the same start model (the previous round's winner), which must be full weights. Each stage's task comes
  from the stage task factory (stage_task.create_side_stage_task) on the pool's stage question set, maths included.
- Round tasks skip model prep, test on the round's pool split, drop every pool question from the train file, and are
  held in prep until their round registers them.
- Their evaluation refuses adapters (the evaluator then never merges into the task's original model).
"""

import json
import uuid
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import requests
from datasets import Dataset

import validator.tasks.datasets.constants as data_cst
from core.constants.credentials import RAYONLABS_HF_USERNAME
from core.constants.environments import TrainingStartPoint
from core.models.dataset_models import FileFormat
from core.models.payload_models import TrainRequestText
from core.models.reward_models import RewardFunction
from core.models.task_models import TaskStatus
from core.models.task_models import TaskType
from core.models.tournament_models import TournamentType
from validator.lifecycle.tasks import task_needs_model_prep
from validator.scoring import tasks as scoring_tasks
from validator.side_tournament import rounds
from validator.side_tournament.evals import question_set_sha256
from validator.side_tournament.round_test_set import SideRoundTestSetError
from validator.side_tournament.round_test_set import side_round_split
from validator.tasks.datasets import preparation
from validator.tasks.datasets.fetch import DataFetchError
from validator.tasks.models import GrpoRawTask
from validator.tournament import orchestrator
from validator.tournament.models import TournamentTask
from validator.tournament.models import generate_round_id


TOURNAMENT_ID = "tourn_side_20261224"
HOTKEY_A = "5Aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
HOTKEY_B = "5Bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
BUILD_ID = 17
STORED_ANSWERS = "s3://side/tourn_side/5Aaaa/answers.json"
FRESH_ANSWERS = "https://minio.example/side/answers.json?X-Amz-Signature=fresh"


def _extra(i: int) -> str:
    return json.dumps({"answer": str(i), "task_id": f"q{i}"})


def _train(ids) -> Dataset:
    return Dataset.from_list([{"prompt": f"train {i}", "extra": _extra(i), "rollouts": [], "sft": []} for i in ids])


def _test(ids) -> Dataset:
    return Dataset.from_list([{"prompt": f"test {i}", "extra": _extra(i)} for i in ids])


def _questions(test_ids=(), train_ids=()) -> Dataset:
    """A stage's one questions file: the former test rows (no rollouts or SFT traces) first, then the train rows."""
    rows = [{"prompt": f"test {i}", "extra": _extra(i), "rollouts": None, "sft": None} for i in test_ids]
    rows += [{"prompt": f"train {i}", "extra": _extra(i), "rollouts": [], "sft": []} for i in train_ids]
    return Dataset.from_list(rows)


def _pool(r1=(), r2=(), final=(), build_id=BUILD_ID) -> list[dict]:
    rows = [("r1", i) for i in r1] + [("r2", i) for i in r2] + [("final", i) for i in final]
    return [{"question_id": f"q{i}", "split": split, "build_id": build_id} for split, i in rows]


def _grpo_task(**overrides) -> GrpoRawTask:
    fields = dict(
        task_id=uuid.uuid4(),
        model_id="gradients-io-tournaments/affine-challenge-starting-point",
        ds="affine-grpo:r000200:b95:build17",
        field_prompt="prompt",
        extra_column="extra",
        field_rollouts="rollouts",
        field_sft="sft",
        system_prompt="Solve the math problem.",
        reward_functions=[
            RewardFunction(reward_func="def f(completions, extra_data=None, **kwargs):\n    return [0.0]", reward_weight=1.0)
        ],
        status=TaskStatus.LOOKING_FOR_NODES,
        is_organic=False,
        account_id=uuid.uuid4(),
        hours_to_complete=2.0,
        created_at=datetime(2026, 12, 24),
        file_format=FileFormat.S3,
        training_data="https://content-s3/affine-grpo/train.json",
        test_data="https://content-s3/affine-grpo/test.json",
        training_start_point=TrainingStartPoint.OWN_PREVIOUS_ROUND,
    )
    fields.update(overrides)
    return GrpoRawTask(**fields)


class TestTrainingRequestAnswersUrl:
    @pytest.fixture
    def lookups(self, monkeypatch):
        state = SimpleNamespace(answers_url=None, presigned=FRESH_ANSWERS, presign=AsyncMock())
        state.presign.side_effect = lambda url: state.presigned
        state.lookup = AsyncMock(side_effect=lambda *a: state.answers_url)
        monkeypatch.setattr(orchestrator.task_sql, "get_expected_repo_name", AsyncMock(return_value="expected-repo"))
        monkeypatch.setattr(orchestrator.task_sql, "get_starting_model_repo", AsyncMock(return_value=None))
        monkeypatch.setattr(orchestrator.task_sql, "get_miner_baseline_stats", AsyncMock(return_value=None))
        monkeypatch.setattr(orchestrator.task_sql, "get_answers_url", state.lookup)
        monkeypatch.setattr(orchestrator.async_minio_client, "get_new_presigned_url", state.presign)
        state.round_number = 1
        state.round_lookup = AsyncMock(side_effect=lambda *a: state.round_number)
        monkeypatch.setattr(orchestrator.side_sql, "get_side_round_number_for_task", state.round_lookup)
        return state

    @staticmethod
    async def _request(task: GrpoRawTask):
        return await orchestrator._create_training_request(
            task,
            hotkey=HOTKEY_A,
            available_gpu_ids=[0, 1],
            training_repo="https://github.com/miner/repo",
            training_commit_hash="abc123",
            github_token=None,
            requested_datasets=None,
            config=SimpleNamespace(psql_db=None),
            prebuilt_image="registry.example:5000/god/trainers@sha256:abc",
        )

    async def test_any_other_task_is_not_looked_up_and_its_payload_is_unchanged(self, lookups):
        lookups.answers_url = STORED_ANSWERS  # never read
        request = await self._request(_grpo_task(training_start_point=TrainingStartPoint.DEFAULT))

        assert isinstance(request.training_data, TrainRequestText)
        assert request.training_data.answers_url is None
        assert "answers_url" not in request.model_dump()["training_data"]
        assert "side_stage" not in request.model_dump()["training_data"]
        assert "side_stage" not in request.model_dump_json()
        lookups.lookup.assert_not_awaited()
        lookups.presign.assert_not_awaited()
        lookups.round_lookup.assert_not_awaited()

    @pytest.mark.parametrize("round_number, stage", [(1, "if"), (2, "maths"), (4, "code")])
    async def test_a_round_task_names_its_cascade_stage(self, lookups, round_number, stage):
        lookups.round_number = round_number
        request = await self._request(_grpo_task())

        assert request.training_data.side_stage == stage
        assert request.model_dump()["training_data"]["side_stage"] == stage

    @pytest.mark.parametrize("round_number", [None, 3])
    async def test_a_round_task_on_no_cascade_round_sends_no_stage(self, lookups, round_number):
        lookups.round_number = round_number
        request = await self._request(_grpo_task())

        assert "side_stage" not in request.model_dump()["training_data"]

    async def test_a_round_task_row_without_an_answers_url_sends_none(self, lookups):
        request = await self._request(_grpo_task())

        assert "answers_url" not in request.model_dump()["training_data"]
        lookups.lookup.assert_awaited_once()
        lookups.presign.assert_not_awaited()

    async def test_the_stored_answers_url_is_sent_freshly_presigned_and_never_logged(self, lookups):
        lookups.answers_url = STORED_ANSWERS

        request = await self._request(_grpo_task())

        assert request.training_data.answers_url == FRESH_ANSWERS
        lookups.presign.assert_awaited_once_with(STORED_ANSWERS)
        assert FRESH_ANSWERS not in orchestrator.loggable_training_request(request)

    async def test_an_answers_file_that_cannot_be_presigned_is_not_trained_without(self, lookups):
        lookups.answers_url, lookups.presigned = STORED_ANSWERS, None

        with pytest.raises(ValueError, match="could not be presigned"):
            await self._request(_grpo_task())


class TestRoundSplit:
    def test_the_test_set_is_exactly_the_round_split_and_every_other_question_is_trainable(self):
        pool = _pool(r1=[11, 12, 3], r2=[13], final=[4])
        train, test = side_round_split(_questions(range(10, 20), range(0, 10)), 1, pool, BUILD_ID)

        assert sorted(json.loads(extra)["task_id"] for extra in test["extra"]) == ["q11", "q12", "q3"]
        assert test.column_names == ["prompt", "extra"]  # the rollouts and SFT traces are training-only
        assert "train 3" in test["prompt"]
        train_ids = {json.loads(extra)["task_id"] for extra in train["extra"]}
        # the former test-file questions not drawn are trainable too
        assert train_ids == {f"q{i}" for i in range(20)} - {"q11", "q12", "q3", "q13", "q4"}
        assert "rollouts" in train.column_names

    def test_a_question_twice_in_the_file_is_taken_once_its_first_row(self):
        _, test = side_round_split(_questions([1, 2], [1, 2]), 1, _pool(r1=[1]), BUILD_ID)

        assert test["prompt"] == ["test 1"]

    def test_a_missing_question_or_another_build_is_refused(self):
        with pytest.raises(SideRoundTestSetError, match="not in the questions file"):
            side_round_split(_questions([2], [1]), 1, _pool(r1=[1, 9]), BUILD_ID)
        with pytest.raises(SideRoundTestSetError, match="build"):
            side_round_split(_questions([2], [1]), 1, _pool(r1=[1], build_id=3), BUILD_ID)
        with pytest.raises(SideRoundTestSetError, match="no r2 questions"):
            side_round_split(_questions([2], [1]), 2, _pool(r1=[1]), BUILD_ID)


class TestPrep:
    @pytest.fixture
    def seams(self, monkeypatch):
        pool = [dict(row, build_id=None, source_ref="side-maths:v1") for row in _pool(r1=[5, 6, 150], final=[7])]
        state = SimpleNamespace(uploads={}, registered=(1, pool), eval_sets=[])
        # the maths stage's frozen file set (a copy of an Affine build), never the live build
        files = SimpleNamespace(source_ref="side-maths:v1", url="https://s3/pool?sig=x")

        async def stage_files(stage):
            return files

        async def load_stage_dataset(stage_files):
            return _questions(range(100, 200), range(0, 100))

        async def download(name, file_format, max_file_size_bytes=None, expected_sha256=None):
            return _train(range(0, 100)) if "train" in name else _test(range(100, 200))

        async def upload(path, bucket, object_name):
            with open(path) as f:
                state.uploads[object_name.split("_", 1)[1]] = json.load(f)
            return f"https://minio/{object_name}?sig=secret"

        async def registered(task_id, psql_db):
            return state.registered

        monkeypatch.setattr(preparation, "download_and_load_dataset", download)
        monkeypatch.setattr(preparation, "stage_files", stage_files)
        monkeypatch.setattr(preparation, "load_stage_dataset", load_stage_dataset)
        monkeypatch.setattr(preparation, "fresh_affine_grpo_task_data", AsyncMock(side_effect=AssertionError("no live build")))
        monkeypatch.setattr(preparation, "upload_file_to_minio", upload)
        monkeypatch.setattr(preparation, "reject_near_duplicate_dataset", AsyncMock())

        async def record_eval_set(task_id, question_ids, set_hash, psql_db):
            state.eval_sets.append((task_id, question_ids, set_hash))
            return True

        monkeypatch.setattr(preparation, "get_side_round_pool_for_task", registered)
        monkeypatch.setattr(preparation, "record_side_round_eval_set", record_eval_set)
        return state

    async def test_a_round_task_tests_on_its_split_and_trains_without_the_pool(self, seams):
        await preparation.prepare_text_task(_grpo_task(status=TaskStatus.PREPARING_DATA), keypair=None, psql_db="db")

        test = seams.uploads["test_data.json"]
        assert sorted(json.loads(row[data_cst.STANDARD_GRPO_EXTRA_COLUMN])["task_id"] for row in test) == ["q150", "q5", "q6"]
        train_ids = {json.loads(row[data_cst.STANDARD_GRPO_EXTRA_COLUMN])["task_id"] for row in seams.uploads["train_data.json"]}
        assert not train_ids & {"q5", "q6", "q7", "q150"}
        assert len(train_ids) == 200 - 4  # the whole file minus the drawn ids

    async def test_the_round_records_its_test_question_ids_in_test_file_order(self, seams):
        task = _grpo_task(status=TaskStatus.PREPARING_DATA)

        await preparation.prepare_text_task(task, keypair=None, psql_db="db")

        file_order = [json.loads(row[data_cst.STANDARD_GRPO_EXTRA_COLUMN])["task_id"] for row in seams.uploads["test_data.json"]]
        assert seams.eval_sets == [(str(task.task_id), file_order, question_set_sha256([file_order]))]

    async def test_an_unregistered_round_task_is_held_not_prepped(self, seams):
        seams.registered = None

        with pytest.raises(DataFetchError, match="not registered"):
            await preparation.prepare_text_task(_grpo_task(status=TaskStatus.PREPARING_DATA), keypair=None, psql_db="db")
        assert seams.uploads == {}

    async def test_any_other_affine_task_still_draws_its_test_set(self, seams):
        seams.registered = AssertionError("never looked up")
        task = _grpo_task(status=TaskStatus.PREPARING_DATA, training_start_point=TrainingStartPoint.DEFAULT)

        await preparation.prepare_text_task(task, keypair=None, psql_db="db")

        assert len(seams.uploads["test_data.json"]) == 100
        assert seams.eval_sets == []

    def test_round_tasks_skip_model_prep_and_others_do_not(self):
        assert task_needs_model_prep(_grpo_task()) is False
        assert task_needs_model_prep(_grpo_task(training_start_point=TrainingStartPoint.DEFAULT)) is True


class TestEvaluationRequiresFullWeights:
    @pytest.fixture
    def dispatched(self, monkeypatch):
        captured: dict = {}

        async def run_text(**kwargs):
            captured.update(kwargs)
            raise RuntimeError("stop after dispatch")

        monkeypatch.setattr(scoring_tasks, "run_evaluation_basilica_text", run_text)
        return captured

    @pytest.mark.parametrize(
        "start_point,expected",
        [(TrainingStartPoint.OWN_PREVIOUS_ROUND, True), (TrainingStartPoint.DEFAULT, None)],
    )
    async def test_only_round_tasks_ask_for_full_weights(self, dispatched, start_point, expected):
        task = _grpo_task(status=TaskStatus.EVALUATING, training_start_point=start_point)

        with pytest.raises(RuntimeError, match="stop after dispatch"):
            await scoring_tasks._evaluate_submissions(task, ["org/miner-output"], num_gpus=2)

        assert dispatched.get("require_full_weights") is expected
        assert dispatched["original_model"] == task.model_id


def _stage_pool(stage, split, ids):
    return [
        {"question_id": f"q{i}", "split": split, "build_id": None, "stage": stage, "source_ref": f"side-{stage}:v1"} for i in ids
    ]


START = f"{RAYONLABS_HF_USERNAME}/tournament-r1-winner"


class FakeRoundsDb:
    """The SQL the round creation uses, recording every write in order."""

    def __init__(self):
        self.writes: list[tuple] = []
        self.round_tasks: dict[str, list[TournamentTask]] = {}
        self.rounds: list[SimpleNamespace] = []
        self.groups: dict[str, list[str]] = {}
        self.next_task_id = uuid.uuid4()
        self.pool_reads: list[tuple] = []
        self.source_refs: list[str | None] = []

    def install(self, monkeypatch, pool, hub: dict[str, str | None]):
        from validator.side_tournament import stage_task

        async def get_tournament(tournament_id, psql_db):
            return SimpleNamespace(tournament_id=tournament_id, tournament_type=TournamentType.CASCADE)

        async def get_tournament_tasks(round_id, psql_db):
            return self.round_tasks.get(round_id, [])

        async def get_side_pool(tournament_id, psql_db, split=None, stage=None):
            self.pool_reads.append((split, stage))
            return [row for row in pool if (split is None or row["split"] == split) and (stage is None or row["stage"] == stage)]

        async def full_model_rejection(repo):
            if repo not in hub:
                response = requests.Response()
                response.status_code = 404
                raise rounds.RepositoryNotFoundError(f"{repo} missing", response=response)
            return hub[repo]

        async def create_side_stage_task(config, stage, hours, source_ref=None):
            self.source_refs.append(source_ref)
            self.writes.append(("create_task", stage.value, hours))
            return SimpleNamespace(task_id=self.next_task_id)

        async def get_rounds(tournament_id, psql_db):
            return self.rounds

        async def insert_round(round_data, psql_db):
            self.rounds.append(round_data)
            self.writes.append(("round", round_data.round_id))

        async def node(hotkey, psql_db):
            return None if hotkey == "no-node" else SimpleNamespace(hotkey=hotkey)

        def recorder(name):
            async def record(*args):
                self.writes.append((name, *[arg.hotkey if hasattr(arg, "hotkey") else arg for arg in args if arg != "db"]))

            return record

        async def add_tournament_tasks(tasks, psql_db):
            self.writes.append(("tournament_task", tasks[0].round_id, tasks[0].task_id))

        async def get_groups(round_id, psql_db):
            return [SimpleNamespace(group_id=g) for g in self.groups.get(round_id, [])]

        async def insert_groups(round_id, round_structure, psql_db):
            members = [g.member_ids for g in round_structure.groups]
            self.groups.setdefault(round_id, []).append(rounds.side_round_group_id(round_id))
            self.writes.append(("group", round_id, *members))

        async def delete_task(task_id, psql_db):
            self.writes.append(("delete_task", str(task_id)))

        monkeypatch.setattr(rounds.tournament_sql, "get_tournament", get_tournament)
        monkeypatch.setattr(rounds.tournament_sql, "get_tournament_tasks", get_tournament_tasks)
        monkeypatch.setattr(rounds.tournament_sql, "get_tournament_rounds", get_rounds)
        monkeypatch.setattr(rounds.tournament_sql, "insert_tournament_round", insert_round)
        monkeypatch.setattr(rounds.tournament_sql, "add_tournament_tasks", add_tournament_tasks)
        monkeypatch.setattr(rounds.tournament_sql, "get_tournament_groups", get_groups)
        monkeypatch.setattr(rounds.tournament_sql, "insert_tournament_groups_with_members", insert_groups)
        monkeypatch.setattr(rounds.side_sql, "get_side_pool", get_side_pool)
        monkeypatch.setattr(rounds.task_sql, "assign_node_to_task", recorder("assign"))
        monkeypatch.setattr(rounds.task_sql, "set_expected_repo_name", recorder("expected_repo"))
        monkeypatch.setattr(rounds.task_sql, "set_starting_model_repo", recorder("starting_model"))
        monkeypatch.setattr(rounds.task_sql, "set_answers_url", recorder("answers_url"))
        monkeypatch.setattr(rounds.task_sql, "delete_task", delete_task)
        monkeypatch.setattr(rounds, "full_model_rejection", full_model_rejection)
        monkeypatch.setattr(stage_task, "create_side_stage_task", create_side_stage_task, raising=False)
        monkeypatch.setattr(rounds, "get_node_by_hotkey", node)


class TestCreateSideRoundTask:
    CONFIG = SimpleNamespace(psql_db="db")
    BOSS = "5Boss"

    async def test_round_one_trains_everyone_from_the_task_model_with_answers_set_before_the_task_is_registered(
        self, monkeypatch
    ):
        db = FakeRoundsDb()
        db.install(monkeypatch, _stage_pool("if", "r1", [1, 2]) + _stage_pool("maths", "r2", [3]), hub={})
        urls = {HOTKEY_A: "https://s3/side/t/if/a/cleaned.json"}

        created = await rounds.create_side_round_task(
            TOURNAMENT_ID, 1, [HOTKEY_A, HOTKEY_B, self.BOSS], self.CONFIG, start_model_repo=rounds.BASE_START_MODEL,
            answers_urls=urls,
        )  # fmt: skip

        task_id = str(db.next_task_id)
        round_id = generate_round_id(TOURNAMENT_ID, 1)
        assert created.players == {HOTKEY_A: None, HOTKEY_B: None, self.BOSS: None}
        assert db.writes[0] == ("create_task", "if", rounds.SIDE_R1_HOURS)  # the IF stage's factory
        assert db.pool_reads == [("r1", "if")]
        assert db.source_refs == ["side-if:v1"]  # the factory checks its stage set is the one the pool was drawn from
        assert not [write for write in db.writes if write[0] == "starting_model"]
        assert [w for w in db.writes if w[0] == "answers_url"] == [("answers_url", task_id, HOTKEY_A, urls[HOTKEY_A])]
        assert db.writes.index(("answers_url", task_id, HOTKEY_A, urls[HOTKEY_A])) < len(db.writes) - 1
        assert db.writes[-1] == ("tournament_task", round_id, task_id)
        assert db.writes[-2] == ("group", round_id, [HOTKEY_A, HOTKEY_B, self.BOSS])
        expected_a = ("expected_repo", task_id, HOTKEY_A, rounds.side_round_expected_repo_name(TOURNAMENT_ID, task_id, HOTKEY_A))
        assert expected_a in db.writes
        await rounds._ensure_group_row(round_id, [HOTKEY_A, HOTKEY_B], "db")
        assert len([w for w in db.writes if w[0] == "group"]) == 1

    async def test_round_two_starts_every_player_and_the_boss_from_the_round_one_winner(self, monkeypatch):
        db = FakeRoundsDb()
        db.install(monkeypatch, _stage_pool("if", "r1", [1]) + _stage_pool("maths", "r2", [2]), hub={START: None})

        created = await rounds.create_side_round_task(
            TOURNAMENT_ID, 2, [HOTKEY_A, HOTKEY_B, self.BOSS], self.CONFIG, start_model_repo=START
        )

        task_id = str(db.next_task_id)
        assert created.players == {HOTKEY_A: START, HOTKEY_B: START, self.BOSS: START}
        assert db.writes[0] == ("create_task", "maths", rounds.SIDE_R2_HOURS)  # the maths stage's file set, no build
        assert db.source_refs == ["side-maths:v1"]
        starting = [write for write in db.writes if write[0] == "starting_model"]
        assert starting == [("starting_model", task_id, h, START) for h in (HOTKEY_A, HOTKEY_B, self.BOSS)]
        # The starting model is set before the tournament task row releases prep (and so training).
        last = ("tournament_task", generate_round_id(TOURNAMENT_ID, 2), task_id)
        assert all(db.writes.index(write) < db.writes.index(last) for write in starting)

    @pytest.mark.parametrize("hub,match", [({START: "has adapter_config.json"}, "not full weights"), ({}, "does not exist")])
    async def test_a_start_model_that_is_not_full_weights_creates_nothing(self, monkeypatch, hub, match):
        db = FakeRoundsDb()
        db.install(monkeypatch, _stage_pool("maths", "r2", [2]), hub=hub)
        with pytest.raises(rounds.SideRoundError, match=match):
            await rounds.create_side_round_task(TOURNAMENT_ID, 2, [HOTKEY_A], self.CONFIG, start_model_repo=START)
        assert db.writes == []

    async def test_a_player_without_a_node_is_left_out(self, monkeypatch):
        db = FakeRoundsDb()
        db.install(monkeypatch, _stage_pool("if", "r1", [1]), hub={})
        created = await rounds.create_side_round_task(TOURNAMENT_ID, 1, [HOTKEY_A, "no-node"], self.CONFIG)
        assert list(created.players) == [HOTKEY_A] and created.left_out == {"no-node": "no node for the hotkey"}

    async def test_a_maths_pool_from_a_live_affine_build_holds(self, monkeypatch):
        db = FakeRoundsDb()  # a pool drawn before the maths stage had a frozen file set: a build id, no source_ref
        pool = [dict(row, build_id=BUILD_ID, source_ref=None) for row in _stage_pool("maths", "r2", [1])]
        db.install(monkeypatch, pool, hub={})

        with pytest.raises(rounds.SideRoundError, match="not one set"):
            await rounds.create_side_round_task(TOURNAMENT_ID, 2, [HOTKEY_A], self.CONFIG)
        assert db.writes == []

    async def test_a_round_is_not_created_twice_nor_without_its_stage_split_nor_in_round_three(self, monkeypatch):
        db = FakeRoundsDb()
        db.install(monkeypatch, _stage_pool("maths", "r1", [1]), hub={})  # an r1 split, but of the wrong stage
        with pytest.raises(rounds.SideRoundError, match="no r1 questions drawn for stage if"):
            await rounds.create_side_round_task(TOURNAMENT_ID, 1, [HOTKEY_A], self.CONFIG)
        with pytest.raises(rounds.SideRoundError, match="not 3"):
            await rounds.create_side_round_task(TOURNAMENT_ID, 3, [HOTKEY_A], self.CONFIG)

        round_id = generate_round_id(TOURNAMENT_ID, 2)
        db.round_tasks[round_id] = [TournamentTask(tournament_id=TOURNAMENT_ID, round_id=round_id, task_id=str(uuid.uuid4()))]
        with pytest.raises(rounds.SideRoundError, match="already has its task"):
            await rounds.create_side_round_task(TOURNAMENT_ID, 2, [HOTKEY_A], self.CONFIG)
        assert db.writes == []

    async def test_round_hours_are_read_at_call_time(self, monkeypatch):
        db = FakeRoundsDb()
        db.install(monkeypatch, _stage_pool("if", "r1", [1]), hub={})
        monkeypatch.setattr(rounds, "SIDE_ROUND_HOURS", 0.25)  # the test harness's short rounds
        await rounds.create_side_round_task(TOURNAMENT_ID, 1, [HOTKEY_A], self.CONFIG)
        assert db.writes[0][2] == 0.25

    async def test_a_stage_whose_question_set_is_not_configured_holds_with_a_clear_reason(self, monkeypatch):
        from validator.side_tournament import stage_task
        from validator.side_tournament import stages

        db = FakeRoundsDb()
        db.install(monkeypatch, _stage_pool("code", "final", [1]), hub={})

        async def not_configured(config, stage, hours, source_ref=None):
            raise stages.StageDatasetNotConfigured("The code stage's question set is not configured")

        monkeypatch.setattr(stage_task, "create_side_stage_task", not_configured)
        with pytest.raises(rounds.SideRoundError, match="not configured"):
            await rounds.create_side_round_task(TOURNAMENT_ID, 4, [HOTKEY_A], self.CONFIG, hours=4.0)
        assert db.writes == []

    async def test_a_stage_pool_from_two_question_sets_holds(self, monkeypatch):
        db = FakeRoundsDb()
        pool = _stage_pool("if", "r1", [1]) + [dict(_stage_pool("if", "r1", [2])[0], source_ref="side-if:v0")]
        db.install(monkeypatch, pool, hub={})
        with pytest.raises(rounds.SideRoundError, match="not one set"):
            await rounds.create_side_round_task(TOURNAMENT_ID, 1, [HOTKEY_A], self.CONFIG)
        assert db.writes == []

    def test_round_tasks_are_grpo_tasks(self):
        assert _grpo_task().task_type == TaskType.GRPOTASK
        assert rounds.SIDE_ROUND_NUMBERS == (1, 2, 4)
