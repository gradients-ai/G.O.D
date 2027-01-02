"""Side tournament evals (validator/side_tournament/evals.py, sharded_eval.py).

- Vectors are aligned by question id: miners whose rows were stored in different orders get the same order.
- A sharded eval split and combined equals the unsharded one on the same fixed result set.
- A missing or failed shard, a fingerprint mismatch or a moved revision fails the combine; nothing partial is kept.
- A round's vectors are read from its scored task, checked against the recorded test question ids, and stored.
- Only means and counts are public.
"""

import json
import random
import uuid
from datetime import datetime
from types import SimpleNamespace

import pytest

import validator.evaluation.constants as vcst
from core.models.grpo_eval_models import GrpoEvalReport
from core.models.payload_models import DockerEvaluationResults
from core.models.payload_models import EvaluationResultText
from validator.db.sql.submissions_and_scoring import StoredLosses
from validator.evaluation.evaluators.grpo_absolute import generation_settings
from validator.evaluation.grpo_scoring import canonical_settings_json
from validator.side_tournament import evals
from validator.side_tournament import sharded_eval
from validator.side_tournament.advance import cut_round
from validator.side_tournament.advance import rank
from validator.side_tournament.evals import EvalFingerprint
from validator.side_tournament.evals import ShardCombineError
from validator.side_tournament.evals import ShardResult
from validator.side_tournament.evals import SideEvalError
from validator.side_tournament.evals import align_by_question_id
from validator.side_tournament.evals import combine_shards
from validator.side_tournament.evals import combine_stored_evals
from validator.side_tournament.evals import public_aggregates
from validator.side_tournament.evals import question_set_sha256
from validator.side_tournament.evals import split_into_shards
from validator.tasks.models import GrpoRawTask


TOURNAMENT_ID = "tourn_side_20261224"
REPO = "gradients-io-tournaments/side-final-a"
FINAL_IDS = [f"q{i:04d}" for i in range(2000)]
# The fixed fake result set: one accuracy per question.
FAKE = {qid: round(random.Random(qid).random(), 6) for qid in FINAL_IDS}


def _fingerprint(revision: str = "rev1", decoding: str = "k4", plan=None) -> str:
    return EvalFingerprint(
        repo=REPO, revision=revision, decoding=decoding, test_set_sha256=question_set_sha256(plan or [])
    ).digest()


def _shard_result(plan, index, scores=FAKE, shuffle=True, **overrides) -> ShardResult:
    ids = list(plan[index])
    if shuffle:
        random.Random(index).shuffle(ids)
    fields = dict(
        shard=index,
        question_ids=ids,
        scores=[scores[qid] for qid in ids],
        eval_set_fingerprint=f"set{index}",
        test_set_sha256=question_set_sha256(plan),
        run_fingerprint=_fingerprint(plan=plan),
    )
    fields.update(overrides)
    return ShardResult(**fields)


class TestShards:
    def test_two_thousand_questions_are_four_shards_of_five_hundred_in_order(self):
        plan = split_into_shards(FINAL_IDS)

        assert [len(shard) for shard in plan] == [500] * 4
        assert [qid for shard in plan for qid in shard] == FINAL_IDS

    def test_uneven_sets_get_the_fewest_shards_of_at_most_five_hundred(self):
        assert [len(s) for s in split_into_shards(FINAL_IDS[:1001])] == [334, 334, 333]
        assert [len(s) for s in split_into_shards(FINAL_IDS[:500])] == [500]
        with pytest.raises(SideEvalError, match="twice"):
            split_into_shards(["q1", "q2", "q1"])
        with pytest.raises(SideEvalError):
            split_into_shards([])

    def test_split_then_combine_equals_the_unsharded_vector(self):
        plan = split_into_shards(FINAL_IDS)

        combined = combine_shards(plan, {i: _shard_result(plan, i) for i in reversed(range(len(plan)))})

        assert combined.question_ids == FINAL_IDS
        assert combined.scores == [FAKE[qid] for qid in FINAL_IDS]
        assert combined.mean == pytest.approx(sum(FAKE.values()) / len(FAKE))

    @pytest.mark.parametrize("failure", [None, RuntimeError("pod died")])
    def test_a_missing_or_failed_shard_fails_the_combine(self, failure):
        plan = split_into_shards(FINAL_IDS)
        results = {i: _shard_result(plan, i) for i in range(len(plan))}
        if failure is None:
            del results[2]
        else:
            results[2] = failure

        with pytest.raises(ShardCombineError, match="Shard 2"):
            combine_shards(plan, results)

    def test_a_fingerprint_mismatch_fails_the_combine(self):
        plan = split_into_shards(FINAL_IDS)
        results = {i: _shard_result(plan, i) for i in range(len(plan))}
        results[3] = _shard_result(plan, 3, run_fingerprint=_fingerprint(decoding="k8", plan=plan))

        with pytest.raises(ShardCombineError, match="run fingerprints"):
            combine_shards(plan, results)

    def test_a_shard_of_another_eval_set_fails_the_combine(self):
        plan = split_into_shards(FINAL_IDS)
        results = {i: _shard_result(plan, i) for i in range(len(plan))}
        results[1] = _shard_result(plan, 1, test_set_sha256=question_set_sha256([["other"]]))

        with pytest.raises(ShardCombineError, match="another eval set"):
            combine_shards(plan, results)

    def test_every_question_must_appear_exactly_once(self):
        plan = split_into_shards(FINAL_IDS)
        results = {i: _shard_result(plan, i) for i in range(len(plan))}
        short = _shard_result(plan, 0, shuffle=False)
        results[0] = short.model_copy(update={"question_ids": short.question_ids[:-1], "scores": short.scores[:-1]})
        with pytest.raises(ShardCombineError, match="1 planned questions missing"):
            combine_shards(plan, results)

        doubled = short.model_copy(update={"question_ids": short.question_ids[:-1] + [short.question_ids[0]]})
        results[0] = doubled
        with pytest.raises(ShardCombineError, match="twice"):
            combine_shards(plan, results)

        with pytest.raises(ShardCombineError, match="does not have"):
            combine_shards(plan, {**{i: _shard_result(plan, i) for i in range(4)}, 4: _shard_result(plan, 0)})


class TestAlignment:
    def test_miners_stored_in_different_orders_are_aligned_by_question_id(self):
        order = ["q3", "q1", "q2"]
        per_model = {
            "hk_a": (["q1", "q2", "q3"], [1.0, 0.0, 0.5]),
            "hk_b": (["q3", "q2", "q1"], [0.25, 0.75, 0.0]),
        }

        aligned = align_by_question_id(per_model, order)

        assert aligned == {"hk_a": [0.5, 1.0, 0.0], "hk_b": [0.25, 0.0, 0.75]}

    def test_a_miner_with_other_questions_is_refused(self):
        with pytest.raises(SideEvalError, match="hk_b: 1 questions missing, 1 extra"):
            align_by_question_id({"hk_a": (["q1", "q2"], [1, 0]), "hk_b": (["q1", "q9"], [1, 0])}, ["q1", "q2"])

    def _rows(self, plan, hotkey, scores, shuffle_seed, overrides=None):
        rows = []
        for index, planned in enumerate(plan):
            ids = list(planned)
            random.Random(shuffle_seed + index).shuffle(ids)
            row = dict(
                hotkey=hotkey,
                shard=index,
                question_ids=ids,
                example_scores=[scores[qid] for qid in ids],
                eval_set_fingerprint=f"set{index}",
                test_set_sha256=question_set_sha256(plan),
                run_fingerprint=f"run-{hotkey}",
            )
            row.update((overrides or {}).get(index, {}))
            rows.append(row)
        return rows

    def test_stored_shards_of_several_miners_combine_into_aligned_vectors(self):
        plan = split_into_shards(FINAL_IDS)
        other = {qid: 1 - score for qid, score in FAKE.items()}
        rows = self._rows(plan, "hk_a", FAKE, 1) + self._rows(plan, "hk_b", other, 7)

        order, vectors = combine_stored_evals(plan, rows)

        assert order == FINAL_IDS
        assert vectors["hk_a"] == [FAKE[qid] for qid in FINAL_IDS]
        assert vectors["hk_b"] == [other[qid] for qid in FINAL_IDS]
        means = {hotkey: sum(vec) / len(vec) for hotkey, vec in vectors.items()}
        assert {miner.hotkey for miner in cut_round(means, means, 1, "seed").miners} == {"hk_a", "hk_b"}
        assert rank(means, means, "seed")[0] == max(means, key=means.get)

    def test_a_miner_with_a_missing_stored_shard_fails(self):
        plan = split_into_shards(FINAL_IDS)
        rows = self._rows(plan, "hk_a", FAKE, 1) + self._rows(plan, "hk_b", FAKE, 7)[:-1]

        with pytest.raises(ShardCombineError, match="hk_b: Shard 3 of 4 has no result"):
            combine_stored_evals(plan, rows)

    def test_miners_scored_on_a_shard_with_different_eval_set_fingerprints_fail(self):
        plan = split_into_shards(FINAL_IDS)
        rows = self._rows(plan, "hk_a", FAKE, 1) + self._rows(plan, "hk_b", FAKE, 7, {2: {"eval_set_fingerprint": "x"}})

        with pytest.raises(SideEvalError, match="Shard 2: 2 eval-set fingerprints"):
            combine_stored_evals(plan, rows)


class TestPublic:
    def test_only_means_and_counts_are_published(self):
        published = public_aggregates({"hk_b": [1.0, 0.0, 0.0, 1.0], "hk_a": [1.0, 1.0, 0.0, 1.0]})

        assert [row.model_dump() for row in published] == [
            {"hotkey": "hk_a", "mean": 0.75, "n": 4},
            {"hotkey": "hk_b", "mean": 0.5, "n": 4},
        ]

    async def test_the_public_round_view_reads_the_combined_vectors(self, monkeypatch):
        async def vectors(tournament_id, round_number, psql_db):
            return {"hk_a": [1.0, 0.0]}

        monkeypatch.setattr(evals, "get_round_vectors", vectors)

        assert [row.model_dump() for row in await evals.public_round_scores(TOURNAMENT_ID, 1, None)] == [
            {"hotkey": "hk_a", "mean": 0.5, "n": 2}
        ]


class TestRoundCollection:
    ROUND_IDS = ["q7", "q2", "q9"]

    @pytest.fixture
    def db(self, monkeypatch):
        task_id = uuid.uuid4()
        state = SimpleNamespace(
            task_id=task_id,
            eval_sets=[
                dict(shard=0, task_id=task_id, question_ids=self.ROUND_IDS, test_set_sha256=question_set_sha256([self.ROUND_IDS]))
            ],
            stored={
                "hk_a": StoredLosses(losses=[0.0, 1.0, 0.25], fingerprint="fp"),
                "hk_b": StoredLosses(losses=[0.5, 0.5, 0.5], fingerprint="fp"),
            },
            players=["hk_a", "hk_b", "hk_c"],
            inserted=[],
        )

        async def get_side_eval_sets(tournament_id, round_number, psql_db):
            return state.eval_sets

        async def get_losses(task_id, psql_db):
            assert task_id == state.task_id
            return state.stored

        async def insert_side_evals(rows, psql_db):
            state.inserted.extend(rows)

        async def get_side_evals(tournament_id, round_number, psql_db):
            return list(reversed(state.inserted))

        async def nodes(task_id, psql_db):
            return [SimpleNamespace(hotkey=hotkey) for hotkey in state.players]

        monkeypatch.setattr(evals.side_sql, "get_side_eval_sets", get_side_eval_sets)
        monkeypatch.setattr(evals.side_sql, "insert_side_evals", insert_side_evals)
        monkeypatch.setattr(evals.side_sql, "get_side_evals", get_side_evals)
        monkeypatch.setattr(evals, "get_per_example_losses_for_task", get_losses)
        monkeypatch.setattr(evals, "get_nodes_assigned_to_task", nodes)
        return state

    async def test_the_round_vectors_are_stored_with_their_question_ids_and_read_back_aligned(self, db):
        collected = await evals.collect_round_evals(TOURNAMENT_ID, 1, None)

        assert collected.question_ids == self.ROUND_IDS
        assert collected.vectors == {"hk_a": [1.0, 0.0, 0.75], "hk_b": [0.5, 0.5, 0.5]}
        assert collected.missing == ["hk_c"]
        assert {row["hotkey"]: row["question_ids"] for row in db.inserted} == {"hk_a": self.ROUND_IDS, "hk_b": self.ROUND_IDS}
        assert {row["hotkey"]: row["score"] for row in db.inserted} == {"hk_a": pytest.approx(7 / 12), "hk_b": 0.5}
        assert all(row["eval_set_fingerprint"] == "fp" and row["shard"] == 0 for row in db.inserted)

        assert await evals.get_round_vectors(TOURNAMENT_ID, 1, None) == collected.vectors

    async def test_vectors_on_different_eval_sets_are_refused_and_nothing_is_stored(self, db):
        db.stored["hk_b"] = StoredLosses(losses=[0.5, 0.5, 0.5], fingerprint="other")

        with pytest.raises(SideEvalError, match="2 eval-set fingerprints"):
            await evals.collect_round_evals(TOURNAMENT_ID, 1, None)
        assert db.inserted == []

    async def test_a_vector_of_the_wrong_length_is_refused(self, db):
        db.stored["hk_b"] = StoredLosses(losses=[0.5, 0.5], fingerprint="fp")

        with pytest.raises(SideEvalError, match="2 per-prompt losses for 3"):
            await evals.collect_round_evals(TOURNAMENT_ID, 1, None)
        assert db.inserted == []

    async def test_a_round_without_its_recorded_test_set_is_refused(self, db):
        db.eval_sets = []

        with pytest.raises(SideEvalError, match="no eval set"):
            await evals.collect_round_evals(TOURNAMENT_ID, 1, None)

    async def test_a_tampered_eval_set_is_refused(self, db):
        db.eval_sets[0]["question_ids"] = ["q7", "q9", "q2"]

        with pytest.raises(SideEvalError, match="hash"):
            await evals.collect_round_evals(TOURNAMENT_ID, 1, None)


def _task() -> GrpoRawTask:
    from core.models.reward_models import RewardFunction

    return GrpoRawTask(
        task_id=uuid.uuid4(),
        model_id="gradients-io-tournaments/affine-challenge-starting-point",
        ds="affine-grpo:build17",
        field_prompt="prompt",
        extra_column="extra",
        reward_functions=[RewardFunction(reward_func="def f(completions, **kwargs):\n    return [1.0]\n", reward_weight=1.0)],
        status="success",
        is_organic=False,
        hours_to_complete=4,
        created_at=datetime(2026, 12, 24),
        account_id=uuid.uuid4(),
    )


def _records(ids) -> list[dict]:
    rows = [{"prompt": f"p {qid}", "extra_data": json.dumps({"task_id": qid, "answer": "1"})} for qid in ids]
    random.Random(3).shuffle(rows)  # the test file's order is not the plan's
    return rows


def _eval_result(records: list[dict], decoding_override: dict | None = None) -> EvaluationResultText:
    settings = generation_settings()
    if decoding_override:
        settings = settings.model_copy(update=decoding_override)
    ids = [json.loads(record["extra_data"])["task_id"] for record in records]
    losses = [1.0 - FAKE[qid] for qid in ids]
    return EvaluationResultText(
        is_finetune=True,
        eval_loss=1 - sum(losses) / len(losses),
        per_example_losses=losses,
        eval_set_fingerprint=f"set-{ids[0]}",
        grpo=GrpoEvalReport(n_prompts=len(ids), samples_per_prompt=4, capped_rate=0.0, generation=settings),
    )


class TestShardedDispatch:
    @pytest.fixture
    def fakes(self):
        state = SimpleNamespace(files={}, dispatched=[], revisions=["rev1", "rev1"], fail_shard=None, decoding={})

        async def upload(shard, records):
            url = f"https://minio/shard{shard}.json"
            state.files[url] = records
            return url

        async def dispatch(shard, url):
            state.dispatched.append(shard)
            if shard == state.fail_shard:
                raise RuntimeError("no Runpod offer")
            result = _eval_result(state.files[url], state.decoding.get(shard))
            return DockerEvaluationResults(results={REPO: result})

        async def revision(repo):
            return state.revisions.pop(0)

        state.kwargs = dict(dispatch=dispatch, upload=upload, resolve_revision=revision)
        return state

    async def test_sharded_eval_equals_the_unsharded_vector(self, fakes):
        plan = split_into_shards(FINAL_IDS)

        combined = await sharded_eval.run_sharded_grpo_eval(
            _task(), REPO, plan, _records(FINAL_IDS), "side:final", max_concurrent_shards=2, **fakes.kwargs
        )

        assert sorted(fakes.dispatched) == [0, 1, 2, 3]
        shard_files = [fakes.files[f"https://minio/shard{i}.json"] for i in range(4)]
        assert [[json.loads(record["extra_data"])["task_id"] for record in records] for records in shard_files] == plan
        assert combined.question_ids == FINAL_IDS
        assert combined.scores == pytest.approx([FAKE[qid] for qid in FINAL_IDS])
        expected = EvalFingerprint(
            repo=REPO,
            revision="rev1",
            decoding=canonical_settings_json(generation_settings()),
            test_set_sha256=question_set_sha256(plan),
        )
        assert {shard.run_fingerprint for shard in combined.shards} == {expected.digest()}

    async def test_a_failed_shard_fails_the_whole_eval(self, fakes):
        fakes.fail_shard = 1

        with pytest.raises(ShardCombineError, match="Shard 1 of 4 failed: no Runpod offer"):
            await sharded_eval.run_sharded_grpo_eval(
                _task(), REPO, split_into_shards(FINAL_IDS), _records(FINAL_IDS), "side:final", **fakes.kwargs
            )
        assert sorted(fakes.dispatched) == [0, 1, 2, 3]

    async def test_a_shard_decoded_differently_fails_the_whole_eval(self, fakes):
        fakes.decoding = {2: {"temperature": 0.6}}

        with pytest.raises(ShardCombineError, match="run fingerprints"):
            await sharded_eval.run_sharded_grpo_eval(
                _task(), REPO, split_into_shards(FINAL_IDS), _records(FINAL_IDS), "side:final", **fakes.kwargs
            )

    async def test_a_model_pushed_during_its_eval_fails(self, fakes):
        fakes.revisions = ["rev1", "rev2"]

        with pytest.raises(ShardCombineError, match="moved"):
            await sharded_eval.run_sharded_grpo_eval(
                _task(), REPO, split_into_shards(FINAL_IDS), _records(FINAL_IDS), "side:final", **fakes.kwargs
            )

    async def test_a_planned_question_missing_from_the_test_file_is_refused_before_dispatch(self, fakes):
        with pytest.raises(SideEvalError, match="1 planned questions"):
            await sharded_eval.run_sharded_grpo_eval(
                _task(), REPO, split_into_shards(FINAL_IDS), _records(FINAL_IDS[1:]), "side:final", **fakes.kwargs
            )
        assert fakes.dispatched == []

    async def test_the_default_dispatch_uses_the_absolute_grpo_eval_without_a_task_id(self, monkeypatch):
        from validator.evaluation import docker_evaluation

        captured = {}

        async def fake_absolute(**kwargs):
            captured.update(kwargs)
            return DockerEvaluationResults(results={})

        monkeypatch.setattr(docker_evaluation, "run_evaluation_basilica_grpo_absolute", fake_absolute)
        task = _task()

        await sharded_eval.default_dispatch(task, REPO, "side:final")(3, "https://minio/shard3.json")

        assert captured["dataset"] == "https://minio/shard3.json"
        assert captured["models"] == [REPO]
        assert captured["original_model"] == task.model_id
        assert captured["task_id"] is None and captured["psql_db"] is None
        assert captured["require_full_weights"] is True
        assert captured["seed_key"] == "side:final:shard3"
        assert captured["num_gpus"] == vcst.GRPO_EVAL_GPU_COUNT
        assert captured["dataset_type"].extra_column == "extra_data"
        assert captured["time_limit"] is False  # never stopped on a wall-clock limit

    async def test_a_combined_eval_is_stored_one_row_per_shard_in_one_call(self, fakes, monkeypatch):
        plan = split_into_shards(FINAL_IDS)
        combined = await sharded_eval.run_sharded_grpo_eval(
            _task(), REPO, plan, _records(FINAL_IDS), "side:final", **fakes.kwargs
        )
        calls = []

        async def insert_side_evals(rows, psql_db):
            calls.append(rows)

        monkeypatch.setattr(sharded_eval.side_sql, "insert_side_evals", insert_side_evals)

        await sharded_eval.store_sharded_eval(TOURNAMENT_ID, evals.SIDE_FINAL_ROUND_NUMBER, "hk_a", combined, None)

        assert len(calls) == 1 and [row["shard"] for row in calls[0]] == [0, 1, 2, 3]
        _, vectors = combine_stored_evals(plan, calls[0])
        assert vectors["hk_a"] == pytest.approx([FAKE[qid] for qid in FINAL_IDS])


class FakeLedger:
    """In-memory side_eval_shards behind the side_sql ledger functions."""

    def __init__(self, monkeypatch, capacity=100):
        self.rows, self.events, self.capacity = {}, [], capacity
        for name in ("get_side_eval_shard", "reserve_side_eval_shard", "hold_side_eval_shard", "release_side_eval_shard"):
            monkeypatch.setattr(sharded_eval.side_sql, name, getattr(self, name))
        monkeypatch.setattr(sharded_eval.side_sql, "set_side_eval_shard_deployment", self.set_deployment)

    def held(self):
        return sum(row["gpu_count"] or 0 for row in self.rows.values())

    async def get_side_eval_shard(self, tid, rnd, hotkey, shard, db):
        return self.rows.get((tid, rnd, hotkey, shard))

    async def reserve_side_eval_shard(self, tid, rnd, hotkey, shard, gpus, revision, set_hash, url, db, force=False):
        if self.held() + gpus > self.capacity:
            self.events.append(("full", shard))
            return False
        self.events.append(("reserve", shard))
        self.rows[(tid, rnd, hotkey, shard)] = dict(
            status="running", gpu_count=gpus, deployment_id=None, dataset_url=url,
            revision=revision, set_hash=set_hash, result=None,
        )  # fmt: skip
        return True

    async def hold_side_eval_shard(self, tid, rnd, hotkey, shard, gpus, db):
        self.events.append(("hold", shard))
        self.rows[(tid, rnd, hotkey, shard)]["gpu_count"] = gpus

    async def set_deployment(self, tid, rnd, hotkey, shard, deployment_id, db):
        self.rows[(tid, rnd, hotkey, shard)]["deployment_id"] = deployment_id

    async def release_side_eval_shard(self, tid, rnd, hotkey, shard, db, result=None):
        self.events.append(("release", shard, result is not None))
        key = (tid, rnd, hotkey, shard)
        if result is None:
            del self.rows[key]
        else:
            self.rows[key].update(status="done", gpu_count=None, deployment_id=None, result=json.dumps(result))


LEDGER_ROUND = 2  # a maths round: its records carry extra.task_id (round 1 is the IF stage, extra.id)


class TestShardLedger:
    PLAN = split_into_shards(FINAL_IDS[:1000])

    @pytest.fixture
    def run(self, monkeypatch):
        ledger_rows = FakeLedger(monkeypatch)
        calls = SimpleNamespace(dispatched=[], resumed={}, fail=set())

        async def upload(shard, records):
            return f"https://minio/shard{shard}.json"

        async def dispatch(shard, url, deployment_id=None):
            calls.dispatched.append(shard)
            calls.resumed[shard] = deployment_id
            assert ledger_rows.rows[(TOURNAMENT_ID, LEDGER_ROUND, "hk", shard)]["gpu_count"] == vcst.GRPO_EVAL_GPU_COUNT
            if shard in calls.fail:
                raise RuntimeError("deployment died")
            records = _records(self.PLAN[shard])
            return DockerEvaluationResults(results={REPO: _eval_result(records)})

        async def revision(repo):
            return "rev1"

        async def sleep(seconds):
            ledger_rows.capacity = 100  # capacity frees up

        def go(**overrides):
            ledger = sharded_eval.ShardLedger(TOURNAMENT_ID, LEDGER_ROUND, "hk", None, sleep=sleep, poll_seconds=1)
            return sharded_eval.run_sharded_grpo_eval(
                _task(), REPO, self.PLAN, _records(FINAL_IDS[:1000]), "side:r1",
                dispatch=dispatch, upload=upload, resolve_revision=revision, ledger=ledger, **overrides,
            )  # fmt: skip

        return SimpleNamespace(go=go, ledger=ledger_rows, calls=calls)

    async def test_each_shard_takes_and_releases_a_reservation(self, run):
        combined = await run.go()

        assert combined.question_ids == FINAL_IDS[:1000]
        for shard in range(len(self.PLAN)):
            assert ("reserve", shard) in run.ledger.events and ("release", shard, True) in run.ledger.events
        assert run.ledger.held() == 0

    async def test_a_failed_shard_releases_and_is_started_afresh_next_time(self, run):
        run.calls.fail = {1}
        with pytest.raises(ShardCombineError):
            await run.go()
        assert ("release", 1, False) in run.ledger.events
        assert (TOURNAMENT_ID, LEDGER_ROUND, "hk", 1) not in run.ledger.rows and run.ledger.held() == 0

        run.calls.fail = set()
        run.calls.dispatched.clear()
        await run.go()
        assert run.calls.dispatched == [1]  # shard 0 finished before, only shard 1 runs

    async def test_a_shard_waits_for_capacity(self, run):
        run.ledger.capacity = 0

        await run.go()

        assert ("full", 0) in run.ledger.events and ("reserve", 0) in run.ledger.events

    async def test_a_finished_shard_is_not_run_again(self, run):
        await run.go()
        run.calls.dispatched.clear()

        combined = await run.go()

        assert run.calls.dispatched == []
        assert combined.question_ids == FINAL_IDS[:1000]

    async def test_a_finished_shard_of_another_revision_is_run_again(self, run):
        await run.go()
        for row in run.ledger.rows.values():
            row["revision"] = "old"
        run.calls.dispatched.clear()

        await run.go()

        assert sorted(run.calls.dispatched) == [0, 1]

    async def test_a_running_shard_is_re_attached_after_a_restart(self, run):
        run.ledger.rows[(TOURNAMENT_ID, LEDGER_ROUND, "hk", 0)] = dict(
            status="running", gpu_count=None, deployment_id="dep-live", dataset_url="https://minio/old0.json",
            revision="rev1", set_hash=question_set_sha256(self.PLAN), result=None,
        )  # fmt: skip

        await run.go()

        assert ("hold", 0) in run.ledger.events and ("reserve", 0) not in run.ledger.events
        assert run.calls.resumed[0] == "dep-live" and run.calls.resumed[1] is None
        assert run.calls.dispatched.count(0) == 1

    async def test_the_default_dispatch_persists_and_resumes_the_deployment(self, monkeypatch):
        from validator.evaluation import docker_evaluation

        captured, stored = {}, []

        async def fake_absolute(**kwargs):
            captured.update(kwargs)
            await kwargs["deployment_id_persister"](REPO, "dep-new")
            return DockerEvaluationResults(results={})

        async def set_deployment(*args):
            stored.append(args)

        monkeypatch.setattr(docker_evaluation, "run_evaluation_basilica_grpo_absolute", fake_absolute)
        monkeypatch.setattr(sharded_eval.side_sql, "set_side_eval_shard_deployment", set_deployment)
        ledger = sharded_eval.ShardLedger(TOURNAMENT_ID, LEDGER_ROUND, "hk", None)

        await sharded_eval.default_dispatch(_task(), REPO, "side:r1", ledger)(2, "https://minio/s.json", deployment_id="dep-old")

        assert captured["deployment_ids_by_repo"] == {REPO: "dep-old"} and captured["task_id"] is None
        assert stored == [(TOURNAMENT_ID, LEDGER_ROUND, "hk", 2, "dep-new", None)]
