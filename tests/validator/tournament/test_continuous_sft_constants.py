"""Continuous-SFT constants + ds/lineage/routing helpers (pure functions).

Guards the encodings the whole feature routes on: the boss-round task mix, the lineage<->ds
round-trip (carry-forward routes winners by parsing ds), and the seed resolution the evaluator pins
the tokenizer to. A silent drift in any of these corrupts the competition without an error, so
these are cheap, high-value regression guards.
"""

from types import SimpleNamespace

import pytest

from core.constants.environments import TrainingStartPoint
from core.models.task_models import TaskType
from validator.tournament import constants as t_cst
from validator.tournament.models import ChunkScheme


class TestFinalRoundComposition:
    def test_distribution_is_3_instruct_1_dpo_1_grpo(self):
        assert t_cst.FINAL_ROUND_TEXT_TASK_DISTRIBUTION == {
            TaskType.INSTRUCTTEXTTASK: 3,
            TaskType.DPOTASK: 1,
            TaskType.GRPOTASK: 1,
        }

    def test_continuous_task_count_equals_lineage_count(self):
        assert t_cst.FINAL_ROUND_CONTINUOUS_SFT_TASKS == len(t_cst.CONTINUOUS_SFT_LINEAGES)

    def test_final_round_total_is_derived_sum_not_stale_literal(self):
        # The completeness gate compares against this; it must stay = standard mix + continuous.
        # 6 tasks means the challenger may drop one and still dethrone (5/6).
        expected = sum(t_cst.FINAL_ROUND_TEXT_TASK_DISTRIBUTION.values()) + t_cst.FINAL_ROUND_CONTINUOUS_SFT_TASKS
        assert t_cst.FINAL_ROUND_TEXT_TASKS == expected == 6


class TestLineages:
    def test_lineage_is_qwen3_8b_with_expected_seed(self):
        # Seed-repo typo would silently train the wrong base every week.
        # Slug must stay off the retired `qwen` row, which still holds that chain's winner.
        assert t_cst.CONTINUOUS_SFT_LINEAGES == {"qwen3-8b": "Qwen/Qwen3-8B-Base"}

    def test_training_hours_constant(self):
        # Fixed budget, pinned after prep too.
        assert t_cst.CONTINUOUS_SFT_TRAINING_HOURS == 3.0

    def test_chunk_scheme_is_v2(self):
        assert t_cst.CONTINUOUS_SFT_CHUNK_SCHEME == ChunkScheme.V2


class TestDsRoundTrip:
    def test_encode_then_decode_recovers_lineage(self):
        ds = t_cst.continuous_sft_ds("qwen", "chunk-00003")
        assert ds == "continuous-sft:qwen:chunk-00003"
        assert t_cst.continuous_sft_lineage_from_ds(ds) == "qwen"

    def test_label_containing_colons_still_recovers_lineage(self):
        # split(":", 2) => label keeps its colons, lineage still parses.
        ds = t_cst.continuous_sft_ds("qwen", "a:b:c")
        assert ds == "continuous-sft:qwen:a:b:c"
        assert t_cst.continuous_sft_lineage_from_ds(ds) == "qwen"

    def test_non_continuous_ds_returns_none(self):
        # A real GRPO/DPO ds must never be misclassified as continuous (would corrupt the
        # boss-round type counting and mis-route carry-forward).
        for ds in (None, "", "tatsu-lab/alpaca", "continuous-sft", "something:qwen:x"):
            assert t_cst.continuous_sft_lineage_from_ds(ds) is None


class TestIsContinuousSftTask:
    def _task(self, task_type, start_point):
        return SimpleNamespace(task_type=task_type, training_start_point=start_point)

    def test_true_only_for_chattask_and_continuous_start_point(self):
        assert t_cst.is_continuous_sft_task(
            self._task(TaskType.CHATTASK, TrainingStartPoint.CONTINUOUS_SFT)
        )

    def test_chattask_with_other_start_point_is_false(self):
        assert not t_cst.is_continuous_sft_task(self._task(TaskType.CHATTASK, TrainingStartPoint.DEFAULT))

    def test_continuous_start_point_but_non_chat_is_false(self):
        assert not t_cst.is_continuous_sft_task(
            self._task(TaskType.INSTRUCTTEXTTASK, TrainingStartPoint.CONTINUOUS_SFT)
        )


class TestSeedRouting:
    def test_seed_repo_for_ds_pins_the_lineage_seed(self):
        assert t_cst.continuous_sft_seed_repo_for_ds(t_cst.continuous_sft_ds("qwen3-8b", "x")) == "Qwen/Qwen3-8B-Base"

    def test_seed_repo_none_for_non_continuous_ds(self):
        assert t_cst.continuous_sft_seed_repo_for_ds("tatsu-lab/alpaca") is None
        assert t_cst.continuous_sft_seed_repo(None) is None


class TestSkippedChunks:
    def test_chunk_13_is_skipped(self):
        assert 13 in t_cst.CONTINUOUS_SFT_SKIPPED_CHUNKS

    def test_usable_index_unchanged_off_a_skipped_chunk(self):
        for index in (0, 12, 14, 15, 16, 28, 30):
            assert t_cst.continuous_sft_usable_train_index(index) == index

    def test_skipped_chunk_moves_to_the_next_one(self):
        assert t_cst.continuous_sft_usable_train_index(13) == 14

    def test_skipped_chunk_after_wrapping(self):
        n = t_cst.CONTINUOUS_SFT_NUM_CHUNKS
        assert t_cst.continuous_sft_usable_train_index(13 + n) == 14 + n

    def test_consecutive_skipped_chunks(self, monkeypatch):
        monkeypatch.setattr(t_cst, "CONTINUOUS_SFT_SKIPPED_CHUNKS", frozenset({13, 14}))
        assert t_cst.continuous_sft_usable_train_index(13) == 15

    def test_all_chunks_skipped_raises(self, monkeypatch):
        monkeypatch.setattr(t_cst, "CONTINUOUS_SFT_SKIPPED_CHUNKS", frozenset(range(t_cst.CONTINUOUS_SFT_NUM_CHUNKS)))
        with pytest.raises(ValueError):
            t_cst.continuous_sft_usable_train_index(0)

    def test_out_of_range_skipped_chunk_raises(self, monkeypatch):
        monkeypatch.setattr(t_cst, "CONTINUOUS_SFT_SKIPPED_CHUNKS", frozenset({t_cst.CONTINUOUS_SFT_NUM_CHUNKS + 13}))
        with pytest.raises(ValueError):
            t_cst.continuous_sft_usable_train_index(0)
