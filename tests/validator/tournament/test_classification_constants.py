"""The classification lineage's constants and the predicates every other part routes on."""

from types import SimpleNamespace

from core.constants.environments import TrainingStartPoint
from core.models.task_models import TaskType
from validator.tournament import classification as cls_cst
from validator.tournament import constants as t_cst


def _task(task_type=TaskType.INSTRUCTTEXTTASK, start=TrainingStartPoint.CONTINUOUS_SFT, ds="classification:jev-qwen3-8b:c0"):
    return SimpleNamespace(task_type=task_type, training_start_point=start, ds=ds)


class TestTheLineage:
    def test_one_lineage_on_the_qwen3_8b_base(self):
        assert cls_cst.CLASSIFICATION_LINEAGES == {"jev-qwen3-8b": "Qwen/Qwen3-8B-Base"}
        assert cls_cst.round_three_lineage() == ("jev-qwen3-8b", "Qwen/Qwen3-8B-Base")

    def test_it_is_not_a_continuous_sft_lineage(self):
        # Kept apart, so the continuous seed loop and its one-lineage boss-round slot never see it.
        assert not set(cls_cst.CLASSIFICATION_LINEAGES) & set(t_cst.CONTINUOUS_SFT_LINEAGES)

    def test_the_floors_and_limits(self):
        assert cls_cst.CLASSIFICATION_MIN_TRAIN_ROWS == 20_000
        assert cls_cst.CLASSIFICATION_MIN_TEST_ROWS == 2_000
        assert cls_cst.CLASSIFICATION_CHUNKS_LOW_ALERT == 3
        assert cls_cst.CLASSIFICATION_HOLD_MAX_HOURS == 6
        assert (cls_cst.CLASSIFICATION_FALLBACK_MIN_SIZE_B, cls_cst.CLASSIFICATION_FALLBACK_MAX_SIZE_B) == (1.5, 4.0)


class TestTheDs:
    def test_round_trip(self):
        ds = cls_cst.classification_ds("jev-qwen3-8b", "a:b")
        assert ds == "classification:jev-qwen3-8b:a:b"
        assert cls_cst.classification_lineage_from_ds(ds) == "jev-qwen3-8b"
        assert cls_cst.classification_seed_repo_for_ds(ds) == "Qwen/Qwen3-8B-Base"

    def test_a_continuous_or_affine_ds_is_not_classification(self):
        for ds in (t_cst.continuous_sft_ds("qwen3-8b", "c3"), "affine-grpo:r000200:b95:build17", "org/dataset", "", None):
            assert cls_cst.classification_lineage_from_ds(ds) is None
            assert cls_cst.classification_seed_repo_for_ds(ds) is None
        assert t_cst.continuous_sft_lineage_from_ds(cls_cst.classification_ds("jev-qwen3-8b", "c0")) is None

    def test_an_unknown_lineage_has_no_seed(self):
        assert cls_cst.classification_seed_repo_for_ds("classification:other:c0") is None


class TestThePredicate:
    def test_the_classification_task(self):
        assert cls_cst.is_classification_task(_task())

    def test_a_chat_task_on_the_start_point_is_not_one(self):
        task = _task(task_type=TaskType.CHATTASK)
        assert not cls_cst.is_classification_task(task)
        assert t_cst.is_continuous_sft_task(task)

    def test_the_classification_task_is_not_a_continuous_sft_task(self):
        assert not t_cst.is_continuous_sft_task(_task())

    def test_another_start_point_or_ds_is_not_one(self):
        assert not cls_cst.is_classification_task(_task(start=TrainingStartPoint.DEFAULT))
        assert not cls_cst.is_classification_task(_task(ds="org/dataset"))
