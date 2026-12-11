"""Helpers of the real-model augmentation validation, on toy inputs; the GPU run itself is not exercised here."""

import json

import pytest


torch = pytest.importorskip("torch", reason="the validation runs on torch models")
transformers = pytest.importorskip("transformers", reason="the validation loads causal LMs")

from ops.augmentation_validation.checks import WEIGHT_CHECKS  # noqa: E402
from ops.augmentation_validation.checks import float_parameters  # noqa: E402
from ops.augmentation_validation.run_real_models import ModelReport  # noqa: E402
from ops.augmentation_validation.run_real_models import RecoveryRun  # noqa: E402
from ops.augmentation_validation.run_real_models import ScaleScores  # noqa: E402
from ops.augmentation_validation.run_real_models import ValidationReport  # noqa: E402
from ops.augmentation_validation.run_real_models import augment_at  # noqa: E402
from ops.augmentation_validation.run_real_models import batches  # noqa: E402
from ops.augmentation_validation.run_real_models import eval_loss  # noqa: E402
from ops.augmentation_validation.run_real_models import finetune  # noqa: E402
from ops.augmentation_validation.run_real_models import format_tables  # noqa: E402
from ops.augmentation_validation.run_real_models import load_records  # noqa: E402
from ops.augmentation_validation.run_real_models import parse_args  # noqa: E402
from ops.augmentation_validation.run_real_models import pooled_aucs  # noqa: E402
from ops.augmentation_validation.run_real_models import record_text  # noqa: E402
from ops.augmentation_validation.run_real_models import restore  # noqa: E402
from ops.augmentation_validation.run_real_models import snapshot  # noqa: E402
from ops.augmentation_validation.run_real_models import split_texts  # noqa: E402
from ops.augmentation_validation.run_real_models import summarise_recovery  # noqa: E402
from ops.augmentation_validation.toy import toy_checkpoint  # noqa: E402
from trainer.model_prep.augmentation import targeted_parameter_names  # noqa: E402
from validator.tasks.prep.augmentation import draw_mixed_config  # noqa: E402


def _tiny_lm():
    torch.manual_seed(0)
    config = transformers.GPT2Config(vocab_size=32, n_positions=16, n_embd=16, n_layer=2, n_head=2)
    return transformers.GPT2LMHeadModel(config)


def test_help_and_defaults():
    with pytest.raises(SystemExit) as exit_info:
        parse_args(["--help"])
    assert exit_info.value.code == 0
    args = parse_args(["--models", "a", "b", "--dataset", "d.json", "--output", "o.json"])
    assert args.models == ["a", "b"] and args.scales == [0.5, 1.0, 2.0, 4.0, 8.0] and not args.lora


def test_records_become_a_fixed_eval_and_train_split(tmp_path):
    path = tmp_path / "data.json"
    path.write_text(json.dumps([{"instruction": f"q{i}", "output": f"a{i}"} for i in range(10)] + [{"output": ""}]))
    records = load_records(str(path))
    assert record_text(records[0], ["instruction", "output"]) == "q0\na0"
    eval_texts, train_texts = split_texts(records, ["instruction", "output"], 3)
    assert len(eval_texts) == 3 and len(train_texts) == 7
    assert split_texts(records, ["instruction", "output"], 3) == (eval_texts, train_texts)


def test_batches_mask_padding_out_of_the_labels():
    (batch,) = batches([[1, 2, 3], [4]], batch_size=2, pad_id=0)
    assert batch["input_ids"].tolist() == [[1, 2, 3], [4, 0, 0]]
    assert batch["labels"].tolist() == [[1, 2, 3], [4, -100, -100]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]


def test_eval_loss_drops_after_a_short_finetune():
    model = _tiny_lm()
    data = batches([[1, 2, 3, 4, 5, 6, 7, 8]] * 4, batch_size=2, pad_id=0)
    before = eval_loss(model, data)
    assert finetune(model, data, learning_rate=1e-2, steps=20, max_seconds=None) == 20
    assert eval_loss(model, data) < before


def test_augment_at_restores_before_each_scale():
    model = toy_checkpoint(0)
    config = draw_mixed_config(7)
    saved = snapshot(model, targeted_parameter_names(model, config))
    augment_at(model, config, 2.0, saved)
    first = {name: t.clone() for name, t in float_parameters(model).items()}
    augment_at(model, config, 0.5, saved)
    augment_at(model, config, 2.0, saved)
    assert all(torch.equal(first[name], t) for name, t in float_parameters(model).items())
    restore(model, saved)
    assert all(torch.equal(saved[name], dict(model.named_parameters())[name]) for name in saved)


def _run(scale, lr, loss):
    return RecoveryRun(damage_scale=scale, learning_rate=lr, start_loss=3.0, final_loss=loss, steps=10, seconds=1.0)


def test_recovery_summary_picks_the_best_rate_per_scale():
    runs = [_run(None, 1e-5, 2.0), _run(None, 1e-4, 1.9), _run(1.0, 1e-5, 2.4), _run(1.0, 1e-4, 2.1)]
    (summary,) = summarise_recovery(runs, {1.0: 1.5})
    assert summary.best_learning_rate == 1e-4 and summary.base_best_learning_rate == 1e-4
    assert summary.gap == pytest.approx(0.2) and summary.loss_ratio == 1.5


def test_pooled_aucs_and_tables():
    checks = dict.fromkeys(WEIGHT_CHECKS, 0.0)
    shifted = dict.fromkeys(WEIGHT_CHECKS, 1.0)
    augmented = [ScaleScores(config_seed=1, damage_scale=1.0, loss=3.0, loss_ratio=1.5, bit_equal=0.0, checks=shifted)]
    runs = [_run(None, 1e-4, 1.9), _run(1.0, 1e-4, 2.1)]
    model = ModelReport(model_id="toy", base_loss=2.0, clean_checks=checks, augmented=augmented, recovery=runs,
                        recovery_summary=summarise_recovery(runs, {1.0: 1.5}))
    aucs = pooled_aucs([model], [1.0])
    assert {row.auc for row in aucs} == {1.0}
    report = ValidationReport(config_source="test", configs=[draw_mixed_config(1)], scales=[1.0], learning_rates=[1e-4],
                              finetune_method="full", models=[model], aucs=aucs)
    table = format_tables(report)
    assert "| 1 | 1.500 | 0.0001 |" in table and "| 1 | 1.00 |" in table
