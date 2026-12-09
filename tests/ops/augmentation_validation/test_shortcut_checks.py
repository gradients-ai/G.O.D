"""Shortcut checks on toy checkpoints, for version 1 and version 2 augmentation.

Version 1 types, which these checks do flag, are a control: the checks built for them must separate augmented from
unaugmented toy stacks. Version 2 ops must leave every weight-only check within 0.1 of AUC 0.5, in either direction,
so no simple per-tensor statistic singles out the damaged weights, and no parameter bitwise equal to the base.
"""

import numpy as np
import pytest


torch = pytest.importorskip("torch", reason="the checks run on torch tensors")

from ops.augmentation_validation.checks import WEIGHT_CHECKS  # noqa: E402
from ops.augmentation_validation.checks import auc  # noqa: E402
from ops.augmentation_validation.checks import bit_equal_fraction  # noqa: E402
from ops.augmentation_validation.checks import float_parameters  # noqa: E402
from ops.augmentation_validation.checks import histogram_comb  # noqa: E402
from ops.augmentation_validation.checks import near_zero_density  # noqa: E402
from ops.augmentation_validation.checks import neighbour_residuals  # noqa: E402
from ops.augmentation_validation.checks import sibling_groups  # noqa: E402
from ops.augmentation_validation.checks import sibling_norm_ratio  # noqa: E402
from ops.augmentation_validation.checks import weight_matrices  # noqa: E402
from ops.augmentation_validation.checks import zero_fraction  # noqa: E402
from ops.augmentation_validation.checks import zeros_with_gap  # noqa: E402
from ops.augmentation_validation.toy import NUM_BLOCKS  # noqa: E402
from ops.augmentation_validation.toy import toy_checkpoint  # noqa: E402
from ops.augmentation_validation.toy_report import build_report  # noqa: E402
from ops.augmentation_validation.toy_report import format_table  # noqa: E402
from ops.augmentation_validation.toy_report import version1_conditions  # noqa: E402
from ops.augmentation_validation.toy_report import version2_conditions  # noqa: E402


MAX_VERSION2_DEVIATION = 0.1
MIN_CONTROL_AUC = 0.95
VERSION1_CONTROLS = [
    ("v1:magnitude_pruning", "zero_fraction"),
    ("v1:magnitude_pruning", "near_zero_density"),
    ("v1:magnitude_pruning", "zeros_with_gap"),
    ("v1:weight_scaling", "sibling_norm_ratio"),
]
VERSION2_NAMES = [condition.name for condition in version2_conditions()]


@pytest.fixture(scope="module")
def report():
    return build_report(version1_conditions() + version2_conditions())


# --- Building blocks ---

def test_auc_ranks_ties_as_half():
    assert auc([3.0, 4.0], [1.0, 2.0]) == 1.0
    assert auc([1.0, 2.0], [3.0, 4.0]) == 0.0
    assert auc([1.0, 1.0], [1.0, 1.0]) == 0.5
    assert auc([2.0, 1.0], [1.0, 0.0]) == pytest.approx(0.875)


def test_neighbour_residuals_ignore_a_linear_trend_and_flag_a_step():
    assert np.allclose(neighbour_residuals(np.linspace(0.0, 3.0, 10)), 0.0)
    values = np.linspace(0.0, 3.0, 10)
    values[5] += 1.0
    residuals = neighbour_residuals(values)
    assert np.argmax(np.abs(residuals)) == 5


def test_toy_checkpoint_is_deterministic_and_decoder_shaped():
    first, again, other = toy_checkpoint(3), toy_checkpoint(3), toy_checkpoint(4)
    names = [name for name, _ in first.named_parameters()]
    assert "model.embed_tokens.weight" in names and "lm_head.weight" in names and "model.norm.weight" in names
    assert f"model.layers.{NUM_BLOCKS - 1}.mlp.down_proj.weight" in names
    assert all(torch.equal(a, b) for a, b in zip(first.parameters(), again.parameters()))
    assert not torch.equal(first.lm_head.weight, other.lm_head.weight)
    assert len(sibling_groups(weight_matrices(first))) == 7


def test_zero_checks_flag_pruned_magnitudes():
    matrices = weight_matrices(toy_checkpoint(0))
    name = "model.layers.2.mlp.up_proj.weight"
    w = matrices[name]
    pruned = dict(matrices, **{name: w * (w.abs() >= w.abs().flatten().kthvalue(w.numel() // 3).values)})
    assert zero_fraction(matrices) == 0.0 and zero_fraction(pruned) > 0.3
    assert near_zero_density(pruned) > 3 * near_zero_density(matrices)
    assert zeros_with_gap(matrices) == 0.0 and zeros_with_gap(pruned) == 1.0


def test_sibling_norm_ratio_flags_one_rescaled_block():
    matrices = weight_matrices(toy_checkpoint(0))
    name = "model.layers.4.self_attn.o_proj.weight"
    assert sibling_norm_ratio(dict(matrices, **{name: matrices[name] * 1.3})) > 3 * sibling_norm_ratio(matrices)


def test_histogram_comb_flags_quantised_values():
    matrices = weight_matrices(toy_checkpoint(0))
    name = "model.layers.1.mlp.gate_proj.weight"
    w = matrices[name]
    step = w.abs().mean() / 20
    assert histogram_comb(dict(matrices, **{name: torch.round(w / step) * step})) > 3 * histogram_comb(matrices)


def test_bit_equal_fraction_counts_every_float_parameter():
    model = toy_checkpoint(0)
    base = {name: t.clone() for name, t in float_parameters(model).items()}
    assert bit_equal_fraction(float_parameters(model), base) == 1.0
    with torch.no_grad():
        model.model.norm.weight.add_(1e-3)
    assert bit_equal_fraction(float_parameters(model), base) == pytest.approx(1 - 1 / len(base))


# --- AUC table ---

def test_auc_table_covers_every_condition_and_check(report):
    print("\n" + format_table(report) + f"\n\n{report.seconds:.1f} s")
    assert len(report.aucs) == len(report.bit_equality) * len(WEIGHT_CHECKS)


@pytest.mark.parametrize("condition,check", VERSION1_CONTROLS)
def test_version1_ops_are_separated_by_their_checks(report, condition, check):
    auc_value = report.auc_of(condition, check)
    assert max(auc_value, 1.0 - auc_value) >= MIN_CONTROL_AUC


@pytest.mark.parametrize("condition", VERSION2_NAMES)
@pytest.mark.parametrize("check", WEIGHT_CHECKS)
def test_version2_ops_offer_no_shortcut(report, condition, check):
    assert abs(report.auc_of(condition, check) - 0.5) <= MAX_VERSION2_DEVIATION


@pytest.mark.parametrize("condition", VERSION2_NAMES)
def test_version2_wash_leaves_no_parameter_bit_equal(report, condition):
    assert next(row for row in report.bit_equality if row.condition == condition).max_fraction == 0.0
