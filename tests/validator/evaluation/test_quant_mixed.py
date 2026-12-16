"""Mixed precision on the fixed track: the spec, the bits count, the shard-header check and the config.json resolution."""

import json
import multiprocessing
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import TypeAdapter

from core.models.quant_models import QuantFixedSpec
from core.models.quant_models import QuantFormat
from core.models.quant_models import QuantMixedFormat
from core.models.quant_models import QuantMixedSpec
from core.models.quant_models import QuantTaskSpec
from core.models.quant_models import quant_format_of
from validator.evaluation import quant_config_check
from validator.evaluation import quant_structure
from validator.evaluation.quant_config_check import mixed_config_mismatch
from validator.evaluation.quant_config_check import mixed_layer_formats
from validator.evaluation.quant_config_check import mixed_layer_formats_bounded
from validator.evaluation.quant_config_check import quant_config_failure
from validator.evaluation.quant_structure import TensorSet
from validator.evaluation.quant_structure import TensorSpec
from validator.evaluation.quant_structure import check_mixed_submission
from validator.evaluation.quant_structure import expected_mixed_base
from validator.evaluation.quant_structure import mixed_submission_failure
from validator.evaluation.quant_structure import packed_layout


FIXTURES = Path(__file__).parent / "fixtures" / "quant_headers"
MIXED_3_0 = QuantMixedFormat.MIXED_3_0.spec()


def _fmt(bits: int, group_size: int = 128, symmetric: bool = True) -> QuantFixedSpec:
    return QuantFixedSpec(weight_bits=bits, activation="bf16", group_size=group_size, symmetric=symmetric)


W2_SYM_G128 = _fmt(2)
W3_SYM_G128 = _fmt(3)
W4_SYM_G128 = _fmt(4)


def _base_header() -> TensorSet:
    return TensorSet(tensors=json.loads((FIXTURES / "base_header.json").read_text()))


def _base_config() -> dict:
    return json.loads((FIXTURES / "base_config.json").read_text())


def _base(spec: QuantMixedSpec = MIXED_3_0):
    return expected_mixed_base(_base_header(), _base_config(), spec)


def _submission(choose) -> TensorSet:
    """The base packed per layer in choose(prefix)'s format, everything else bf16 as the base stores it."""
    base = _base()
    tensors = {name: tensor for name, tensor in base.unquantised.tensors.items()}
    for prefix, (out_features, in_features) in base.linear.items():
        for suffix, tensor in packed_layout(out_features, in_features, choose(prefix)).items():
            tensors[f"{prefix}.{suffix}"] = tensor
    return TensorSet(tensors=tensors)


def _down_in_4_else_2(prefix: str) -> QuantFixedSpec:
    return W4_SYM_G128 if prefix.endswith("down_proj") else W2_SYM_G128


# ------------------------------------------------------------------------------------------------------------- the spec


def test_stored_bits_count_packed_weights_scales_and_zero_points():
    assert W4_SYM_G128.stored_bits(256, 1024) == 256 * 1024 * 4 + 256 * 8 * 16
    asym = _fmt(2, 64, symmetric=False)
    # 2-bit zero points pack 16 per int32 word along the output dimension, one row per group.
    assert asym.stored_bits(1000, 384) == 1000 * 24 * 32 + 1000 * 6 * 16 + 63 * 6 * 32


def test_stored_bits_match_the_packed_layout_tensors():
    for layer_format in MIXED_3_0.layer_formats():
        layout = packed_layout(896, 4864, layer_format)
        bits = {"I32": 32, "BF16": 16}
        counted = sum(bits[t.dtype] * t.shape[0] * t.shape[1] for name, t in layout.items() if name != "weight_shape")
        assert layer_format.stored_bits(896, 4864) == counted


def test_the_mixed_spec_allows_every_2_3_4_bit_int_format_with_bf16_activations():
    formats = MIXED_3_0.layer_formats()
    assert len(formats) == 18 and len(set(formats)) == 18
    assert {f.weight_bits for f in formats} == {2, 3, 4} and {f.group_size for f in formats} == {32, 64, 128}
    assert MIXED_3_0.allows(QuantFormat.W2A16_ASYM_G32.spec())
    assert not MIXED_3_0.allows(QuantFormat.W4A8_FP8_G128.spec())


def test_the_budgets_are_2_5_3_0_and_3_5():
    assert [f.spec().max_bits_per_weight for f in QuantMixedFormat] == [2.5, 3.0, 3.5]
    assert [f.spec().name for f in QuantMixedFormat] == [f.value for f in QuantMixedFormat]


def test_a_stored_spec_parses_back_to_its_own_kind():
    adapter = TypeAdapter(QuantTaskSpec)
    fixed = QuantFormat.W3A16_SYM_G128.spec()
    assert adapter.validate_json(fixed.model_dump_json()) == fixed
    assert adapter.validate_python(json.loads(MIXED_3_0.model_dump_json())) == MIXED_3_0
    assert quant_format_of(MIXED_3_0) == QuantMixedFormat.MIXED_3_0
    assert quant_format_of(fixed) == QuantFormat.W3A16_SYM_G128
    assert quant_format_of(None) is None


# ------------------------------------------------------------------------------------------------- the shard headers


def test_an_honest_mix_under_budget_passes_and_reports_each_layer():
    failure, layout = check_mixed_submission(_submission(_down_in_4_else_2), _base(), MIXED_3_0)

    assert failure is None
    assert layout.layer_formats["model.layers.0.mlp.down_proj"] == W4_SYM_G128
    assert layout.layer_formats["model.layers.0.self_attn.q_proj"] == W2_SYM_G128
    assert 2.125 < layout.bits_per_weight < 3.0


def test_the_embedding_and_lm_head_are_not_counted():
    base = _base()
    assert not any("embed_tokens" in prefix or prefix == "lm_head" for prefix in base.linear)
    _, layout = check_mixed_submission(_submission(lambda prefix: W2_SYM_G128), base, MIXED_3_0)
    assert layout.bits_per_weight == pytest.approx(2 + 16 / 128)


def test_over_budget_fails_with_the_average():
    failure, layout = check_mixed_submission(_submission(lambda prefix: W4_SYM_G128), _base(), MIXED_3_0)

    assert failure == "structural: 4.1250 bits per weight, over the 3.0 budget"
    assert layout.bits_per_weight == pytest.approx(4.125)


def test_exactly_on_budget_passes():
    # Every layer 2-bit asym g32 is 2 + 16/32 + 2/32 = 2.5625 bpw, over 2.5; sym g32 is exactly 2.5.
    spec = QuantMixedFormat.MIXED_2_5.spec()
    failure, layout = check_mixed_submission(_submission(lambda prefix: _fmt(2, 32)), _base(spec), spec)
    assert failure is None and layout.bits_per_weight == 2.5
    failure, _ = check_mixed_submission(_submission(lambda prefix: _fmt(2, 32, symmetric=False)), _base(spec), spec)
    assert failure is not None and "over the 2.5 budget" in failure


def test_split_fused_layers_fail():
    def split_qkv(prefix: str) -> QuantFixedSpec:
        return W3_SYM_G128 if prefix.endswith("k_proj") else W2_SYM_G128

    failure, _ = check_mixed_submission(_submission(split_qkv), _base(), MIXED_3_0)

    assert failure.startswith("structural: fused layers differ in format:")
    assert "k_proj=W3A16-sym-g128" in failure


def test_split_gate_up_fails_but_down_proj_is_free():
    def split_gate_up(prefix: str) -> QuantFixedSpec:
        return W3_SYM_G128 if prefix.endswith("up_proj") else W2_SYM_G128

    failure, _ = check_mixed_submission(_submission(split_gate_up), _base(), MIXED_3_0)
    assert failure is not None and "gate_proj" in failure


def test_a_bf16_layer_fails():
    tensors = dict(_submission(_down_in_4_else_2).tensors)
    prefix = "model.layers.0.mlp.down_proj"
    for suffix in ("weight_packed", "weight_scale", "weight_shape"):
        del tensors[f"{prefix}.{suffix}"]
    tensors[f"{prefix}.weight"] = TensorSpec(dtype="BF16", shape=[896, 4864])

    failure, _ = check_mixed_submission(TensorSet(tensors=tensors), _base(), MIXED_3_0)

    assert failure.startswith("structural: 1 layers are in no allowed mixed-3.0bpw format, e.g. model.layers.0.mlp.down_proj")


def test_an_extra_tensor_on_a_layer_fails():
    tensors = dict(_submission(_down_in_4_else_2).tensors)
    tensors["model.layers.0.mlp.down_proj.weight_g_idx"] = TensorSpec(dtype="I32", shape=[4864])

    failure, _ = check_mixed_submission(TensorSet(tensors=tensors), _base(), MIXED_3_0)
    assert failure is not None and "no allowed" in failure


def test_a_changed_norm_fails_like_the_fixed_check():
    tensors = dict(_submission(_down_in_4_else_2).tensors)
    tensors["model.norm.weight"] = TensorSpec(dtype="F32", shape=[896])

    failure, _ = check_mixed_submission(TensorSet(tensors=tensors), _base(), MIXED_3_0)
    assert failure.startswith("structural: first mismatch model.norm.weight")


def test_a_group_size_the_layer_cannot_take_is_skipped():
    spec = MIXED_3_0
    assert quant_structure.layer_format_of(packed_layout(64, 96, _fmt(2, 32)), 64, 96, spec) == _fmt(2, 32)
    assert quant_structure.layer_format_of({}, 64, 96, spec) is None


# ------------------------------------------------------------------------------------------------------- config.json


def _group(targets, bits, group_size=128, symmetric=True, **weights) -> dict:
    return {
        "targets": targets,
        "weights": {
            "type": "int",
            "strategy": "group",
            "num_bits": bits,
            "group_size": group_size,
            "symmetric": symmetric,
            "actorder": None,
            "scale_dtype": "torch.bfloat16",
            **weights,
        },
        "input_activations": None,
        "output_activations": None,
        "format": "pack-quantized",
    }


def _config(*groups) -> dict:
    return {
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "ignore": ["lm_head"],
            "kv_cache_scheme": None,
            "config_groups": {f"group_{i}": group for i, group in enumerate(groups)},
        }
    }


MODULES = [
    f"model.layers.{i}.{proj}"
    for i in range(2)
    for proj in (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    )
]


def test_a_regex_group_overrides_the_linear_default():
    config = _config(_group(["re:.*mlp\\.down_proj$"], 4), _group(["Linear"], 2))

    failure, formats = mixed_layer_formats(config, MIXED_3_0, MODULES)

    assert failure is None
    assert formats["model.layers.1.mlp.down_proj"] == W4_SYM_G128
    assert formats["model.layers.1.mlp.up_proj"] == W2_SYM_G128
    assert quant_config_failure(config, MIXED_3_0) is None


def test_exact_names_resolve_without_a_default():
    config = _config(_group(MODULES[:7], 3), _group(MODULES[7:], 2, 64, False))

    failure, formats = mixed_layer_formats(config, MIXED_3_0, MODULES)

    assert failure is None
    assert formats[MODULES[0]] == W3_SYM_G128 and formats[MODULES[-1]] == _fmt(2, 64, False)


def test_a_layer_named_by_two_groups_fails():
    config = _config(_group(["re:.*down_proj"], 4), _group(["re:.*layers\\.0\\..*"], 3), _group(["Linear"], 2))

    failure, _ = mixed_layer_formats(config, MIXED_3_0, MODULES)
    assert failure == "model.layers.0.mlp.down_proj is named by 2 config groups; name each layer in at most one"


def test_an_uncovered_layer_fails():
    failure, _ = mixed_layer_formats(_config(_group(["re:.*proj$"], 3)), MIXED_3_0, MODULES + ["model.layers.0.mlp.fc"])
    assert failure == "1 layers are in no config group, e.g. ['model.layers.0.mlp.fc']"


def test_two_linear_defaults_fail():
    failure, _ = mixed_layer_formats(_config(_group(["Linear"], 3), _group(["Linear"], 2)), MIXED_3_0, MODULES)
    assert failure == "only one config group may target 'Linear'"


@pytest.mark.parametrize(
    ("group", "expected"),
    [
        (_group(["Linear"], 8), "config_groups.group_0.weights is W8A16-sym-g128, not a mixed-3.0bpw layer format"),
        (_group(["Linear"], 4, 16), "config_groups.group_0.weights is not an int format"),
        (_group(["Linear"], 4, actorder="group"), "config_groups.group_0.weights.actorder is 'group', expected None"),
        (_group([], 4), "config_groups.group_0.targets must be a non-empty list of strings"),
        (_group(["re:("], 4), "config_groups.group_0.targets pattern 're:(' does not compile"),
        (_group(["re:" + "(" * 3000 + ")" * 3000], 4), "config_groups.group_0.targets pattern is over 512 characters"),
        (
            _group(["re:a{99999999999999999999}"], 4),
            "config_groups.group_0.targets pattern 're:a{99999999999999999999}' does not compile",
        ),
        (_group(["Linear"] * 513, 4), "config_groups.group_0.targets has over 512 entries"),
        (_group(["re:(a|ab)*"], 4), "config_groups.group_0.targets pattern 're:(a|ab)*' repeats a group"),
        (_group(["re:([a-z_.0-9]+)+!"], 4), "config_groups.group_0.targets pattern 're:([a-z_.0-9]+)+!' repeats a group"),
        (
            _group(["re:(?=.*qkv_proj)((([a-z_.0-9])+)+)+!"], 4),
            "config_groups.group_0.targets pattern 're:(?=.*qkv_proj)((([a-z_.0-9])+)+)+!' uses assert",
        ),
        (_group(["re:(?<!x)q_proj"], 4), "config_groups.group_0.targets pattern 're:(?<!x)q_proj' uses assert_not"),
        (_group(["re:(?P<a>q)(?P=a)"], 4), "config_groups.group_0.targets pattern 're:(?P<a>q)(?P=a)' uses groupref"),
        (
            _group(["re:.*.*.*.*q"], 4),
            "config_groups.group_0.targets pattern 're:.*.*.*.*q' has 4 repeats and alternations (at most 3)",
        ),
        (
            _group(["re:(ab|cd)(ab|cd)(ab|cd)(ab|cd)"], 4),
            "config_groups.group_0.targets pattern 're:(ab|cd)(ab|cd)(ab|cd)(ab|cd)' has 4 repeats and alternations",
        ),
        (_group(["re:" + "(|)" * 40 + "!"], 4), "config_groups.group_0.targets pattern 're:(|)(|)"),
        (_group(["re:" + "(a|a)" * 40 + "!"], 4), "config_groups.group_0.targets pattern 're:(a|a)(a|a)"),
        (_group(["re:abc(?i)"], 4), "config_groups.group_0.targets pattern 're:abc(?i)' has inline flags '(?i)'"),
        (_group(["re:^(?!.*lm_head).*$"], 4), "config_groups.group_0.targets pattern 're:^(?!.*lm_head).*$' uses assert_not"),
        (_group(["re:.*(q_proj|k_proj)?$"], 4), "config_groups.group_0.targets pattern 're:.*(q_proj|k_proj)?$' repeats a group"),
        (_group([f"re:.*layers\\.{i}\\..*" for i in range(33)], 4), "config has 33 're:' targets (at most 32)"),
        (
            {**_group(["Linear"], 4), "input_activations": {"num_bits": 8}},
            "config_groups.group_0.input_activations must be null for W4A16-sym-g128",
        ),
    ],
)
def test_a_bad_group_fails(group, expected):
    failure = quant_config_failure(_config(group), MIXED_3_0)
    assert failure is not None and failure.startswith(expected)


@pytest.mark.parametrize(
    "pattern",
    [
        "re:.*mlp\\.down_proj$",
        "re:model\\.layers\\.([0-9]|1[0-5])\\.mlp\\..*",
        "re:.*\\.(q|k|v)_proj$",
        "re:[^.]+\\.layers\\.\\d+\\.self_attn\\..*?",
        "re:(?i)model.*",
        "re:(model\\.)?layers\\..*",
        "re:(?:model\\.)?layers\\.\\d+\\..*",
        "re:.*\\.(gate|up|down)_proj$",
    ],
)
def test_ordinary_patterns_are_allowed(pattern):
    assert quant_config_failure(_config(_group([pattern], 4), _group(["Linear"], 2)), MIXED_3_0) is None


@pytest.mark.parametrize(
    "pattern",
    ["re:" + "(|)" * 40 + "!", "re:" + "(a|a)" * 40 + "!", "re:.*?.*?.*?[!]$", "re:(.*?|x)(.*?|y)(.*?|z)[!]$"],
)
def test_no_allowed_or_rejected_pattern_is_slow_on_long_names(pattern):
    """Rejected patterns never reach a matcher; allowed ones stay fast on fused and class names, which only vLLM sees."""
    config = _config(_group([pattern] * 32, 4), _group(["Linear"], 2))
    names = MODULES + ["model.layers.10.self_attn.qkv_proj" * 3, "MergedColumnParallelLinear" * 3]
    start = time.monotonic()
    if quant_config_failure(config, MIXED_3_0) is None:
        mixed_layer_formats(config, MIXED_3_0, names)
    assert time.monotonic() - start < 2


def test_an_unknown_bare_target_fails():
    failure, _ = mixed_layer_formats(_config(_group(["Attention"], 3), _group(["Linear"], 2)), MIXED_3_0, MODULES)
    assert failure == "target 'Attention' is not 'Linear', a 're:' pattern or a quantised layer name"


def test_the_fixed_track_still_wants_exactly_one_group():
    config = _config(_group(["Linear"], 3), _group(["re:.*down_proj"], 3))
    assert quant_config_failure(config, W3_SYM_G128) == "quantization_config.config_groups must hold exactly one group"


def test_a_config_that_disagrees_with_the_weights_is_named():
    stored = {"a.q_proj": W2_SYM_G128, "a.down_proj": W4_SYM_G128}
    assert mixed_config_mismatch(dict(stored), stored) is None
    assert mixed_config_mismatch({"a.q_proj": W2_SYM_G128, "a.down_proj": W2_SYM_G128}, stored) == (
        "config does not match the weights in 1 layers: a.down_proj config W2A16-sym-g128 weights W4A16-sym-g128"
    )


def test_the_bounded_resolution_matches_the_direct_one():
    config = _config(_group(["re:.*mlp\\.down_proj$"], 4), _group(["Linear"], 2))
    assert mixed_layer_formats_bounded(config, MIXED_3_0, MODULES, 10) == mixed_layer_formats(config, MIXED_3_0, MODULES)


def test_a_slow_resolution_times_out_as_a_fail(monkeypatch):
    """The allowed pattern subset cannot backtrack badly; the timeout is the second guard, tested with a stand-in."""
    monkeypatch.setattr(quant_config_check, "mixed_layer_formats", lambda *args: time.sleep(30))
    config = _config(_group(["re:.*mlp\\.down_proj$"], 4), _group(["Linear"], 2))
    failure, formats = mixed_layer_formats_bounded(config, MIXED_3_0, MODULES, 0.5)
    assert failure == "config targets took over 0.5s to resolve" and formats == {}


def test_a_failed_fork_is_raised_not_scored(monkeypatch):
    def no_fork(self):
        raise OSError("Resource temporarily unavailable")

    monkeypatch.setattr(multiprocessing.get_context("fork").Process, "start", no_fork)
    config = _config(_group(["re:.*mlp\\.down_proj$"], 4), _group(["Linear"], 2))
    with pytest.raises(OSError):
        mixed_layer_formats_bounded(config, MIXED_3_0, MODULES, 5)


def _hub_lists_config(monkeypatch, size):
    """quant_structure.HfApi listing config.json at size bytes (no listing when size is None)."""
    listed = [] if size is None else [SimpleNamespace(size=size)]

    def get_paths_info(repo, paths):
        assert (repo, paths) == ("org/repo", ["config.json"])
        return listed

    monkeypatch.setattr(quant_structure, "HfApi", lambda token=None: SimpleNamespace(get_paths_info=get_paths_info))


def test_an_oversized_config_fails_before_the_download(monkeypatch):
    _hub_lists_config(monkeypatch, quant_structure.vcst.QUANT_CONFIG_MAX_BYTES + 1)

    def download(*args, **kwargs):
        raise AssertionError("downloaded an oversized config.json")

    monkeypatch.setattr(quant_structure, "hf_hub_download", download)
    with pytest.raises(quant_structure.StructuralMismatch, match="over the"):
        quant_structure.fetch_model_config("org/repo")


def test_a_config_json_folder_is_a_scored_fail(monkeypatch):
    folder = [SimpleNamespace(path="config.json")]
    monkeypatch.setattr(quant_structure, "HfApi", lambda token=None: SimpleNamespace(get_paths_info=lambda repo, paths: folder))
    with pytest.raises(quant_structure.StructuralMismatch, match="not a file"):
        quant_structure.fetch_model_config("org/repo")


def test_a_hub_error_reading_the_size_is_retried_not_scored(monkeypatch):
    def down(repo, paths):
        raise OSError("503 Service Unavailable")

    monkeypatch.setattr(quant_structure, "HfApi", lambda token=None: SimpleNamespace(get_paths_info=down))
    with pytest.raises(quant_structure.StructuralCheckUnavailable):
        quant_structure.fetch_model_config("org/repo")


def test_a_repo_without_config_is_a_scored_fail(monkeypatch):
    _hub_lists_config(monkeypatch, None)
    with pytest.raises(quant_structure.StructuralMismatch, match="no config.json"):
        quant_structure.fetch_model_config("org/repo")


def test_a_config_that_grew_after_the_size_read_is_a_scored_fail(monkeypatch, tmp_path):
    _hub_lists_config(monkeypatch, 2)
    path = tmp_path / "config.json"
    path.write_text(" " * (quant_structure.vcst.QUANT_CONFIG_MAX_BYTES + 1) + "{}")
    monkeypatch.setattr(quant_structure, "hf_hub_download", lambda repo, name, token=None: str(path))
    with pytest.raises(quant_structure.StructuralMismatch, match="over the"):
        quant_structure.fetch_model_config("org/repo")


def test_a_deeply_nested_config_is_a_scored_fail(monkeypatch, tmp_path):
    _hub_lists_config(monkeypatch, 2)
    path = tmp_path / "config.json"
    path.write_text("[" * 200_000 + "]" * 200_000)
    monkeypatch.setattr(quant_structure, "hf_hub_download", lambda repo, name, token=None: str(path))
    monkeypatch.setattr(quant_structure.vcst, "QUANT_CONFIG_MAX_BYTES", 1 << 30)
    with pytest.raises(quant_structure.StructuralMismatch, match="not JSON"):
        quant_structure.fetch_model_config("org/repo")


# --------------------------------------------------------------------------------------------------- the hub wrapper


@pytest.fixture
def hub(monkeypatch):
    state = SimpleNamespace(tensors=_submission(_down_in_4_else_2), config=None)
    monkeypatch.setattr(quant_structure, "fetch_tensor_set", lambda repo, token=None: state.tensors)
    monkeypatch.setattr(quant_structure, "fetch_model_config", lambda repo, token=None: state.config)
    return state


def _all_modules() -> list[str]:
    return list(_base().linear)


async def test_a_submission_whose_config_matches_its_weights_passes(hub):
    hub.config = _config(_group(["re:.*mlp\\.down_proj$"], 4), _group(["Linear"], 2))
    assert await mixed_submission_failure("org/repo", _base(), MIXED_3_0) is None


async def test_a_config_claiming_another_format_than_the_weights_fails(hub):
    hub.config = _config(_group(["Linear"], 2))

    failure = await mixed_submission_failure("org/repo", _base(), MIXED_3_0)

    assert failure.startswith("structural: quantization_config: config does not match the weights in 24 layers")


async def test_header_failures_come_before_the_config(hub):
    hub.tensors = _submission(lambda prefix: W4_SYM_G128)
    hub.config = {}
    failure = await mixed_submission_failure("org/repo", _base(), MIXED_3_0)
    assert "over the 3.0 budget" in failure


async def test_a_missing_config_is_a_scored_fail(hub, monkeypatch):
    def no_config(repo, token=None):
        raise quant_structure.StructuralMismatch("no config.json")

    monkeypatch.setattr(quant_structure, "fetch_model_config", no_config)
    assert await mixed_submission_failure("org/repo", _base(), MIXED_3_0) == "structural: no config.json"


async def test_a_failed_fork_is_retried_not_scored(hub, monkeypatch):
    def no_fork(*args):
        raise OSError("Resource temporarily unavailable")

    hub.config = _config(_group(["re:.*mlp\\.down_proj$"], 4), _group(["Linear"], 2))
    monkeypatch.setattr(quant_structure, "mixed_layer_formats_bounded", no_fork)
    with pytest.raises(quant_structure.StructuralCheckUnavailable):
        await mixed_submission_failure("org/repo", _base(), MIXED_3_0)
