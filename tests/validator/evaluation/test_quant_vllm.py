import importlib
import json
import sys
from pathlib import Path

import pytest

import validator.evaluation.constants as vcst
from core.models.quant_models import LAUNCH_QUANT_FORMATS
from core.models.quant_models import QuantFormat
from core.models.quant_models import QuantMixedFormat
from tests.validator.evaluation import fake_vllm
from validator.evaluation.errors import EVALUATION_ERROR_RESULT_KEY
from validator.evaluation.evaluators import quant
from validator.evaluation.quant_loss import QuantKernelMismatch


W3A16 = QuantFormat.W3A16_ASYM_G128.spec()
W4A16 = QuantFormat.W4A16_SYM_G128.spec()
W2A16 = QuantFormat.W2A16_ASYM_G64.spec()
W4A8_FP8 = QuantFormat.W4A8_FP8_G128.spec()
HUMMING = vcst.QUANT_EXPECTED_KERNEL_CLASSES[QuantFormat.W3A16_ASYM_G128]
MACHETE = vcst.QUANT_EXPECTED_KERNEL_CLASSES[QuantFormat.W4A16_SYM_G128]
SCORER_MODULES = ("validator.evaluation.quant_vllm", "validator.evaluation.evaluators.single_quant")


def _honest_w3():
    return fake_vllm.quantised(
        name="CompressedTensorsWNA16", kernel="HummingLinearKernel", bits=3, group_size=128, symmetric=False
    )


def _model(**overrides) -> dict:
    """A two-layer decoder as vLLM 0.31 loads an honest W3A16 checkpoint, plus the lm_head."""
    modules = {
        f"model.layers.{i}.{proj}": _honest_w3()
        for i in range(2)
        for proj in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj")
    }
    modules["lm_head"] = fake_vllm.ParallelLMHead()
    modules.update(overrides)
    return modules


@pytest.fixture
def heuristics():
    """Stand-in for humming.tune._get_heuristics_config: stream-K on, in both return shapes."""

    def get_heuristics_config(layer_config, shape_m=None):
        if isinstance(shape_m, int):
            return {"block_shape": [64, 128, 64], "use_stream_k": True}
        return [(16, 32, {"use_stream_k": True}), (32, 64, {"use_stream_k": True})]

    return get_heuristics_config


@pytest.fixture
def quant_vllm(monkeypatch, heuristics):
    """quant_vllm imported fresh against the fakes; dropped again so no other test sees it."""
    for name, module in fake_vllm.fake_modules(heuristics).items():
        monkeypatch.setitem(sys.modules, name, module)
    for name in SCORER_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    for name in vcst.QUANT_VLLM_ENV:
        monkeypatch.setenv(name, "1")
    yield importlib.import_module("validator.evaluation.quant_vllm")
    for name in SCORER_MODULES:
        sys.modules.pop(name, None)


def test_vllm_env_is_set_in_process_on_import(quant_vllm):
    assert all(quant_vllm.os.environ[name] == value for name, value in vcst.QUANT_VLLM_ENV.items())


def test_honest_layers_pass_and_report_kernels(quant_vllm):
    kernels = quant_vllm.checked_kernel_classes(fake_vllm.FakeLLM(_model()), W3A16, HUMMING)

    assert len(kernels) == 8
    assert set(kernels.values()) == {"HummingLinearKernel"}
    assert "lm_head" not in kernels


def _mismatch(quant_vllm, modules, spec=W3A16, expected=HUMMING) -> str:
    with pytest.raises(QuantKernelMismatch) as exc_info:
        quant_vllm.checked_kernel_classes(fake_vllm.FakeLLM(modules), spec, expected)
    return str(exc_info.value)


def test_bf16_mlps_are_offenders(quant_vllm):
    bf16_mlps = {
        f"model.layers.{i}.{proj}": fake_vllm.unquantised() for i in range(2) for proj in ("mlp.gate_up_proj", "mlp.down_proj")
    }

    reason = _mismatch(quant_vllm, _model(**bf16_mlps))

    assert reason.startswith("4 of 8 linear layers are not W3A16-asym-g128")
    assert "('model.layers.0.mlp.gate_up_proj', 'unquantised (UnquantizedLinearMethod)')" in reason


def test_fully_unquantised_model_fails(quant_vllm):
    reason = _mismatch(quant_vllm, {"model.layers.0.mlp.down_proj": fake_vllm.unquantised()})

    assert "1 of 1 linear layers" in reason


@pytest.mark.parametrize(
    ("scheme_args", "loaded"),
    [
        ({"bits": 6}, "W6 g128"),
        ({"bits": 2, "group_size": 64}, "W2 g64"),
        ({"symmetric": True}, "symmetric=True"),
    ],
    ids=["w6-as-w3", "w2-g64-as-w3", "symmetric-as-asym"],
)
def test_humming_layers_in_another_format_are_offenders(quant_vllm, scheme_args, loaded):
    args = {"name": "CompressedTensorsWNA16", "kernel": "HummingLinearKernel", "bits": 3, "group_size": 128, "symmetric": False}
    impostor = fake_vllm.quantised(**{**args, **scheme_args})

    reason = _mismatch(quant_vllm, _model(**{"model.layers.1.mlp.down_proj": impostor}))

    assert "1 of 8" in reason
    assert loaded in reason


def test_w4a8_int8_through_machete_is_not_w4a16(quant_vllm):
    int8 = {
        "model.layers.0.mlp.down_proj": fake_vllm.quantised(
            name="CompressedTensorsWNA8Int", kernel="MacheteLinearKernel", bits=4, group_size=128, symmetric=True
        )
    }

    assert "activation=int8" in _mismatch(quant_vllm, int8, spec=W4A16, expected=MACHETE)


def test_w4a8_fp8_layers_match_their_spec(quant_vllm):
    fp8 = {
        "model.layers.0.mlp.down_proj": fake_vllm.quantised(
            name="CompressedTensorsW4A8Fp8", kernel="CutlassW4A8LinearKernel", bits=4, group_size=128, symmetric=True
        )
    }
    expected = vcst.QUANT_EXPECTED_KERNEL_CLASSES[QuantFormat.W4A8_FP8_G128]

    assert quant_vllm.checked_kernel_classes(fake_vllm.FakeLLM(fp8), W4A8_FP8, expected) == {
        "model.layers.0.mlp.down_proj": "CutlassW4A8LinearKernel"
    }


def test_right_format_on_an_unexpected_kernel_fails(quant_vllm):
    exllama = {
        "model.layers.0.mlp.down_proj": fake_vllm.quantised(
            name="CompressedTensorsWNA16", kernel="ExllamaLinearKernel", bits=4, group_size=128, symmetric=True
        )
    }

    assert "unexpected kernels" in _mismatch(quant_vllm, exllama, spec=W4A16, expected=MACHETE)


def test_unknown_scheme_is_an_offender_not_a_crash(quant_vllm):
    bare = fake_vllm.LinearBase("CompressedTensorsLinearMethod", type("CompressedTensorsW8A8Fp8", (), {})())

    reason = _mismatch(quant_vllm, {"model.layers.0.mlp.down_proj": bare})

    assert "CompressedTensorsW8A8Fp8 WNone gNone symmetric=None activation=unknown" in reason


def test_freeform_reports_without_checking(quant_vllm):
    decoded = {"model.layers.0.mlp.down_proj": fake_vllm.unquantised()}

    assert quant_vllm.checked_kernel_classes(fake_vllm.FakeLLM(decoded), None, None) == {}


def test_kernels_are_read_through_public_apply_model(quant_vllm):
    calls = []

    class RecordingLLM(fake_vllm.FakeLLM):
        def apply_model(self, func):
            calls.append(func)
            return super().apply_model(func)

    quant_vllm.collect_linear_layers(RecordingLLM(_model()))

    assert len(calls) == 1
    assert not hasattr(quant_vllm, "_LOADED_MODEL_PATHS")


def test_launch_formats_map_to_expected_kernels(quant_vllm):
    assert {f: quant_vllm.expected_kernels_for(f.spec()) for f in QuantFormat} == {
        QuantFormat.W4A16_SYM_G128: frozenset({"MacheteLinearKernel", "MarlinLinearKernel"}),
        QuantFormat.W4A8_FP8_G128: frozenset({"CutlassW4A8LinearKernel", "HummingLinearKernel"}),
        QuantFormat.W3A16_ASYM_G128: frozenset({"HummingLinearKernel"}),
        QuantFormat.W3A16_SYM_G128: frozenset({"HummingLinearKernel"}),
        QuantFormat.W2A16_ASYM_G128: frozenset({"HummingLinearKernel"}),
        QuantFormat.W2A16_ASYM_G64: frozenset({"HummingLinearKernel"}),
        QuantFormat.W2A16_SYM_G64: frozenset({"HummingLinearKernel"}),
        QuantFormat.W2A16_ASYM_G32: frozenset({"HummingLinearKernel"}),
    }


def test_every_quant_format_has_an_expected_kernel(quant_vllm):
    assert set(vcst.QUANT_EXPECTED_KERNEL_CLASSES) == set(QuantFormat)
    assert quant_vllm.expected_kernels_for(W2A16) == frozenset({"HummingLinearKernel"})


def test_honest_w2a16_layers_pass(quant_vllm):
    w2 = fake_vllm.quantised(name="CompressedTensorsWNA16", kernel="HummingLinearKernel", bits=2, group_size=64, symmetric=False)
    modules = _model(**{name: w2 for name in _model() if name != "lm_head"})

    assert quant_vllm.checked_kernel_classes(fake_vllm.FakeLLM(modules), W2A16, HUMMING)


MIXED = QuantMixedFormat.MIXED_3_0.spec()


def _layer(bits, group_size=128, symmetric=True, kernel=None):
    kernel = kernel or ("MacheteLinearKernel" if bits == 4 else "HummingLinearKernel")
    return fake_vllm.quantised(
        name="CompressedTensorsWNA16", kernel=kernel, bits=bits, group_size=group_size, symmetric=symmetric
    )


def _mixed_config(*groups) -> dict:
    def group(targets, bits):
        weights = dict(type="int", strategy="group", num_bits=bits, group_size=128, symmetric=True, actorder=None)
        return {"targets": targets, "weights": weights, "input_activations": None, "output_activations": None}

    return {
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "ignore": ["lm_head"],
            "kv_cache_scheme": None,
            "config_groups": {f"group_{i}": group(*g) for i, g in enumerate(groups)},
        }
    }


DOWN_IN_4 = _mixed_config(([name for name in _model() if name.endswith("down_proj")], 4), (["Linear"], 2))


def _mixed_model(**overrides):
    modules = _model(**{name: _layer(4 if name.endswith("down_proj") else 2) for name in _model() if name != "lm_head"})
    modules.update(overrides)
    return modules


def test_mixed_layers_loaded_as_configured_pass(quant_vllm):
    kernels = quant_vllm.checked_kernel_classes(fake_vllm.FakeLLM(_mixed_model()), MIXED, None, config_loader=lambda: DOWN_IN_4)

    assert kernels["model.layers.0.mlp.down_proj"] == "MacheteLinearKernel"
    assert kernels["model.layers.0.self_attn.qkv_proj"] == "HummingLinearKernel"


def test_a_mixed_layer_loaded_in_another_format_than_configured_fails(quant_vllm):
    modules = _mixed_model(**{"model.layers.1.mlp.gate_up_proj": _layer(3)})

    with pytest.raises(QuantKernelMismatch, match="1 of 8 linear layers are not as configured for mixed-3.0bpw"):
        quant_vllm.checked_kernel_classes(fake_vllm.FakeLLM(modules), MIXED, None, config_loader=lambda: DOWN_IN_4)


def test_a_fused_layer_whose_shards_are_configured_apart_fails(quant_vllm):
    k_proj = [name.replace("qkv_proj", "k_proj") for name in _model() if name.endswith("qkv_proj")]
    config = _mixed_config((k_proj, 3), (["Linear"], 2))

    with pytest.raises(QuantKernelMismatch, match="shards configured as"):
        quant_vllm.checked_kernel_classes(fake_vllm.FakeLLM(_mixed_model()), MIXED, None, config_loader=lambda: config)


def test_a_mixed_4_bit_g32_layer_on_marlin_passes(quant_vllm):
    # vLLM 0.31.0 on H100 runs 4-bit g32 on Marlin (g64/g128 on Machete).
    marlin = _layer(4, group_size=32, kernel="MarlinLinearKernel")
    modules = _mixed_model(**{name: marlin for name in _mixed_model() if name.endswith("down_proj")})
    config = DOWN_IN_4["quantization_config"]["config_groups"]
    g32 = {**config, "group_0": {**config["group_0"], "weights": {**config["group_0"]["weights"], "group_size": 32}}}
    config_g32 = {"quantization_config": {**DOWN_IN_4["quantization_config"], "config_groups": g32}}

    kernels = quant_vllm.checked_kernel_classes(fake_vllm.FakeLLM(modules), MIXED, None, config_loader=lambda: config_g32)

    assert kernels["model.layers.0.mlp.down_proj"] == "MarlinLinearKernel"


def test_a_mixed_layer_on_an_unexpected_kernel_fails(quant_vllm):
    modules = _mixed_model(**{"model.layers.0.mlp.down_proj": _layer(4, kernel="ExllamaLinearKernel")})

    with pytest.raises(QuantKernelMismatch, match="ran kernel ExllamaLinearKernel"):
        quant_vllm.checked_kernel_classes(fake_vllm.FakeLLM(modules), MIXED, None, config_loader=lambda: DOWN_IN_4)


def test_an_unquantised_mixed_layer_fails(quant_vllm):
    modules = _mixed_model(**{"model.layers.0.mlp.down_proj": fake_vllm.unquantised()})

    with pytest.raises(QuantKernelMismatch, match="unquantised"):
        quant_vllm.checked_kernel_classes(fake_vllm.FakeLLM(modules), MIXED, None, config_loader=lambda: DOWN_IN_4)


def test_a_base_that_stores_fused_layers_is_named_by_them(quant_vllm):
    """Phi-3 checkpoints store qkv_proj and gate_up_proj fused: a config naming those (which the precheck allows only
    for such a base) is checked against them, not against q/k/v shards the checkpoint never had."""
    fused = [name for name in _model() if name.endswith(("qkv_proj", "gate_up_proj"))]
    modules = _mixed_model(**{name: _layer(3) for name in fused})
    config = _mixed_config((fused, 3), (["Linear"], 2))
    config["quantization_config"]["config_groups"]["group_2"] = _mixed_config(
        ([name for name in _model() if name.endswith("down_proj")], 4)
    )["quantization_config"]["config_groups"]["group_0"]

    kernels = quant_vllm.checked_kernel_classes(fake_vllm.FakeLLM(modules), MIXED, None, config_loader=lambda: config)

    assert kernels["model.layers.0.self_attn.qkv_proj"] == "HummingLinearKernel"
    assert quant_vllm.unfused_names("a.qkv_proj", frozenset({"a.qkv_proj"})) == ["a.qkv_proj"]


def test_mixed_precision_expects_the_kernels_of_every_allowed_width(quant_vllm):
    assert quant_vllm.expected_kernels_for(MIXED) == frozenset(
        {"HummingLinearKernel", "MacheteLinearKernel", "MarlinLinearKernel"}
    )
    assert quant_vllm.unfused_names("a.self_attn.qkv_proj") == ["a.self_attn.q_proj", "a.self_attn.k_proj", "a.self_attn.v_proj"]
    assert quant_vllm.unfused_names("a.mlp.down_proj") == ["a.mlp.down_proj"]


def test_stream_k_patch_forces_stream_k_off(quant_vllm):
    quant_vllm.disable_humming_stream_k()
    patched = quant_vllm.humming_tune._get_heuristics_config

    assert patched("layer", shape_m=16) == {"block_shape": [64, 128, 64], "use_stream_k": False}
    assert [entry[2]["use_stream_k"] for entry in patched("layer")] == [False, False]


def test_missing_stream_k_patch_target_raises(quant_vllm, monkeypatch):
    monkeypatch.delattr(quant_vllm.humming_tune, "_get_heuristics_config")

    with pytest.raises(RuntimeError, match="humming-kernels 0.1.16"):
        quant_vllm.disable_humming_stream_k()


@pytest.fixture
def single_quant(quant_vllm, monkeypatch, tmp_path):
    single_quant = importlib.import_module("validator.evaluation.evaluators.single_quant")
    monkeypatch.setattr(quant, "CONTAINER_EVAL_RESULTS_PATH", str(tmp_path / "evaluation_results.json"))
    monkeypatch.setattr(single_quant, "record_base_model_params", lambda _model: None)
    monkeypatch.setattr(single_quant, "input_model_kv_cache_bytes", lambda _model, _max_prompt_len: 7)
    dataset = tmp_path / "test.jsonl"
    dataset.write_text(json.dumps({"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}) + "\n")
    args = quant.QuantEvaluationArgs(
        dataset=str(dataset), original_model="org/base", repo="org/repo", quant_format=QuantFormat.W3A16_ASYM_G128
    )
    return single_quant, args


def test_run_patches_stream_k_before_scoring(single_quant, monkeypatch):
    module, args = single_quant
    order = []
    monkeypatch.setattr(module, "disable_humming_stream_k", lambda: order.append("patch"))

    def fake_evaluate_repo(**kwargs):
        order.append("evaluate")
        assert kwargs["quant_spec"] == W3A16
        return {"is_finetune": True, "eval_loss": 1.0}

    monkeypatch.setattr(module, "evaluate_repo", fake_evaluate_repo)

    module.run(args)

    assert order == ["patch", "evaluate"]
    assert quant.load_results() == {"org/repo": {"is_finetune": True, "eval_loss": 1.0}}


def test_missing_patch_target_is_an_evaluation_error_not_a_scored_fail(single_quant, monkeypatch):
    module, args = single_quant
    monkeypatch.delattr(sys.modules["humming.tune"], "_get_heuristics_config")
    monkeypatch.setattr(module, "evaluate_repo", lambda **_kwargs: pytest.fail("scored without the patch"))

    module.run(args)

    result = quant.load_results()["org/repo"]
    assert set(result) == {EVALUATION_ERROR_RESULT_KEY}
    assert "_get_heuristics_config is missing" in result[EVALUATION_ERROR_RESULT_KEY]


def test_the_reference_run_saves_under_its_key_with_no_spec(single_quant, monkeypatch):
    module, args = single_quant
    reference_args = args.model_copy(update={"quant_format": None, "result_key": vcst.QUANT_REFERENCE_RESULT_KEY})
    monkeypatch.setattr(module, "disable_humming_stream_k", lambda: None)

    def fake_evaluate_repo(**kwargs):
        assert kwargs["quant_spec"] is None
        return {"is_finetune": True, "eval_loss": 1.0}

    monkeypatch.setattr(module, "evaluate_repo", fake_evaluate_repo)

    module.run(reference_args)

    assert quant.load_results() == {vcst.QUANT_REFERENCE_RESULT_KEY: {"is_finetune": True, "eval_loss": 1.0}}


def test_a_reference_run_with_calibration_rows_saves_both_results_from_one_engine(single_quant, monkeypatch, tmp_path):
    module, args = single_quant
    calibration = tmp_path / "calibration.jsonl"
    calibration.write_text(json.dumps({"input_ids": [4, 5, 6, 7, 8], "labels": [-100, 5, 6, 7, 8]}) + "\n")
    reference_args = args.model_copy(update={"quant_format": None, "calibration_dataset": str(calibration)})
    monkeypatch.setattr(module, "disable_humming_stream_k", lambda: None)
    engines = []

    def fake_evaluate_repo(**kwargs):
        engines.append(kwargs["engine_factory"]("org/repo"))
        assert [len(e.input_ids) for e in kwargs["examples"]] == [3]
        assert [len(e.input_ids) for e in kwargs["calibration_examples"]] == [5]
        return {"is_finetune": True, "eval_loss": 1.0, vcst.QUANT_CALIBRATION_REFERENCE_RESULT_KEY: {"eval_loss": 2.0}}

    monkeypatch.setattr(module, "evaluate_repo", fake_evaluate_repo)

    module.run(reference_args)

    assert quant.load_results() == {
        "org/repo": {"is_finetune": True, "eval_loss": 1.0},
        vcst.QUANT_CALIBRATION_REFERENCE_RESULT_KEY: {"eval_loss": 2.0},
    }
    # One engine, sized for the longest prompt of either set (plus the generated token).
    [engine] = engines
    assert engine.llm.kwargs["max_model_len"] == 6
    assert engine.llm.kwargs["kv_cache_memory_bytes"] == 7


def test_an_empty_calibration_set_is_an_evaluation_error(single_quant, monkeypatch, tmp_path):
    module, args = single_quant
    calibration = tmp_path / "calibration.jsonl"
    calibration.write_text("")
    monkeypatch.setattr(module, "disable_humming_stream_k", lambda: None)
    monkeypatch.setattr(module, "evaluate_repo", lambda **_kwargs: pytest.fail("scored without calibration rows"))

    module.run(args.model_copy(update={"calibration_dataset": str(calibration)}))

    assert set(quant.load_results()["org/repo"]) == {EVALUATION_ERROR_RESULT_KEY}


QWEN3_8B_KV = {"num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "hidden_size": 4096}


def _input_model_config(quant_vllm, monkeypatch, values=QWEN3_8B_KV) -> list:
    """The input model's config for the engine's KV sizing; returns the models it was read for."""
    reads = []

    def get_config(model, **kwargs):
        reads.append((model, kwargs))
        return fake_vllm.FakeHfConfig(values)

    monkeypatch.setattr(quant_vllm, "get_config", get_config)
    return reads


def test_the_engine_reads_only_weights_and_config_from_the_repo(quant_vllm):
    engine = quant_vllm.VllmPromptLogprobEngine("org/miner-repo", max_prompt_len=99, tokenizer="org/base", kv_cache_bytes=7)

    kwargs = engine.llm.kwargs
    assert kwargs["model"] == "org/miner-repo"
    assert kwargs["tokenizer"] == "org/base"
    assert (kwargs["tokenizer_mode"], kwargs["config_format"], kwargs["load_format"], kwargs["generation_config"]) == (
        "hf",
        "hf",
        "safetensors",
        "vllm",
    )
    assert kwargs["max_model_len"] == kwargs["max_num_batched_tokens"] == 100
    assert "chat_template" not in kwargs


def test_the_kv_cache_is_sized_for_one_sequence_of_the_input_model(quant_vllm, monkeypatch):
    reads = _input_model_config(quant_vllm, monkeypatch)

    kv_cache_bytes = quant_vllm.input_model_kv_cache_bytes("org/base", max_prompt_len=32767)
    engine = quant_vllm.VllmPromptLogprobEngine("org/miner-repo", 32767, "org/base", kv_cache_bytes)

    # The shape comes from the input model, never the submitted repo, and in HF format only.
    assert reads == [("org/base", {"trust_remote_code": False, "config_format": "hf"})]
    # Qwen3-8B: 2 (K, V) x 36 layers x 8 KV heads x 128 x 2 bytes = 147,456 bytes per token.
    expected = int(147_456 * (32_768 + vcst.QUANT_VLLM_KV_SLACK_TOKENS) * vcst.QUANT_VLLM_KV_HEADROOM)
    assert kv_cache_bytes == engine.llm.kwargs["kv_cache_memory_bytes"] == expected
    # Well under the ~73 GiB vLLM's default 0.92 share would take on an 80 GB H100.
    assert expected < 6 * 2**30


@pytest.mark.parametrize(
    ("config", "bytes_per_token"),
    [
        # head_dim missing: hidden_size // num_attention_heads.
        ({"num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "hidden_size": 64}, 2 * 2 * 2 * 16 * 2),
        # No num_key_value_heads: plain multi-head attention.
        ({"num_hidden_layers": 2, "num_attention_heads": 4, "hidden_size": 64}, 2 * 2 * 4 * 16 * 2),
        # Multimodal wrapper: the text model's shape.
        ({"text_config": QWEN3_8B_KV}, 147_456),
    ],
)
def test_one_sequence_kv_cache_bytes(quant_vllm, config, bytes_per_token):
    expected = int(bytes_per_token * (10 + vcst.QUANT_VLLM_KV_SLACK_TOKENS) * vcst.QUANT_VLLM_KV_HEADROOM)

    assert quant_vllm.one_sequence_kv_cache_bytes(config, 10) == expected


def test_a_config_without_the_attention_shape_keeps_vllms_default_kv_size(quant_vllm):
    assert quant_vllm.one_sequence_kv_cache_bytes({"model_type": "odd"}, 10) is None


def test_a_failed_kv_size_read_is_an_evaluation_error_and_builds_no_engine(single_quant, monkeypatch):
    module, args = single_quant
    monkeypatch.setattr(module, "disable_humming_stream_k", lambda: None)

    def unreachable_hub(_model, _max_prompt_len):
        raise OSError("hub unreachable")

    monkeypatch.setattr(module, "input_model_kv_cache_bytes", unreachable_hub)
    monkeypatch.setattr(module, "evaluate_repo", lambda **_kwargs: pytest.fail("scored without a KV size"))

    module.run(args)

    assert set(quant.load_results()["org/repo"]) == {EVALUATION_ERROR_RESULT_KEY}


def test_resolved_model_config_is_vllms_hf_view_of_that_file_alone(quant_vllm, monkeypatch):
    raw = {"model_type": "qwen2", "rms_norm_eps": 1e-06, "rope_theta": 1000000.0}
    calls = []

    def get_config(model, **kwargs):
        model_dir = Path(model)
        calls.append(([path.name for path in model_dir.iterdir()], json.loads((model_dir / "config.json").read_text()), kwargs))
        return fake_vllm.FakeHfConfig({"model_type": "qwen2", "rope_parameters": {"rope_theta": 1000000.0}})

    monkeypatch.setattr(quant_vllm, "get_config", get_config)

    assert quant_vllm.resolved_model_config(raw) == {"model_type": "qwen2", "rope_parameters": {"rope_theta": 1000000.0}}
    assert calls == [(["config.json"], raw, {"trust_remote_code": False, "config_format": "hf"})]


def test_run_checks_the_config_against_the_input_model_and_pins_its_tokenizer(single_quant, monkeypatch):
    """A miner's tokenizer files (a changed chat template, special tokens) never reach the engine: it is built
    with the input model's tokenizer, and the config is resolved against the input model."""
    module, args = single_quant
    monkeypatch.setattr(module, "disable_humming_stream_k", lambda: None)
    built = []
    monkeypatch.setattr(module, "VllmPromptLogprobEngine", lambda path, _max_len, tokenizer, _kv: built.append((path, tokenizer)))

    def fake_evaluate_repo(**kwargs):
        check = kwargs["config_check"]
        assert check.base_model == "org/base"
        assert check.resolve is module.resolved_model_config
        kwargs["engine_factory"]("org/repo")
        return {"is_finetune": True, "eval_loss": 1.0}

    monkeypatch.setattr(module, "evaluate_repo", fake_evaluate_repo)

    module.run(args)

    assert built == [("org/repo", "org/base")]


@pytest.mark.parametrize("quant_format", LAUNCH_QUANT_FORMATS, ids=lambda f: f.value)
def test_every_launch_format_passes_on_humming_and_rejects_a_neighbour(quant_vllm, quant_format):
    spec = quant_format.spec()

    def layer(symmetric=spec.symmetric, group_size=spec.group_size):
        return fake_vllm.quantised(
            name="CompressedTensorsWNA16",
            kernel="HummingLinearKernel",
            bits=spec.weight_bits,
            group_size=group_size,
            symmetric=symmetric,
        )

    modules = {name: layer() for name in _model() if name != "lm_head"}
    kernels = quant_vllm.checked_kernel_classes(fake_vllm.FakeLLM(modules), spec, quant_vllm.expected_kernels_for(spec))
    assert set(kernels.values()) == {"HummingLinearKernel"}
    for neighbour in (layer(symmetric=not spec.symmetric), layer(group_size=spec.group_size * 2)):
        mutated = {**modules, "model.layers.0.mlp.down_proj": neighbour}
        assert "1 of 8" in _mismatch(quant_vllm, mutated, spec=spec, expected=HUMMING)


def test_linear_attention_conv1d_is_not_checked(quant_vllm):
    # Gated DeltaNet blocks (Affine / Qwen3.5 hybrid): vLLM loads the short conv as a Linear layer, left bf16.
    model = _model(**{"model.layers.0.linear_attn.conv1d": fake_vllm.unquantised()})

    layers = quant_vllm.collect_linear_layers(fake_vllm.FakeLLM(model))

    assert "model.layers.0.linear_attn.conv1d" not in layers
    quant_vllm.assert_layers_match(layers, W3A16, HUMMING)


def test_an_unquantised_projection_still_fails(quant_vllm):
    model = _model(**{"model.layers.0.linear_attn.in_proj_qkvz": fake_vllm.unquantised()})

    with pytest.raises(QuantKernelMismatch, match="1 of 9 linear layers"):
        quant_vllm.assert_layers_match(quant_vllm.collect_linear_layers(fake_vllm.FakeLLM(model)), W3A16, HUMMING)


def test_gated_deltanet_fused_layers_unfuse_to_their_checkpoint_shards(quant_vllm):
    assert quant_vllm.unfused_names("m.layers.0.linear_attn.in_proj_qkvz") == [
        "m.layers.0.linear_attn.in_proj_qkv",
        "m.layers.0.linear_attn.in_proj_z",
    ]
    assert quant_vllm.unfused_names("m.layers.0.linear_attn.in_proj_ba") == [
        "m.layers.0.linear_attn.in_proj_b",
        "m.layers.0.linear_attn.in_proj_a",
    ]
