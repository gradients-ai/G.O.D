"""Quant model-pool shape filter and the seeded fixed-track format draw."""

import inspect
import json
import random

import pytest

import core.constants.credentials as credentials
from core.models.quant_models import LAUNCH_QUANT_FORMATS
from core.models.quant_models import QuantKind
from validator.tasks import quant_shapes
from validator.tasks.quant_shapes import filter_has_chat_template
from validator.tasks.quant_shapes import filter_quant_compatible
from validator.tasks.quant_shapes import quant_compatible
from validator.tasks.synthetics.scheduler import draw_quant_format


def _qwen2_1_5b(**overrides) -> dict:
    config = {
        "model_type": "qwen2",
        "hidden_size": 1536,
        "intermediate_size": 8960,
        "num_attention_heads": 12,
        "num_key_value_heads": 2,
        "head_dim": 128,
    }
    config.update(overrides)
    return config


def test_dense_qwen2_config_is_compatible():
    assert quant_compatible(_qwen2_1_5b()) is None


def test_head_dim_defaults_to_hidden_over_heads():
    config = _qwen2_1_5b()
    del config["head_dim"]
    assert quant_compatible(config) is None  # 1536 / 12 = 128, 2 kv heads -> 256


@pytest.mark.parametrize(
    ("overrides", "reason_fragment"),
    [
        ({"auto_map": {"AutoModel": "modeling_x.X"}}, "remote code"),
        ({"num_local_experts": 8}, "mixture-of-experts"),
        ({"model_type": "mamba"}, "model_type"),
        ({"intermediate_size": 8964}, "intermediate_size"),
        ({"num_key_value_heads": 3, "head_dim": 64}, "num_key_value_heads * head_dim=192"),
    ],
)
def test_incompatible_configs_give_a_reason(overrides, reason_fragment):
    reason = quant_compatible(_qwen2_1_5b(**overrides))
    assert reason is not None and reason_fragment in reason


def test_missing_shape_key_gives_a_reason():
    config = _qwen2_1_5b()
    del config["num_key_value_heads"]
    assert "missing" in quant_compatible(config)


async def test_filter_yields_only_compatible_models_and_skips_download_errors(monkeypatch, tmp_path):
    configs = {
        "org/dense": _qwen2_1_5b(),
        "org/moe": _qwen2_1_5b(num_experts=64),
        "org/also-dense": _qwen2_1_5b(model_type="llama"),
    }

    def fake_download(model_id, filename, token=None):
        if model_id == "org/gone":
            raise OSError("404")
        path = tmp_path / f"{model_id.replace('/', '--')}-{filename}"
        path.write_text(json.dumps(configs[model_id]))
        return str(path)

    monkeypatch.setattr(quant_shapes, "hf_hub_download", fake_download)

    async def models():
        for model_id in ("org/dense", "org/moe", "org/gone", "org/also-dense"):
            yield model_id

    assert [model_id async for model_id in filter_quant_compatible(models())] == ["org/dense", "org/also-dense"]


def test_filter_defaults_to_the_validator_hf_token():
    assert inspect.signature(filter_quant_compatible).parameters["token"].default is credentials.HUGGINGFACE_TOKEN


async def test_filter_accepts_an_explicit_none_token(monkeypatch, tmp_path):
    tokens = []

    def fake_download(model_id, filename, token=None):
        tokens.append(token)
        path = tmp_path / "config.json"
        path.write_text(json.dumps(_qwen2_1_5b()))
        return str(path)

    async def one_model():
        yield "org/gated"

    monkeypatch.setattr(quant_shapes, "hf_hub_download", fake_download)

    assert [model_id async for model_id in filter_quant_compatible(one_model(), token=None)] == ["org/gated"]
    assert tokens == [None]


async def test_chat_filter_yields_only_tokenizers_with_a_chat_template(monkeypatch):
    templates = {"org/instruct": "{{ messages }}", "org/base-no-template": None, "org/unreadable": None}
    calls = []

    def fake_read_chat_template(model_id, token=None):
        calls.append((model_id, token))
        return templates[model_id]

    monkeypatch.setattr(quant_shapes, "read_chat_template", fake_read_chat_template)

    async def models():
        for model_id in templates:
            yield model_id

    assert [model_id async for model_id in filter_has_chat_template(models(), token="hf_x")] == ["org/instruct"]
    assert calls == [(model_id, "hf_x") for model_id in templates]


async def test_chat_filter_reads_the_template_from_the_hub_tokenizer_files(monkeypatch, tmp_path):
    """No template anywhere (a base tokenizer) is skipped; a standalone chat_template.jinja or an inline string counts."""
    files = {
        ("org/jinja", "chat_template.jinja"): "{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}",
        ("org/inline", "tokenizer_config.json"): json.dumps({"chat_template": "{{ messages }}"}),
        ("org/base", "tokenizer_config.json"): json.dumps({"bos_token": "<s>"}),
    }

    def fake_download(model_id, filename, token=None):
        if (model_id, filename) not in files:
            raise OSError(f"404 {filename}")
        path = tmp_path / f"{model_id.replace('/', '--')}-{filename}"
        path.write_text(files[(model_id, filename)])
        return str(path)

    monkeypatch.setattr("core.tokenizer_utils.hf_hub_download", fake_download)

    async def models():
        for model_id in ("org/jinja", "org/base", "org/inline"):
            yield model_id

    assert [model_id async for model_id in filter_has_chat_template(models())] == ["org/jinja", "org/inline"]


def test_chat_filter_defaults_to_the_validator_hf_token():
    assert inspect.signature(filter_has_chat_template).parameters["token"].default is credentials.HUGGINGFACE_TOKEN


def test_format_draw_is_seeded_and_from_the_launch_set():
    first = draw_quant_format(random.Random(1))
    assert first == draw_quant_format(random.Random(1))
    assert first in LAUNCH_QUANT_FORMATS


def _gguf_config(architecture: str, model_type: str, **overrides) -> dict:
    return _qwen2_1_5b(architectures=[architecture], model_type=model_type, num_hidden_layers=28, vocab_size=151936, **overrides)


def test_gguf_supported_takes_the_gguf_architectures_and_names_why_not_for_the_rest():
    for architecture, model_type in (
        ("Qwen2ForCausalLM", "qwen2"),
        ("LlamaForCausalLM", "llama"),
        ("GraniteForCausalLM", "granite"),
        ("SmolLM3ForCausalLM", "smollm3"),
        ("Olmo2ForCausalLM", "olmo2"),
        ("Exaone4ForCausalLM", "exaone4"),
    ):
        assert quant_shapes.gguf_supported(_gguf_config(architecture, model_type)) is None
    phi3 = _gguf_config("Phi3ForCausalLM", "phi3", max_position_embeddings=4096, original_max_position_embeddings=4096)
    assert quant_shapes.gguf_supported(phi3) is None
    for architecture, model_type in (("Lfm2ForCausalLM", "lfm2"), ("FalconForCausalLM", "falcon")):
        assert "not supported for GGUF" in quant_shapes.gguf_supported(_gguf_config(architecture, model_type))
    assert quant_shapes.gguf_supported(_gguf_config("Qwen2ForCausalLM", "qwen2", attention_bias=True)) is not None
    assert quant_shapes.gguf_supported({"architectures": ["Qwen2ForCausalLM"]}) is not None


async def test_the_gguf_filter_skips_unsupported_and_unreadable_models(monkeypatch, tmp_path):
    configs = {
        "org/qwen": _gguf_config("Qwen2ForCausalLM", "qwen2"),
        "org/lfm2": _gguf_config("Lfm2ForCausalLM", "lfm2"),
        "org/llama": _gguf_config("LlamaForCausalLM", "llama"),
    }

    def fake_download(model_id, filename, token=None):
        if model_id == "org/gone":
            raise OSError("404")
        path = tmp_path / f"{model_id.replace('/', '--')}-{filename}"
        path.write_text(json.dumps(configs[model_id]))
        return str(path)

    monkeypatch.setattr(quant_shapes, "hf_hub_download", fake_download)

    async def models():
        for model_id in ("org/qwen", "org/lfm2", "org/gone", "org/llama"):
            yield model_id

    assert [model_id async for model_id in quant_shapes.filter_gguf_supported(models())] == ["org/qwen", "org/llama"]
    assert inspect.signature(quant_shapes.filter_gguf_supported).parameters["token"].default is credentials.HUGGINGFACE_TOKEN


@pytest.mark.parametrize("model_type, ok", [("granite", True), ("qwen3", True), ("llama", True), ("smollm3", True)])
def test_mlx_tasks_take_dense_types(model_type, ok):
    assert (quant_shapes.mlx_supported(_qwen2_1_5b(model_type=model_type)) is None) is ok


async def test_mlx_filter_keeps_granite_skips_download_errors(monkeypatch, tmp_path):
    configs = {"org/qwen": _qwen2_1_5b(model_type="qwen3"), "org/granite": _qwen2_1_5b(model_type="granite")}

    def fake_download(model_id, filename, token=None):
        if model_id == "org/gone":
            raise OSError("404")
        path = tmp_path / f"{model_id.replace('/', '--')}-{filename}"
        path.write_text(json.dumps(configs[model_id]))
        return str(path)

    monkeypatch.setattr(quant_shapes, "hf_hub_download", fake_download)

    async def models():
        for model_id in ("org/granite", "org/gone", "org/qwen"):
            yield model_id

    assert [model_id async for model_id in quant_shapes.filter_mlx_supported(models())] == ["org/granite", "org/qwen"]


ALL_KINDS = set(QuantKind)


@pytest.mark.parametrize(
    "model_type, kinds",
    [
        ("qwen3", ALL_KINDS),
        ("exaone4", ALL_KINDS),
        ("olmo2", ALL_KINDS),
        ("smollm3", ALL_KINDS),
        ("granite", ALL_KINDS),
        ("lfm2", {QuantKind.FREE}),
        ("falcon", set()),
    ],
)
def test_kinds_follow_the_per_type_lists(model_type, kinds):
    """The tested matrix: these dense types take every kind (GGUF on its derived rule)."""
    architectures = {"qwen3": ["Qwen3ForCausalLM"], "smollm3": ["SmolLM3ForCausalLM"]}.get(
        model_type, [f"{model_type.capitalize()}ForCausalLM"]
    )
    config = _qwen2_1_5b(model_type=model_type, architectures=architectures)
    config.update(_gguf_ready_extras())
    assert set(quant_shapes.quant_kinds_supported(config)) == kinds


def _gguf_ready_extras() -> dict:
    """Keys expected_gguf_base reads beyond the shape keys, for a plain dense config."""
    return {
        "num_hidden_layers": 2,
        "vocab_size": 1024,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": False,
    }


def test_free_skips_the_group_rule_the_packed_kinds_keep():
    config = _qwen2_1_5b(hidden_size=1000)
    assert quant_shapes.quant_kind_compatible(config, QuantKind.FREE) is None
    assert "not divisible" in quant_shapes.quant_kind_compatible(config, QuantKind.FIXED)
    assert "not divisible" in quant_compatible(config)


def test_kind_only_types_stay_out_of_the_shared_pools():
    """The shared pools also train text tasks, so a type tested only on the compression evaluator stays out of them."""
    assert quant_shapes.quant_kind_compatible(_qwen2_1_5b(model_type="exaone4"), QuantKind.FIXED) is None
    assert "not supported" in quant_compatible(_qwen2_1_5b(model_type="exaone4"))
    assert "mixture-of-experts" in quant_shapes.quant_kind_compatible(_qwen2_1_5b(num_experts=8), QuantKind.FREE)


async def test_the_kind_fit_check_names_a_kind_the_model_cannot_take(monkeypatch, tmp_path):
    configs = {
        "org/granite": _qwen2_1_5b(model_type="granite"),
        "org/qwen": _qwen2_1_5b(),
        "org/null-kv": _qwen2_1_5b(num_key_value_heads=None),
        "org/no-heads": _qwen2_1_5b(num_attention_heads=0),
        "org/list": [1, 2],
    }

    def fake_download(model_id, filename, token=None):
        if model_id == "org/gone":
            raise OSError("404")
        path = tmp_path / f"{model_id.replace('/', '--')}-{filename}"
        path.write_text("{not json" if model_id == "org/not-json" else json.dumps(configs[model_id]))
        return str(path)

    monkeypatch.setattr(quant_shapes, "hf_hub_download", fake_download)

    assert await quant_shapes.check_quant_kind_fit("org/granite", QuantKind.FIXED) is None
    assert await quant_shapes.check_quant_kind_fit("org/qwen", QuantKind.MIXED) is None
    # An unreadable config tells nothing, and is never read as a fit: the caller decides.
    with pytest.raises(quant_shapes.QuantConfigUnavailable, match="org/gone"):
        await quant_shapes.check_quant_kind_fit("org/gone", QuantKind.FIXED)
    assert await quant_shapes.check_quant_kind_fit("org/granite", QuantKind.MLX) is None
    # A malformed config (a miner's winner repo can be the model) is a reason, never raised: no repo could pass on it.
    for model_id in ("org/null-kv", "org/list", "org/not-json"):
        assert "malformed" in await quant_shapes.check_quant_kind_fit(model_id, QuantKind.FIXED)
    # Zero heads with an explicit head_dim is never divided by: the shapes still fit.
    assert await quant_shapes.check_quant_kind_fit("org/no-heads", QuantKind.FIXED) is None


async def test_free_takes_only_types_vllm_loads_natively(monkeypatch, tmp_path):
    """A free upload is scored as bf16 in vLLM with trust_remote_code off: a remote-code or unlisted architecture is a
    reason for free too, so the slot takes another kind."""
    configs = {
        "org/remote": _qwen2_1_5b(auto_map={"AutoModelForCausalLM": "modeling.Custom"}),
        "org/unlisted": _qwen2_1_5b(model_type="deepseek_v3"),
        "org/odd-shape": _qwen2_1_5b(hidden_size=1544),
    }

    def fake_download(model_id, filename, token=None):
        path = tmp_path / f"{model_id.replace('/', '--')}-{filename}"
        path.write_text(json.dumps(configs[model_id]))
        return str(path)

    monkeypatch.setattr(quant_shapes, "hf_hub_download", fake_download)
    assert "remote code" in await quant_shapes.check_quant_kind_fit("org/remote", QuantKind.FREE)
    assert "not supported" in await quant_shapes.check_quant_kind_fit("org/unlisted", QuantKind.FREE)
    # No packed layout: free skips the group-size rule a fixed task holds the same model to.
    assert await quant_shapes.check_quant_kind_fit("org/odd-shape", QuantKind.FREE) is None
    assert "divisible" in await quant_shapes.check_quant_kind_fit("org/odd-shape", QuantKind.FIXED)


@pytest.mark.parametrize("model_type", ["lfm2", "gemma", "falcon_h1", "opt", "phi", "starcoder2"])
def test_free_takes_the_types_probe_a_passed_and_no_packed_kind_does(model_type):
    """Types that vLLM loads natively and scores like HF in bf16 fit free, even without the packed kinds' shape keys (OPT
    has no intermediate_size or num_key_value_heads); the packed kinds still refuse them."""
    config = {"model_type": model_type, "hidden_size": 2048, "num_attention_heads": 32, "ffn_dim": 8192}
    assert quant_shapes.quant_kind_compatible(config, QuantKind.FREE) is None
    for kind in (QuantKind.FIXED, QuantKind.MIXED, QuantKind.MLX, QuantKind.GGUF):
        assert "not supported" in quant_shapes.quant_kind_compatible(config, kind)
    assert quant_shapes.quant_compatible(config) is not None


@pytest.mark.parametrize("model_type", ["gpt_neox", "bloom", "gpt_neo"])
def test_free_refuses_the_types_probe_a_failed(model_type):
    """GPT-NeoX scored 0.01 nats off HF in vLLM; BLOOM and GPT-Neo did not run in it."""
    assert "not supported" in quant_shapes.quant_kind_compatible({**_qwen2_1_5b(), "model_type": model_type}, QuantKind.FREE)


def test_free_still_refuses_mixture_of_experts_of_a_type_it_takes():
    config = {"model_type": "phi", "hidden_size": 2048, "num_attention_heads": 32, "num_local_experts": 8}
    assert "mixture-of-experts" in quant_shapes.quant_kind_compatible(config, QuantKind.FREE)


async def test_the_some_kind_filter_keeps_models_any_kind_can_use(monkeypatch, tmp_path):
    moe = _gguf_config("Qwen2MoeForCausalLM", "qwen2_moe")
    moe["num_experts"] = 8
    configs = {
        "org/qwen": _gguf_config("Qwen2ForCausalLM", "qwen2"),
        "org/lfm2": _gguf_config("Lfm2ForCausalLM", "lfm2"),
        "org/moe": moe,
        "org/broken": ["not", "a", "dict"],
    }

    def fake_download(model_id, filename, token=None):
        if model_id == "org/gone":
            raise OSError("404")
        path = tmp_path / f"{model_id.replace('/', '--')}-{filename}"
        path.write_text(json.dumps(configs[model_id]))
        return str(path)

    monkeypatch.setattr(quant_shapes, "hf_hub_download", fake_download)

    async def models():
        for model_id in ("org/qwen", "org/broken", "org/lfm2", "org/moe", "org/gone"):
            yield model_id

    some = quant_shapes.filter_some_kind_supported
    # lfm2 fits free alone: kept while free is in the set, dropped without it. A mixture of experts fits no kind, and a
    # config.json the checks cannot read is skipped, not raised.
    assert [model_id async for model_id in some(models(), tuple(QuantKind))] == ["org/qwen", "org/lfm2"]
    assert [model_id async for model_id in some(models(), (QuantKind.GGUF,))] == ["org/qwen"]
    assert inspect.signature(some).parameters["token"].default is credentials.HUGGINGFACE_TOKEN
