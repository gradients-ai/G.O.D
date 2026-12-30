"""The GGUF decode (quant_gguf_decode): small synthetic GGUF files written with gguf-py's writer, from tensors converted the
way convert_hf_to_gguf.py converts them (re-implemented here, by name and by transform), decode back to the input model:
bit-exact from BF16, within the format's error from Q8_0 / Q4_0 / Q5_0, and value for value as gguf-py dequantises every
other type a GGUF task can hold."""

import json
from pathlib import Path

import numpy as np
import pytest

from core.models.quant_models import QuantGgufFormat
from tests.validator.evaluation.gguf_files import gguf_header_bytes
from tests.validator.evaluation.gguf_files import qwen35_tensors
from validator.evaluation.quant_gguf import GGML_TYPES
from validator.evaluation.quant_structure import TensorSet
from validator.evaluation.quant_structure import TensorSpec


torch = pytest.importorskip("torch", reason="the GGUF decode runs on torch")
gguf = pytest.importorskip("gguf", reason="the GGUF decode dequantises with gguf-py")
pytest.importorskip("safetensors.torch")

from safetensors.torch import load_file  # noqa: E402

from validator.evaluation import quant_gguf_decode  # noqa: E402
from validator.evaluation.quant_gguf_decode import GgufDecodeInvalid  # noqa: E402
from validator.evaluation.quant_gguf_decode import decode_gguf_file  # noqa: E402
from validator.evaluation.quant_gguf_decode import decode_plan  # noqa: E402
from validator.evaluation.quant_llamacpp import GgufSubmissionInvalid  # noqa: E402
from validator.evaluation.quant_llamacpp import read_gguf_header  # noqa: E402


Q = gguf.GGMLQuantizationType
CONVERSIONS = Path(__file__).parent / "gguf_conversions"
N_EMBD, N_HEAD, N_KV, HEAD_DIM, N_FF, N_VOCAB, N_LAYER = 64, 4, 2, 16, 128, 96, 2


def _config(architecture: str, **extra) -> dict:
    return {
        "architectures": [architecture],
        "hidden_size": N_EMBD,
        "num_attention_heads": N_HEAD,
        "num_key_value_heads": N_KV,
        "head_dim": HEAD_DIM,
        "intermediate_size": N_FF,
        "vocab_size": N_VOCAB,
        "num_hidden_layers": N_LAYER,
        "tie_word_embeddings": False,
        **extra,
    }


LLAMA = _config("LlamaForCausalLM")
QWEN2 = _config("Qwen2ForCausalLM")
QWEN3 = _config("Qwen3ForCausalLM")
GEMMA3 = _config("Gemma3ForCausalLM", tie_word_embeddings=True)
PHI3 = _config("Phi3ForCausalLM")
QWEN35 = _config(
    "Qwen3_5ForCausalLM",
    num_hidden_layers=4,
    layer_types=["linear_attention"] * 3 + ["full_attention"],
    full_attention_interval=4,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    linear_conv_kernel_dim=4,
    mtp_num_hidden_layers=1,
)


# ---- The input model's checkpoint (HF names and shapes) ----


def hf_shapes(config: dict) -> dict[str, list[int]]:
    """The tensors of a small checkpoint of each architecture, as transformers names them."""
    arch = config["architectures"][0]
    q, kv = N_HEAD * HEAD_DIM, N_KV * HEAD_DIM
    shapes = {"model.embed_tokens.weight": [N_VOCAB, N_EMBD], "model.norm.weight": [N_EMBD]}
    if not config["tie_word_embeddings"]:
        shapes["lm_head.weight"] = [N_VOCAB, N_EMBD]
    for layer in range(config["num_hidden_layers"]):
        p = f"model.layers.{layer}."
        shapes |= {p + "input_layernorm.weight": [N_EMBD], p + "post_attention_layernorm.weight": [N_EMBD]}
        shapes |= {p + "mlp.down_proj.weight": [N_EMBD, N_FF]}
        if arch == "Phi3ForCausalLM":
            shapes |= {p + "self_attn.qkv_proj.weight": [q + 2 * kv, N_EMBD], p + "mlp.gate_up_proj.weight": [2 * N_FF, N_EMBD]}
        else:
            shapes |= {p + "mlp.gate_proj.weight": [N_FF, N_EMBD], p + "mlp.up_proj.weight": [N_FF, N_EMBD]}
        if arch == "Qwen3_5ForCausalLM" and config["layer_types"][layer] == "linear_attention":
            k_dim = config["linear_key_head_dim"] * config["linear_num_key_heads"]
            v_heads = config["linear_num_value_heads"]
            v_dim = config["linear_value_head_dim"] * v_heads
            a = p + "linear_attn."
            shapes |= {
                a + "in_proj_qkv.weight": [2 * k_dim + v_dim, N_EMBD],
                a + "in_proj_z.weight": [v_dim, N_EMBD],
                a + "in_proj_b.weight": [v_heads, N_EMBD],
                a + "in_proj_a.weight": [v_heads, N_EMBD],
                a + "conv1d.weight": [2 * k_dim + v_dim, 1, config["linear_conv_kernel_dim"]],
                a + "A_log": [v_heads],
                a + "dt_bias": [v_heads],
                a + "norm.weight": [config["linear_value_head_dim"]],
                a + "out_proj.weight": [N_EMBD, v_dim],
            }
            continue
        query = 2 * q if arch == "Qwen3_5ForCausalLM" else q  # Qwen 3.5's q_proj also holds the output gate
        if arch != "Phi3ForCausalLM":
            shapes |= {p + "self_attn.q_proj.weight": [query, N_EMBD], p + "self_attn.k_proj.weight": [kv, N_EMBD]}
            shapes |= {p + "self_attn.v_proj.weight": [kv, N_EMBD]}
        shapes |= {p + "self_attn.o_proj.weight": [N_EMBD, q]}
        if arch == "Qwen2ForCausalLM":
            shapes |= {p + "self_attn.q_proj.bias": [q], p + "self_attn.k_proj.bias": [kv], p + "self_attn.v_proj.bias": [kv]}
        if arch in ("Qwen3ForCausalLM", "Gemma3ForCausalLM", "Qwen3_5ForCausalLM"):
            shapes |= {p + "self_attn.q_norm.weight": [HEAD_DIM], p + "self_attn.k_norm.weight": [HEAD_DIM]}
        if arch == "Gemma3ForCausalLM":
            shapes |= {p + "pre_feedforward_layernorm.weight": [N_EMBD], p + "post_feedforward_layernorm.weight": [N_EMBD]}
    return shapes


def hf_checkpoint(config: dict, seed: int = 0) -> dict[str, torch.Tensor]:
    """Random bf16 values for every tensor; norms around 0 and 1 alike, so a lost norm offset shows."""
    generator = torch.Generator().manual_seed(seed)
    return {name: (torch.randn(shape, generator=generator) * 0.5).to(torch.bfloat16) for name, shape in hf_shapes(config).items()}


def tensor_set(checkpoint: dict[str, torch.Tensor]) -> TensorSet:
    return TensorSet(tensors={name: TensorSpec(dtype="BF16", shape=list(t.shape)) for name, t in checkpoint.items()})


# ---- convert_hf_to_gguf, re-implemented for these tensors ----

_LEAVES = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.qkv_proj": "attn_qkv",
    "self_attn.o_proj": "attn_output",
    "self_attn.q_norm": "attn_q_norm",
    "self_attn.k_norm": "attn_k_norm",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.gate_up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
    "input_layernorm": "attn_norm",
    "pre_feedforward_layernorm": "ffn_norm",
    "post_feedforward_layernorm": "post_ffw_norm",
    "linear_attn.in_proj_qkv": "attn_qkv",
    "linear_attn.in_proj_z": "attn_gate",
    "linear_attn.in_proj_b": "ssm_beta",
    "linear_attn.in_proj_a": "ssm_alpha",
    "linear_attn.conv1d": "ssm_conv1d",
    "linear_attn.norm": "ssm_norm",
    "linear_attn.out_proj": "ssm_out",
    "linear_attn.dt_bias": "ssm_dt",
}


def _gguf_name(name: str, arch: str) -> str:
    top = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight"}
    if name in top or name == "lm_head.weight":
        return top.get(name, "output.weight")
    _, _, layer, rest = name.split(".", 3)
    if rest == "linear_attn.A_log":
        return f"blk.{layer}.ssm_a"
    module, _, suffix = rest.rpartition(".")
    if module == "linear_attn.dt_bias" or rest == "linear_attn.dt_bias":
        return f"blk.{layer}.ssm_dt.bias"
    if module == "post_attention_layernorm":
        leaf = "post_attention_norm" if arch in ("Gemma3ForCausalLM", "Qwen3_5ForCausalLM") else "ffn_norm"
    else:
        leaf = _LEAVES[module]
    return f"blk.{layer}.{leaf}.{suffix}"


def _rope_permute(w: torch.Tensor, n_head: int) -> torch.Tensor:
    """LlamaModel.permute."""
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def _v_reorder(t: torch.Tensor, dim: int, k_heads: int, v_per_k: int, head_dim: int) -> torch.Tensor:
    """_LinearAttentionVReorderBase._reorder_v_heads."""
    shape = list(t.shape)
    t = t.reshape(shape[:dim] + [k_heads, v_per_k, head_dim] + shape[dim + 1 :])
    perm = list(range(t.ndim))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return t.permute(*perm).contiguous().reshape(shape)


def _qwen35_reorder(name: str, t: torch.Tensor, config: dict) -> torch.Tensor:
    k, v, kd, vd = (
        config[key] for key in ("linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim")
    )
    if k == v or "linear_attn." not in name:
        return t
    r = v // k
    if ".in_proj_qkv." in name:
        return torch.cat([t[: 2 * kd * k], _v_reorder(t[2 * kd * k :], 0, k, r, vd)])
    if ".in_proj_z." in name:
        return _v_reorder(t, 0, k, r, vd)
    if ".in_proj_b." in name or ".in_proj_a." in name:
        return _v_reorder(t, 0, k, r, 1)
    if ".A_log" in name or ".dt_bias" in name:
        return _v_reorder(t[:, None], 0, k, r, 1)[:, 0]
    if ".conv1d" in name:
        t = t.reshape(t.shape[0], -1)
        return torch.cat([t[: 2 * kd * k], _v_reorder(t[2 * kd * k :], 0, k, r, vd)])
    if ".out_proj." in name:
        return _v_reorder(t, 1, k, r, vd)
    return t


def convert(checkpoint: dict[str, torch.Tensor], config: dict, join: bool = True, fuse_qkv: bool = False) -> dict:
    """What convert_hf_to_gguf writes for the checkpoint (float32, numpy order), by GGUF name."""
    arch = config["architectures"][0]
    out: dict[str, torch.Tensor] = {}
    for name, value in checkpoint.items():
        t = value.to(torch.float32)
        if arch in ("LlamaForCausalLM", "MistralForCausalLM", "SmolLM3ForCausalLM", "GraniteForCausalLM"):
            if name.endswith("q_proj.weight"):
                t = _rope_permute(t, N_HEAD)
            elif name.endswith("k_proj.weight"):
                t = _rope_permute(t, N_KV)
        if arch == "Gemma3ForCausalLM" and name.endswith("norm.weight"):
            t = t + 1
        if arch == "Qwen3_5ForCausalLM":
            t = _qwen35_reorder(name, t, config)
            if name.endswith(".A_log"):
                t = -torch.exp(t)
            elif "conv1d" in name:
                t = t.reshape(t.shape[0], -1)
            elif name.endswith("norm.weight") and not name.endswith("linear_attn.norm.weight"):
                t = t + 1
        out[_gguf_name(name, arch)] = t
    linear = {layer for layer, kind in enumerate(config.get("layer_types", [])) if kind == "linear_attention"}
    for layer in range(config["num_hidden_layers"]):
        b = f"blk.{layer}."
        if join and layer in linear:
            out[b + "attn_qkv_gate.weight"] = torch.cat([out.pop(b + "attn_qkv.weight"), out.pop(b + "attn_gate.weight")])
            out[b + "ssm_beta_alpha.weight"] = torch.cat([out.pop(b + "ssm_beta.weight"), out.pop(b + "ssm_alpha.weight")])
        if fuse_qkv and b + "attn_q.weight" in out:
            out[b + "attn_qkv.weight"] = torch.cat([out.pop(b + f"attn_{part}.weight") for part in "qkv"])
    return out


def _keeps_float(name: str, t: torch.Tensor) -> bool:
    """What the converter and llama-quantize leave F32: 1-D tensors, norms, the conv kernel."""
    return t.ndim < 2 or name.endswith("_norm.weight") or "ssm_conv1d" in name


def write_gguf(path: Path, tensors: dict[str, torch.Tensor], qtype, arch: str = "llama") -> Path:
    """A GGUF file of the tensors, written by gguf-py: 2-D weights quantised to qtype by gguf-py, the rest F32."""
    writer = gguf.GGUFWriter(str(path), arch)
    for name, t in tensors.items():
        array = t.numpy().astype(np.float32)
        if _keeps_float(name, t) or qtype == Q.F32:
            writer.add_tensor(name, array)
        else:
            writer.add_tensor(name, gguf.quants.quantize(array, qtype), raw_dtype=qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def decode(path: Path, checkpoint: dict, config: dict, dest: Path) -> dict[str, torch.Tensor]:
    dest.mkdir(exist_ok=True)
    decode_gguf_file(path, tensor_set(checkpoint), config, dest)
    decoded: dict[str, torch.Tensor] = {}
    for shard in sorted(dest.glob("*.safetensors")):
        decoded |= load_file(str(shard))
    return decoded


ARCHITECTURES = {"llama": LLAMA, "qwen2": QWEN2, "qwen3": QWEN3, "gemma3": GEMMA3, "phi3": PHI3, "qwen35": QWEN35}


class TestRoundTrip:
    @pytest.mark.parametrize("arch", ARCHITECTURES)
    def test_a_bf16_conversion_decodes_bit_exact(self, tmp_path, arch):
        config = ARCHITECTURES[arch]
        checkpoint = hf_checkpoint(config)
        path = write_gguf(tmp_path / "model.gguf", convert(checkpoint, config), Q.BF16, arch)

        decoded = decode(path, checkpoint, config, tmp_path / "decoded")

        assert decoded.keys() == checkpoint.keys()
        for name, value in checkpoint.items():
            assert decoded[name].dtype == torch.bfloat16
            assert torch.equal(decoded[name], value), name

    @pytest.mark.parametrize("arch", ["llama", "qwen35"])
    def test_an_f32_conversion_decodes_bit_exact(self, tmp_path, arch):
        config = ARCHITECTURES[arch]
        checkpoint = hf_checkpoint(config, seed=1)
        path = write_gguf(tmp_path / "model.gguf", convert(checkpoint, config), Q.F32, arch)

        decoded = decode(path, checkpoint, config, tmp_path / "decoded")

        assert all(torch.equal(decoded[name], value) for name, value in checkpoint.items())

    def test_qwen35_with_its_pairs_kept_apart_decodes_bit_exact(self, tmp_path):
        checkpoint = hf_checkpoint(QWEN35, seed=2)
        converted = convert(checkpoint, QWEN35, join=False)
        assert "blk.0.attn_qkv.weight" in converted and "blk.0.attn_qkv_gate.weight" not in converted
        path = write_gguf(tmp_path / "model.gguf", converted, Q.BF16, "qwen35")

        decoded = decode(path, checkpoint, QWEN35, tmp_path / "decoded")

        assert all(torch.equal(decoded[name], value) for name, value in checkpoint.items())

    @pytest.mark.parametrize("arch", ["llama", "qwen3"])
    def test_a_fused_qkv_conversion_decodes_bit_exact(self, tmp_path, arch):
        config = ARCHITECTURES[arch]
        checkpoint = hf_checkpoint(config, seed=3)
        converted = convert(checkpoint, config, fuse_qkv=True)
        assert "blk.0.attn_qkv.weight" in converted and "blk.0.attn_q.weight" not in converted
        path = write_gguf(tmp_path / "model.gguf", converted, Q.BF16, arch)

        decoded = decode(path, checkpoint, config, tmp_path / "decoded")

        assert all(torch.equal(decoded[name], value) for name, value in checkpoint.items())

    @pytest.mark.parametrize(("qtype", "bound"), [(Q.Q8_0, 2**-7), (Q.Q5_0, 2**-4), (Q.Q4_0, 2**-3), (Q.F16, 2**-8)])
    @pytest.mark.parametrize("arch", ["llama", "gemma3", "qwen35"])
    def test_a_quantised_conversion_decodes_within_the_formats_error(self, tmp_path, arch, qtype, bound):
        config = ARCHITECTURES[arch]
        checkpoint = hf_checkpoint(config, seed=4)
        converted = convert(checkpoint, config)
        path = write_gguf(tmp_path / "model.gguf", converted, qtype, arch)

        decoded = decode(path, checkpoint, config, tmp_path / "decoded")

        for name, value in checkpoint.items():
            original = value.to(torch.float32)
            # The format's own error (half a quantisation step of the block's largest value), then one bf16 rounding.
            error = (decoded[name].to(torch.float32) - original).abs().max().item()
            assert error <= bound * original.abs().max().item() + 2**-8 * original.abs().max().item(), (name, error)
            if value.ndim < 2 or name.endswith("norm.weight") or "conv1d" in name:
                assert torch.equal(decoded[name], value), name  # stored F32: exact

    def test_the_decode_is_the_same_a_chunk_of_rows_at_a_time(self, tmp_path, monkeypatch):
        checkpoint = hf_checkpoint(LLAMA, seed=5)
        path = write_gguf(tmp_path / "model.gguf", convert(checkpoint, LLAMA), Q.Q8_0)
        whole = decode(path, checkpoint, LLAMA, tmp_path / "whole")
        monkeypatch.setattr(quant_gguf_decode, "DEQUANT_CHUNK_VALUES", 3 * N_EMBD)

        chunked = decode(path, checkpoint, LLAMA, tmp_path / "chunked")

        assert all(torch.equal(chunked[name], whole[name]) for name in whole)

    def test_shards_are_split_at_the_byte_cap(self, tmp_path):
        checkpoint = hf_checkpoint(LLAMA, seed=6)
        path = write_gguf(tmp_path / "model.gguf", convert(checkpoint, LLAMA), Q.BF16)
        dest = tmp_path / "decoded"
        dest.mkdir()

        decode_gguf_file(path, tensor_set(checkpoint), LLAMA, dest, max_shard_bytes=N_VOCAB * N_EMBD * 2)

        shards = sorted(dest.glob("*.safetensors"))
        assert len(shards) > 2
        decoded = {name: t for shard in shards for name, t in load_file(str(shard)).items()}
        assert all(torch.equal(decoded[name], value) for name, value in checkpoint.items())


# Where gguf-py's dequantisation reads each block's float16 scales (ggml-common.h block layouts): set to a small finite
# value so random block bytes decode to finite weights.
FP16_SCALE_OFFSETS: dict[str, tuple[int, ...]] = {
    "Q4_0": (0,),
    "Q5_0": (0,),
    "Q5_1": (0, 2),
    "Q8_0": (0,),
    "Q2_K": (80, 82),
    "Q3_K": (108,),
    "Q4_K": (0, 2),
    "Q5_K": (0, 2),
    "Q6_K": (208,),
    "IQ2_XXS": (0,),
    "IQ2_XS": (0,),
    "IQ3_XXS": (0,),
    "IQ4_NL": (0,),
    "IQ3_S": (0,),
    "IQ2_S": (0,),
    "IQ4_XS": (0,),
}


def random_blocks(rows: int, row_length: int, type_name: str, rng: np.random.Generator) -> np.ndarray:
    _, block_values, block_bytes = next(entry for entry in GGML_TYPES.values() if entry[0] == type_name)
    blocks = rng.integers(0, 256, size=(rows, row_length // block_values, block_bytes), dtype=np.uint8)
    for offset in FP16_SCALE_OFFSETS[type_name]:
        blocks[..., offset : offset + 2] = np.frombuffer(np.float16(0.01).tobytes(), dtype=np.uint8)
    return blocks.reshape(rows, -1)


class TestEveryType:
    """Every quantised type a GGUF task's file can hold (quant_gguf.GGML_TYPES: the 12 file types' K and I-quant mixes,
    their fallbacks and Q8_0) decodes value for value to gguf-py's dequantisation, rounded to bf16 once."""

    @pytest.mark.parametrize("type_name", sorted(FP16_SCALE_OFFSETS))
    def test_each_type_decodes_to_gguf_pys_dequantisation(self, tmp_path, type_name):
        assert set(FP16_SCALE_OFFSETS) == {name for name, _, _ in GGML_TYPES.values()} - {"F32", "F16", "BF16"}
        width = 256
        config = {**QWEN3, "hidden_size": width, "intermediate_size": width, "head_dim": width // N_HEAD}
        shapes = {
            "model.embed_tokens.weight": [N_VOCAB, width],
            "model.norm.weight": [width],
            "lm_head.weight": [N_VOCAB, width],
            "model.layers.0.mlp.down_proj.weight": [width, width],
        }
        qtype = Q[type_name]
        rng = np.random.default_rng(7)
        raw = {
            "token_embd.weight": random_blocks(N_VOCAB, width, type_name, rng),
            "output.weight": random_blocks(N_VOCAB, width, type_name, rng),
            "blk.0.ffn_down.weight": random_blocks(width, width, type_name, rng),
        }
        norm = torch.randn(width).to(torch.bfloat16)
        writer = gguf.GGUFWriter(str(tmp_path / "model.gguf"), "qwen3")
        writer.add_tensor("output_norm.weight", norm.to(torch.float32).numpy())
        for name, blocks in raw.items():
            writer.add_tensor(name, blocks, raw_dtype=qtype)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        base = TensorSet(tensors={name: TensorSpec(dtype="BF16", shape=shape) for name, shape in shapes.items()})
        dest = tmp_path / "decoded"
        dest.mkdir()

        decode_gguf_file(tmp_path / "model.gguf", base, config, dest)

        decoded = {name: t for shard in dest.glob("*.safetensors") for name, t in load_file(str(shard)).items()}
        hf = {"token_embd.weight": "model.embed_tokens.weight", "output.weight": "lm_head.weight"}
        for name, blocks in raw.items():
            values = gguf.quants.dequantize(blocks, qtype)
            assert values.dtype == np.float32 and np.isfinite(values).all()
            expected = torch.from_numpy(values).to(torch.bfloat16)
            assert torch.equal(decoded[hf.get(name, "model.layers.0.mlp.down_proj.weight")], expected), name
        assert torch.equal(decoded["model.norm.weight"], norm)


def _remove(converted: dict, name: str) -> dict:
    return {key: value for key, value in converted.items() if key != name}


class TestWhatDoesNotDecode:
    def _write(self, tmp_path, converted, arch="llama"):
        return write_gguf(tmp_path / "model.gguf", converted, Q.BF16, arch)

    def test_a_missing_tensor_is_the_files_fault(self, tmp_path):
        checkpoint = hf_checkpoint(LLAMA)
        path = self._write(tmp_path, _remove(convert(checkpoint, LLAMA), "blk.1.ffn_up.weight"))

        with pytest.raises(GgufDecodeInvalid, match="blk.1.ffn_up.weight .*is missing"):
            decode(path, checkpoint, LLAMA, tmp_path / "decoded")

    def test_a_tensor_the_input_model_does_not_have_is_the_files_fault(self, tmp_path):
        checkpoint = hf_checkpoint(LLAMA)
        converted = convert(checkpoint, LLAMA) | {"blk.0.attn_q.bias": torch.zeros(N_HEAD * HEAD_DIM)}
        path = self._write(tmp_path, converted)

        with pytest.raises(GgufDecodeInvalid, match="blk.0.attn_q.bias is not a tensor"):
            decode(path, checkpoint, LLAMA, tmp_path / "decoded")

    def test_a_tensor_of_another_shape_is_the_files_fault(self, tmp_path):
        checkpoint = hf_checkpoint(LLAMA)
        converted = convert(checkpoint, LLAMA)
        converted["blk.0.ffn_gate.weight"] = converted["blk.0.ffn_gate.weight"][: N_FF // 2]
        path = self._write(tmp_path, converted)

        with pytest.raises(GgufDecodeInvalid, match="blk.0.ffn_gate.weight is"):
            decode(path, checkpoint, LLAMA, tmp_path / "decoded")

    def test_a_joined_tensor_of_another_size_is_the_files_fault(self, tmp_path):
        checkpoint = hf_checkpoint(QWEN35)
        converted = convert(checkpoint, QWEN35)
        converted["blk.0.ssm_beta_alpha.weight"] = converted["blk.0.ssm_beta_alpha.weight"][:-1]
        path = self._write(tmp_path, converted, "qwen35")

        with pytest.raises(GgufDecodeInvalid, match="blk.0.ssm_beta_alpha.weight is"):
            decode(path, checkpoint, QWEN35, tmp_path / "decoded")

    def test_an_ssm_a_that_no_a_log_gives_is_the_files_fault(self, tmp_path):
        checkpoint = hf_checkpoint(QWEN35)
        converted = convert(checkpoint, QWEN35)
        converted["blk.1.ssm_a"] = converted["blk.1.ssm_a"].abs()
        path = self._write(tmp_path, converted, "qwen35")

        with pytest.raises(GgufDecodeInvalid, match="blk.1.ssm_a holds a value that is not negative"):
            decode(path, checkpoint, QWEN35, tmp_path / "decoded")

    def test_a_value_that_is_not_finite_is_the_files_fault(self, tmp_path):
        checkpoint = hf_checkpoint(LLAMA)
        converted = convert(checkpoint, LLAMA)
        converted["blk.1.ffn_up.weight"] = converted["blk.1.ffn_up.weight"].clone()
        converted["blk.1.ffn_up.weight"][0, 0] = float("nan")
        path = self._write(tmp_path, converted)

        with pytest.raises(GgufDecodeInvalid, match="blk.1.ffn_up.weight decodes to a value that is not finite"):
            decode(path, checkpoint, LLAMA, tmp_path / "decoded")

    def test_a_tied_input_model_with_a_stored_head_is_the_files_fault(self, tmp_path):
        config = {**QWEN3, "tie_word_embeddings": True}
        checkpoint = hf_checkpoint({**config, "tie_word_embeddings": False})
        checkpoint["lm_head.weight"] = checkpoint["model.embed_tokens.weight"].clone()
        path = write_gguf(tmp_path / "model.gguf", convert(checkpoint, config), Q.BF16, "qwen3")

        with pytest.raises(GgufDecodeInvalid, match="output.weight is stored, but the input model ties it"):
            decode(path, checkpoint, config, tmp_path / "decoded")

    def test_the_decode_failure_is_a_gguf_submission_failure(self):
        assert issubclass(GgufDecodeInvalid, GgufSubmissionInvalid)

    def test_an_untied_input_model_needs_its_output_head(self, tmp_path):
        checkpoint = hf_checkpoint(LLAMA)
        path = self._write(tmp_path, _remove(convert(checkpoint, LLAMA), "output.weight"))

        with pytest.raises(GgufDecodeInvalid, match="output.weight is missing"):
            decode(path, checkpoint, LLAMA, tmp_path / "decoded")


class TestOutputHeadAndDerivedTensors:
    def test_a_tied_input_model_without_a_stored_head_writes_none(self, tmp_path):
        checkpoint = hf_checkpoint(GEMMA3)
        assert "lm_head.weight" not in checkpoint
        path = write_gguf(tmp_path / "model.gguf", convert(checkpoint, GEMMA3), Q.BF16, "gemma3")

        assert "lm_head.weight" not in decode(path, checkpoint, GEMMA3, tmp_path / "decoded")

    def test_a_tied_input_model_storing_its_head_takes_it_from_the_embedding_when_the_file_has_none(self, tmp_path):
        config = {**QWEN3, "tie_word_embeddings": True}
        checkpoint = hf_checkpoint({**config, "tie_word_embeddings": False})
        checkpoint["lm_head.weight"] = checkpoint["model.embed_tokens.weight"].clone()
        path = write_gguf(tmp_path / "model.gguf", _remove(convert(checkpoint, config), "output.weight"), Q.BF16, "qwen3")

        decoded = decode(path, checkpoint, config, tmp_path / "decoded")

        assert torch.equal(decoded["lm_head.weight"], checkpoint["model.embed_tokens.weight"])

    def test_rope_frequencies_are_read_from_the_config_not_the_file(self, tmp_path):
        checkpoint = hf_checkpoint(LLAMA)
        converted = convert(checkpoint, LLAMA) | {"rope_freqs.weight": torch.ones(HEAD_DIM // 2)}
        path = write_gguf(tmp_path / "model.gguf", converted, Q.BF16)

        assert decode(path, checkpoint, LLAMA, tmp_path / "decoded").keys() == checkpoint.keys()

    def test_rotary_inverse_frequencies_the_converter_drops_are_not_written(self, tmp_path):
        checkpoint = hf_checkpoint(LLAMA)
        path = write_gguf(tmp_path / "model.gguf", convert(checkpoint, LLAMA), Q.BF16)
        with_inv_freq = {**checkpoint, "model.layers.0.self_attn.rotary_emb.inv_freq": torch.ones(HEAD_DIM // 2)}

        assert decode(path, with_inv_freq, LLAMA, tmp_path / "decoded").keys() == checkpoint.keys()


class TestTheAffineModel:
    """The decode plan of a conversion of the Affine task's model, from its real config.json and tensor list
    (gguf_conversions/affine-i-9b-text.*): headers only, no weights."""

    def _plan(self, tmp_path, merged: bool):
        config = json.loads((CONVERSIONS / "affine-i-9b-text.config.json").read_text())
        listed = json.loads((CONVERSIONS / "affine-i-9b-text.tensors.json").read_text())
        base = TensorSet(tensors={name: TensorSpec(**spec) for name, spec in listed.items()})
        types = {1: "F32", 2: "Q4_K"}
        tensors = [
            (name, shape, types[len(shape)] if "conv1d" not in name else "F32") for name, shape in qwen35_tensors(config, merged)
        ]
        header, data_bytes = gguf_header_bytes({"general.architecture": "qwen35"}, tensors)
        path = tmp_path / "header.gguf"
        path.write_bytes(header)
        return decode_plan(read_gguf_header(path), base, config), base

    @pytest.mark.parametrize("merged", [True, False])
    def test_every_tensor_of_the_affine_model_is_found_with_its_own_shape(self, tmp_path, merged):
        plans, base = self._plan(tmp_path, merged)

        assert sorted(plan.name for plan in plans) == sorted(base.tensors)
        by_name = {plan.name: plan for plan in plans}
        qkv = by_name["model.layers.0.linear_attn.in_proj_qkv.weight"]
        z = by_name["model.layers.0.linear_attn.in_proj_z.weight"]
        if merged:
            assert (qkv.source, qkv.first_row, qkv.n_rows) == ("blk.0.attn_qkv_gate.weight", 0, 8192)
            assert (z.source, z.first_row, z.n_rows) == ("blk.0.attn_qkv_gate.weight", 8192, 4096)
            a = by_name["model.layers.0.linear_attn.in_proj_a.weight"]
            assert (a.source, a.first_row, a.n_rows) == ("blk.0.ssm_beta_alpha.weight", 32, 32)
        else:
            assert (qkv.source, z.source) == ("blk.0.attn_qkv.weight", "blk.0.attn_gate.weight")
        # 16 key heads, 32 value heads: the converter tiles the value heads of every Gated DeltaNet tensor.
        assert qkv.v_heads.model_dump() == {"dim": 0, "start": 4096, "k_heads": 16, "v_per_k": 2, "head_dim": 128}
        assert by_name["model.layers.0.linear_attn.out_proj.weight"].v_heads.dim == 1
        assert by_name["model.layers.0.linear_attn.A_log"].neg_exp
        assert by_name["model.layers.0.linear_attn.A_log"].v_heads.head_dim == 1
        assert by_name["model.layers.0.linear_attn.norm.weight"].norm_shift == 0.0
        assert by_name["model.layers.3.self_attn.q_norm.weight"].norm_shift == 1.0
        assert by_name["model.norm.weight"].norm_shift == 1.0
        assert by_name["lm_head.weight"].source == "output.weight"
        assert by_name["model.layers.3.self_attn.q_proj.weight"].rope_heads is None


class TestMaterialise:
    """materialise_gguf_model: the layout-checked file (quant_llamacpp.fetch_gguf_file) decoded under the input model's own
    config and tokenizer."""

    def _hub(self, monkeypatch, tmp_path, checkpoint, config, path, fetch=None):
        calls = {}

        def fetch_file(original_model, repo, spec, dest, token, *, decoded=False):
            calls["fetch"] = (original_model, repo, spec, dest)
            calls["decoded"] = decoded
            return path

        def snapshot(repo, local_dir, ignore_patterns, token):
            calls["snapshot"] = (repo, ignore_patterns)
            (local_dir / "config.json").write_text(json.dumps(config))
            (local_dir / "tokenizer.json").write_text("{}")
            (local_dir / "model.safetensors.index.json").write_text("{}")

        monkeypatch.setattr(quant_gguf_decode, "fetch_gguf_file", fetch or fetch_file)
        monkeypatch.setattr(quant_gguf_decode, "fetch_tensor_set", lambda repo, token: tensor_set(checkpoint))
        monkeypatch.setattr(quant_gguf_decode, "fetch_model_config", lambda repo, token: config)
        monkeypatch.setattr(quant_gguf_decode, "snapshot_download", snapshot)
        return calls

    def test_the_decoded_dir_is_the_input_models_config_tokenizer_and_bf16_weights(self, monkeypatch, tmp_path):
        checkpoint = hf_checkpoint(QWEN35, seed=8)
        path = write_gguf(tmp_path / "model.gguf", convert(checkpoint, QWEN35), Q.BF16, "qwen35")
        calls = self._hub(monkeypatch, tmp_path, checkpoint, QWEN35, path)
        download_dir, dest = tmp_path / "upload", tmp_path / "decoded"
        download_dir.mkdir()
        dest.mkdir()
        spec = QuantGgufFormat.GGUF_Q4_K_M.spec()

        got = quant_gguf_decode.materialise_gguf_model("org/base", "miner/repo", spec, download_dir, dest, None)

        assert got == dest
        assert calls["fetch"] == ("org/base", "miner/repo", spec, download_dir)
        # Held to the layout of a decoded file: a tied input model takes no stored output.weight (decode_plan agrees).
        assert calls["decoded"] is True
        assert calls["snapshot"][0] == "org/base" and "*.safetensors" in calls["snapshot"][1]
        assert (dest / "config.json").exists() and (dest / "tokenizer.json").exists()
        assert not list(dest.glob("*.index.json"))
        decoded = {name: t for shard in dest.glob("*.safetensors") for name, t in load_file(str(shard)).items()}
        assert all(torch.equal(decoded[name], value) for name, value in checkpoint.items())

    def test_a_file_that_fails_the_layout_check_is_never_decoded(self, monkeypatch, tmp_path):
        def failing_fetch(*args, **kwargs):
            raise GgufSubmissionInvalid("structural: general.file_type is 7, Q4_K_M is 15")

        self._hub(monkeypatch, tmp_path, {}, QWEN35, None, fetch=failing_fetch)
        monkeypatch.setattr(quant_gguf_decode, "decode_gguf_file", lambda *a: pytest.fail("decoded"))

        with pytest.raises(GgufSubmissionInvalid, match="file_type"):
            quant_gguf_decode.materialise_gguf_model(
                "org/base", "miner/repo", QuantGgufFormat.GGUF_Q4_K_M.spec(), tmp_path, tmp_path, None
            )


class TestTheImagesGgufPy:
    """check_gguf_py_names runs at the evaluator image build (ops/docker/quant-evaluator.dockerfile)."""

    def test_the_installed_gguf_py_has_every_name_the_decode_needs(self):
        quant_gguf_decode.check_gguf_py_names()

    def test_a_tensor_name_gguf_py_does_not_have_fails(self, monkeypatch):
        monkeypatch.setattr(quant_gguf_decode, "JOINED_TENSORS", {**quant_gguf_decode.JOINED_TENSORS, "ssm_ba": ("ssm_b",)})

        with pytest.raises(RuntimeError, match=r"qwen35 has no tensors \['ssm_b', 'ssm_ba'\]"):
            quant_gguf_decode.check_gguf_py_names()

    def test_an_architecture_gguf_py_does_not_have_fails(self, monkeypatch):
        monkeypatch.setattr(quant_gguf_decode, "GGUF_ARCHITECTURES", {"NewForCausalLM": "newarch"})

        with pytest.raises(RuntimeError, match="no architecture 'newarch'"):
            quant_gguf_decode.check_gguf_py_names()
