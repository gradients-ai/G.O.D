"""The published augmented snapshot has the base snapshot's files, shard layout and headers, with the augmented values."""

import json

import pytest


torch = pytest.importorskip("torch", reason="publishing requires torch")

from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from trainer.model_prep.publish import write_augmented_snapshot  # noqa: E402


SHARDS = {
    "model-00001-of-00002.safetensors": {
        "model.embed_tokens.weight": torch.float32,
        "model.layers.0.mlp.up_proj.weight": torch.bfloat16,
    },
    "model-00002-of-00002.safetensors": {
        "model.layers.1.mlp.up_proj.weight": torch.bfloat16,
        "model.norm.weight": torch.float32,
    },
}
SHAPES = {
    "model.embed_tokens.weight": (16, 4),
    "model.layers.0.mlp.up_proj.weight": (8, 4),
    "model.layers.1.mlp.up_proj.weight": (8, 4),
    "model.norm.weight": (4,),
}
OTHER_FILES = {
    "config.json": b'{"model_type": "llama"}\n',
    "README.md": b"# Model card\n",
    "tokenizer.json": b'{"version": "1.0"}',
    ".gitattributes": b"*.safetensors filter=lfs diff=lfs merge=lfs -text\n",
}


def _base_snapshot(root):
    base = root / "base"
    base.mkdir()
    generator = torch.Generator().manual_seed(0)
    weight_map = {}
    for shard, dtypes in SHARDS.items():
        tensors = {name: torch.randn(SHAPES[name], generator=generator).to(dtype) for name, dtype in dtypes.items()}
        save_file(tensors, str(base / shard), metadata={"format": "pt"})
        weight_map.update({name: shard for name in tensors})
    index = {"metadata": {"total_size": 0}, "weight_map": weight_map}
    (base / "model.safetensors.index.json").write_text(json.dumps(index))
    for name, content in OTHER_FILES.items():
        (base / name).write_bytes(content)
    (base / ".cache" / "huggingface").mkdir(parents=True)
    (base / ".cache" / "huggingface" / "download.lock").write_text("")
    return base


def _augmented_state_dict():
    """Perturbed float32 weights, one tensor in a different dtype from its shard, plus a tied head the shards lack."""
    generator = torch.Generator().manual_seed(1)
    state_dict = {name: torch.randn(shape, generator=generator) for name, shape in SHAPES.items()}
    state_dict["model.norm.weight"] = state_dict["model.norm.weight"].to(torch.float16)
    state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]
    return state_dict


def _files(directory) -> set[str]:
    return {str(path.relative_to(directory)) for path in directory.rglob("*") if path.is_file()}


def test_snapshot_mirrors_the_base_layout(tmp_path):
    base = _base_snapshot(tmp_path)
    out = tmp_path / "out"
    state_dict = _augmented_state_dict()

    assert write_augmented_snapshot(str(base), str(out), state_dict) is True

    assert _files(out) == _files(base) - {".cache/huggingface/download.lock"}
    for name in [*OTHER_FILES, "model.safetensors.index.json"]:
        assert (out / name).read_bytes() == (base / name).read_bytes()
    for shard in SHARDS:
        assert (out / shard).stat().st_size == (base / shard).stat().st_size
        with safe_open(str(base / shard), "pt") as original, safe_open(str(out / shard), "pt") as written:
            assert list(written.keys()) == list(original.keys())
            assert written.metadata() == original.metadata() == {"format": "pt"}
            for name in original.keys():
                before, after = original.get_tensor(name), written.get_tensor(name)
                assert after.dtype == before.dtype and after.shape == before.shape
                assert not torch.equal(after, before)
                assert torch.equal(after, state_dict[name].to(before.dtype))


def test_bin_only_snapshot_is_not_mirrored(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    torch.save({"w": torch.zeros(2)}, base / "pytorch_model.bin")
    (base / "config.json").write_text("{}")
    out = tmp_path / "out"

    assert write_augmented_snapshot(str(base), str(out), {"w": torch.ones(2)}) is False
    assert not out.exists()


@pytest.mark.parametrize("change", ["missing", "reshaped"])
def test_unmatched_tensor_is_not_mirrored(tmp_path, change):
    base = _base_snapshot(tmp_path)
    out = tmp_path / "out"
    state_dict = _augmented_state_dict()
    if change == "missing":
        del state_dict["model.layers.1.mlp.up_proj.weight"]
    else:
        state_dict["model.layers.1.mlp.up_proj.weight"] = torch.zeros(4, 8)

    assert write_augmented_snapshot(str(base), str(out), state_dict) is False
    assert not out.exists()
