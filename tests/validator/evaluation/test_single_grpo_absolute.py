"""single_grpo_absolute end to end on stand-ins: whose fault each failure is, what is served and what is written.

torch, peft, transformers and validator.evaluation.grpo_vllm (which imports vLLM) are replaced in sys.modules before the
module is imported: none of them is installed in the dev venv, and the sampler's own inputs are tested in
test_grpo_vllm.py. huggingface_hub is the real package with the module's hub calls (HfApi, hf_hub_download,
snapshot_download) replaced by an in-memory hub that serves real config.json and safetensors bytes. The real
model_checks.model_is_a_finetune runs against the stand-in AutoConfig.
"""

import fnmatch
import importlib
import json
import math
import sys
import time
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace

import pytest
import requests
from huggingface_hub.errors import EntryNotFoundError
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.errors import NotASafetensorsRepoError
from huggingface_hub.errors import RepositoryNotFoundError
from huggingface_hub.utils import validate_repo_id

from validator.evaluation.grpo_generation import GrpoGenerationFailure
from validator.evaluation.grpo_generation import GrpoGenerationJob
from validator.evaluation.grpo_generation import GrpoGenerationOutput
from validator.evaluation.grpo_generation import GrpoGenerationRequest
from validator.evaluation.grpo_generation import GrpoSample
from validator.evaluation.grpo_generation import GrpoShardFailure
from validator.evaluation.grpo_generation import GrpoShardJob
from validator.evaluation.grpo_generation import GrpoShardOutput
from validator.evaluation.grpo_generation import GrpoShardStage
from validator.evaluation.grpo_generation import chat_template_sha256
from validator.evaluation.grpo_generation import generation_settings


ORIGINAL = "org/base"
SUBMISSION = "miner/model"
SHA = "a" * 40
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "I8": 1, "I32": 4}
BASE_CONFIG = {
    "architectures": ["Qwen3ForCausalLM"],
    "model_type": "qwen3",
    "hidden_size": 4,
    "hidden_act": "silu",
    "num_hidden_layers": 1,
    "vocab_size": 8,
    "max_position_embeddings": 64,
}
BASE_TENSORS = {
    "model.embed_tokens.weight": ("BF16", [8, 4]),
    "model.layers.0.mlp.up_proj.weight": ("BF16", [6, 4]),
    "lm_head.weight": ("BF16", [8, 4]),
    "mtp.layers.0.proj.weight": ("BF16", [4, 4]),
}
PROMPTS = ["what is two plus two", "reason about it"]


def safetensors_bytes(tensors: dict[str, tuple[str, list[int]]], data: dict[str, bytes] | None = None) -> bytes:
    """Zero-filled tensors, except those given their raw bytes in data."""
    header, offset, body = {}, 0, b""
    for name, (dtype, shape) in tensors.items():
        length = DTYPE_BYTES[dtype] * math.prod(shape)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + length]}
        chunk = (data or {}).get(name, b"\0" * length)
        assert len(chunk) == length
        body += chunk
        offset += length
    raw = json.dumps(header).encode()
    return len(raw).to_bytes(8, "little") + raw + body


def with_one_value(dtype: str, shape: list[int], value: bytes) -> bytes:
    """A tensor's raw bytes: zeros with value (one element, little-endian) in the middle."""
    width = DTYPE_BYTES[dtype]
    count = math.prod(shape)
    return b"\0" * (width * (count // 2)) + value + b"\0" * (width * (count - count // 2 - 1))


def _response(status: int) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    return response


def full_model_files(config: dict | None = None, tensors: dict | None = None) -> dict[str, bytes]:
    weights = {name: spec for name, spec in (tensors or BASE_TENSORS).items() if not name.startswith("mtp.")}
    return {
        "config.json": json.dumps(config or BASE_CONFIG).encode(),
        "model.safetensors": safetensors_bytes(weights),
        "pytorch_model.bin": b"junk",
        "README.md": b"hi",
    }


class FakeHub:
    """Repos as {file name: bytes}; failures as {(repo, operation): exception}."""

    def __init__(self, cache: Path):
        self.cache = cache
        self.repos: dict[str, dict[str, bytes]] = {ORIGINAL: full_model_files(tensors=BASE_TENSORS)}
        self.repos[ORIGINAL]["model.safetensors"] = safetensors_bytes(BASE_TENSORS)
        self.failures: dict[tuple[str, str], BaseException] = {}
        self.calls: list[tuple[str, str]] = []
        self.snapshots: list[dict] = []

    def _call(self, repo: str, operation: str) -> dict[str, bytes]:
        self.calls.append((repo, operation))
        if (repo, operation) in self.failures:
            raise self.failures[(repo, operation)]
        if repo not in self.repos:
            raise RepositoryNotFoundError(f"404 {repo}", response=_response(404))
        return self.repos[repo]

    def model_info(self, repo, token=None):
        validate_repo_id(repo)
        files = self._call(repo, "model_info")
        return SimpleNamespace(sha=SHA, siblings=[SimpleNamespace(rfilename=name) for name in files])

    def get_safetensors_metadata(self, repo, revision=None, token=None):
        files = self._call(repo, "metadata")

        def parse(name):
            data = files[name]
            header = json.loads(data[8 : 8 + int.from_bytes(data[:8], "little")])
            return SimpleNamespace(tensors={k: SimpleNamespace(dtype=v["dtype"], shape=v["shape"]) for k, v in header.items()})

        if "model.safetensors" in files:
            return SimpleNamespace(sharded=False, files_metadata={"model.safetensors": parse("model.safetensors")})
        if "model.safetensors.index.json" in files:
            shards = set(json.loads(files["model.safetensors.index.json"])["weight_map"].values())
            return SimpleNamespace(sharded=True, files_metadata={name: parse(name) for name in shards})
        raise NotASafetensorsRepoError(f"{repo} is not a safetensors repo")

    def hf_hub_download(self, repo, filename, revision=None, local_dir=None, token=None):
        files = self._call(repo, f"download:{filename}")
        if filename not in files:
            raise EntryNotFoundError(f"404 {filename}", response=_response(404))
        target = Path(local_dir or self.cache / repo) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(files[filename])
        return str(target)

    def snapshot_download(self, repo, revision=None, allow_patterns=None, local_dir=None, token=None):
        files = self._call(repo, "snapshot")
        self.snapshots.append({"repo": repo, "revision": revision, "allow_patterns": list(allow_patterns)})
        for name, data in files.items():
            if any(fnmatch.fnmatch(name, pattern) for pattern in allow_patterns):
                (Path(local_dir) / name).parent.mkdir(parents=True, exist_ok=True)
                (Path(local_dir) / name).write_bytes(data)
        return str(local_dir)


class FakeAutoConfig:
    hub: FakeHub
    fail_for: set[str] = set()

    @classmethod
    def from_pretrained(cls, name_or_path, **kwargs):
        if name_or_path in cls.fail_for:
            raise ValueError(f"config of {name_or_path} is unreadable")
        path = Path(name_or_path)
        raw = (path / "config.json").read_bytes() if path.is_dir() else cls.hub.repos[name_or_path]["config.json"]
        config = json.loads(raw)
        if config.get("model_type") == "unknown":
            raise ValueError("Unrecognized model type unknown")
        return SimpleNamespace(**config)


class FakeTokenizer:
    chat_template = "{{ messages }}"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        text = "<s> " + " ".join(message["content"] for message in messages)
        return text + " <think>" if "reason" in text else text

    def encode(self, text, add_special_tokens=True):
        return list(range(len(text.split())))


class FakeAutoTokenizer:
    error: BaseException | None = None

    @classmethod
    def from_pretrained(cls, name, **kwargs):
        if cls.error:
            raise cls.error
        return FakeTokenizer()


class FakeMerged:
    """Saves the original's model tensors (no MTP layers) as a merge would, or what the test sets in ``tensors``/``data``."""

    tensors: dict | None = None
    data: dict[str, bytes] | None = None
    save_error: BaseException | None = None

    def __init__(self, base, adapter, revision):
        self.base, self.adapter, self.revision = base, adapter, revision

    def merge_and_unload(self):
        return self

    def save_pretrained(self, path, safe_serialization):
        if FakeMerged.save_error:
            raise FakeMerged.save_error
        Path(path).mkdir(parents=True)
        (Path(path) / "merged.json").write_text(
            json.dumps({"base": self.base.name, "adapter": self.adapter, "revision": self.revision})
        )
        files = full_model_files(tensors=FakeMerged.tensors)
        (Path(path) / "config.json").write_bytes(files["config.json"])
        weights = {n: spec for n, spec in (FakeMerged.tensors or BASE_TENSORS).items() if not n.startswith("mtp.")}
        (Path(path) / "model.safetensors").write_bytes(safetensors_bytes(weights, FakeMerged.data))


class FakePeftModel:
    error: BaseException | None = None

    @classmethod
    def from_pretrained(cls, base, repo, revision=None, token=None):
        if cls.error:
            raise cls.error
        return FakeMerged(base, repo, revision)


class FakeAutoModel:
    error: BaseException | None = None

    @classmethod
    def from_pretrained(cls, name, **kwargs):
        if cls.error:
            raise cls.error
        return SimpleNamespace(name=name)


class FakeSampler:
    instances: list["FakeSampler"] = []
    start_error: BaseException | None = None
    generate_error: BaseException | None = None
    # Rows whose samples this stand-in returns as unfinished at the time limit.
    unfinished_rows: set[int] = set()

    def __init__(self, model_path, tokenizer, max_model_len, tensor_parallel_size):
        if FakeSampler.start_error:
            raise FakeSampler.start_error
        path = Path(model_path)
        self.files = sorted(p.name for p in path.iterdir() if p.is_file()) if path.is_dir() else None
        self.merged = json.loads((path / "merged.json").read_text()) if (path / "merged.json").exists() else None
        self.args = (model_path, tokenizer, max_model_len, tensor_parallel_size)
        FakeSampler.instances.append(self)

    def generate(self, requests, settings, stop_token_ids, deadline_unix=None):
        if FakeSampler.generate_error:
            raise FakeSampler.generate_error
        self.stop_token_ids = stop_token_ids
        self.deadline_unix = deadline_unix
        self.requests = requests
        return [
            GrpoSample(
                text=f"r{r.row_index}s{r.sample_index}",
                capped=r.sample_index == 0 and r.row_index not in FakeSampler.unfinished_rows,
                unfinished=r.row_index in FakeSampler.unfinished_rows,
            )
            for r in requests
        ]


class ShardRunner:
    """run_engine_shards in process: each job through grpo_engine_shard.run_shard (on FakeSampler), recording devices."""

    def __init__(self, shard_module, real):
        self.shard_module = shard_module
        self.real = real
        self.devices = []

    def __call__(self, jobs, devices):
        self.devices.append(devices)
        return [self.shard_module.run_shard(job) for job in jobs]


@pytest.fixture
def hub(tmp_path):
    return FakeHub(tmp_path / "cache")


@pytest.fixture
def sga(monkeypatch, hub):
    torch = ModuleType("torch")
    torch.bfloat16 = "bfloat16"
    torch.cuda = SimpleNamespace(device_count=lambda: 2)
    peft = ModuleType("peft")
    peft.PeftModel = FakePeftModel
    transformers = ModuleType("transformers")
    transformers.AutoConfig = FakeAutoConfig
    transformers.AutoModelForCausalLM = FakeAutoModel
    transformers.AutoTokenizer = FakeAutoTokenizer
    grpo_vllm = ModuleType("validator.evaluation.grpo_vllm")
    grpo_vllm.VllmSampler = FakeSampler
    grpo_vllm.original_stop_token_ids = lambda model, token: [7]
    stubs = {"torch": torch, "peft": peft, "transformers": transformers, "validator.evaluation.grpo_vllm": grpo_vllm}
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "validator.evaluation.evaluators.single_grpo_absolute", raising=False)
    monkeypatch.delitem(sys.modules, "validator.evaluation.evaluators.grpo_engine_shard", raising=False)
    module = importlib.import_module("validator.evaluation.evaluators.single_grpo_absolute")
    shard_module = importlib.import_module("validator.evaluation.evaluators.grpo_engine_shard")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(module, "run_engine_shards", ShardRunner(shard_module, module.run_engine_shards))

    monkeypatch.setattr(FakeAutoConfig, "hub", hub, raising=False)
    monkeypatch.setattr(FakeAutoConfig, "fail_for", set())
    monkeypatch.setattr(FakeAutoTokenizer, "error", None)
    monkeypatch.setattr(FakePeftModel, "error", None)
    monkeypatch.setattr(FakeAutoModel, "error", None)
    monkeypatch.setattr(FakeMerged, "tensors", None)
    monkeypatch.setattr(FakeMerged, "data", None)
    monkeypatch.setattr(FakeMerged, "save_error", None)
    monkeypatch.setattr(FakeSampler, "instances", [])
    monkeypatch.setattr(FakeSampler, "start_error", None)
    monkeypatch.setattr(FakeSampler, "generate_error", None)
    monkeypatch.setattr(FakeSampler, "unfinished_rows", set())
    monkeypatch.setattr(module, "HfApi", lambda token=None: hub)
    monkeypatch.setattr(module, "hf_hub_download", hub.hf_hub_download)
    monkeypatch.setattr(module, "snapshot_download", hub.snapshot_download)
    yield module
    sys.modules.pop("validator.evaluation.evaluators.single_grpo_absolute", None)
    sys.modules.pop("validator.evaluation.evaluators.grpo_engine_shard", None)


def job(repo: str = SUBMISSION, prompts: list[str] = PROMPTS, max_new_tokens: int = 16) -> GrpoGenerationJob:
    settings = generation_settings().model_copy(update={"samples_per_prompt": 2, "max_new_tokens": max_new_tokens})
    return GrpoGenerationJob(repo=repo, original_model=ORIGINAL, prompts=prompts, seed_key="task", settings=settings)


def failure(result) -> tuple[bool, str]:
    assert isinstance(result, GrpoGenerationFailure), result
    return result.evaluation_error, result.error


def test_original_model_is_served_by_repo_id_and_the_output_is_grouped_per_prompt(sga, hub):
    hub.repos[SUBMISSION] = full_model_files()
    result = sga.generate(job(repo=ORIGINAL))

    assert isinstance(result, GrpoGenerationOutput)
    # One full engine per GPU (2 GPUs), each on its own rows: "<s> what is two plus two" is 6 tokens, the longest
    # prompt; 6 + 16 new tokens.
    first, second = FakeSampler.instances
    assert first.args == second.args == (ORIGINAL, ORIGINAL, 22, 1)
    assert first.stop_token_ids == second.stop_token_ids == [7]
    assert [(r.row_index, r.sample_index) for r in first.requests] == [(0, 0), (0, 1)]
    assert [(r.row_index, r.sample_index) for r in second.requests] == [(1, 0), (1, 1)]
    assert sga.run_engine_shards.devices == [["0", "1"]]
    assert result.is_finetune is False
    assert result.chat_template_sha256 == chat_template_sha256(FakeTokenizer())
    assert result.prompt_opens_reasoning == [False, True]
    assert [[sample.text for sample in row] for row in result.samples] == [["r0s0", "r0s1"], ["r1s0", "r1s1"]]
    assert [[sample.capped for sample in row] for row in result.samples] == [[True, False], [True, False]]
    assert not [call for call in hub.calls if call[0] == SUBMISSION]


def test_full_submission_is_downloaded_checked_and_served_from_disk(sga, hub):
    hub.repos[SUBMISSION] = full_model_files()

    result = sga.generate(job())

    assert isinstance(result, GrpoGenerationOutput)
    assert result.is_finetune is True
    sampler = FakeSampler.instances[0]
    assert sampler.args[1:] == (ORIGINAL, 22, 1)
    # Only the config and the weights the metadata names; never the .bin or anything else in the repo.
    assert sampler.files == ["config.json", "model.safetensors"]
    assert hub.snapshots == [{"repo": SUBMISSION, "revision": SHA, "allow_patterns": ["model.safetensors"]}]
    # The original checkpoint's extra multi-token-prediction tensor, which a fine-tune drops, is not required.


def test_sharded_submission_downloads_the_index_and_its_shards_only(sga, hub):
    names = list(BASE_TENSORS)[:3]
    files = full_model_files()
    del files["model.safetensors"]
    files["model-00001-of-00002.safetensors"] = safetensors_bytes({names[0]: BASE_TENSORS[names[0]]})
    files["model-00002-of-00002.safetensors"] = safetensors_bytes({n: BASE_TENSORS[n] for n in names[1:]})
    files["stray.safetensors"] = safetensors_bytes({"x": ("BF16", [1])})
    weight_map = {names[0]: "model-00001-of-00002.safetensors", **{n: "model-00002-of-00002.safetensors" for n in names[1:]}}
    files["model.safetensors.index.json"] = json.dumps({"weight_map": weight_map}).encode()
    hub.repos[SUBMISSION] = files

    result = sga.generate(job())

    assert isinstance(result, GrpoGenerationOutput)
    assert FakeSampler.instances[0].files == [
        "config.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.safetensors.index.json",
    ]


def test_resized_vocabulary_matching_its_own_config_is_accepted(sga, hub):
    tensors = {**BASE_TENSORS, "model.embed_tokens.weight": ("BF16", [10, 4]), "lm_head.weight": ("F32", [10, 4])}
    hub.repos[SUBMISSION] = full_model_files(config={**BASE_CONFIG, "vocab_size": 10}, tensors=tensors)

    assert isinstance(sga.generate(job()), GrpoGenerationOutput)


def test_lora_is_merged_into_the_original_model_and_the_merged_dir_served(sga, hub):
    hub.repos[SUBMISSION] = {"adapter_config.json": b"{}", "adapter_model.safetensors": b""}

    result = sga.generate(job())

    assert isinstance(result, GrpoGenerationOutput)
    assert result.is_finetune is True
    sampler = FakeSampler.instances[0]
    # The adapter is fetched at the listed revision, so the merge serves the commit that was checked.
    assert sampler.merged == {"base": ORIGINAL, "adapter": SUBMISSION, "revision": SHA}
    assert sampler.args[0].endswith("merged")
    assert hub.snapshots == []


def test_lora_is_refused_unmerged_when_full_weights_are_required(sga, hub):
    """Side tournament rounds: the adapter's base is the miner's own previous model, not the original, so it is never merged."""
    hub.repos[SUBMISSION] = {"adapter_config.json": b"{}", "adapter_model.safetensors": b""}

    evaluation_error, error = failure(sga.generate(job().model_copy(update={"require_full_weights": True})))

    assert evaluation_error is False
    assert "full weights only" in error
    assert FakeSampler.instances == []


@pytest.mark.parametrize(
    "extra",
    [
        {"adapter_model.safetensors": b""},  # adapter weights without their config
        {"adapter_config.json": b"{}"},  # a config beside full weights
        {"sub/adapter_model.bin": b""},
    ],
)
def test_any_adapter_file_fails_a_full_weights_eval_with_the_miner_facing_reason(sga, hub, extra):
    """The Cascade tournament: full weights only, no adapters (LoRA/PEFT); an adapter upload fails the round (the repo's
    fault, never ours), even with full weights beside it."""
    hub.repos[SUBMISSION] = {**full_model_files(), **extra}

    evaluation_error, error = failure(sga.generate(job().model_copy(update={"require_full_weights": True})))

    assert evaluation_error is False
    assert sga.FULL_WEIGHTS_ONLY_REASON in error and "adapter" in error
    assert FakeSampler.instances == []


def test_full_weights_are_checked_against_the_original_model_when_required(sga, hub):
    """Full weights descend from the original model through every round, so the fine-tune check and the tensor checks
    still compare against it."""
    hub.repos[SUBMISSION] = full_model_files()

    result = sga.generate(job().model_copy(update={"require_full_weights": True}))

    assert isinstance(result, GrpoGenerationOutput)
    assert result.is_finetune is True
    assert FakeSampler.instances[0].args[1:] == (ORIGINAL, 22, 1)


def test_lora_that_cannot_be_merged_is_the_miners(sga, hub, monkeypatch):
    hub.repos[SUBMISSION] = {"adapter_config.json": b"{}"}
    monkeypatch.setattr(FakePeftModel, "error", RuntimeError("size mismatch for lora_A"))

    evaluation_error, error = failure(sga.generate(job()))
    assert evaluation_error is False
    assert "LoRA adapter could not be merged" in error


@pytest.mark.parametrize(
    "stage, exception",
    [
        pytest.param("base", OSError("original model shard is corrupt"), id="original-model-load"),
        pytest.param("save", OSError(28, "No space left on device"), id="save-merged-enospc"),
    ],
)
def test_lora_merge_failures_of_ours_are_evaluation_errors(sga, hub, monkeypatch, stage, exception):
    hub.repos[SUBMISSION] = {"adapter_config.json": b"{}"}
    if stage == "base":
        monkeypatch.setattr(FakeAutoModel, "error", exception)
    else:
        monkeypatch.setattr(FakeMerged, "save_error", exception)

    evaluation_error, _ = failure(sga.generate(job()))
    assert evaluation_error is True
    assert FakeSampler.instances == []


def test_lora_adapter_outage_is_an_evaluation_error(sga, hub, monkeypatch):
    hub.repos[SUBMISSION] = {"adapter_config.json": b"{}"}
    monkeypatch.setattr(FakePeftModel, "error", HfHubHTTPError("503", response=_response(503)))

    assert failure(sga.generate(job()))[0] is True


BF16_NAN = (0x7FC0).to_bytes(2, "little")
BF16_INF = (0x7F80).to_bytes(2, "little")
F32_NAN = (0x7FC00000).to_bytes(4, "little")
BF16_LARGEST_FINITE = (0x7F7F).to_bytes(2, "little")
UP_PROJ = "model.layers.0.mlp.up_proj.weight"


def test_lora_merging_into_non_finite_weights_is_the_miners(sga, hub, monkeypatch):
    hub.repos[SUBMISSION] = {"adapter_config.json": b"{}"}
    monkeypatch.setattr(FakeMerged, "data", {UP_PROJ: with_one_value("BF16", [6, 4], BF16_NAN)})

    evaluation_error, error = failure(sga.generate(job()))
    assert evaluation_error is False
    assert "NaN or infinite" in error and UP_PROJ in error
    assert FakeSampler.instances == []


def test_merged_model_missing_a_tensor_is_ours(sga, hub, monkeypatch):
    hub.repos[SUBMISSION] = {"adapter_config.json": b"{}"}
    monkeypatch.setattr(FakeMerged, "tensors", {n: s for n, s in BASE_TENSORS.items() if n != UP_PROJ})

    evaluation_error, error = failure(sga.generate(job()))
    assert evaluation_error is True
    assert UP_PROJ in error


@pytest.mark.parametrize(
    "tensors, data",
    [
        pytest.param(BASE_TENSORS, {UP_PROJ: with_one_value("BF16", [6, 4], BF16_NAN)}, id="bf16-nan"),
        pytest.param(BASE_TENSORS, {UP_PROJ: with_one_value("BF16", [6, 4], BF16_INF)}, id="bf16-inf"),
        pytest.param({**BASE_TENSORS, UP_PROJ: ("F32", [6, 4])}, {UP_PROJ: with_one_value("F32", [6, 4], F32_NAN)}, id="f32-nan"),
    ],
)
def test_full_submission_with_non_finite_weights_is_the_miners(sga, hub, tensors, data):
    weights = {n: s for n, s in tensors.items() if not n.startswith("mtp.")}
    hub.repos[SUBMISSION] = _unusable({"model.safetensors": safetensors_bytes(weights, data)})

    evaluation_error, error = failure(sga.generate(job()))
    assert evaluation_error is False
    assert "NaN or infinite" in error and UP_PROJ in error
    assert FakeSampler.instances == []


def test_largest_finite_weight_is_accepted(sga, hub):
    weights = {n: s for n, s in BASE_TENSORS.items() if not n.startswith("mtp.")}
    data = {UP_PROJ: with_one_value("BF16", [6, 4], BF16_LARGEST_FINITE)}
    hub.repos[SUBMISSION] = _unusable({"model.safetensors": safetensors_bytes(weights, data)})

    assert isinstance(sga.generate(job()), GrpoGenerationOutput)


def test_full_finetune_missing_a_loaded_tensor_is_the_miners(sga, hub):
    weights = {n: s for n, s in BASE_TENSORS.items() if n != UP_PROJ and not n.startswith("mtp.")}
    hub.repos[SUBMISSION] = _unusable({"model.safetensors": safetensors_bytes(weights)})

    evaluation_error, error = failure(sga.generate(job()))
    assert evaluation_error is False
    assert "missing" in error and UP_PROJ in error
    assert FakeSampler.instances == []


def test_tied_head_and_unloaded_tensors_may_be_left_out(sga, hub):
    hub.repos[ORIGINAL]["model.safetensors"] = safetensors_bytes(
        {**BASE_TENSORS, "model.layers.0.self_attn.rotary_emb.inv_freq": ("F32", [2]), "model.mtp_layers.0.w": ("BF16", [4])}
    )
    weights = {n: s for n, s in BASE_TENSORS.items() if n != "lm_head.weight" and not n.startswith("mtp.")}
    hub.repos[SUBMISSION] = full_model_files(config={**BASE_CONFIG, "tie_word_embeddings": True}, tensors=weights)

    assert isinstance(sga.generate(job()), GrpoGenerationOutput)


def test_non_finetune_is_not_held_to_the_original_tensors_but_must_be_finite(sga, hub):
    other = {**BASE_CONFIG, "hidden_act": "gelu"}
    weights = {n: s for n, s in BASE_TENSORS.items() if n != UP_PROJ and not n.startswith("mtp.")}
    hub.repos[SUBMISSION] = full_model_files(config=other, tensors=weights)
    assert isinstance(sga.generate(job()), GrpoGenerationOutput)

    data = {"model.embed_tokens.weight": with_one_value("BF16", [8, 4], BF16_NAN)}
    hub.repos[SUBMISSION]["model.safetensors"] = safetensors_bytes(weights, data)
    assert failure(sga.generate(job()))[0] is False


def test_non_finite_check_reads_in_chunks(sga, tmp_path, monkeypatch):
    monkeypatch.setattr(sga, "NON_FINITE_CHECK_CHUNK_ELEMENTS", 5)
    path = tmp_path / "model.safetensors"
    tensors = {"a": ("BF16", [6, 4]), "b": ("BF16", [6, 4]), "c": ("I32", [2])}
    path.write_bytes(safetensors_bytes(tensors, {"b": b"\0" * 46 + BF16_NAN, "c": b"\xff" * 8}))

    assert sga.non_finite_tensors(path) == ["b"]


def test_prompt_preparation_failure_is_an_evaluation_error(sga, hub, monkeypatch):
    monkeypatch.setattr(FakeAutoTokenizer, "error", OSError("tokenizer.json is corrupt"))

    evaluation_error, _ = failure(sga.generate(job()))
    assert evaluation_error is True


def test_original_model_config_unreadable_is_an_evaluation_error(sga, hub):
    hub.failures[(ORIGINAL, "download:config.json")] = HfHubHTTPError("503", response=_response(503))

    evaluation_error, _ = failure(sga.generate(job()))
    assert evaluation_error is True


def test_prompt_longer_than_the_original_model_allows_is_a_task_error_before_the_submission_is_touched(sga, hub):
    hub.repos[SUBMISSION] = full_model_files()
    long_prompt = " ".join(["word"] * 60)

    evaluation_error, error = failure(sga.generate(job(prompts=[long_prompt, "short"])))

    assert evaluation_error is True
    assert "61 tokens" in error and "77" in error and "64" in error
    assert not [call for call in hub.calls if call[0] == SUBMISSION]
    assert FakeSampler.instances == []


@pytest.mark.parametrize(
    "exception",
    [
        HfHubHTTPError("503 Service Unavailable", response=_response(503)),
        requests.ConnectionError("connection reset"),
    ],
)
def test_repo_listing_outage_is_an_evaluation_error(sga, hub, exception):
    hub.repos[SUBMISSION] = full_model_files()
    hub.failures[(SUBMISSION, "model_info")] = exception

    evaluation_error, _ = failure(sga.generate(job()))
    assert evaluation_error is True


def test_missing_repo_is_the_miners(sga, hub):
    evaluation_error, error = failure(sga.generate(job()))
    assert evaluation_error is False
    assert "repo could not be listed" in error


def test_invalid_repo_id_is_the_miners(sga, hub):
    evaluation_error, _ = failure(sga.generate(job(repo="not//a valid id")))
    assert evaluation_error is False


def test_submission_config_outage_is_an_evaluation_error(sga, hub):
    hub.repos[SUBMISSION] = full_model_files()
    hub.failures[(SUBMISSION, "download:config.json")] = requests.ConnectionError("hub unreachable")

    evaluation_error, _ = failure(sga.generate(job()))
    assert evaluation_error is True
    assert FakeSampler.instances == []


def test_original_model_config_failing_inside_the_finetune_check_is_an_evaluation_error(sga, hub):
    hub.repos[SUBMISSION] = full_model_files()
    FakeAutoConfig.fail_for.add(ORIGINAL)

    evaluation_error, _ = failure(sga.generate(job()))
    assert evaluation_error is True


def _unusable(files: dict[str, bytes]) -> dict[str, bytes]:
    return {**full_model_files(), **files}


def _truncated() -> bytes:
    data = full_model_files()["model.safetensors"]
    return data[:-3]


@pytest.mark.parametrize(
    "files, expected",
    [
        pytest.param({"config.json": b"{not json"}, "could not be parsed", id="config-not-json"),
        pytest.param(
            {"config.json": json.dumps({**BASE_CONFIG, "model_type": "unknown"}).encode()},
            "could not be parsed",
            id="config-unknown-model-type",
        ),
        pytest.param(
            {"config.json": json.dumps({**BASE_CONFIG, "max_position_embeddings": 16}).encode()},
            "declares a context of 16 tokens; the evaluation needs 22",
            id="config-shorter-context",
        ),
        pytest.param(
            {"config.json": json.dumps({**BASE_CONFIG, "model_max_length": 20}).encode()},
            "declares a context of 20 tokens",
            id="config-other-length-key",
        ),
        pytest.param(
            {"config.json": json.dumps({**BASE_CONFIG, "quantization_config": {"quant_method": "fp8"}}).encode()},
            "quantization_config",
            id="quantization-added",
        ),
        pytest.param(
            {"model.safetensors": safetensors_bytes({**BASE_TENSORS, "model.layers.0.mlp.up_proj.weight": ("BF16", [7, 4])})},
            "tensor shapes differ",
            id="shape-mismatch",
        ),
        pytest.param(
            {"model.safetensors": safetensors_bytes({**BASE_TENSORS, "lm_head.weight": ("BF16", [9, 4])})},
            "tensor shapes differ",
            id="vocab-rows-not-its-config",
        ),
        pytest.param(
            {"model.safetensors": safetensors_bytes({**BASE_TENSORS, "model.layers.0.mlp.up_proj.weight": ("I8", [6, 4])})},
            "dtype",
            id="integer-weights",
        ),
        pytest.param({"model.safetensors": _truncated()}, "not complete", id="truncated-weights"),
    ],
)
def test_unusable_submission_is_the_miners(sga, hub, files, expected):
    hub.repos[SUBMISSION] = _unusable(files)

    evaluation_error, error = failure(sga.generate(job()))

    assert evaluation_error is False
    assert expected in error
    assert FakeSampler.instances == []


def test_no_safetensors_is_the_miners(sga, hub):
    files = full_model_files()
    del files["model.safetensors"]
    hub.repos[SUBMISSION] = files

    evaluation_error, error = failure(sga.generate(job()))
    assert evaluation_error is False
    assert "no safetensors weights" in error
    assert hub.snapshots == []


def test_shard_names_must_be_plain_file_names(sga, hub):
    files = full_model_files()
    del files["model.safetensors"]
    files["sub/[x].safetensors"] = safetensors_bytes({"model.embed_tokens.weight": BASE_TENSORS["model.embed_tokens.weight"]})
    files["model.safetensors.index.json"] = json.dumps(
        {"weight_map": {"model.embed_tokens.weight": "sub/[x].safetensors"}}
    ).encode()
    hub.repos[SUBMISSION] = files

    evaluation_error, error = failure(sga.generate(job()))
    assert evaluation_error is False
    assert "plain file names" in error


@pytest.mark.parametrize(
    "exception, evaluation_error",
    [
        (HfHubHTTPError("502 Bad Gateway", response=_response(502)), True),
        (OSError(28, "No space left on device"), True),
        (RepositoryNotFoundError("404 repo deleted", response=_response(404)), False),
    ],
)
def test_weight_download_failure_is_classified(sga, hub, exception, evaluation_error):
    hub.repos[SUBMISSION] = full_model_files()
    hub.failures[(SUBMISSION, "snapshot")] = exception

    assert failure(sga.generate(job()))[0] is evaluation_error


@pytest.mark.parametrize(
    "repo, config, evaluation_error",
    [
        pytest.param(ORIGINAL, None, True, id="original-model"),
        pytest.param(SUBMISSION, BASE_CONFIG, True, id="fine-tune-that-passed-the-checks"),
        pytest.param(SUBMISSION, {**BASE_CONFIG, "hidden_act": "gelu"}, False, id="not-a-fine-tune"),
    ],
)
def test_engine_start_failure(sga, hub, repo, config, evaluation_error):
    hub.repos[SUBMISSION] = full_model_files(config=config)
    FakeSampler.start_error = RuntimeError("Engine core initialization failed. See root cause above.")

    result_error, error = failure(sga.generate(job(repo=repo)))
    assert result_error is evaluation_error
    assert error.startswith("model failed to load in vLLM")


def test_engine_start_outage_is_an_evaluation_error_even_for_a_non_finetune(sga, hub):
    hub.repos[SUBMISSION] = full_model_files(config={**BASE_CONFIG, "hidden_act": "gelu"})
    FakeSampler.start_error = requests.ConnectionError("hub unreachable")

    assert failure(sga.generate(job()))[0] is True


def test_non_finetune_that_loads_is_generated_and_reported(sga, hub):
    hub.repos[SUBMISSION] = full_model_files(config={**BASE_CONFIG, "hidden_act": "gelu"})

    result = sga.generate(job())
    assert isinstance(result, GrpoGenerationOutput)
    assert result.is_finetune is False


def test_generation_failure_is_an_evaluation_error(sga, hub):
    hub.repos[SUBMISSION] = full_model_files()
    FakeSampler.generate_error = RuntimeError("CUDA out of memory")

    assert failure(sga.generate(job()))[0] is True


def test_every_engine_stops_at_the_same_time_limit_and_the_merged_samples_are_complete(sga, hub):
    hub.repos[SUBMISSION] = full_model_files()
    # Row 1 is on the second engine (rows are dealt round-robin), which ran out of time on it.
    FakeSampler.unfinished_rows = {1}
    limited = job().model_copy(update={"deadline_unix": 1_000_000.0})

    result = sga.generate(limited)

    assert isinstance(result, GrpoGenerationOutput)
    assert len(FakeSampler.instances) == 2
    assert [sampler.deadline_unix for sampler in FakeSampler.instances] == [1_000_000.0, 1_000_000.0]
    assert [[sample.unfinished for sample in row] for row in result.samples] == [[False, False], [True, True]]
    assert [[sample.text for sample in row] for row in result.samples] == [["r0s0", "r0s1"], ["r1s0", "r1s1"]]


def test_an_engine_that_finished_nothing_by_the_time_limit_is_an_evaluation_error(sga, hub):
    hub.repos[SUBMISSION] = full_model_files()
    FakeSampler.generate_error = RuntimeError("no sample of 2 finished before the generation time limit")

    evaluation_error, error = failure(sga.generate(job().model_copy(update={"deadline_unix": 1.0})))

    assert evaluation_error is True
    assert "time limit" in error


def test_main_writes_the_output_file(sga, hub, tmp_path, monkeypatch):
    hub.repos[SUBMISSION] = full_model_files()
    job_path, output_path = tmp_path / "job.json", tmp_path / "output.json"
    job_path.write_text(job().model_dump_json())
    monkeypatch.setattr(sys, "argv", ["single_grpo_absolute", str(job_path), str(output_path)])

    sga.main()

    output = GrpoGenerationOutput.model_validate_json(output_path.read_text())
    assert output.is_finetune is True
    assert len(output.samples) == len(PROMPTS)


def test_safetensors_header_check_reads_a_complete_file(sga, tmp_path):
    path = tmp_path / "model.safetensors"
    path.write_bytes(safetensors_bytes({"a": ("BF16", [2, 3]), "b": ("F32", [4])}))

    tensors = sga.read_safetensors_header(path)
    assert {name: (t.dtype, t.shape) for name, t in tensors.items()} == {"a": ("BF16", [2, 3]), "b": ("F32", [4])}


def _with_header(header: dict, data_bytes: int) -> bytes:
    raw = json.dumps(header).encode()
    return len(raw).to_bytes(8, "little") + raw + b"\0" * data_bytes


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"\x01\x02", id="shorter-than-prefix"),
        pytest.param((10**9).to_bytes(8, "little") + b"{}", id="header-length-past-the-end"),
        pytest.param((4).to_bytes(8, "little") + b"nope", id="header-not-json"),
        pytest.param(
            _with_header({"a": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 3]}}, 3), id="length-not-dtype-x-shape"
        ),
        pytest.param(
            _with_header(
                {
                    "a": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
                    "b": {"dtype": "BF16", "shape": [2], "data_offsets": [2, 6]},
                },
                6,
            ),
            id="overlapping-offsets",
        ),
        pytest.param(_with_header({"a": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}, 8), id="trailing-bytes"),
        pytest.param(_with_header({"a": {"dtype": "Q4", "shape": [2], "data_offsets": [0, 1]}}, 1), id="unknown-dtype"),
    ],
)
def test_safetensors_header_check_rejects_defects(sga, tmp_path, content):
    path = tmp_path / "model.safetensors"
    path.write_bytes(content)

    with pytest.raises(ValueError):
        sga.read_safetensors_header(path)


def test_context_limit_is_the_smallest_declared_length_of_the_text_config(sga):
    assert sga.context_limit({"max_position_embeddings": 4096, "seq_length": 2048}) == 2048
    assert sga.context_limit({"text_config": {"max_position_embeddings": 1024}, "max_position_embeddings": 9}) == 1024
    assert sga.context_limit({"hidden_size": 4}) is None


def test_gpu_devices_follow_cuda_visible_devices_else_every_gpu(sga, monkeypatch):
    assert sga.gpu_devices() == ["0", "1"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2, 3")
    assert sga.gpu_devices() == ["2", "3"]


def test_an_engine_that_does_not_start_on_one_gpu_is_reported_as_a_load_failure(sga, hub, monkeypatch):
    hub.repos[SUBMISSION] = full_model_files(config={**BASE_CONFIG, "hidden_act": "gelu"})
    stopped = GrpoShardFailure(stage=GrpoShardStage.STOPPED, error="stopped because another engine failed", infra_error=False)
    start = GrpoShardFailure(stage=GrpoShardStage.ENGINE_START, error="unsupported activation", infra_error=False)
    monkeypatch.setattr(sga, "run_engine_shards", lambda jobs, devices: [stopped, start])

    evaluation_error, error = failure(sga.generate(job()))
    assert evaluation_error is False
    assert error == "model failed to load in vLLM: unsupported activation"


def _shard_jobs(paths: list[str]) -> list[GrpoShardJob]:
    requests = [GrpoGenerationRequest(row_index=i, sample_index=0, prompt_token_ids=[1], seed=10 + i) for i in range(2)]
    return [
        GrpoShardJob(
            served_path=path,
            tokenizer=ORIGINAL,
            max_model_len=8,
            settings=generation_settings(),
            stop_token_ids=[7],
            requests=requests,
        )
        for path in paths
    ]


@pytest.fixture
def fake_shard_processes(sga, monkeypatch, tmp_path):
    monkeypatch.setattr(sga, "run_engine_shards", sga.run_engine_shards.real)
    monkeypatch.setattr(sga, "SHARD_MODULE", "tests.validator.evaluation.fake_engine_shard")
    monkeypatch.setattr(sga.vcst, "GRPO_EVAL_SHARD_POLL_SECONDS", 0.05)
    monkeypatch.setattr(sga.tempfile, "TemporaryDirectory", lambda prefix: _KeptDir(tmp_path))
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    return tmp_path


class _KeptDir:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        return str(self.path)

    def __exit__(self, *exc):
        return False


def test_engine_processes_run_one_per_device_and_return_in_job_order(sga, fake_shard_processes):
    results = sga.run_engine_shards(_shard_jobs(["ok", "ok"]), ["4", "5"])

    assert [type(result) for result in results] == [GrpoShardOutput, GrpoShardOutput]
    assert [sample.text for sample in results[0].samples] == ["seed 10", "seed 11"]
    devices = [(fake_shard_processes / f"shard-{i}.device").read_text() for i in range(2)]
    assert devices == ["4", "5"]


def test_the_first_engine_to_fail_stops_the_others(sga, fake_shard_processes):
    started = time.monotonic()
    hang, failed = sga.run_engine_shards(_shard_jobs(["hang", "fail"]), ["0", "1"])

    assert time.monotonic() - started < 30
    assert hang.stage == GrpoShardStage.STOPPED
    assert (failed.stage, failed.error) == (GrpoShardStage.ENGINE_START, "no kernel for this")


def _process_gone(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return True
    return state == "Z"


def test_an_engine_core_child_is_killed_with_its_engine_process(sga, fake_shard_processes):
    ok, orphan = sga.run_engine_shards(_shard_jobs(["ok", "orphan"]), ["0", "1"])

    assert isinstance(ok, GrpoShardOutput) and isinstance(orphan, GrpoShardOutput)
    child = int((fake_shard_processes / "shard-1.child").read_text())
    deadline = time.monotonic() + 10
    while not _process_gone(child) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert _process_gone(child)


def test_an_engine_that_exits_without_output_is_a_generation_failure(sga, fake_shard_processes):
    ok, crashed = sga.run_engine_shards(_shard_jobs(["ok", "crash"]), ["0", "1"])

    assert isinstance(ok, GrpoShardOutput)
    assert crashed.stage == GrpoShardStage.GENERATION
    assert "without writing its output" in crashed.error


def test_sigterm_exits_through_the_finally_that_stops_the_engines(sga):
    # run_process_tree's SIGTERM on a generation timeout: a SystemExit unwinds run_engine_shards' finally.
    with pytest.raises(SystemExit) as exited:
        sga._exit_on_sigterm(15, None)
    assert exited.value.code == 143
