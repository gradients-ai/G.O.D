"""single_quant_grade and quant_grade_shard on stand-ins: the config, load and layer checks of loss scoring around GRPO
generation, and whose fault each failure is.

torch, peft, transformers, validator.evaluation.grpo_vllm and validator.evaluation.quant_vllm (both import vLLM) are
replaced in sys.modules before the modules are imported. The engine processes run in process (run_engine_shards is
replaced by a runner that calls quant_grade_shard.run_shard on each job).
"""

import importlib
import sys
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace

import pytest
import requests

import validator.evaluation.constants as vcst
from core.models.quant_models import QuantFormat
from validator.evaluation.evaluators.quant_grade import QuantGradeJob
from validator.evaluation.evaluators.quant_grade import QuantGradeOutput
from validator.evaluation.evaluators.quant_grade import QuantGradeShardJob
from validator.evaluation.evaluators.quant_grade import QuantGradeShardOutput
from validator.evaluation.grpo_generation import GrpoGenerationFailure
from validator.evaluation.grpo_generation import GrpoSample
from validator.evaluation.grpo_generation import GrpoShardStage
from validator.evaluation.grpo_generation import generation_settings
from validator.evaluation.quant_loss import QuantKernelMismatch


KING = "org/king"
REPO = "miner/w4"
W4 = QuantFormat.W4A16_SYM_G128.spec()
KERNELS = {"model.layers.0.mlp.down_proj": "MacheteLinearKernel"}
MODULES = (
    "validator.evaluation.evaluators.single_grpo_absolute",
    "validator.evaluation.evaluators.single_quant_grade",
    "validator.evaluation.evaluators.quant_grade_shard",
    "validator.evaluation.evaluators.quant_grade_llamacpp_shard",
)
GGUF_TYPES = {"blk.0.attn_q.weight": "Q4_K", "blk.0.ffn_down.weight": "Q6_K"}


class FakeTokenizer:
    chat_template = "{{ messages }}"
    eos_token_id = None

    def decode(self, token_ids, skip_special_tokens=False):
        return "".join(f"<{token}>" for token in token_ids)

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        return "<s> " + " ".join(message["content"] for message in messages)

    def encode(self, text, add_special_tokens=True):
        return list(range(len(text.split())))


class FakeSampler:
    instances: list["FakeSampler"] = []
    start_error: BaseException | None = None

    def __init__(self, model_path, tokenizer, max_model_len, tensor_parallel_size):
        if FakeSampler.start_error:
            raise FakeSampler.start_error
        self.args = (model_path, tokenizer, max_model_len, tensor_parallel_size)
        self.llm = SimpleNamespace(path=model_path)
        FakeSampler.instances.append(self)

    def generate(self, requests, settings, stop_token_ids, deadline_unix=None):
        return [GrpoSample(text=f"r{r.row_index}s{r.sample_index}", capped=False) for r in requests]


class LayerCheck:
    """quant_vllm.checked_kernel_classes stand-in: records its spec and raises `error` when set."""

    def __init__(self):
        self.calls = []
        self.error: BaseException | None = None

    def __call__(self, llm, spec, expected_kernels, config_loader=None):
        self.calls.append((llm.path, spec, expected_kernels))
        if self.error:
            raise self.error
        return dict(KERNELS) if spec is not None else {}


@pytest.fixture
def stack(monkeypatch, tmp_path):
    torch = ModuleType("torch")
    torch.bfloat16 = "bfloat16"
    torch.cuda = SimpleNamespace(device_count=lambda: 2)
    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda name, **kwargs: FakeTokenizer())
    transformers.AutoConfig = object
    transformers.AutoModelForCausalLM = object
    peft = ModuleType("peft")
    peft.PeftModel = object
    grpo_vllm = ModuleType("validator.evaluation.grpo_vllm")
    grpo_vllm.VllmSampler = FakeSampler
    grpo_vllm.original_stop_token_ids = lambda model, token: [7]
    layer_check = LayerCheck()
    patched = []
    quant_vllm = ModuleType("validator.evaluation.quant_vllm")
    quant_vllm.checked_kernel_classes = layer_check
    quant_vllm.disable_humming_stream_k = lambda: patched.append(True)
    quant_vllm.expected_kernels_for = lambda spec: frozenset({"MacheteLinearKernel"})
    quant_vllm.resolved_model_config = lambda config: config
    for name, module in {
        "torch": torch,
        "transformers": transformers,
        "peft": peft,
        "validator.evaluation.grpo_vllm": grpo_vllm,
        "validator.evaluation.quant_vllm": quant_vllm,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    for name in MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    sqg = importlib.import_module("validator.evaluation.evaluators.single_quant_grade")
    shard = importlib.import_module("validator.evaluation.evaluators.quant_grade_shard")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    runs = []

    def run_engine_shards(jobs, devices, shard_module=None, output_type=None):
        runs.append(SimpleNamespace(jobs=jobs, devices=devices, shard_module=shard_module, output_type=output_type))
        return [shard.run_shard(QuantGradeShardJob.model_validate_json(job.model_dump_json())) for job in jobs]

    monkeypatch.setattr(sqg, "run_engine_shards", run_engine_shards)
    monkeypatch.setattr(sqg, "original_model_config", lambda model: {"max_position_embeddings": 65536})
    downloads = []

    def snapshot_download(repo, allow_patterns, local_dir, token):
        downloads.append((repo, allow_patterns))
        return str(local_dir)

    monkeypatch.setattr(sqg, "snapshot_download", snapshot_download)
    verdicts = {}
    monkeypatch.setattr(sqg, "fixed_config_verdict", lambda repo, spec, check: verdicts.get(repo))
    monkeypatch.setattr(FakeSampler, "instances", [])
    monkeypatch.setattr(FakeSampler, "start_error", None)
    yield SimpleNamespace(
        sqg=sqg, shard=shard, runs=runs, downloads=downloads, verdicts=verdicts, layer_check=layer_check, patched=patched
    )
    for name in MODULES:
        sys.modules.pop(name, None)


def _job(repo=REPO, quant_spec=W4, model_path=None, llamacpp=False) -> QuantGradeJob:
    settings = generation_settings().model_copy(update={"samples_per_prompt": 2, "max_new_tokens": 16})
    return QuantGradeJob(
        repo=repo,
        original_model=KING,
        prompts=["what is two plus two", "and three"],
        system_prompt="Solve it.",
        seed_key="task",
        settings=settings,
        model_path=model_path,
        quant_spec=quant_spec,
        llamacpp=llamacpp,
    )


def test_a_fixed_repo_is_downloaded_served_on_one_checked_engine_per_gpu_and_grouped(stack):
    result = stack.sqg.generate(_job())

    assert isinstance(result, QuantGradeOutput)
    assert stack.downloads == [(REPO, stack.sqg.SERVED_FILE_PATTERNS)]
    (run,) = stack.runs
    assert run.devices == ["0", "1"]
    assert run.shard_module == "validator.evaluation.evaluators.quant_grade_shard"
    assert run.output_type is QuantGradeShardOutput
    assert [(job.repo, job.quant_spec, job.tokenizer) for job in run.jobs] == [(REPO, W4, KING)] * 2
    # Both engines serve the downloaded files; rows are dealt between them.
    assert {sampler.args[0] for sampler in FakeSampler.instances} == {run.jobs[0].served_path}
    assert [len(job.requests) for job in run.jobs] == [2, 2]
    assert [call[1] for call in stack.layer_check.calls] == [W4, W4]
    assert len(stack.patched) == 2
    assert result.kernel_classes == KERNELS
    assert result.is_finetune is True
    assert [[sample.text for sample in row] for row in result.samples] == [["r0s0", "r0s1"], ["r1s0", "r1s1"]]


def test_a_decoded_model_is_served_from_its_dir_with_no_download_and_no_spec(stack, tmp_path):
    result = stack.sqg.generate(_job(quant_spec=None, model_path=str(tmp_path)))

    assert isinstance(result, QuantGradeOutput)
    assert stack.downloads == []
    assert {sampler.args[0] for sampler in FakeSampler.instances} == {str(tmp_path)}
    assert [call[1] for call in stack.layer_check.calls] == [None, None]
    assert result.kernel_classes == {}


def test_a_config_that_is_not_the_spec_is_a_scored_fail_before_any_engine(stack):
    stack.verdicts[REPO] = {"is_finetune": True, "eval_loss": None, "quant_failure": "quantization_config is not W4A16"}

    result = stack.sqg.generate(_job())

    assert result == GrpoGenerationFailure(error="quantization_config is not W4A16", evaluation_error=False)
    assert stack.runs == [] and stack.downloads == []


def test_a_config_the_hub_would_not_serve_is_an_evaluation_error(stack):
    stack.verdicts[REPO] = {"evaluation_error": "503 from the hub"}

    result = stack.sqg.generate(_job())

    assert isinstance(result, GrpoGenerationFailure) and result.evaluation_error is True


def test_a_layer_or_kernel_mismatch_is_the_submissions_scored_fail(stack):
    stack.layer_check.error = QuantKernelMismatch("3 of 8 linear layers are not W4A16")

    result = stack.sqg.generate(_job())

    assert result == GrpoGenerationFailure(error="3 of 8 linear layers are not W4A16", evaluation_error=False)


@pytest.mark.parametrize(
    ("repo", "error", "evaluation_error"),
    [
        (REPO, ValueError("unsupported quantization scheme"), False),
        (REPO, requests.ConnectionError("connection reset"), True),
        (KING, ValueError("out of memory"), True),
    ],
)
def test_a_model_that_does_not_load_is_the_submissions_unless_an_outage_or_the_input_model(
    stack, monkeypatch, repo, error, evaluation_error
):
    monkeypatch.setattr(FakeSampler, "start_error", error)

    result = stack.sqg.generate(_job(repo=repo, quant_spec=None if repo == KING else W4))

    assert isinstance(result, GrpoGenerationFailure)
    assert result.evaluation_error is evaluation_error
    assert result.error.startswith("model failed to load in vLLM")


@pytest.mark.parametrize(
    ("error", "evaluation_error"),
    [(ValueError("Repository Not Found"), False), (requests.ConnectionError("connection reset"), True)],
)
def test_a_download_failure_is_an_outage_or_the_repo(stack, monkeypatch, error, evaluation_error):
    def refuse(*args, **kwargs):
        raise error

    monkeypatch.setattr(stack.sqg, "snapshot_download", refuse)

    result = stack.sqg.generate(_job())

    assert isinstance(result, GrpoGenerationFailure) and result.evaluation_error is evaluation_error
    assert stack.runs == []


def test_a_prompt_too_long_for_the_input_model_is_ours(stack, monkeypatch):
    monkeypatch.setattr(stack.sqg, "original_model_config", lambda model: {"max_position_embeddings": 8})

    result = stack.sqg.generate(_job())

    assert isinstance(result, GrpoGenerationFailure) and result.evaluation_error is True
    assert stack.runs == []


def test_a_missing_stream_k_patch_target_is_a_broken_image_not_the_miners(stack, monkeypatch):
    def broken():
        raise RuntimeError("humming.tune._get_heuristics_config is missing")

    monkeypatch.setattr(stack.shard, "disable_humming_stream_k", broken)

    result = stack.sqg.generate(_job())

    assert isinstance(result, GrpoGenerationFailure) and result.evaluation_error is True


def test_an_engine_start_failure_is_reported_before_a_layer_mismatch(stack):
    failures = [
        stack.shard.GrpoShardFailure(stage=GrpoShardStage.LAYER_CHECK, error="layers", infra_error=False),
        stack.shard.GrpoShardFailure(stage=GrpoShardStage.ENGINE_START, error="load", infra_error=False),
    ]
    stack.sqg.run_engine_shards = lambda jobs, devices, shard_module=None, output_type=None: failures

    result = stack.sqg.generate(_job())

    assert result.error == "model failed to load in vLLM: load"


class FakeLlamaBackend:
    """grpo_llamacpp.LlamaCppBackend stand-in: every sequence samples two tokens, then the stop token 7."""

    instances: list["FakeLlamaBackend"] = []
    start_error: BaseException | None = None
    sample_error: BaseException | None = None

    def __init__(self, model_path, max_model_len, n_slots):
        if FakeLlamaBackend.start_error:
            raise FakeLlamaBackend.start_error
        self.args = (model_path, max_model_len, n_slots)
        self.n_slots, self.n_batch, self.n_vocab = n_slots, 512, 1000
        self.drawn = {}
        FakeLlamaBackend.instances.append(self)

    def start(self, slot, seed, settings):
        self.drawn[slot] = 0

    def decode(self, tokens, positions, slots, logits):
        pass

    def sample(self, slot, batch_index):
        if FakeLlamaBackend.sample_error:
            raise FakeLlamaBackend.sample_error
        self.drawn[slot] += 1
        return [3, 4, 7][self.drawn[slot] - 1]

    def release(self, slot):
        del self.drawn[slot]


class LlamaLog:
    """quant_llamacpp's GPU-fault mirror stand-in: what was mirrored where, in order, and whether a fault was logged."""

    def __init__(self):
        self.events = []
        self.fault = False

    def mirror(self, path):
        self.events.append(("mirror", str(path)))

    def mark(self):
        self.events.append(("load started",))


@pytest.fixture
def llama_stack(stack, monkeypatch, tmp_path):
    from validator.evaluation import grpo_llamacpp
    from validator.evaluation import quant_llamacpp

    shard = importlib.import_module("validator.evaluation.evaluators.quant_grade_llamacpp_shard")
    log = LlamaLog()
    offload = []
    monkeypatch.setattr(quant_llamacpp, "mirror_gpu_faults_to", log.mirror)
    monkeypatch.setattr(quant_llamacpp, "mark_file_load_started", log.mark)
    monkeypatch.setattr(quant_llamacpp, "require_gpu_offload", lambda: offload.append(True))
    monkeypatch.setattr(quant_llamacpp, "quantised_tensor_types", lambda path: dict(GGUF_TYPES))
    monkeypatch.setattr(quant_llamacpp, "gpu_fault_logged", lambda: log.fault)
    monkeypatch.setattr(quant_llamacpp, "llama_log_tail", lambda: "ggml_cuda: out of memory" if log.fault else "")
    monkeypatch.setattr(grpo_llamacpp, "LlamaCppBackend", FakeLlamaBackend)
    monkeypatch.setattr(FakeLlamaBackend, "instances", [])
    monkeypatch.setattr(FakeLlamaBackend, "start_error", None)
    monkeypatch.setattr(FakeLlamaBackend, "sample_error", None)

    def run_engine_shards(jobs, devices, shard_module=None, output_type=None):
        stack.runs.append(SimpleNamespace(jobs=jobs, devices=devices, shard_module=shard_module, output_type=output_type))
        assert shard_module == "validator.evaluation.evaluators.quant_grade_llamacpp_shard"
        return [shard.run_shard(QuantGradeShardJob.model_validate_json(job.model_dump_json())) for job in jobs]

    monkeypatch.setattr(stack.sqg, "run_engine_shards", run_engine_shards)
    gguf = tmp_path / "model-Q4_K_M.gguf"
    gguf.write_bytes(b"GGUF")
    return SimpleNamespace(stack=stack, shard=shard, log=log, offload=offload, gguf=str(gguf))


def _gguf_job(llama_stack, repo=REPO) -> QuantGradeJob:
    return _job(repo=repo, quant_spec=None, model_path=llama_stack.gguf, llamacpp=True)


def test_a_gguf_file_generates_in_llama_cpp_on_one_engine_per_gpu_with_no_download_or_config_check(llama_stack):
    stack = llama_stack.stack
    stack.verdicts[REPO] = {"quant_failure": "the config check must not run on a GGUF file"}

    result = stack.sqg.generate(_gguf_job(llama_stack))

    assert isinstance(result, QuantGradeOutput)
    assert stack.downloads == [] and stack.layer_check.calls == [] and FakeSampler.instances == []
    (run,) = stack.runs
    assert run.devices == ["0", "1"] and [len(job.requests) for job in run.jobs] == [2, 2]
    assert {job.served_path for job in run.jobs} == {llama_stack.gguf}
    logs = [job.gpu_fault_log for job in run.jobs]
    assert None not in logs and len(set(logs)) == 2
    # Each engine mirrors its GPU faults to its own log, then marks the load, then loads the file.
    assert llama_stack.log.events == [("mirror", logs[0]), ("load started",), ("mirror", logs[1]), ("load started",)]
    assert [backend.args for backend in FakeLlamaBackend.instances] == [
        (llama_stack.gguf, run.jobs[0].max_model_len, vcst.QUANT_LLAMACPP_GRADE_SEQUENCES)
    ] * 2
    assert result.kernel_classes == GGUF_TYPES
    # Stopped by the input model's stop token (7): counted, not in the text.
    assert [[(sample.text, sample.n_tokens) for sample in row] for row in result.samples] == [[("<3><4>", 3)] * 2] * 2


def test_a_gguf_job_without_its_checked_file_is_ours(llama_stack):
    result = llama_stack.stack.sqg.generate(_job(quant_spec=None, model_path=None, llamacpp=True))

    assert isinstance(result, GrpoGenerationFailure) and result.evaluation_error is True
    assert llama_stack.stack.runs == []


@pytest.mark.parametrize(("gpu_fault", "evaluation_error"), [(False, False), (True, True)])
def test_a_file_that_does_not_load_in_llama_cpp_is_the_files_unless_the_gpu_faulted(
    llama_stack, monkeypatch, gpu_fault, evaluation_error
):
    monkeypatch.setattr(FakeLlamaBackend, "start_error", ValueError("llama.cpp could not load the file"))
    llama_stack.log.fault = gpu_fault

    result = llama_stack.stack.sqg.generate(_gguf_job(llama_stack))

    assert isinstance(result, GrpoGenerationFailure) and result.evaluation_error is evaluation_error
    if not gpu_fault:
        assert result.error.startswith("model failed to load in llama.cpp")


def test_a_container_that_cannot_offload_to_a_gpu_is_ours_before_the_file_is_loaded(llama_stack, monkeypatch):
    from validator.evaluation import quant_llamacpp

    def no_gpu():
        raise quant_llamacpp.LlamaCppUnavailable("this llama.cpp build or container cannot offload to a GPU")

    monkeypatch.setattr(quant_llamacpp, "require_gpu_offload", no_gpu)

    result = llama_stack.stack.sqg.generate(_gguf_job(llama_stack))

    assert isinstance(result, GrpoGenerationFailure) and result.evaluation_error is True
    assert FakeLlamaBackend.instances == [] and ("load started",) not in llama_stack.log.events


def test_a_failure_while_generating_from_a_loaded_file_is_ours(llama_stack, monkeypatch):
    monkeypatch.setattr(FakeLlamaBackend, "sample_error", RuntimeError("llama_decode returned -3"))

    result = llama_stack.stack.sqg.generate(_gguf_job(llama_stack))

    assert isinstance(result, GrpoGenerationFailure) and result.evaluation_error is True


@pytest.mark.parametrize(
    ("returncode", "log_lines", "outcome"),
    [
        # Aborted once the file was handed to llama.cpp, no GPU fault logged: the file's.
        (-6, [vcst.QUANT_LLAMACPP_FILE_LOAD_STARTED], "scored"),
        (-11, [vcst.QUANT_LLAMACPP_FILE_LOAD_STARTED], "scored"),
        # A GPU fault was mirrored before the abort: ours.
        (-6, [vcst.QUANT_LLAMACPP_FILE_LOAD_STARTED, "ggml_cuda_error: out of memory"], "ours"),
        # Died before the file load started, or killed (the OOM killer): never the file's.
        (-6, [], "ours"),
        (-9, [vcst.QUANT_LLAMACPP_FILE_LOAD_STARTED], "ours"),
        (1, [vcst.QUANT_LLAMACPP_FILE_LOAD_STARTED], "ours"),
    ],
)
def test_an_engine_that_dies_is_settled_from_its_gpu_fault_mirror(llama_stack, returncode, log_lines, outcome):
    stack = llama_stack.stack
    seen = []

    def run_engine_shards(jobs, devices, shard_module=None, output_type=None):
        seen.extend(jobs)
        Path(jobs[0].gpu_fault_log).write_text("".join(line + "\n" for line in log_lines))
        crashed = stack.shard.GrpoShardFailure(
            stage=GrpoShardStage.GENERATION,
            error=f"engine process exited with status {returncode} without writing its output",
            infra_error=False,
            returncode=returncode,
        )
        stopped = stack.shard.GrpoShardFailure(stage=GrpoShardStage.STOPPED, error="stopped", infra_error=False)
        return [crashed, stopped]

    stack.sqg.run_engine_shards = run_engine_shards

    result = stack.sqg.generate(_gguf_job(llama_stack))

    assert isinstance(result, GrpoGenerationFailure)
    assert result.evaluation_error is (outcome == "ours")
    if outcome == "scored":
        assert result.error.startswith("llama.cpp aborted while loading or generating from the file")
    # The mirror logs are gone with the generation.
    assert not Path(seen[0].gpu_fault_log).exists()


def test_a_vllm_engine_that_dies_is_never_settled_as_a_llama_cpp_crash(stack):
    crashed = stack.shard.GrpoShardFailure(
        stage=GrpoShardStage.GENERATION, error="exited with status -6", infra_error=False, returncode=-6
    )
    stack.sqg.run_engine_shards = lambda jobs, devices, shard_module=None, output_type=None: [crashed, crashed]

    result = stack.sqg.generate(_job())

    assert isinstance(result, GrpoGenerationFailure) and result.evaluation_error is True
