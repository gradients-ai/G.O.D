"""Quant grade mode (evaluators/quant_grade.py) through quant.main, generation mocked: what each repo is served and held
to, the pass-rate result convention, whose fault each failure is, and the bf16 reference."""

import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

import core.constants as core_cst
import validator.evaluation.constants as vcst
from core.models.dataset_models import GrpoDatasetType
from core.models.quant_models import QuantEvalGpu
from core.models.quant_models import QuantFormat
from core.models.quant_models import QuantGgufFormat
from core.models.quant_models import QuantKind
from core.models.quant_models import QuantMlxSpec
from core.models.reward_models import RewardFunction
from validator.evaluation.errors import EVALUATION_ERROR_RESULT_KEY
from validator.evaluation.evaluators import grpo_absolute
from validator.evaluation.evaluators import quant
from validator.evaluation.evaluators import quant_grade
from validator.evaluation.grpo_generation import GrpoGenerationFailure
from validator.evaluation.grpo_generation import GrpoSample
from validator.evaluation.grpo_rewards import grade_in_workers


REPO = "miner/affine-w4"
OTHER_REPO = "miner/affine-other"
KING = "gradients-io-tournaments/affine-king"
H100_SXM = QuantEvalGpu(name="NVIDIA H100 80GB HBM3", sm_count=132)
A100 = QuantEvalGpu(name="NVIDIA A100-SXM4-80GB", sm_count=108)
W4 = QuantFormat.W4A16_SYM_G128.spec()
MLX = QuantMlxSpec(bits=4, group_size=64)
ANSWER_FN = """def answer_reward(completions, extra_data=None, **kwargs):
    import json
    scores = []
    for completion, item in zip(completions, extra_data or [None] * len(completions)):
        if isinstance(item, str):
            item = json.loads(item)
        scores.append(1.0 if isinstance(item, dict) and str(item.get("answer")) in completion else 0.0)
    return scores
"""
RECORDS = [
    {"prompt": "Q0", "extra": '{"answer": "10"}'},
    {"prompt": "Q1", "extra": '{"answer": "11"}'},
]
DATASET_TYPE = GrpoDatasetType(
    field_prompt="prompt",
    extra_column="extra",
    system_prompt="Solve it.",
    reward_functions=[RewardFunction(reward_func=ANSWER_FN, reward_weight=1.0)],
)
KERNELS = {"model.layers.0.mlp.down_proj": "MacheteLinearKernel"}


def _sample(answer: str) -> GrpoSample:
    return GrpoSample(text=f"<think>working</think>The answer is {answer}", capped=False)


# Row 0: 3 of 4 right; row 1: 1 of 4 right. Pass rate 0.5.
SAMPLES = [
    [_sample("10"), _sample("10"), _sample("10"), _sample("9")],
    [_sample("11"), _sample("0"), _sample("0"), _sample("0")],
]


def _output(kernel_classes=KERNELS) -> quant_grade.QuantGradeOutput:
    return quant_grade.QuantGradeOutput(
        is_finetune=True,
        chat_template_sha256="a" * 64,
        prompt_opens_reasoning=[False, False],
        samples=SAMPLES,
        kernel_classes=kernel_classes,
    )


class FakeGenerate:
    def __init__(self, outcomes=None):
        self.outcomes = outcomes or {}
        self.jobs: list[quant_grade.QuantGradeJob] = []

    def __call__(self, job):
        assert isinstance(job, quant_grade.QuantGradeJob)
        self.jobs.append(job)
        return self.outcomes.get(job.repo, _output())


@pytest.fixture
def grade_env(monkeypatch, tmp_path):
    """quant.main in grade mode with generation mocked; returns (generate, results path)."""
    dataset = tmp_path / "test.json"
    dataset.write_text(json.dumps(RECORDS))
    results_path = tmp_path / "out" / "evaluation_results.json"
    monkeypatch.setattr(quant, "CONTAINER_EVAL_RESULTS_PATH", str(results_path))
    monkeypatch.setattr(quant, "probe_gpu", lambda: H100_SXM)
    monkeypatch.setattr(quant, "record_base_model_params", lambda model: None)
    monkeypatch.setattr(quant_grade, "record_base_model_params", lambda model: None)
    in_process = lambda functions, rows, chunks, processes: grade_in_workers(functions, rows, chunks, processes=0)  # noqa: E731
    monkeypatch.setattr(grpo_absolute, "grade_in_workers", in_process)
    monkeypatch.setattr(quant_grade, "grade_in_workers", in_process)
    generate = FakeGenerate()
    monkeypatch.setattr(quant_grade, "generate_quant_in_subprocess", generate)
    monkeypatch.setattr(quant.subprocess, "run", lambda *a, **k: pytest.fail("loss scoring must not run in grade mode"))
    for name in (
        core_cst.QUANT_SPEC_ENV,
        core_cst.QUANT_FORMAT_ENV,
        core_cst.DECODED_MODEL_URLS_ENV,
        core_cst.QUANT_REFERENCE_MODEL_ENV,
        core_cst.QUANT_CACHED_REFERENCES_ENV,
        core_cst.QUANT_REFERENCE_ONLY_ENV,
        core_cst.QUANT_CALIBRATION_DATASET_URL_ENV,
        "DATASET_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(core_cst.QUANT_GRADE_MODE_ENV, "1")
    monkeypatch.setenv("DATASET", str(dataset))
    monkeypatch.setenv("DATASET_TYPE", DATASET_TYPE.model_dump_json())
    monkeypatch.setenv("ORIGINAL_MODEL", KING)
    monkeypatch.setenv("MODELS", REPO)
    monkeypatch.setenv(core_cst.GRPO_EVAL_SEED_KEY_ENV, "task-1")
    return generate, results_path


def _results(path: Path) -> dict:
    return json.loads(path.read_text())


def test_a_fixed_repo_is_served_as_uploaded_held_to_its_spec_and_stored_as_one_minus_pass_rate(monkeypatch, grade_env):
    generate, results_path = grade_env
    monkeypatch.setenv(core_cst.QUANT_SPEC_ENV, W4.model_dump_json())

    quant.main()

    (job,) = generate.jobs
    assert (job.repo, job.original_model, job.model_path, job.quant_spec) == (REPO, KING, None, W4)
    assert job.system_prompt == "Solve it." and job.seed_key == "task-1"
    assert job.prompts == ["Q0", "Q1"]
    assert job.settings.samples_per_prompt == vcst.GRPO_EVAL_SAMPLES_PER_PROMPT
    assert job.settings.max_new_tokens == vcst.GRPO_EVAL_MAX_NEW_TOKENS
    result = _results(results_path)[REPO]
    # Pass rate 4 / 8: eval_loss = 1 - 0.5; per prompt 1 - 3/4 and 1 - 1/4.
    assert result["eval_loss"] == pytest.approx(0.5)
    assert result["per_example_losses"] == pytest.approx([0.25, 0.75])
    assert result["kernel_classes"] == KERNELS
    assert result["eval_gpu"]["sku"] == "H100 SXM"
    assert result["eval_set_fingerprint"]
    assert "quant_failure" not in result or result.get("quant_failure") is None


def test_a_freeform_repo_is_graded_on_its_decoded_model_with_no_spec(monkeypatch, grade_env, tmp_path):
    generate, results_path = grade_env
    urls = {REPO: {"index.json": "https://s3/i"}}
    monkeypatch.setenv(core_cst.DECODED_MODEL_URLS_ENV, json.dumps(urls))
    monkeypatch.setattr(quant, "materialise_decoded_model", lambda original, got_urls, dest, token: dest)

    quant.main()

    (job,) = generate.jobs
    assert job.model_path is not None and "decoded-" in job.model_path
    assert job.quant_spec is None
    assert _results(results_path)[REPO]["eval_loss"] == pytest.approx(0.5)


def test_an_mlx_repo_is_decoded_here_graded_as_bf16_and_its_decode_freed(monkeypatch, grade_env, tmp_path):
    generate, results_path = grade_env
    spec = MLX
    monkeypatch.setenv(core_cst.QUANT_SPEC_ENV, spec.model_dump_json())
    decoded = []

    def decode(original_model, repo, got_spec, workdir):
        model_dir = workdir / "decoded"
        model_dir.mkdir()
        decoded.append(model_dir)
        return str(model_dir)

    monkeypatch.setitem(quant.LOCAL_DECODERS, QuantKind.MLX, decode)

    quant.main()

    (job,) = generate.jobs
    assert job.model_path == str(decoded[0])
    assert job.quant_spec is None
    assert not decoded[0].parent.exists()
    assert _results(results_path)[REPO]["eval_loss"] == pytest.approx(0.5)


def test_an_mlx_upload_not_in_the_tasks_format_is_a_scored_fail_without_generation(monkeypatch, grade_env):
    generate, results_path = grade_env
    monkeypatch.setenv(core_cst.QUANT_SPEC_ENV, MLX.model_dump_json())

    def decode(*args):
        raise quant.SubmissionNotDecodable("not a 4-bit g64 MLX upload")

    monkeypatch.setitem(quant.LOCAL_DECODERS, QuantKind.MLX, decode)

    quant.main()

    assert generate.jobs == []
    assert _results(results_path)[REPO]["quant_failure"] == "not a 4-bit g64 MLX upload"


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (GrpoGenerationFailure(error="2 of 8 linear layers are not W4A16", evaluation_error=False), "scored"),
        (GrpoGenerationFailure(error="engine core died", evaluation_error=True), "evaluation error"),
    ],
)
def test_generation_failures_keep_whose_fault_they_were(monkeypatch, grade_env, failure, expected):
    generate, results_path = grade_env
    monkeypatch.setenv("MODELS", f"{REPO},{OTHER_REPO}")
    generate.outcomes[REPO] = failure

    quant.main()

    result = _results(results_path)
    if expected == "scored":
        assert (result[REPO]["eval_loss"], result[REPO]["quant_failure"]) == (None, failure.error)
    else:
        assert result[REPO][EVALUATION_ERROR_RESULT_KEY]
        assert "quant_failure" not in result[REPO]
    assert result[OTHER_REPO]["eval_loss"] == pytest.approx(0.5)


def test_the_reference_only_run_grades_the_king_and_caches_it_as_the_reference(monkeypatch, grade_env):
    generate, results_path = grade_env
    monkeypatch.setenv("MODELS", KING)
    monkeypatch.setenv(core_cst.QUANT_REFERENCE_MODEL_ENV, KING)
    monkeypatch.setenv(core_cst.QUANT_CACHED_REFERENCES_ENV, "{}")
    monkeypatch.setenv(core_cst.QUANT_REFERENCE_ONLY_ENV, "1")

    quant.main()

    (job,) = generate.jobs
    assert (job.repo, job.quant_spec, job.model_path) == (KING, None, None)
    results = _results(results_path)
    assert results[vcst.QUANT_REFERENCE_RESULT_KEY] == results[KING]
    assert results[KING]["eval_loss"] == pytest.approx(0.5)


def test_the_reference_only_run_stays_on_an_h100(monkeypatch, grade_env):
    generate, _ = grade_env
    monkeypatch.setenv("MODELS", KING)
    monkeypatch.setenv(core_cst.QUANT_REFERENCE_MODEL_ENV, KING)
    monkeypatch.setenv(core_cst.QUANT_REFERENCE_ONLY_ENV, "1")
    monkeypatch.setattr(quant, "probe_gpu", lambda: A100)

    with pytest.raises(quant.QuantGpuMismatch):
        quant.main()
    assert generate.jobs == []


def test_an_uncached_reference_is_never_generated_next_to_a_submission(monkeypatch, grade_env):
    generate, results_path = grade_env
    monkeypatch.setenv(core_cst.QUANT_REFERENCE_MODEL_ENV, KING)
    monkeypatch.setenv(core_cst.QUANT_CACHED_REFERENCES_ENV, "{}")

    quant.main()

    assert [job.repo for job in generate.jobs] == [REPO]
    assert vcst.QUANT_REFERENCE_RESULT_KEY not in _results(results_path)


def test_a_calibration_set_is_refused_in_grade_mode(monkeypatch, grade_env):
    generate, _ = grade_env
    monkeypatch.setenv("MODELS", KING)
    monkeypatch.setenv(core_cst.QUANT_REFERENCE_MODEL_ENV, KING)
    monkeypatch.setenv(core_cst.QUANT_REFERENCE_ONLY_ENV, "1")
    monkeypatch.setenv(core_cst.QUANT_CALIBRATION_DATASET_URL_ENV, "https://s3/calibration.json")

    with pytest.raises(quant.QuantReferenceOnlyMisuse):
        quant.main()
    assert generate.jobs == []


def test_a_task_without_reward_functions_fails_before_any_model(monkeypatch, grade_env):
    generate, _ = grade_env
    monkeypatch.setenv("DATASET_TYPE", GrpoDatasetType(field_prompt="prompt").model_dump_json())

    with pytest.raises(grpo_absolute.GrpoSelfTestFailed):
        quant.main()
    assert generate.jobs == []


def test_an_already_scored_repo_is_skipped(monkeypatch, grade_env):
    generate, results_path = grade_env
    quant.save_results({REPO: {"is_finetune": True, "eval_loss": 0.1}})

    quant.main()

    assert generate.jobs == []
    assert _results(results_path)[REPO]["eval_loss"] == 0.1


def test_pass_rate_result_flips_the_scalar_and_keeps_the_vector():
    graded = {
        "is_finetune": True,
        "eval_loss": 0.8,
        "per_example_losses": [0.0, 0.4],
        "eval_set_fingerprint": "fp",
        "final_raw_rewards": {},
        "final_weighted_rewards": {},
        "weights": {},
        "grpo": {
            "samples_per_prompt": 4,
            "n_prompts": 2,
            "capped_rate": 0.0,
            "generation": grpo_absolute.generation_settings().model_dump(),
        },
    }
    result = quant_grade.pass_rate_result(graded, KERNELS, H100_SXM)

    assert result["eval_loss"] == pytest.approx(0.2)
    assert result["per_example_losses"] == [0.0, 0.4]
    assert (result["kernel_classes"], result["eval_set_fingerprint"]) == (KERNELS, "fp")


def test_the_grade_orchestrator_imports_no_torch_or_vllm():
    script = (
        "import sys\n"
        "import validator.evaluation.evaluators.quant_grade\n"
        "print(sorted(name for name in ('torch', 'vllm', 'transformers', 'peft') if name in sys.modules))\n"
    )
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run([sys.executable, "-c", script], cwd=root, capture_output=True, text=True, check=True)

    assert result.stdout.strip() == "[]"


def test_grade_mode_is_only_the_literal_one(monkeypatch):
    for value, expected in (("1", True), ("", False), ("true", False), (" 1 ", True)):
        monkeypatch.setenv(core_cst.QUANT_GRADE_MODE_ENV, value)
        assert quant.grade_mode_requested() is expected


def test_the_affine_grade_generation_runs_under_the_4_h_limit(monkeypatch):
    seen = {}

    def fake_generate(job, module, result_type, generation_timeout_seconds):
        seen["limit"] = generation_timeout_seconds
        seen["module"] = module
        return "out"

    monkeypatch.setattr(quant_grade, "generate_in_subprocess", fake_generate)

    assert quant_grade.generate_quant_in_subprocess(object()) == "out"
    assert seen["limit"] == vcst.AFFINE_QUANT_GENERATION_TIMEOUT_SECONDS
    assert seen["module"] == quant_grade.GENERATION_MODULE


GGUF = QuantGgufFormat.GGUF_Q4_K_M.spec()


def test_a_gguf_repo_is_decoded_to_bf16_here_and_graded_in_vllm_with_no_spec(monkeypatch, grade_env):
    # vLLM cannot load a .gguf file: grade mode decodes it (GRADE_MODE_DECODERS), never the llama.cpp file fetch.
    generate, results_path = grade_env
    monkeypatch.setenv(core_cst.QUANT_SPEC_ENV, GGUF.model_dump_json())
    monkeypatch.setenv(core_cst.QUANT_FORMAT_ENV, QuantGgufFormat.GGUF_Q4_K_M.value)
    decoded = []

    def decode(original_model, repo, got_spec, workdir):
        assert (original_model, repo, got_spec) == (KING, REPO, GGUF)
        model_dir = workdir / "decoded"
        model_dir.mkdir()
        decoded.append(model_dir)
        return str(model_dir)

    monkeypatch.setitem(quant.GRADE_MODE_DECODERS, QuantKind.GGUF, decode)
    monkeypatch.setitem(quant.LOCAL_DECODERS, QuantKind.GGUF, lambda *a: pytest.fail("the llama.cpp file fetch ran"))

    quant.main()

    (job,) = generate.jobs
    assert job.model_path == str(decoded[0])
    assert job.quant_spec is None
    assert not decoded[0].parent.exists()
    assert _results(results_path)[REPO]["eval_loss"] == pytest.approx(0.5)


def test_a_gguf_upload_that_fails_its_check_or_decode_is_a_scored_fail_without_generation(monkeypatch, grade_env):
    generate, results_path = grade_env
    monkeypatch.setenv(core_cst.QUANT_SPEC_ENV, GGUF.model_dump_json())
    from validator.evaluation import quant_llamacpp

    def materialise(*args):
        raise quant_llamacpp.GgufSubmissionInvalid("structural: blk.0.ffn_up.weight is Q4_K, Q4_K_M stores it Q6_K")

    fake_decode = types.ModuleType("validator.evaluation.quant_gguf_decode")
    fake_decode.materialise_gguf_model = materialise
    monkeypatch.setitem(sys.modules, "validator.evaluation.quant_gguf_decode", fake_decode)

    quant.main()

    assert generate.jobs == []
    assert _results(results_path)[REPO]["quant_failure"] == "structural: blk.0.ffn_up.weight is Q4_K, Q4_K_M stores it Q6_K"


def test_a_failure_decoding_a_gguf_upload_that_is_not_the_miners_is_an_evaluation_error(monkeypatch, grade_env):
    generate, results_path = grade_env
    monkeypatch.setenv(core_cst.QUANT_SPEC_ENV, GGUF.model_dump_json())

    def materialise(*args):
        raise OSError("No space left on device")

    fake_decode = types.ModuleType("validator.evaluation.quant_gguf_decode")
    fake_decode.materialise_gguf_model = materialise
    monkeypatch.setitem(sys.modules, "validator.evaluation.quant_gguf_decode", fake_decode)

    quant.main()

    assert generate.jobs == []
    assert EVALUATION_ERROR_RESULT_KEY in _results(results_path)[REPO]


def test_loss_scoring_still_loads_a_gguf_file_in_llamacpp():
    assert quant.LOCAL_DECODERS[QuantKind.GGUF] is quant._fetch_gguf
    assert quant.GRADE_MODE_DECODERS == {QuantKind.GGUF: quant._decode_gguf}
