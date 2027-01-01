import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
# The orchestrator and the scoring modules run with neither the training stack nor the engine: only the generation
# subprocess (single_grpo_absolute.py, grpo_vllm.py) imports torch, transformers, peft and vLLM. core.logging is allowed:
# the image installs the repo with --no-deps, so it logs through the standard library there.
FORBIDDEN_IMPORTS = (
    "torch",
    "transformers",
    "vllm",
    "axolotl",
    "peft",
    "accelerate",
    "datasets",
    "trl",
    "validator.evaluation.common",
)

IMPORT_SCRIPT = f"""
import sys
import validator.evaluation.evaluators.grpo_absolute
import validator.evaluation.evaluators.code_grading
import validator.evaluation.code_grading
import validator.evaluation.grpo_generation
import validator.evaluation.grpo_loops
import validator.evaluation.grpo_rewards
import validator.evaluation.grpo_scoring
print(sorted(name for name in {FORBIDDEN_IMPORTS!r} if name in sys.modules))
"""


def test_grpo_scorer_imports_without_torch_or_vllm():
    # A fresh interpreter, so modules other tests imported cannot hide an import.
    result = subprocess.run([sys.executable, "-c", IMPORT_SCRIPT], cwd=REPO_ROOT, capture_output=True, text=True, check=True)

    assert result.stdout.strip().splitlines()[-1] == "[]"
