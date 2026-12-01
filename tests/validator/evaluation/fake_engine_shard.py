"""Stand-in for evaluators/grpo_engine_shard.py, run as a module by run_engine_shards in test_single_grpo_absolute.py.

Its job's served_path says what it does: "ok" answers every request, "fail" reports an engine-start failure, "crash"
exits without writing, "hang" never finishes, "orphan" answers and exits leaving a child running (as vLLM's engine core
can), its pid written next to its output. It writes the CUDA_VISIBLE_DEVICES it saw next to its output.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

from validator.evaluation.grpo_generation import GrpoSample
from validator.evaluation.grpo_generation import GrpoShardFailure
from validator.evaluation.grpo_generation import GrpoShardJob
from validator.evaluation.grpo_generation import GrpoShardOutput
from validator.evaluation.grpo_generation import GrpoShardStage


def main() -> None:
    job = GrpoShardJob.model_validate_json(Path(sys.argv[1]).read_text())
    output = Path(sys.argv[2])
    output.with_suffix(".device").write_text(os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    if job.served_path == "hang":
        while True:
            time.sleep(1)
    if job.served_path == "orphan":
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        output.with_suffix(".child").write_text(str(child.pid))
    if job.served_path == "crash":
        sys.exit(1)
    if job.served_path == "fail":
        failure = GrpoShardFailure(stage=GrpoShardStage.ENGINE_START, error="no kernel for this", infra_error=False)
        output.write_text(failure.model_dump_json())
        return
    samples = [GrpoSample(text=f"seed {r.seed}", capped=False) for r in job.requests]
    output.write_text(GrpoShardOutput(samples=samples).model_dump_json())


if __name__ == "__main__":
    main()
