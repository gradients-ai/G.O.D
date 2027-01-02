"""Terminal-Bench 2 on a rented GPU box (build plan C8): the team's TB2 tooling of conclusions C62/C67, driven from Python.

No new harness: Harbor runs the tasks with the Qwen Code agent, and the model is served by vLLM on the same box. The stack,
pins and checks are those of the C67 scripts (tb21b.sh, tb21c.sh): Harbor 0.31.0, agent qwen-coder 0.30.6, the
terminal-bench-2-1 task files from the team bucket tarball (89 tasks, sha256 3ed3931d7caf6cfb...), vLLM 0.35.0 with
transformers 5.25.1 and the qwen3 tool-call and reasoning parsers, reached by the task containers through the docker bridge
(http://172.17.0.1:<port>/v1). The agent cap is set by patching Harbor's printed config (override_timeout_sec), which is
checked before the run, and a task subset goes into datasets[0].task_names of the same config.

The box is reached through an injected BoxClient (one shell command at a time), so everything here is testable with a fake.
Long steps are started with nohup and then waited for by a separate, repeatable command, so a dropped connection does not
kill a run, and a job that already finished on the box is collected, not run again.

No wall-clock limit ends a run (WanderingWeights 2027-01-01: a benchmark is never stopped before it is done). A Harbor job
is waited for (wait_for_background) until its process exits, however long it takes; it counts as dead only when its
process is gone without an exit code, or when the box stays unreachable for BOX_UNREACHABLE_S in a row (a liveness
check, not a duration cap). The limits that stay are the benchmark's own rules: the per-trial agent cap
(TB2_AGENT_TIMEOUT_S, Harbor's override_timeout_sec) and the served context (ServeConfig.max_model_len); and the setup
steps that get a box ready (SETUP_TIMEOUT_S, SERVE_TIMEOUT_S), which run before any trial.

Scoring (the care points of C67): a trial passes when its reward is 1; the pass rate is recomputed from the per-trial
rewards (Harbor's own mean leaves unscored trials out). A trial whose model never ran (no reward and no output tokens: the
agent install failed, the environment did not start) is an infra failure, not a fail: it is rerun once, then left out (None).
The two qemu tasks always fail the agent install and are not in the pool.
"""

import asyncio
import hashlib
import json
import shlex
import statistics
import time
from dataclasses import dataclass
from dataclasses import field
from typing import Protocol

from core.logging import get_logger
from ops.tools.benchmarks import constants as cst
from ops.tools.benchmarks.common import BenchmarkItem


logger = get_logger(__name__)

HARBOR_VERSION = "0.31.0"
AGENT = "qwen-coder"
AGENT_VERSION = "0.30.6"
VLLM_VERSION = "0.35.0"
TRANSFORMERS_VERSION = "5.25.1"
SUITE = "terminal-bench-2-1"
SUITE_SHA256_PREFIX = "3ed3931d7caf6cfb"
SUITE_OBJECT_KEY = "experiments/tb2-daniel-grpo-model/terminal-bench-2-1.tgz"  # team bucket; pass a presigned URL
SUITE_TASK_COUNT = 89
# The agent's install downloads these in every trial; a box that cannot reach them fails every task (one Lium host did).
NETWORK_CHECK_URLS = (
    "https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.2/install.sh",
    "https://nodejs.org/dist/v22.12.0/node-v22.12.0-linux-x64.tar.xz",
    "https://registry.npmjs.org/@qwen-code%2fqwen-code",
)
# Always an infra failure (apt 404 on the bullseye security mirror during the agent install): never in the pool.
EXCLUDED_TASKS = ("qemu-alpine-ssh", "qemu-startup")
SUITE_TASKS = (
    "adaptive-rejection-sampler bn-fit-modify break-filter-js-from-html build-cython-ext build-pmars build-pov-ray "
    "caffe-cifar-10 cancel-async-tasks chess-best-move circuit-fibsqrt cobol-modernization code-from-image compile-compcert "
    "configure-git-webserver constraints-scheduling count-dataset-tokens crack-7z-hash custom-memory-heap-crash "
    "db-wal-recovery distribution-search dna-assembly dna-insert extract-elf extract-moves-from-video "
    "feal-differential-cryptanalysis feal-linear-cryptanalysis filter-js-from-html financial-document-processor "
    "fix-code-vulnerability fix-git fix-ocaml-gc gcode-to-text git-leak-recovery git-multibranch gpt2-codegolf "
    "headless-terminal hf-model-inference install-windows-3.11 kv-store-grpc large-scale-text-editing largest-eigenval "
    "llm-inference-batching-scheduler log-summary-date-ranges mailman make-doom-for-mips make-mips-interpreter "
    "mcmc-sampling-stan merge-diff-arc-agi-task model-extraction-relu-logits modernize-scientific-stack mteb-leaderboard "
    "mteb-retrieve multi-source-data-merger nginx-request-logging openssl-selfsigned-cert overfull-hbox password-recovery "
    "path-tracing path-tracing-reverse polyglot-c-py polyglot-rust-c portfolio-optimization protein-assembly "
    "prove-plus-comm pypi-server pytorch-model-cli pytorch-model-recovery qemu-alpine-ssh qemu-startup query-optimize "
    "raman-fitting regex-chess regex-log reshard-c4-data rstan-to-pystan sam-cell-seg sanitize-git-repo "
    "schemelike-metacircular-eval sparql-university sqlite-db-truncate sqlite-with-gcov torch-pipeline-parallelism "
    "torch-tensor-parallelism train-fasttext tune-mjcf video-processing vulnerable-secret winning-avg-corewars "
    "write-compressor"
).split()
POOL_TASKS = tuple(task for task in SUITE_TASKS if task not in EXCLUDED_TASKS)  # 87 scored tasks, as in C67

ROOT = "/root"
BRIDGE_HOST = "172.17.0.1"
MARKER = "TB2BOX"
SETUP_TIMEOUT_S = 3600.0  # getting the box ready: no trial runs yet
SERVE_TIMEOUT_S = 3600.0  # download + load + tool-call smoke, before any trial
TRIAL_OVERHEAD_S = 900.0  # environment start, agent install, verifier: on top of the agent cap, per wave (estimates only)
# Waiting on a background job (wait_for_background): each wait command returns after at most WAIT_CHUNK_S with the job's
# state; a box that cannot be reached is retried every BOX_RECONNECT_S and the job is dead once it has been unreachable
# for BOX_UNREACHABLE_S in a row. None of these ends a job that is running.
WAIT_CHUNK_S = 600.0
BOX_RECONNECT_S = 60.0
BOX_UNREACHABLE_S = 30 * 60.0
BOX_STEP_RETRIES = 3  # a repeatable box step (launch, collect, health, discard) whose ssh call failed is tried again


class TB2BoxError(RuntimeError):
    pass


class BoxJobDead(TB2BoxError):
    """A background job on a box is dead: its process is gone without an exit code, or the box stayed unreachable."""


@dataclass(frozen=True)
class BoxResult:
    exit_code: int
    stdout: str
    stderr: str = ""


class BoxClient(Protocol):
    """One shell command on the rented box (bash, as root). env carries secrets (presigned URL, HF token): a client must
    not log them. Raises on a lost connection; a non-zero exit is a BoxResult."""

    async def run(self, command: str, *, timeout_s: float, env: dict[str, str] | None = None) -> BoxResult: ...


@dataclass(frozen=True)
class ServeConfig:
    """vLLM serving of C67 (Qwen3.5 family: the qwen3 parsers, the model card's sampling)."""

    port: int = 8000
    max_model_len: int = 131_072
    gpu_memory_utilization: float = 0.90
    tool_call_parser: str = "qwen3_coder"
    reasoning_parser: str = "qwen3"
    generation_config: dict = field(default_factory=lambda: {"temperature": 0.6, "top_p": 0.95, "top_k": 20})
    ready_checks: int = 180  # x 10 s on the box


@dataclass(frozen=True)
class Trial:
    task_id: str
    reward: float | None
    exception: str | None = None
    agent_sec: float | None = None
    n_input_tokens: int | None = None
    n_output_tokens: int | None = None

    @property
    def infra(self) -> bool:
        """The model never ran: no reward and no output tokens (agent install or environment start failed)."""
        return self.reward is None and not self.n_output_tokens

    @property
    def score(self) -> float | None:
        """1.0 resolved, 0.0 not (an agent timeout or a verifier error after the model ran is a fail), None infra."""
        if self.infra:
            return None
        return 1.0 if self.reward is not None and self.reward >= 1.0 else 0.0

    @property
    def tok_s(self) -> float | None:
        if not self.n_output_tokens or not self.agent_sec:
            return None
        return self.n_output_tokens / self.agent_sec


@dataclass
class TB2Evaluation:
    """One model on a task list: runs[r][i] is run r's score of task_ids[i] (1.0, 0.0, or None for an infra failure that
    failed again on its rerun). tooling identifies the setup; only vectors with equal tooling are compared."""

    model_repo: str
    revision: str
    task_ids: list[str]
    runs: list[list[float | None]]
    tooling: dict
    trials: list[list[Trial]] = field(default_factory=list)
    node: dict | None = None  # where it ran, when the caller records it (lium.LiumTB2Runner: executor and host)

    def run_score(self, run_index: int) -> float:
        """Pass rate of one run over its scored tasks (C67 reports it over 87 scored tasks)."""
        scored = [s for s in self.runs[run_index] if s is not None]
        return sum(scored) / len(scored) if scored else 0.0

    def task_scores(self) -> list[float | None]:
        """Per task: the resolved rate over the runs that scored it; None when no run did."""
        out: list[float | None] = []
        for i in range(len(self.task_ids)):
            scored = [run[i] for run in self.runs if run[i] is not None]
            out.append(sum(scored) / len(scored) if scored else None)
        return out

    def median_tok_s(self) -> float | None:
        values = [t.tok_s for run in self.trials for t in run if t.tok_s is not None]
        return statistics.median(values) if values else None


def load_pool() -> list[BenchmarkItem]:
    """The gate's TB2 pool: the 87 scored tasks of terminal-bench-2-1 (no download; ids only)."""
    return [BenchmarkItem(id=task, prompt="") for task in POOL_TASKS]


# ---- parsing (pure)


def _seconds(started: str | None, finished: str | None) -> float | None:
    from datetime import datetime

    if not started or not finished:
        return None
    parse = lambda x: datetime.fromisoformat(x.replace("Z", "+00:00"))  # noqa: E731
    return (parse(finished) - parse(started)).total_seconds()


def trial_task_id(result: dict) -> str:
    """The bare task id of a Harbor trial result ("adaptive-rejection-sampler"): the trial name's part before "__", else
    task_name without any "<source>/" prefix (Harbor 0.31 writes task_name "terminal-bench/<task>")."""
    trial_name = str(result.get("trial_name") or "")
    if "__" in trial_name:
        return trial_name.split("__")[0]
    return str(result.get("task_name") or trial_name).rsplit("/", 1)[-1]


def parse_trial(result: dict) -> Trial:
    """A Harbor trial result.json (the fields the C67 extractor read)."""
    rewards = (result.get("verifier_result") or {}).get("rewards") or {}
    reward = rewards.get("reward")
    execution = result.get("agent_execution") or {}
    agent = result.get("agent_result") or {}
    return Trial(
        task_id=trial_task_id(result),
        reward=None if reward is None else float(reward),
        exception=(result.get("exception_info") or {}).get("exception_type") or None,
        agent_sec=_seconds(execution.get("started_at"), execution.get("finished_at")),
        n_input_tokens=agent.get("n_input_tokens"),
        n_output_tokens=agent.get("n_output_tokens"),
    )


def parse_trials(stdout: str) -> list[Trial]:
    """The collect command's output: one JSON object per line, {"trial_dir": ..., "result": {...}}."""
    trials = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        row = json.loads(line)
        trial = parse_trial(row["result"])
        if not trial.task_id:
            trial = Trial(**{**trial.__dict__, "task_id": row["trial_dir"].split("__")[0]})
        trials.append(trial)
    return trials


def _marker_fields(stdout: str, name: str) -> dict[str, str]:
    """The tab-separated key=value fields of the last '<MARKER> <name>' line of a box step."""
    found = None
    for line in stdout.splitlines():
        parts = line.rstrip("\n").split("\t")
        if parts[0] == f"{MARKER} {name}":
            found = parts[1:]
    if found is None:
        raise TB2BoxError(f"box step {name} gave no result line")
    return dict(part.split("=", 1) for part in found if "=" in part)


# ---- box scripts (pure: each returns one bash command)


def setup_script() -> str:
    """Install the pinned stack, check network and Docker, fetch and check the task files ($TB2_SUITE_URL), start the disk
    prune loop, and report the GPUs and whether Docker has default-address-pools. Idempotent."""
    net = "\n".join(
        f'curl -sf -o /dev/null --max-time 60 {shlex.quote(u)} || {{ echo "NET FAIL {u}"; exit 3; }}' for u in NETWORK_CHECK_URLS
    )
    suite = f"{ROOT}/{SUITE}"
    return f"""set -eo pipefail
export PATH={ROOT}/.local/bin:$PATH HF_HUB_DISABLE_XET=1 UV_HTTP_TIMEOUT=300
docker run --rm hello-world >/dev/null
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -x {ROOT}/vllm/bin/vllm ] || {{ uv venv {ROOT}/vllm --python 3.12 --allow-existing;
  VIRTUAL_ENV={ROOT}/vllm uv pip install vllm=={VLLM_VERSION} transformers=={TRANSFORMERS_VERSION}; }}
command -v harbor >/dev/null || uv tool install harbor=={HARBOR_VERSION}
harbor --version | grep -q {HARBOR_VERSION} || {{ echo "harbor is not {HARBOR_VERSION}"; exit 3; }}
{net}
docker pull -q ubuntu:24.04 >/dev/null || {{ echo "NET FAIL dockerhub"; exit 3; }}
if [ ! -d {suite}/fix-git ]; then
  cd {ROOT}; rm -f tbp.*
  for i in $(seq 0 10); do s=$((i*5000000)); e=$((s+4999999))
    ( for t in 1 2 3 4; do curl -s --max-time 60 -r $s-$e -o tbp.$(printf %02d $i) "$TB2_SUITE_URL" && break; done ) &
  done; wait
  cat tbp.* > tb21.tgz; rm -f tbp.*
  sha256sum tb21.tgz | grep -q ^{SUITE_SHA256_PREFIX} || {{ echo "dataset sha mismatch"; exit 3; }}
  tar xzf tb21.tgz; cd - >/dev/null
fi
[ $(ls {suite} | wc -l) -eq {SUITE_TASK_COUNT} ] || {{ echo "dataset missing"; exit 3; }}
[ -e {ROOT}/tb2-prune.pid ] && kill -0 $(cat {ROOT}/tb2-prune.pid) 2>/dev/null || {{
  nohup bash -c 'while sleep 120; do u=$(df --output=pcent /var/lib/docker | tail -1 | tr -dc 0-9);
    [ "$u" -gt 80 ] && docker image prune -f; done' < /dev/null >> {ROOT}/prune.log 2>&1 &
  echo $! > {ROOT}/tb2-prune.pid; }}
pools=0; grep -q default-address-pools /etc/docker/daemon.json 2>/dev/null && pools=1
gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
printf '{MARKER} setup\\tgpus=%s\\tgpu_name=%s\\tdocker_pools=%s\\n' "$(nvidia-smi -L | wc -l)" "$gpu_name" "$pools"
"""


def _model_dir(repo: str, revision: str) -> str:
    return f"{ROOT}/models/" + hashlib.sha256(f"{repo}@{revision}".encode()).hexdigest()[:16]


# The base model's files that make up its tokenizer and chat template (downloaded with --include; config.json lets the
# tokenizer load on its own). Nothing else of the base model is downloaded.
TOKENIZER_FILES = (
    "tokenizer*",
    "special_tokens_map.json",
    "chat_template*",
    "vocab*",
    "merges.txt",
    "*.tiktoken",
    "config.json",
)
TEMPLATE_FILE = "tb2-chat-template.jinja"
# The downloaded base tokenizer must be whole: tokenizer_config.json (special and added tokens) and the vocabulary
# (tokenizer.json, tokenizer.model, vocab.json with merges.txt, or a .tiktoken file). Exits 6, naming what is there,
# so a serve never goes on with a partial tokenizer.
_TOKENIZER_CHECK_PY = (
    "import os,sys;d=sys.argv[1];f=set(os.listdir(d)) if os.path.isdir(d) else set()\n"
    "v=('tokenizer.json' in f or 'tokenizer.model' in f or {'vocab.json','merges.txt'}<=f"
    " or any(x.endswith('.tiktoken') for x in f))\n"
    "if 'tokenizer_config.json' not in f or not v: print('files:',sorted(f)); sys.exit(6)"
)
# Write the base model's chat template to a file of its own: chat_template.jinja, else tokenizer_config.json's
# chat_template (a string, or the "default" of a list of named templates). Exits 5 when the base model has none.
_TEMPLATE_PY = (
    "import json,os,sys;d=sys.argv[1];j=os.path.join(d,'chat_template.jinja');t=None\n"
    "if os.path.exists(j): t=open(j).read()\n"
    "else:\n"
    " t=json.load(open(os.path.join(d,'tokenizer_config.json'))).get('chat_template')\n"
    " if isinstance(t,list): t=next((x.get('template') for x in t if x.get('name')=='default'),None)\n"
    "if not t: sys.exit(5)\n"
    f"open(os.path.join(d,'{TEMPLATE_FILE}'),'w').write(t)"
)


def serve_script(repo: str, revision: str, gpus: int, serve: ServeConfig, original_model: str | None = None) -> str:
    """Stop the served model, download repo@revision ($HF_TOKEN if set), serve it on every GPU (data parallel), wait until
    it answers, and check that a chat request with a tool returns tool_calls (the parser check of C67). A server of
    repo@revision that is already up and answering is left as it is (a runner re-attached after a restart must not
    restart the model under a running job).

    original_model: the base model whose tokenizer and chat template are served (--tokenizer, --chat-template), never
    the repo's own: a chat template is code, and one in a challenger's repo could add text to chosen task instructions.
    None serves the repo's own (a stand-alone benchmark run of a model, no crown)."""
    model_dir = _model_dir(repo, revision)
    served = shlex.quote(f"{repo}@{revision}" + (f"+tokenizer={original_model}" if original_model else ""))
    base_setup, base_flags = "", ""
    if original_model:
        base_dir = f"{ROOT}/models/base-" + hashlib.sha256(original_model.encode()).hexdigest()[:16]
        # One --include per pattern: the hf CLI (huggingface_hub 1.x) takes one value per flag, and extra values become
        # file names, which make it ignore --include.
        includes = " ".join(f"--include {shlex.quote(pattern)}" for pattern in TOKENIZER_FILES)
        base_setup = (
            f"rm -rf {base_dir}\n"
            f"{ROOT}/vllm/bin/hf download {shlex.quote(original_model)} {includes} --local-dir {base_dir} >/dev/null\n"
            f"{ROOT}/vllm/bin/python -c {shlex.quote(_TOKENIZER_CHECK_PY)} {base_dir} || "
            f'{{ echo "the base model {original_model}: tokenizer files missing after download"; exit 6; }}\n'
            f"{ROOT}/vllm/bin/python -c {shlex.quote(_TEMPLATE_PY)} {base_dir} || "
            f'{{ echo "the base model {original_model} has no chat template"; exit 5; }}\n'
        )
        base_flags = f"--tokenizer {base_dir} --chat-template {base_dir}/{TEMPLATE_FILE} "
    gen = shlex.quote(json.dumps(serve.generation_config))
    smoke = shlex.quote(
        json.dumps(
            {
                "model": "model",
                "max_tokens": 2000,
                "messages": [{"role": "user", "content": "List the files in /tmp using the tool."}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "run_shell",
                            "description": "Run a shell command",
                            "parameters": {
                                "type": "object",
                                "properties": {"command": {"type": "string"}},
                                "required": ["command"],
                            },
                        },
                    }
                ],
            }
        )
    )
    port = serve.port
    return f"""set -eo pipefail
export HF_HUB_DISABLE_XET=1
if [ "$(cat {ROOT}/tb2-vllm.model 2>/dev/null)" = {served} ] && kill -0 "$(cat {ROOT}/tb2-vllm.pid 2>/dev/null)" 2>/dev/null \\
  && curl -sf localhost:{port}/v1/models >/dev/null; then
  printf '{MARKER} serve\\tmodel=%s\\n' {served}; exit 0
fi
rm -f {ROOT}/tb2-vllm.model
[ -e {ROOT}/tb2-vllm.pid ] && {{ kill $(cat {ROOT}/tb2-vllm.pid) 2>/dev/null || true; rm -f {ROOT}/tb2-vllm.pid; }}
for i in $(seq 1 60); do curl -sf localhost:{port}/v1/models >/dev/null || break; sleep 5; done
{ROOT}/vllm/bin/hf download {shlex.quote(repo)} --revision {shlex.quote(revision)} --local-dir {model_dir} >/dev/null
{base_setup}nohup {ROOT}/vllm/bin/vllm serve {model_dir} {base_flags}--served-model-name model --host 0.0.0.0 --port {port} \\
  --max-model-len {serve.max_model_len} --gpu-memory-utilization {serve.gpu_memory_utilization} \\
  --tool-call-parser {serve.tool_call_parser} --reasoning-parser {serve.reasoning_parser} --enable-auto-tool-choice \\
  --enable-prefix-caching --override-generation-config {gen} --data-parallel-size {gpus} < /dev/null > {ROOT}/tb2-vllm.log 2>&1 &
echo $! > {ROOT}/tb2-vllm.pid
for i in $(seq 1 {serve.ready_checks}); do
  curl -sf localhost:{port}/v1/models >/dev/null && break
  kill -0 $(cat {ROOT}/tb2-vllm.pid) || {{ tail -40 {ROOT}/tb2-vllm.log; exit 4; }}
  sleep 10
done
curl -sf localhost:{port}/v1/models >/dev/null || {{ echo "vllm not ready"; exit 4; }}
curl -sf localhost:{port}/v1/chat/completions -H 'Content-Type: application/json' -d {smoke} > {ROOT}/tb2-smoke.json
grep -q '"tool_calls":\\[{{' {ROOT}/tb2-smoke.json || {{
  echo "tool-call smoke failed"; head -c 1500 {ROOT}/tb2-smoke.json; exit 4; }}
echo {served} > {ROOT}/tb2-vllm.model
printf '{MARKER} serve\\tmodel=%s\\n' {served}
"""


def launch_script(job: str, task_ids: list[str], n_concurrent: int, agent_timeout_s: int, port: int) -> str:
    """Start one Harbor job in the background (nohup): print the config, set the agent cap and the task names, check the
    cap, run with the C67 retry rule (retry only a run that failed within 300 s). Writes <job>.exit when done. A job that is
    running or finished is left alone."""
    url = f"http://{BRIDGE_HOST}:{port}/v1"
    jobs = f"{ROOT}/jobs"
    cfg = f"{jobs}/{job}.cfg.json"
    tasks = shlex.quote(json.dumps(task_ids))
    patch = (
        "import json,sys;p,t,n=sys.argv[1],int(sys.argv[2]),json.loads(sys.argv[3]);c=json.load(open(p));"
        "c['agents'][0]['override_timeout_sec']=t;c['datasets'][0]['task_names']=n;json.dump(c,open(p,'w'),indent=1)"
    )
    body = f"""set -eo pipefail
export PATH={ROOT}/.local/bin:$PATH
harbor run -p {ROOT}/{SUITE} -a {AGENT} -m openai/model --ak version={AGENT_VERSION} \\
  --ae OPENAI_BASE_URL={url} --ae OPENAI_API_KEY=dummy --ak base_url={url} --ak api_key=dummy \\
  -n {n_concurrent} -o {jobs} --job-name {job} --print-config > {cfg}
python3 -c {shlex.quote(patch)} {cfg} {agent_timeout_s} {tasks}
grep -q '"override_timeout_sec": {agent_timeout_s}' {cfg}
for t in 1 2 3; do
  s0=$(date +%s); harbor run -c {cfg} >> {jobs}/{job}.log 2>&1 && exit 0
  [ $(( $(date +%s)-s0 )) -gt 300 ] && exit 1; sleep 30
done
exit 1"""
    return f"""mkdir -p {jobs}
if [ ! -e {jobs}/{job}.exit ] && [ ! -e {jobs}/{job}.launched ]; then
  cat > {jobs}/{job}.sh <<'TB2_JOB_EOF'
{body}
TB2_JOB_EOF
  touch {jobs}/{job}.launched
  nohup bash -c 'bash {jobs}/{job}.sh > {jobs}/{job}.out 2>&1; echo $? > {jobs}/{job}.exit' < /dev/null > /dev/null 2>&1 &
  echo $! > {jobs}/{job}.pid
fi
printf '{MARKER} launch\\tjob=%s\\n' {job}
"""


def background_wait_script(
    exit_file: str, pid_file: str, chunk_s: float, label: str = "wait", progress_cmd: str | None = None
) -> str:
    """Wait on the box, for at most chunk_s, for a background job's exit file; print its state (repeatable): exited (with
    its exit code), running (its process is alive: wait again), or dead (its process is gone and there is no exit file).
    progress_cmd: a command printing the job's progress counter (e.g. items done), reported as progress= on a running
    line (wait_for_background's on_progress: a stall alert, never a stop)."""
    running = f"printf '{MARKER} {label}\\tstate=running\\n'"
    if progress_cmd:  # only a plain counter goes back: nothing the box prints can add a field or a line
        counter = f"$( ( {progress_cmd} ) 2>/dev/null | head -c 64 | tr -cd '0-9A-Za-z:._-')"
        running = f"printf '{MARKER} {label}\\tstate=running\\tprogress=%s\\n' \"{counter}\""
    return f"""end=$(( $(date +%s) + {int(chunk_s)} ))
while [ ! -e {exit_file} ]; do
  kill -0 "$(cat {pid_file} 2>/dev/null)" 2>/dev/null || {{ [ -e {exit_file} ] && break;
    printf '{MARKER} {label}\\tstate=dead\\n'; exit 0; }}
  [ $(date +%s) -ge $end ] && {{ {running}; exit 0; }}
  sleep 15
done
printf '{MARKER} {label}\\tstate=exited\\texit=%s\\n' "$(cat {exit_file})"
"""


# The progress counter of a TB2 box: every trial that finished (its result.json), over all Harbor jobs on it.
TB2_PROGRESS_CMD = f"ls -1 {ROOT}/jobs/*/*/result.json | wc -l"


def wait_script(job: str, chunk_s: float = WAIT_CHUNK_S) -> str:
    """One wait of at most chunk_s on a Harbor job (background_wait_script on its exit and pid files), reporting the
    box's finished trials as its progress (TB2_PROGRESS_CMD)."""
    jobs = f"{ROOT}/jobs"
    return background_wait_script(f"{jobs}/{job}.exit", f"{jobs}/{job}.pid", chunk_s, progress_cmd=TB2_PROGRESS_CMD)


async def wait_for_background(
    box: "BoxClient",
    script: str,
    what: str,
    *,
    label: str = "wait",
    chunk_s: float = WAIT_CHUNK_S,
    reconnect_s: float = BOX_RECONNECT_S,
    unreachable_s: float = BOX_UNREACHABLE_S,
    clock=None,
    sleep=None,
    on_progress=None,
) -> str:
    """Wait for a background job on the box until its process exits, however long it runs; its exit code (text). script:
    background_wait_script's output for the job. BoxJobDead when its process is gone without an exit code, or when the box
    has been unreachable for unreachable_s in a row (retried every reconnect_s). There is no overall time limit.
    on_progress: awaited with the progress counter of each running report (its failure is only logged)."""
    clock = clock or time.monotonic
    sleep = sleep or asyncio.sleep
    unreachable_since: float | None = None
    while True:
        try:
            result = await box.run(script, timeout_s=chunk_s + 300.0)
        except Exception as error:  # noqa: BLE001 - the box is unreachable: the job keeps running there, wait again
            now = clock()
            unreachable_since = now if unreachable_since is None else unreachable_since
            if now - unreachable_since >= unreachable_s:
                raise BoxJobDead(f"the box was unreachable for {now - unreachable_since:.0f} s waiting for {what}: {error}")
            logger.warning(f"Box: waiting for {what} dropped, retrying in {reconnect_s:.0f} s: {error}")
            await sleep(reconnect_s)
            continue
        unreachable_since = None
        if result.exit_code != 0:
            raise TB2BoxError(f"box step {label} for {what} exited {result.exit_code}: {(result.stdout + result.stderr)[-500:]}")
        fields = _marker_fields(result.stdout, label)
        state = fields.get("state", "").strip()
        if state == "running":
            if on_progress is not None and "progress" in fields:
                try:
                    await on_progress(fields["progress"].strip())
                except Exception as error:  # noqa: BLE001 - the record of progress is an alert aid, never the wait
                    logger.warning(f"Box: recording the progress of {what} failed: {error}")
            continue
        if state == "exited":
            return fields.get("exit", "").strip()
        raise BoxJobDead(f"{what} died on the box: its process is gone and it left no exit code")


def collect_script(job: str) -> str:
    """Every trial result.json of the job, one JSON line each."""
    code = (
        "import glob,json,os,sys\n"
        "for f in sorted(glob.glob(os.path.join(sys.argv[1],'*','result.json'))):\n"
        "    print(json.dumps({'trial_dir':os.path.basename(os.path.dirname(f)),'result':json.load(open(f))}))\n"
    )
    return f"python3 -c {shlex.quote(code)} {ROOT}/jobs/{job}\n"


def health_script(port: int) -> str:
    """The served model still answers and its process is alive (a server that died mid-run fails every later trial)."""
    return (
        f"kill -0 $(cat {ROOT}/tb2-vllm.pid) && curl -sf --max-time 30 localhost:{port}/v1/models >/dev/null && "
        f"printf '{MARKER} health\\tok=1\\n'\n"
    )


def discard_script(jobs: list[str]) -> str:
    """Set jobs aside (their results are not used), so the same job names run again."""
    root = f"{ROOT}/jobs"
    lines = [
        f"[ -e {root}/{job} ] && mv {root}/{job} {root}/{job}.discarded-$(date +%s); "
        f"rm -f {root}/{job}.exit {root}/{job}.launched"
        for job in jobs
    ]
    return "\n".join(lines) + f"\nprintf '{MARKER} discard\\tn={len(jobs)}\\n'\n"


def stop_script(port: int) -> str:
    return (
        f"[ -e {ROOT}/tb2-vllm.pid ] && kill $(cat {ROOT}/tb2-vllm.pid) 2>/dev/null; rm -f {ROOT}/tb2-vllm.pid "
        f"{ROOT}/tb2-vllm.model; "
        f"printf '{MARKER} stop\\tport={port}\\n'\n"
    )


# ---- the runner


def job_name(repo: str, revision: str, task_ids: list[str], agent_timeout_s: int, run_index: int, rerun: bool = False) -> str:
    """Deterministic: the same model, tasks and cap give the same job, so a restarted runner collects it."""
    digest = hashlib.sha256(json.dumps([repo, revision, sorted(task_ids), agent_timeout_s]).encode()).hexdigest()[:12]
    return f"tb2-{digest}-r{run_index}" + ("-rerun" if rerun else "")


class TB2BoxRunner:
    """Serves a model on the box and runs TB2 tasks through Harbor. One model at a time on all GPUs (an asyncio lock):
    two models never share GPUs. Implements common.TB2Runner (run_task) and the batch call the gates use (evaluate)."""

    def __init__(
        self,
        box: BoxClient,
        *,
        suite_url: str,
        hf_token: str | None = None,
        serve: ServeConfig | None = None,
        agent_timeout_s: int = cst.TB2_AGENT_TIMEOUT_S,
        tasks_per_gpu: int = cst.TB2_TASKS_PER_GPU,
        wait: dict | None = None,
        original_model: str | None = None,
    ):
        """wait: wait_for_background's chunk_s, reconnect_s and unreachable_s (tests shorten them). original_model: the
        base model whose tokenizer and chat template are served (serve_script); the crown always sets it."""
        self._original_model = original_model
        self._wait = {"chunk_s": WAIT_CHUNK_S, "reconnect_s": BOX_RECONNECT_S, "unreachable_s": BOX_UNREACHABLE_S, **(wait or {})}
        self._box = box
        self._suite_url = suite_url
        self._hf_token = hf_token
        self._serve = serve or ServeConfig()
        self._agent_timeout_s = agent_timeout_s
        self._tasks_per_gpu = tasks_per_gpu
        self._lock = asyncio.Lock()
        self._box_facts: dict | None = None
        self._served: tuple[str, str] | None = None

    async def _run(
        self, step: str, command: str, timeout_s: float, env: dict[str, str] | None = None, retries: int = 0
    ) -> BoxResult:
        """One box step. retries: how many times a step that could not reach the box (the ssh call failed, not the
        script) is tried again, BOX_RECONNECT_S apart: for the steps that are safe to repeat (launch, collect, health,
        discard), so one dropped connection after a finished run does not throw that run away."""
        for attempt in range(retries + 1):
            try:
                result = await self._box.run(command, timeout_s=timeout_s, env=env)
                break
            except Exception as error:  # noqa: BLE001 - the box was not reached: tried again, then raised
                if attempt >= retries:
                    raise
                logger.warning(f"TB2 box step {step}: the box was not reached ({error}); trying again")
                await (self._wait.get("sleep") or asyncio.sleep)(self._wait["reconnect_s"])
        if result.exit_code != 0:
            tail = (result.stdout + result.stderr)[-1500:]
            raise TB2BoxError(f"TB2 box step {step} exited {result.exit_code}: {tail}")
        return result

    async def prepare(self) -> dict:
        """Setup once per runner: {gpus, gpu_name}. Refuses a box whose Docker would run out of bridge subnets."""
        if self._box_facts is None:
            result = await self._run("setup", setup_script(), SETUP_TIMEOUT_S, env={"TB2_SUITE_URL": self._suite_url})
            fields = _marker_fields(result.stdout, "setup")
            gpus = int(fields.get("gpus") or 0)
            if gpus < 1:
                raise TB2BoxError("the TB2 box has no GPU")
            concurrency = self._tasks_per_gpu * gpus
            if concurrency > cst.TB2_DOCKER_POOLS_CONCURRENCY and fields.get("docker_pools") != "1":
                raise TB2BoxError(
                    f"{concurrency} concurrent trials need default-address-pools in /etc/docker/daemon.json "
                    "(e.g. 10.200.0.0/16 and 10.201.0.0/16 as /24) and a dockerd restart"
                )
            self._box_facts = {"gpus": gpus, "gpu_name": fields.get("gpu_name", "").strip()}
        return self._box_facts

    def tooling(self) -> dict:
        """What must match for two vectors to be compared (the score depends on decode speed and the agent cap)."""
        facts = self._box_facts or {}
        return {
            "suite": SUITE,
            "suite_sha256_prefix": SUITE_SHA256_PREFIX,
            "harbor": HARBOR_VERSION,
            "agent": f"{AGENT}=={AGENT_VERSION}",
            "vllm": VLLM_VERSION,
            "transformers": TRANSFORMERS_VERSION,
            "agent_timeout_s": self._agent_timeout_s,
            "tasks_per_gpu": self._tasks_per_gpu,
            "max_model_len": self._serve.max_model_len,
            "generation_config": self._serve.generation_config,
            "tokenizer": self._original_model or "the model's own",
            "gpus": facts.get("gpus"),
            "gpu_name": facts.get("gpu_name"),
        }

    async def _ensure_served(self, repo: str, revision: str) -> None:
        if self._served == (repo, revision):
            return
        facts = await self.prepare()
        env = {"HF_TOKEN": self._hf_token} if self._hf_token else None
        self._served = None
        await self._run(
            "serve", serve_script(repo, revision, facts["gpus"], self._serve, self._original_model), SERVE_TIMEOUT_S, env=env
        )
        self._served = (repo, revision)

    async def _job(self, job: str, task_ids: list[str], n_concurrent: int) -> dict[str, Trial]:
        """Launch (or find) a job, wait for it until its process exits (wait_for_background: no time limit), and return its
        trials by task id."""
        await self._run(
            "launch",
            launch_script(job, task_ids, n_concurrent, self._agent_timeout_s, self._serve.port),
            120.0,
            retries=BOX_STEP_RETRIES,
        )
        exit_code = await wait_for_background(
            self._box,
            wait_script(job, self._wait["chunk_s"]),
            f"TB2 job {job}",
            **self._wait,
        )
        if exit_code != "0":
            raise TB2BoxError(f"TB2 job {job} exited {exit_code}")
        trials = parse_trials((await self._run("collect", collect_script(job), 600.0, retries=BOX_STEP_RETRIES)).stdout)
        found = {trial.task_id: trial for trial in trials}
        if not set(found) & set(task_ids):
            # never a silent 0: trials that match no requested id are a parsing or naming fault, not the model's
            seen = sorted(found)[:5]
            raise TB2BoxError(f"TB2 job {job}: no trial matches a requested task id ({len(trials)} trials, ids {seen})")
        return found

    async def evaluate(self, model_repo: str, revision: str, task_ids: list[str], runs: int, first_run: int = 0) -> TB2Evaluation:
        """runs full runs of task_ids for model_repo@revision, concurrently (a fixed number of trials per GPU in total),
        then one rerun of each infra failure. A task missing from a job's results counts as an infra failure."""
        if not task_ids or runs < 1:
            raise ValueError("TB2 needs at least one task and one run")
        async with self._lock:
            await self._ensure_served(model_repo, revision)
            facts = await self.prepare()
            n_concurrent = max(1, self._tasks_per_gpu * facts["gpus"] // runs)
            jobs = [job_name(model_repo, revision, task_ids, self._agent_timeout_s, first_run + r) for r in range(runs)]
            results = await asyncio.gather(*(self._job(job, task_ids, n_concurrent) for job in jobs))

            def infra(found: dict[str, Trial], task: str) -> bool:
                return task not in found or found[task].infra

            reruns = {r: [t for t in task_ids if infra(found, t)] for r, found in enumerate(results)}
            reruns = {r: tasks for r, tasks in reruns.items() if tasks}
            if reruns:
                logger.info(f"TB2 box: rerunning {sum(map(len, reruns.values()))} infra failures once")
                per_gpu = max(1, self._tasks_per_gpu * facts["gpus"] // len(reruns))
                again = await asyncio.gather(
                    *(
                        self._job(
                            job_name(model_repo, revision, task_ids, self._agent_timeout_s, first_run + r, rerun=True),
                            tasks,
                            per_gpu,
                        )
                        for r, tasks in reruns.items()
                    )
                )
                for (r, _), found in zip(reruns.items(), again):
                    for task, trial in found.items():
                        if not trial.infra:
                            results[r][task] = trial
            try:
                await self._run("health", health_script(self._serve.port), 120.0, retries=BOX_STEP_RETRIES)
            except TB2BoxError:  # the server died during the runs: its failed trials are not the model's
                self._served = None
                ran = jobs + [
                    job_name(model_repo, revision, task_ids, self._agent_timeout_s, first_run + r, rerun=True) for r in reruns
                ]
                await self._run("discard", discard_script(ran), 120.0, retries=BOX_STEP_RETRIES)
                raise
            scores, trials = [], []
            for found in results:
                scores.append([None if infra(found, t) else found[t].score for t in task_ids])
                trials.append([found[t] for t in task_ids if t in found])
            return TB2Evaluation(model_repo, revision, list(task_ids), scores, self.tooling(), trials)

    async def run_task(self, model_repo: str, task_id: str, run_index: int) -> float:
        """common.TB2Runner: one run of one task (the model at its hub head is not pinned here: use evaluate for gates).
        An infra failure scores 0.0 here; evaluate leaves it out instead."""
        evaluation = await self.evaluate(model_repo, "main", [task_id], 1, first_run=run_index)
        score = evaluation.runs[0][0]
        return 0.0 if score is None else score

    async def close(self) -> None:
        """Stop the served model (the box itself is the caller's to release)."""
        async with self._lock:
            if self._served is not None:
                await self._run("stop", stop_script(self._serve.port), 120.0)
                self._served = None
