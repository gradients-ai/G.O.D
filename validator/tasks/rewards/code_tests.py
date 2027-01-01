"""Code tests reward function for GRPO tasks whose rows carry stdin/stdout tests (the side tournament's code stage).

The function is shipped to miners and evaluators as source and run on its own, so it is self-contained and stdlib-only:
every import and helper lives inside its body (see math_answer.py for why). The module-level names below are for the
validator's own code (task creation, the evaluator dispatch, the LiveCodeBench gate) and are not part of the source.

The sandbox each program runs in:
- Always: a fresh process group, `python -I -X utf8`, an environment holding only OMP/OpenBLAS/MKL thread counts of 1
  (no tokens, nothing of the grader's), its own temporary working directory that holds only the program, CPU,
  address-space, file-size, process-count and core limits, a wall-clock limit per test and a total time budget per
  sample, a cap on captured stdout (stderr is read and dropped), and the whole process group killed after each test.
  Test inputs go in on stdin and expected outputs stay in the grading process: they are never written.
  Not covered: the program can read any file its user may read (world-readable files of the image or the host).
- When `unshare` works: new network and pid namespaces (with a new user namespace when not root). The program then has
  no network at all, sees no other process and cannot ptrace one, and everything it started dies with it.
- As root: the program runs as nobody (65534), so it cannot raise its limits, write the image's files or read files
  only root may read.

SIDE_CODE_REQUIRE_ISOLATION=1 (set by the code grader, validator/evaluation/evaluators/code_grading.py) makes the function
check once per process that a program cannot reach any network, and raise when it can or the check cannot run: grading
then fails as an evaluation error, never as a miner's zero. The check passes when the program has no up interface but
loopback and no route to a public address, whether from its own namespace or from the grader's (a `--network none`
container, where `unshare` does not work). Unset (the miner's training container, which has no internet), nothing is
checked and `unshare` is still used where it works. SIDE_CODE_PARALLEL is how many programs one call runs at once (default: the
CPUs, at most 8); it changes timing only.
"""

import inspect
import re

from core.models.reward_models import RewardFunction


REQUIRE_ISOLATION_ENV = "SIDE_CODE_REQUIRE_ISOLATION"
PARALLEL_ENV = "SIDE_CODE_PARALLEL"
# The limits inside the function's source (so its hash changes with them), repeated for the grading-time arithmetic in
# validator/evaluation/constants.py. A test asserts they match the source.
TEST_TIMEOUT_S = 6.0
SAMPLE_BUDGET_S = 12.0


def code_tests_reward(completions, extra_data=None, _test_timeout_s=None, **kwargs):
    """
    1.0 when the last fenced code block of a completion's answer prints the expected output for every one of the row's
    stdin/stdout tests, else 0.0.

    The answer is the text after the completion's last </think>, or the whole completion when it has none; the program
    is its last ```python (or ```py, or bare ```) block. Each test runs the program as its own process with the test
    input on stdin. It passes when the process exits 0 within the limits and its stdout matches the expected output line
    by line after stripping, lines compared as whitespace-split tokens (numbers equal as decimals, so 1.0 matches 1.00):
    the LiveCodeBench rule. Tests run in order and stop at the first failure.

    Expects extra_data with a 'tests' field per row: a list (or its JSON text) of {"input": str, "output": str}.
    A completion without a code block, a row without tests, a test over its limits, a sample over its total time budget
    and stdout past the cap score 0.0. Raises only when SIDE_CODE_REQUIRE_ISOLATION=1 and a program can reach the
    network, or the check cannot run.
    _test_timeout_s overrides the per-test limit (the LiveCodeBench gate's tests use it); graders never pass it.
    """
    import json
    import math
    import os
    import re
    import selectors
    import shutil
    import signal
    import subprocess
    import sys
    import tempfile
    import time
    from concurrent.futures import ThreadPoolExecutor
    from decimal import Decimal
    from decimal import InvalidOperation

    version = "1/code-tests"  # noqa: F841  part of the source, so the function's hash changes with its behaviour
    test_timeout_s = 6.0 if _test_timeout_s is None else float(_test_timeout_s)
    sample_budget_s = 12.0
    memory_bytes = 1 << 30
    file_size_bytes = 16 << 20
    child_processes = 64
    min_stdout_cap = 1 << 20
    read_size = 1 << 16
    nobody = 65534
    require_isolation_env = "SIDE_CODE_REQUIRE_ISOLATION"
    parallel_env = "SIDE_CODE_PARALLEL"
    fence = re.compile(r"```(?:python|py|Python)?\s*\n(.*?)```", re.DOTALL)

    # Runs in the child before the program: limits, then (as root) the drop to nobody, then the program as __main__.
    # The environment is cleared again (Python's locale coercion sets LC_CTYPE in an empty one) and holds only the
    # thread counts of numerical libraries, 1, so a numpy import stays inside the process and memory limits.
    bootstrap = (
        "import os,resource,runpy,sys\n"
        "a=sys.argv\n"
        "m,c,f,p,u=(int(x) for x in a[1:6])\n"
        "resource.setrlimit(resource.RLIMIT_CORE,(0,0))\n"
        "resource.setrlimit(resource.RLIMIT_FSIZE,(f,f))\n"
        "resource.setrlimit(resource.RLIMIT_CPU,(c,c+1))\n"
        "if p>0:resource.setrlimit(resource.RLIMIT_NPROC,(p,p))\n"
        "if u>=0:os.setgroups([]);os.setgid(u);os.setuid(u)\n"
        "resource.setrlimit(resource.RLIMIT_AS,(m,m))\n"
        "os.environ.clear()\n"
        "os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')\n"
        "sys.argv=[a[6]]\n"
        "del a,m,c,f,p,u\n"
        "runpy.run_path(sys.argv[0],run_name='__main__')\n"
    )
    # OPEN when the child has a non-loopback interface that is up, or a route to a public address. An interface whose
    # flags cannot be read counts as up. A network-none container or a fresh network namespace (only interfaces that are
    # down, such as the tunl0 or sit0 a kernel module adds to every namespace) is CLOSED without unshare.
    probe_program = (
        "import fcntl,socket,struct\n"
        "up=[]\n"
        "for _,n in socket.if_nameindex():\n"
        "    try:\n"
        "        s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)\n"
        "        flags=struct.unpack('H',fcntl.ioctl(s.fileno(),0x8913,struct.pack('256s',n.encode()[:15]))[16:18])[0]\n"
        "        s.close()\n"
        "    except OSError:\n"
        "        flags=1\n"
        "    if flags&1 and not flags&8:up.append(n)\n"
        "routed=[]\n"
        "for family,address in ((socket.AF_INET,('1.1.1.1',53)),(socket.AF_INET6,('2606:4700:4700::1111',53))):\n"
        "    try:\n"
        "        s=socket.socket(family,socket.SOCK_DGRAM);s.connect(address);routed.append(address[0])\n"
        "    except OSError:\n"
        "        pass\n"
        "print('OPEN' if up or routed else 'CLOSED',up,routed)\n"
    )

    def final_answer(text):
        _, close, after = text.rpartition("</think>")
        return after if close else text

    def as_text(completion):
        # A completion is text, or chat messages whose last one holds the text.
        if isinstance(completion, list) and completion:
            completion = completion[-1]
        if isinstance(completion, dict):
            completion = completion.get("content", "")
        return str(completion)

    def extract_code(text):
        blocks = fence.findall(final_answer(text))
        return blocks[-1].strip() if blocks else None

    def decimal_tokens(line):
        try:
            return [Decimal(token) for token in line.split()]
        except (InvalidOperation, ValueError):
            return None

    def outputs_match(got, expected):
        got_lines = got.strip().split("\n")
        expected_lines = expected.strip().split("\n")
        if len(got_lines) != len(expected_lines):
            return False
        for got_line, expected_line in zip(got_lines, expected_lines):
            if got_line.split() == expected_line.split():
                continue
            got_numbers, expected_numbers = decimal_tokens(got_line), decimal_tokens(expected_line)
            if got_numbers is None or expected_numbers is None or got_numbers != expected_numbers:
                return False
        return True

    def cache_key():
        return (os.environ.get("PATH", ""), os.geteuid())

    def sandbox():
        """(command prefix, drop to nobody, in namespaces): the first candidate, strongest first, under which a known
        program runs and prints what it should; chosen once per PATH and user. Raises when none does: grading cannot
        run here, and that must not score as zeros."""
        cache = globals().setdefault("_code_tests_reward_sandbox", {})
        key = cache_key()
        if cache.get(key) is not None:
            return cache[key]
        as_root = os.geteuid() == 0
        unshare = shutil.which("unshare")
        candidates = []
        if unshare:
            tail = ["--net", "--pid", "--fork", "--kill-child", "--mount-proc"]
            # As root no user namespace is needed (the child drops to nobody); unprivileged, it is what allows the rest.
            if as_root:
                candidates.append(([unshare, *tail], True, True))
            candidates.append(([unshare, "--user", "--map-root-user", *tail], False, True))
            candidates.append(([unshare, "--user", "--map-root-user", "--net"], False, True))
        if as_root:
            candidates.append(([], True, False))
        candidates.append(([], False, False))

        def works(choice):
            def check(script, workdir):
                within, status, out = run_once(command(script, 10.0, choice), workdir, b"21", min_stdout_cap, 30.0)
                return within and status == 0 and out.strip() == b"42"

            return in_workdir("print(int(input()) * 2)", check)

        for choice in candidates:
            if works(choice):
                cache[key] = choice
                return choice
        raise RuntimeError(f"no sandbox runs a known program here (tried {[choice[0] for choice in candidates]})")

    def command(script, timeout_s, choice=None):
        prefix, drop_to_nobody, in_namespaces = choice or sandbox()
        cpu = max(1, math.ceil(timeout_s))
        # RLIMIT_NPROC counts per user: only bounded where the child's user is its own (a fresh namespace, or nobody).
        nproc = child_processes if (in_namespaces or drop_to_nobody) else 0
        limits = [memory_bytes, cpu, file_size_bytes, nproc, nobody if drop_to_nobody else -1]
        return [*prefix, sys.executable, "-I", "-X", "utf8", "-c", bootstrap, *map(str, limits), script]

    def run_once(argv, workdir, stdin_bytes, stdout_cap, wall_s):
        """(finished within the limits, exit status, stdout bytes)."""
        deadline = time.monotonic() + wall_s
        try:
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=workdir,
                env={},
                start_new_session=True,
                close_fds=True,
            )
        except OSError:
            return False, None, b""
        out = bytearray()
        within = True
        pending = memoryview(stdin_bytes)
        selector = selectors.DefaultSelector()
        try:
            if pending:
                os.set_blocking(proc.stdin.fileno(), False)
                selector.register(proc.stdin, selectors.EVENT_WRITE)
            else:
                proc.stdin.close()
            selector.register(proc.stdout, selectors.EVENT_READ)
            selector.register(proc.stderr, selectors.EVENT_READ)
            while within and selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    within = False
                    break
                for key, _ in selector.select(remaining):
                    stream = key.fileobj
                    if stream is proc.stdin:
                        try:
                            pending = pending[os.write(stream.fileno(), pending[:read_size]) :]
                        except BlockingIOError:
                            continue
                        except OSError:
                            pending = pending[:0]
                        if not pending:
                            selector.unregister(stream)
                            stream.close()
                        continue
                    chunk = os.read(stream.fileno(), read_size)
                    if not chunk:
                        selector.unregister(stream)
                        continue
                    if stream is proc.stdout:
                        out += chunk
                        if len(out) > stdout_cap:
                            within = False
                            break
            # Pipes closed: wait for the exit without reaping, so the group id stays the child's until it is killed.
            while within:
                if os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
                    break
                if time.monotonic() >= deadline:
                    within = False
                    break
                time.sleep(0.002)
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            proc.kill()
            proc.wait()
            selector.close()
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                try:
                    stream.close()
                except OSError:
                    pass
        return within, proc.returncode, bytes(out)

    def in_workdir(code, use):
        """use(script path, work dir) with the code written to a fresh directory, removed afterwards."""
        workdir = tempfile.mkdtemp(prefix="code_tests_")
        try:
            script = os.path.join(workdir, "solution.py")
            with open(script, "w", encoding="utf-8") as f:
                f.write(code)
            # Readable by nobody when the child drops to it; writable by no one but the grader.
            os.chmod(script, 0o644)
            os.chmod(workdir, 0o755)
            return use(script, workdir)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    def require_isolation():
        cache = globals().setdefault("_code_tests_reward_isolation", {})
        key = cache_key()
        if key not in cache:

            def probe(script, workdir):
                within, status, out = run_once(command(script, 10.0), workdir, b"", min_stdout_cap, 30.0)
                text = out.decode("utf-8", "replace").strip()
                if not within or status != 0 or not text.startswith(("OPEN", "CLOSED")):
                    return f"the network isolation check could not run (status {status}, output {text[:200]!r})"
                if text.startswith("OPEN"):
                    return f"a graded program can reach the network ({text[:200]}; sandbox prefix {sandbox()[0]})"
                return None

            cache[key] = in_workdir(probe_program, probe)
        if cache[key] is not None:
            raise RuntimeError(f"{require_isolation_env}=1 but {cache[key]}")

    def grade(code, tests):
        def run_tests(script, workdir):
            budget_end = time.monotonic() + sample_budget_s
            for test in tests:
                remaining = budget_end - time.monotonic()
                if remaining <= 0:
                    return 0.0
                expected = str(test["output"])
                cap = max(min_stdout_cap, 2 * len(expected.encode("utf-8")) + 4096)
                within, status, out = run_once(
                    command(script, test_timeout_s),
                    workdir,
                    str(test["input"]).encode("utf-8"),
                    cap,
                    min(test_timeout_s, remaining),
                )
                if not within or status != 0 or not outputs_match(out.decode("utf-8", "replace"), expected):
                    return 0.0
            return 1.0

        return in_workdir(code, run_tests)

    def row_tests(item):
        if isinstance(item, str):
            item = json.loads(item)
        tests = item.get("tests") if isinstance(item, dict) else None
        if isinstance(tests, str):
            tests = json.loads(tests)
        if not isinstance(tests, list) or not tests:
            return None
        if not all(isinstance(t, dict) and "input" in t and "output" in t for t in tests):
            return None
        return tests

    if os.environ.get(require_isolation_env, "").strip() == "1":
        require_isolation()

    extra_data_list = extra_data if extra_data is not None else kwargs.get("extra_data", [])
    if not extra_data_list:
        return [0.0] * len(completions)
    if isinstance(extra_data_list, (dict, str)):
        extra_data_list = [extra_data_list] * len(completions)
    elif len(extra_data_list) == 1 and len(completions) > 1:
        extra_data_list = list(extra_data_list) * len(completions)

    jobs = []
    for index, (completion, item) in enumerate(zip(completions, extra_data_list)):
        try:
            tests = row_tests(item)
        except (ValueError, TypeError, AttributeError):
            tests = None
        code = extract_code(as_text(completion))
        if tests is not None and code:
            jobs.append((index, code, tests))

    scores = [0.0] * len(completions)
    if jobs:
        try:
            parallel = int(os.environ.get(parallel_env, "0"))
        except ValueError:
            parallel = 0
        if parallel <= 0:
            cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
            parallel = min(8, cpus)
        parallel = max(1, min(parallel, len(jobs)))
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            for (index, _, _), score in zip(jobs, pool.map(lambda job: grade(job[1], job[2]), jobs)):
                scores[index] = score
    return scores


CODE_TESTS_REWARD_DEF = re.compile(rf"^def {code_tests_reward.__name__}\(", re.MULTILINE)


def code_tests_reward_function(reward_weight: float = 1.0) -> RewardFunction:
    """The code tests reward function as a task carries it: its source, hashed by the task model."""
    return RewardFunction(
        reward_func=inspect.getsource(code_tests_reward), reward_weight=reward_weight, is_generic=False, is_manual=True
    )


def uses_code_tests_reward(reward_functions: list[RewardFunction]) -> bool:
    """True when one of a task's reward functions is the code tests reward (any version of its body)."""
    return any(CODE_TESTS_REWARD_DEF.search(function.reward_func) for function in reward_functions)
