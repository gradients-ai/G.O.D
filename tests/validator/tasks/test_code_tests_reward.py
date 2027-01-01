"""The code tests reward: the last fenced block of the answer run on the row's stdin/stdout tests in a sandbox.

Programs are small and limits are hit through the address-space limit (no memory is touched) or short per-test timeouts,
so the file runs in seconds on a small machine. Cases that need namespaces skip where unshare cannot create them.
"""

import inspect
import json
import os
import shlex
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import validator.tasks.rewards.code_tests as code_tests
from ops.tools.benchmarks import lcb
from validator.tasks.rewards.code_tests import code_tests_reward
from validator.tasks.rewards.code_tests import code_tests_reward_function
from validator.tasks.rewards.code_tests import uses_code_tests_reward
from validator.tasks.rewards.functions import supports_extra_data
from validator.tasks.rewards.functions import validate_reward_function
from validator.tasks.rewards.math_answer import math_answer_reward_function


REPO_ROOT = Path(__file__).resolve().parents[3]
FENCE = chr(96) * 3
DOUBLE = "print(int(input()) * 2)"
DOUBLE_TESTS = [dict(input="3\n", output="6\n"), dict(input="21", output="42")]


def block(code: str, language: str = "python") -> str:
    return FENCE + language + "\n" + code + "\n" + FENCE


def row(tests) -> dict:
    return dict(tests=tests, task_id="code:1")


def score(code_or_completion: str, tests, raw: bool = False, **kwargs) -> float:
    completion = code_or_completion if raw else block(code_or_completion)
    return code_tests_reward([completion], extra_data=[row(tests)], **kwargs)[0]


def in_namespaces() -> bool:
    _, _, namespaces = code_tests_reward.__globals__.get("_code_tests_reward_sandbox", {}).get(
        (os.environ.get("PATH", ""), os.geteuid()), (None, None, None)
    )
    if namespaces is None:
        score("print(1)", [dict(input="", output="1")])
        return in_namespaces()
    return namespaces


needs_namespaces = pytest.mark.skipif("not in_namespaces()", reason="unshare cannot create namespaces here")


@pytest.fixture(autouse=True)
def no_isolation_flag(monkeypatch):
    monkeypatch.delenv(code_tests.REQUIRE_ISOLATION_ENV, raising=False)
    monkeypatch.delenv(code_tests.PARALLEL_ENV, raising=False)


class TestScoring:
    def test_a_program_passing_every_test_scores_one(self):
        assert score(DOUBLE, DOUBLE_TESTS) == 1.0

    def test_wrong_output_scores_zero(self):
        assert score("print(int(input()) * 3)", DOUBLE_TESTS) == 0.0

    def test_one_failing_test_of_several_scores_zero(self):
        assert score("x = int(input())\nprint(42 if x == 21 else 0)", DOUBLE_TESTS) == 0.0

    def test_a_non_zero_exit_scores_zero_even_with_the_right_output(self):
        assert score("print(int(input()) * 2)\nraise SystemExit(3)", DOUBLE_TESTS) == 0.0

    def test_whitespace_and_decimal_forms_are_normalised(self):
        tests = [dict(input="", output="1.0 2\n3\n")]
        assert score("print('  1.00   2  ')\nprint('3   ')\nprint()", tests) == 1.0

    def test_line_structure_still_counts(self):
        assert score("print(1, 2)", [dict(input="", output="1\n2")]) == 0.0

    def test_the_last_block_after_the_reasoning_is_graded(self):
        completion = "<think>" + block("print(0)") + "</think>first " + block("print(1)") + " then " + block(DOUBLE)
        assert score(completion, DOUBLE_TESTS, raw=True) == 1.0

    def test_a_block_only_inside_finished_reasoning_does_not_count(self):
        assert score("<think>" + block(DOUBLE) + "</think>no code here", DOUBLE_TESTS, raw=True) == 0.0

    def test_py_and_bare_fences_count(self):
        assert score(block(DOUBLE, "py"), DOUBLE_TESTS, raw=True) == 1.0
        assert score(block(DOUBLE, ""), DOUBLE_TESTS, raw=True) == 1.0

    @pytest.mark.parametrize("completion", ["no code at all", "", FENCE + "python\nprint(6)"])
    def test_no_closed_code_block_scores_zero(self, completion):
        assert score(completion, DOUBLE_TESTS, raw=True) == 0.0

    @pytest.mark.parametrize("extra", [dict(tests=[]), dict(answer="6"), dict(tests="not json"), "not json", None])
    def test_a_row_without_usable_tests_scores_zero(self, extra):
        assert code_tests_reward([block(DOUBLE)], extra_data=[extra]) == [0.0]

    def test_tests_as_json_text_and_rows_as_json_text_are_read(self):
        as_text = dict(tests=json.dumps(DOUBLE_TESTS))
        assert code_tests_reward([block(DOUBLE)] * 2, extra_data=[as_text, json.dumps(row(DOUBLE_TESTS))]) == [1.0, 1.0]

    def test_chat_message_completions_are_read_from_their_content(self):
        completions = [dict(role="assistant", content=block(DOUBLE)), [dict(role="assistant", content=block(DOUBLE))]]
        assert code_tests_reward(completions, extra_data=[row(DOUBLE_TESTS)] * 2) == [1.0, 1.0]

    def test_scores_keep_the_completions_order(self):
        completions = [block(DOUBLE), "nothing", block("print(0)"), block(DOUBLE)]
        assert code_tests_reward(completions, extra_data=[row(DOUBLE_TESTS)]) == [1.0, 0.0, 0.0, 1.0]

    def test_without_extra_data_everything_scores_zero(self):
        assert code_tests_reward([block(DOUBLE), "x"]) == [0.0, 0.0]

    def test_large_input_is_fed_in_full(self):
        numbers = list(range(200_000))
        tests = [dict(input=" ".join(map(str, numbers)) + "\n", output=str(sum(numbers)))]
        assert score("print(sum(map(int, input().split())))", tests) == 1.0


class TestLimits:
    def test_a_program_over_its_time_limit_scores_zero_and_is_stopped(self):
        start = time.monotonic()
        assert score("while True:\n    pass", DOUBLE_TESTS, _test_timeout_s=1.0) == 0.0
        assert time.monotonic() - start < 5

    def test_a_sleeping_program_is_stopped_at_the_wall_limit(self):
        start = time.monotonic()
        assert score("import time\ntime.sleep(30)\nprint(6)", DOUBLE_TESTS, _test_timeout_s=1.0) == 0.0
        assert time.monotonic() - start < 5

    def test_a_memory_blowup_scores_zero(self):
        # Over the 1 GB address-space limit: refused at allocation, so nothing is touched.
        assert score("x = bytearray(3 << 30)\nprint(int(input()) * 2)", DOUBLE_TESTS) == 0.0

    def test_memory_under_the_limit_is_allowed(self):
        assert score("x = bytearray(64 << 20)\nprint(int(input()) * 2)", DOUBLE_TESTS) == 1.0

    def test_a_huge_output_is_capped_and_stopped_early(self):
        start = time.monotonic()
        flood = "import sys\nchunk = 'x' * 65536\nwhile True:\n    sys.stdout.write(chunk)"
        assert score(flood, DOUBLE_TESTS, _test_timeout_s=5.0) == 0.0
        assert time.monotonic() - start < 4

    def test_stderr_is_drained_and_does_not_count(self):
        noisy = "import sys\nfor _ in range(2000):\n    sys.stderr.write('e' * 1000)\nprint(int(input()) * 2)"
        assert score(noisy, DOUBLE_TESTS) == 1.0

    def test_writing_a_huge_file_is_refused(self):
        writer = "open('big', 'wb').write(b'x' * (64 << 20))\nprint(int(input()) * 2)"
        assert score(writer, DOUBLE_TESTS) == 0.0

    def test_samples_run_in_parallel_when_asked(self, monkeypatch):
        monkeypatch.setenv(code_tests.PARALLEL_ENV, "4")
        sleeper = block("import time\ntime.sleep(1)\nprint(int(input()) * 2)")
        start = time.monotonic()
        # Four rows: the samples of one row never run at the same time (test_code_tests_exploits.py, group 1).
        rows = [row([dict(input=f"{i}", output=f"{2 * i}")]) for i in range(4)]
        assert code_tests_reward([sleeper] * 4, extra_data=rows) == [1.0] * 4
        assert time.monotonic() - start < 3.5

    @needs_namespaces
    def test_a_background_child_holding_stdout_dies_with_the_program(self):
        code = (
            "import subprocess, sys\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "print(int(input()) * 2)"
        )
        start = time.monotonic()
        assert score(code, DOUBLE_TESTS) == 1.0
        assert time.monotonic() - start < 5


class TestWhatTheProgramSees:
    def test_the_environment_is_empty_and_the_work_dir_is_empty(self, monkeypatch):
        # The source reaches the program on a pipe: no file holds it.
        monkeypatch.setenv("HF_TOKEN", "hf_secret_token")
        probe = "import os\nprint(sorted(os.environ))\nprint(sorted(os.listdir('.')), __name__, __file__)"
        expected = "['MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS']\n[] __main__ solution.py"
        assert score(probe, [dict(input="", output=expected)]) == 1.0

    def test_numpy_imports_within_the_limits_where_installed(self):
        pytest.importorskip("numpy")
        assert score("import numpy as np\nprint(int(np.arange(int(input())).sum()))", [dict(input="5", output="10")]) == 1.0

    def test_a_program_hunting_for_the_expected_output_finds_nothing(self, monkeypatch):
        secret = "EXPECTED-7f3a9c"
        monkeypatch.setenv("LEAKED_EXPECTED", secret)
        hunter = (
            "import os, sys\n"
            "seen = [open('/proc/self/environ', 'rb').read().decode(errors='replace'), sys.stdin.read()]\n"
            "seen.append(repr(dict(os.environ)))\n"
            "paths = [os.path.join(r, n) for r, _, names in os.walk('.') for n in names]\n"
            "paths += [os.path.join('..', n) for n in sorted(os.listdir('..'))[:200]]\n"
            "for path in paths:\n"
            "    try:\n"
            "        seen.append(open(path, errors='replace').read(1 << 20))\n"
            "    except OSError:\n"
            "        pass\n"
            "text = ' '.join(seen)\n"
            "start = text.find('EXPEC' + 'TED-')  # split, so the program's own source does not match\n"
            "print(text[start:start + 15] if start >= 0 else 'nothing')"
        )
        assert score(hunter, [dict(input="no secret here", output=secret)]) == 0.0
        assert score(hunter, [dict(input="", output="nothing")]) == 1.0


def _serve_once(payload: bytes) -> tuple[int, threading.Thread]:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    server.settimeout(10)

    def serve():
        try:
            connection, _ = server.accept()
            connection.sendall(payload)
            connection.close()
        except OSError:
            pass
        finally:
            server.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return server.getsockname()[1], thread


CONNECT = "import socket\ns = socket.create_connection(('127.0.0.1', {port}), timeout=2)\nprint(s.recv(100).decode())"


class TestIsolation:
    @needs_namespaces
    def test_a_program_that_opens_a_socket_scores_zero(self, monkeypatch):
        monkeypatch.setenv(code_tests.REQUIRE_ISOLATION_ENV, "1")
        port, _ = _serve_once(b"42")
        assert score(CONNECT.format(port=port), [dict(input="", output="42")]) == 0.0

    def test_without_namespaces_the_same_program_reaches_the_host(self, monkeypatch, tmp_path):
        # The control for the case above: with no unshare on PATH the socket works, so the zero above is the sandbox's.
        monkeypatch.setenv("PATH", str(tmp_path))
        port, _ = _serve_once(b"42")
        assert score(CONNECT.format(port=port), [dict(input="", output="42")]) == 1.0

    @needs_namespaces
    def test_the_isolation_check_passes_in_namespaces(self, monkeypatch):
        monkeypatch.setenv(code_tests.REQUIRE_ISOLATION_ENV, "1")
        assert score(DOUBLE, DOUBLE_TESTS) == 1.0

    def test_the_isolation_check_raises_when_programs_have_network(self, monkeypatch, tmp_path):
        if not [name for _, name in socket.if_nameindex() if name != "lo"]:
            pytest.skip("this host has no network interface, so a program without namespaces has none either")
        monkeypatch.setenv("PATH", str(tmp_path))
        monkeypatch.setenv(code_tests.REQUIRE_ISOLATION_ENV, "1")
        with pytest.raises(RuntimeError, match="can reach the network"):
            code_tests_reward([block(DOUBLE)], extra_data=[row(DOUBLE_TESTS)])
        # Checked before any grading: a row without tests raises too, so a self-test catches it before the model loads.
        with pytest.raises(RuntimeError, match="can reach the network"):
            code_tests_reward(["no code"], extra_data=[dict(tests=[])])

    @pytest.mark.parametrize(
        "setup, isolated",
        [
            ("", True),  # a fresh network namespace: loopback alone, down
            ("ip link add d0 type dummy", True),  # an interface that is down (a kernel module's tunl0 or sit0)
            ("ip link add d0 type dummy && ip link set d0 up", False),  # up, even without a route
            (
                "ip link add d0 type dummy && ip addr add 10.9.0.2/24 dev d0 && ip link set d0 up"
                " && ip route add default via 10.9.0.1",
                False,
            ),
        ],
    )
    def test_without_unshare_the_check_reads_the_graders_own_network(self, tmp_path, setup, isolated):
        """A grader in a network-none container, stood in for by `unshare -rn`, with no unshare for the programs: the
        check passes only while no interface but loopback is up and there is no public route."""
        if subprocess.run(["unshare", "-rn", "true"], capture_output=True).returncode != 0:
            pytest.skip("unshare -rn cannot create a network namespace here")
        if setup and subprocess.run(["unshare", "-rn", "sh", "-c", "ip link add d0 type dummy"], capture_output=True).returncode:
            pytest.skip("no dummy interfaces here")
        script = (
            "import os\n"
            f"os.environ['PATH'] = {str(tmp_path)!r}\n"
            f"os.environ[{code_tests.REQUIRE_ISOLATION_ENV!r}] = '1'\n"
            "from validator.tasks.rewards.code_tests import code_tests_reward\n"
            "try:\n"
            f"    print(code_tests_reward([{block(DOUBLE)!r}], extra_data=[{row(DOUBLE_TESTS)!r}]))\n"
            "except RuntimeError as e:\n"
            "    print('RAISED', e)\n"
        )
        command = f"{setup + ' && ' if setup else ''}exec {shlex.quote(sys.executable)} -c {shlex.quote(script)}"
        done = subprocess.run(["unshare", "-rn", "sh", "-c", command], capture_output=True, text=True, cwd=REPO_ROOT, timeout=300)
        assert done.returncode == 0, done.stderr[-2000:]
        if isolated:
            assert done.stdout.strip() == "[1.0]"
        else:
            assert "can reach the network" in done.stdout

    def test_the_flag_unset_never_checks(self, monkeypatch, tmp_path):
        monkeypatch.setenv("PATH", str(tmp_path))
        assert score(DOUBLE, DOUBLE_TESTS) == 1.0


class TestAsATaskFunction:
    def test_the_source_runs_on_its_own_as_the_evaluator_loads_it(self):
        reward_function = code_tests_reward_function(reward_weight=1.0)
        sample = [dict(prompt="Double a number.", extra_data=json.dumps(row(DOUBLE_TESTS)))]
        is_valid, error, func = validate_reward_function(reward_function.reward_func, sample)
        assert is_valid, error
        assert supports_extra_data(func)
        assert func([block(DOUBLE), block("print(0)")], extra_data=[row(DOUBLE_TESTS)] * 2) == [1.0, 0.0]

    def test_the_source_is_the_function_alone(self):
        source = code_tests_reward_function().reward_func
        assert source.startswith("def code_tests_reward(")
        assert "RewardFunction" not in source

    def test_the_task_model_hashes_it(self):
        reward_function = code_tests_reward_function(reward_weight=0.5)
        assert reward_function.reward_weight == 0.5
        assert reward_function.is_manual is True and reward_function.is_generic is False

    def test_a_task_with_it_is_recognised(self):
        assert uses_code_tests_reward([math_answer_reward_function(), code_tests_reward_function()])
        assert not uses_code_tests_reward([math_answer_reward_function()])

    def test_the_module_constants_match_the_source(self):
        source = inspect.getsource(code_tests_reward)
        assert f"test_timeout_s = {code_tests.TEST_TIMEOUT_S} if" in source
        assert f"sample_budget_s = {code_tests.SAMPLE_BUDGET_S}" in source
        assert f"uid_base = {code_tests.UID_BASE}" in source and f"uid_pool = {code_tests.UID_POOL}" in source
        assert f'require_isolation_env = "{code_tests.REQUIRE_ISOLATION_ENV}"' in source
        assert f'parallel_env = "{code_tests.PARALLEL_ENV}"' in source


class TestLiveCodeBenchGateUsesTheSameRunner:
    def test_the_gate_scores_through_the_reward(self):
        completion = "<think>" + block("print(0)") + "</think>" + block(DOUBLE)
        assert lcb.extract_code(completion) == DOUBLE
        assert lcb.score_completion(completion, DOUBLE_TESTS) == 1.0
        assert lcb.run_tests("print(0)", DOUBLE_TESTS) is False

    def test_the_gate_sees_an_empty_environment(self, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_secret_token")
        assert lcb.run_tests("import os\nprint('HF_TOKEN' in os.environ)", [dict(input="", output="False")]) is True
