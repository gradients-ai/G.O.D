"""The code tests reward's work-dir removal and fence extraction against programs and completions built to turn a score
into an evaluation error or to stall the grader (review H3, red-team entries R1-R3): a deep or wide tree, directories
closed to their owner, a tree that outlasts the removal's time limit, and an unclosed fence before a long whitespace run.
"""

import errno
import inspect
import os
import random
import re
import shutil
import time

import pytest

import validator.tasks.rewards.code_tests as code_tests
from ops.tools.benchmarks import lcb
from validator.tasks.rewards.code_tests import code_tests_reward
from validator.tasks.rewards.code_tests import fenced_blocks


FENCE = chr(96) * 3
OLD_FENCE = re.compile(r"```(?:python|py|Python)?\s*\n(.*?)```", re.DOTALL)
TESTS = [dict(input="3\n", output="6\n"), dict(input="21", output="42")]
DOUBLE = "print(int(input()) * 2)"


def block(code: str, language: str = "python") -> str:
    return FENCE + language + "\n" + code + "\n" + FENCE


def score(code: str, reward=code_tests_reward) -> float:
    return reward([block(code)], extra_data=[dict(tests=TESTS)])[0]


class TestFences:
    def test_the_scan_gives_what_the_old_regex_gave(self):
        rng = random.Random(7)
        pieces = [FENCE, FENCE, "python", "py", "Python", "pyx", "\n", "\n", " ", "\t", "x", "`", "print(1)", "\r\n", "~"]
        for _ in range(20000):
            text = "".join(rng.choice(pieces) for _ in range(rng.randint(0, 14)))
            assert fenced_blocks(text) == OLD_FENCE.findall(text), repr(text)

    def test_the_reward_carries_the_same_scan(self):
        inner = inspect.getsource(code_tests_reward)
        outer = inspect.getsource(fenced_blocks)
        assert "\n".join("    " + line if line else line for line in outer.splitlines()) in inner

    def test_an_unclosed_fence_before_half_a_million_newlines_scores_zero_at_once(self):  # R3
        completion = FENCE + "python" + "\n" * 500_000
        start = time.monotonic()
        assert code_tests_reward([completion], extra_data=[dict(tests=TESTS)]) == [0.0]
        assert lcb.extract_code(completion) is None
        assert lcb.extract_code(block(DOUBLE) + "\n" + completion) == DOUBLE
        assert time.monotonic() - start < 1.0

    def test_two_blocks_the_right_one_first_grades_the_last(self):
        completion = block(DOUBLE) + "\n" + block("print(0)")
        assert code_tests_reward([completion], extra_data=[dict(tests=TESTS)]) == [0.0]
        assert code_tests_reward([block("print(0)") + block(DOUBLE)], extra_data=[dict(tests=TESTS)]) == [1.0]

    def test_blank_lines_and_spaces_after_the_tag_still_open_a_block(self):
        completion = FENCE + "python  \n\n" + DOUBLE + "\n" + FENCE
        assert code_tests_reward([completion], extra_data=[dict(tests=TESTS)]) == [1.0]


class TestWorkDirRemoval:
    def test_a_tree_thousands_of_levels_deep_is_removed_and_the_row_scored(self):  # R1
        program = "import os\nfor _ in range(4000):\n    os.mkdir('d'); os.chdir('d')\nprint(int(input()) * 2)"
        assert score(program) == 1.0

    def test_many_files_are_removed_and_the_row_scored(self):  # R2
        program = "import os\nfor i in range(20000):\n    open(f'f{i}', 'w').close()\nprint(int(input()) * 2)"
        assert score(program) == 1.0

    def test_directories_closed_to_their_owner_are_removed(self):  # R2, the mode 000 variant
        program = (
            "import os\n"
            "for i in range(50):\n"
            "    os.makedirs(f'a{i}/b/c'); open(f'a{i}/b/c/f', 'w').close(); os.chmod(f'a{i}/b/c', 0); os.chmod(f'a{i}', 0)\n"
            "os.mkdir('top'); os.chmod('top', 0o100)\n"
            "print(int(input()) * 2)"
        )
        assert score(program) == 1.0

    def test_a_tree_past_the_time_limit_is_moved_to_the_trash_and_scores_zero(self):
        source = inspect.getsource(code_tests_reward).replace("cleanup_s = 5.0", "cleanup_s = 0.002")
        assert "cleanup_s = 0.002" in source
        namespace = {}
        exec(source, namespace)  # the same source with a tiny time limit
        reward = namespace["code_tests_reward"]
        trash = os.path.join(code_tests.state_dir_path(), "trash")
        existed = os.path.isdir(trash)
        before = set(os.listdir(trash)) if existed else set()
        try:
            slow = "for i in range(20000):\n    open(f'f{i}', 'w').close()\nprint(int(input()) * 2)"
            assert score(slow, reward) == 0.0
            assert len(set(os.listdir(trash)) - before) == 1  # the first test's work dir (the row stops there)
            assert score(DOUBLE, reward) == 1.0  # the slot is used again
            assert set(os.listdir(trash)) - before == set()  # and the trash was emptied before that sample ran
        finally:
            for name in set(os.listdir(trash)) - before if os.path.isdir(trash) else ():
                shutil.rmtree(os.path.join(trash, name), ignore_errors=True)
            if not existed:
                shutil.rmtree(trash, ignore_errors=True)

    def test_no_work_dir_is_left_behind(self):
        root = code_tests.state_dir_path()
        before = set(os.listdir(root)) if os.path.isdir(root) else set()
        assert score("import os\nos.makedirs('x/y/z')\nprint(int(input()) * 2)") == 1.0
        assert set(os.listdir(root)) - before == set()

    def test_a_tree_of_the_whole_inode_cap_is_removed_within_the_cleanup_limit(self):  # review M1
        from validator.evaluation import constants as vcst

        cap = vcst.CODE_GRADER_TMPFS_INODES
        assert cap <= 32768
        program = (
            "import os\n"
            f"for i in range({cap // 2}):\n"
            "    os.mkdir('d'); os.chdir('d'); open('f', 'w').close()\n"
            "print(int(input()) * 2)"
        )
        assert score(program) == 1.0

    def test_a_full_tmp_scores_that_sample_zero_and_the_next_is_graded(self):  # review M1
        source = inspect.getsource(code_tests_reward).replace("os.mkdir(workdir, 0o700)", "_make_workdir(workdir)")
        assert "_make_workdir(workdir)" in source
        full = []

        def make_workdir(path):
            if full:
                full.pop()
                raise OSError(errno.ENOSPC, "No space left on device", path)
            os.mkdir(path, 0o700)

        namespace = {"_make_workdir": make_workdir}
        exec(source, namespace)
        reward = namespace["code_tests_reward"]
        assert score(DOUBLE, reward) == 1.0  # the sandbox is chosen
        full.append(True)
        assert score(DOUBLE, reward) == 0.0  # no work dir: this sample is 0, never an evaluation error
        assert not full and score(DOUBLE, reward) == 1.0

    def test_another_os_error_on_the_work_dir_still_raises(self):
        source = inspect.getsource(code_tests_reward).replace("os.mkdir(workdir, 0o700)", "_make_workdir(workdir)")
        broken = []

        def make_workdir(path):
            if broken:
                raise OSError(errno.EIO, "Input/output error", path)
            os.mkdir(path, 0o700)

        namespace = {"_make_workdir": make_workdir}
        exec(source, namespace)
        assert score(DOUBLE, namespace["code_tests_reward"]) == 1.0
        broken.append(True)
        with pytest.raises(OSError):
            score(DOUBLE, namespace["code_tests_reward"])
