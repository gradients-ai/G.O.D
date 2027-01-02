"""Code tests reward function for GRPO tasks whose rows carry stdin/stdout tests (the side tournament's code stage).

The function is shipped to miners and evaluators as source and run on its own, so it is self-contained and stdlib-only:
every import and helper lives inside its body (see math_answer.py for why). The module-level names below are for the
validator's own code (task creation, the evaluator dispatch, the LiveCodeBench gate) and are not part of the source.

The sandbox each program runs in:
- Always: a fresh process group, `python -I -X utf8`, an environment holding only OMP/OpenBLAS/MKL thread counts of 1
  (no tokens, nothing of the grader's), the program's source on a pipe the bootstrap reads and closes before it runs
  (no file holds it), a fresh empty work directory per test under the grader's state directory (<tmp>/code_tests_<uid>,
  0711: no one else can list it), CPU, address-space, file-size, open-file, POSIX message queue, process-count and core
  limits, an OOM score of 1000 (the kernel kills programs before the grader), a wall-clock limit per test and a total
  time budget per sample, a cap on captured stdout (stderr goes to /dev/null), and the whole process group killed after
  each test. Test inputs go in on stdin and expected outputs stay in the grading process: they are never written.
  The samples of one row (the same tests) never run at the same time, in this process or another (a lock per row), so
  no channel between running programs lets one sample use another's answer.
- When `unshare` works: new network and pid namespaces (with a new user namespace when not root). The program then has
  no network at all, sees no other process and cannot ptrace one, and everything it started dies with it.
- As root (the code grader): each running program gets a uid and gid of its own from a pool (61000 + slot, a slot per
  running program, held through a lock file across processes), in a work directory whose random name no other program
  can learn. After each test every process of that uid is killed and the directory removed, as root, before the slot
  is used again. A program so cannot read, signal or ptrace another program or the grader, cannot raise its limits, and
  leaves nothing behind. What it may still read is what its uid may: the image's world-readable files.
  The pool's uids must belong to no one else on the machine (in the grader's container they do not): their processes
  are killed.
  Not covered without root: an unprivileged grader runs every program as its own uid, so programs can read each
  other's work directories and write where that uid may (this is why the code grader requires root). Without root and
  without namespaces, a program's setsid() child also outlives it.

SIDE_CODE_REQUIRE_ISOLATION=1 (set by the code grader, validator/evaluation/evaluators/code_grading.py) makes the function
check once per process that a program cannot reach any network, and, as root, that it can create no file outside its
work directory (every writable mount is walked) and no System V or POSIX IPC object; it raises when it can or the check
cannot run: grading then fails as an evaluation error, never as a miner's zero. The network check passes when the
program has no up interface but loopback and no route to a public address, whether from its own namespace or from the
grader's (a `--network none` container, where `unshare` does not work). Unset (the miner's training container, which has
no internet), nothing is checked and `unshare` is still used where it works. SIDE_CODE_PARALLEL is how many programs one
call runs at once (default: the CPUs, at most 8); it changes timing only.

A program that cannot start (the interpreter missing, no process or file left for it) raises instead of scoring 0.0.
"""

import inspect
import os
import re
import tempfile

from core.models.reward_models import RewardFunction


REQUIRE_ISOLATION_ENV = "SIDE_CODE_REQUIRE_ISOLATION"
PARALLEL_ENV = "SIDE_CODE_PARALLEL"
# The limits inside the function's source (so its hash changes with them), repeated for the grading-time arithmetic in
# validator/evaluation/constants.py and the grader's preflight. A test asserts they match the source.
TEST_TIMEOUT_S = 6.0
SAMPLE_BUDGET_S = 12.0
UID_BASE = 61000
UID_POOL = 1024


def state_dir_path() -> str:
    """Where the function keeps its locks and the programs' work directories, in this process."""
    return os.path.join(tempfile.gettempdir(), f"code_tests_{os.geteuid()}")


def fenced_blocks(text):
    """The bodies re.findall(r"```(?:python|py|Python)?\\s*\\n(.*?)```", text, re.DOTALL) gives, in one pass: an opening
    fence, its tag, whitespace holding a newline, then the text up to the next fence. Linear, where the regex is
    quadratic on an unclosed fence before a long whitespace run."""
    fence, tags = "`" * 3, ("python", "py", "Python", "")
    blocks = []
    start = text.find(fence)
    while start >= 0:
        after = start + 3
        tag = next(t for t in tags if text.startswith(t, after))
        end = after + len(tag)
        while end < len(text) and text[end].isspace():
            end += 1
        newline = text.rfind("\n", after + len(tag), end)
        if newline < 0:
            start = text.find(fence, start + 1)
            continue
        close = text.find(fence, newline + 1)
        if close < 0:
            break  # nothing closes this body, so no later fence's either
        blocks.append(text[newline + 1 : close])
        start = text.find(fence, close + 3)
    return blocks


def code_tests_reward(completions, extra_data=None, _test_timeout_s=None, **kwargs):
    """
    1.0 when the last fenced code block of a completion's answer prints the expected output for every one of the row's
    stdin/stdout tests, else 0.0.

    The answer is the text after the completion's last </think>, or the whole completion when it has none; the program
    is its last ```python (or ```py, or bare ```) block, at most 1 MB. Each test runs the program as its own process
    with the test input on stdin. It passes when the process exits 0 within the limits and its stdout matches the
    expected output line by line after stripping, lines compared token by token (whitespace-split): two tokens match
    when they are the same text, or when both are plain decimals (-?digits[.digits]) of equal value, so 1.0 matches
    1.00 but 1_000, 1E+3, +1, 0x10 and inf match only themselves. Tests run in order and stop at the first failure.

    Expects extra_data with a 'tests' field per row: a list (or its JSON text) of {"input": str, "output": str}.
    A completion without a code block or with a larger one, a row without tests or with a test whose expected output is
    empty, a test over its limits, a sample over its total time budget and stdout past the cap score 0.0. Raises when a
    program cannot start or its sandbox cannot be cleaned, and when SIDE_CODE_REQUIRE_ISOLATION=1 and a program can
    reach the network, write outside its work directory or create IPC objects, or the check cannot run.
    _test_timeout_s overrides the per-test limit (the LiveCodeBench gate's tests use it); graders never pass it.
    """
    import errno
    import fcntl
    import hashlib
    import json
    import math
    import os
    import re
    import secrets
    import selectors
    import shutil
    import signal
    import stat
    import subprocess
    import sys
    import tempfile
    import time
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager
    from decimal import Decimal

    version = "4/code-tests"  # noqa: F841  part of the source, so the function's hash changes with its behaviour
    test_timeout_s = 6.0 if _test_timeout_s is None else float(_test_timeout_s)
    sample_budget_s = 12.0
    memory_bytes = 1 << 30
    file_size_bytes = 16 << 20
    child_processes = 64
    open_files = 256
    max_code_bytes = 1 << 20
    min_stdout_cap = 1 << 20
    read_size = 1 << 16
    uid_base = 61000
    uid_pool = 1024
    started = b"\x06"
    require_isolation_env = "SIDE_CODE_REQUIRE_ISOLATION"
    parallel_env = "SIDE_CODE_PARALLEL"
    cleanup_s = 5.0
    trash_s = 2.0
    no_space = (errno.ENOSPC, errno.EDQUOT)
    plain_decimal = re.compile(r"-?[0-9]+(?:\.[0-9]+)?\Z")

    # Runs in the child before the program: the source from its pipe, limits, the OOM score, then (as root) the drop to
    # the slot's uid, then an ack byte on stdout (so a sandbox that never ran the program is told from a program that
    # failed, even on a syntax error), then the program as __main__. The environment is cleared again (Python's locale
    # coercion sets LC_CTYPE in an empty one) and holds only the thread counts of numerical libraries, 1, so a numpy
    # import stays inside the process and memory limits.
    bootstrap = (
        "import os,resource,sys,types\n"
        "a=sys.argv\n"
        "m,c,f,p,n,u,r=(int(x) for x in a[1:8])\n"
        "s=[]\n"
        "while True:\n"
        "    b=os.read(r,65536)\n"
        "    if not b:break\n"
        "    s.append(b)\n"
        "os.close(r)\n"
        "resource.setrlimit(resource.RLIMIT_CORE,(0,0))\n"
        "resource.setrlimit(resource.RLIMIT_FSIZE,(f,f))\n"
        "resource.setrlimit(resource.RLIMIT_CPU,(c,c+1))\n"
        "resource.setrlimit(resource.RLIMIT_NOFILE,(n,n))\n"
        "resource.setrlimit(resource.RLIMIT_MSGQUEUE,(0,0))\n"
        "if p>0:resource.setrlimit(resource.RLIMIT_NPROC,(p,p))\n"
        "try:\n"
        "    with open('/proc/self/oom_score_adj','w') as h:h.write('1000')\n"
        "except OSError:pass\n"
        "if u>=0:os.setgroups([]);os.setgid(u);os.setuid(u)\n"
        "resource.setrlimit(resource.RLIMIT_AS,(m,m))\n"
        "os.umask(0)\n"
        "os.environ.clear()\n"
        "os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')\n"
        "g=types.ModuleType('__main__')\n"
        "g.__file__='solution.py'\n"
        "sys.modules['__main__']=g\n"
        "sys.argv=['solution.py']\n"
        "s=b''.join(s)\n"
        "os.write(1,b'\\x06')\n"
        "del a,m,c,f,p,n,u,r,b\n"
        "exec(compile(s,'solution.py','exec'),g.__dict__)\n"
    )
    # The isolation check, run as a program. net: an up interface but loopback (an interface whose flags cannot be read
    # counts as up), or a route to a public address. A network-none container or a fresh network namespace (only
    # interfaces that are down, such as the tunl0 or sit0 a kernel module adds to every namespace) has neither.
    # FULL (as root only, where programs have their own uid): writable = a directory or regular file the program may
    # write outside its work directory, on any read-write mount but the kernel's (proc, sysfs, ...), or unchecked when
    # a mount has too many files to walk; ipc = the System V and POSIX IPC objects it could create.
    probe_program = (
        "import ctypes,fcntl,json,os,re,socket,stat,struct\n"
        "FULL=False\n"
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
        "writable=[];ipc=[]\n"
        "if FULL:\n"
        "    here=os.getcwd()\n"
        "    skip={'proc','sysfs','cgroup','cgroup2','devpts','mqueue','debugfs','tracefs','securityfs','pstore',\n"
        "          'bpf','fusectl','configfs','binfmt_misc','autofs','nsfs','hugetlbfs','efivarfs'}\n"
        "    unescape=lambda t:re.sub(r'\\\\([0-7]{3})',lambda m:chr(int(m.group(1),8)),t)\n"
        "    budget=[50000]\n"
        "    def check(path):\n"
        "        try:\n"
        "            st=os.lstat(path)\n"
        "        except OSError:\n"
        "            return\n"
        "        if stat.S_ISDIR(st.st_mode):\n"
        "            if path!=here and os.access(path,os.W_OK|os.X_OK):writable.append(path)\n"
        "        elif stat.S_ISREG(st.st_mode) and os.access(path,os.W_OK):writable.append(path)\n"
        "    mounts=[]\n"
        "    for line in open('/proc/self/mountinfo'):\n"
        "        left,_,right=line.partition(' - ')\n"
        "        fields=left.split();rest=right.split()\n"
        "        if len(fields)>=6 and len(rest)>=3:\n"
        "            rw='rw' in fields[5].split(',') and 'ro' not in rest[2].split(',')\n"
        "            mounts.append((unescape(fields[4]),rest[0] not in skip and rw))\n"
        "    kernel={top for top,walk in mounts if not walk}-{top for top,walk in mounts if walk}\n"
        "    for top in sorted({top for top,walk in mounts if walk}):\n"
        "        check(top)\n"
        "        for base,dirs,names in os.walk(top):\n"
        "            dirs[:]=[d for d in dirs if os.path.join(base,d) not in kernel]\n"
        "            if base==here:\n"
        "                dirs[:]=[];continue\n"
        "            for name in dirs+names:check(os.path.join(base,name))\n"
        "            budget[0]-=len(dirs)+len(names)\n"
        "            if budget[0]<0:\n"
        "                writable.append('unchecked: '+top);break\n"
        "    libc=ctypes.CDLL(None,use_errno=True)\n"
        "    i=libc.shmget(0,4096,0o1600)\n"
        "    if i>=0:ipc.append('shm');libc.shmctl(i,0,None)\n"
        "    i=libc.msgget(0,0o1600)\n"
        "    if i>=0:ipc.append('msg');libc.msgctl(i,0,None)\n"
        "    i=libc.semget(0,1,0o1600)\n"
        "    if i>=0:ipc.append('sem');libc.semctl(i,0,0)\n"
        "    try:\n"
        "        rt=ctypes.CDLL('librt.so.1',use_errno=True)\n"
        "    except OSError:\n"
        "        rt=libc\n"
        "    q=rt.mq_open(b'/code_tests_probe',os.O_CREAT|os.O_RDWR,0o600,None)\n"
        "    if q>=0:ipc.append('mq');rt.mq_unlink(b'/code_tests_probe')\n"
        "print(json.dumps(dict(up=up,routed=routed,writable=writable[:20],ipc=ipc)))\n"
    )
    # Removes a work directory's tree without recursion and without paths (every step relative to an open directory, one
    # open at a time, the pending subdirectory names of each level on a stack), so a deep or wide tree a program left
    # can neither overflow the stack nor outgrow PATH_MAX. own: the files are this process's user's (a program may have
    # taken their permissions away: they are given back). True once the tree is gone (keep_top: emptied); False at the
    # deadline (time.monotonic()) or when something cannot be removed. Never raises. Run in this process, and as the
    # cleaner: as the slot's uid, whose processes are all dead by then, when root may not enter what a program made
    # (root here has no CAP_DAC_OVERRIDE).
    remover = (
        "import os,stat,time\n"
        "def remove_tree(path,own,deadline,keep_top=False):\n"
        "    flags=os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC\n"
        "    def opened(name,parent):\n"
        "        try:\n"
        "            return os.open(name,flags,dir_fd=parent)\n"
        "        except PermissionError:\n"
        "            if not own:raise\n"
        "            os.chmod(name,0o700,dir_fd=parent)\n"
        "            return os.open(name,flags,dir_fd=parent)\n"
        "    def retried(call,fd):\n"
        "        try:\n"
        "            return call()\n"
        "        except PermissionError:\n"
        "            if not own:raise\n"
        "            os.chmod(fd,0o700)\n"
        "            return call()\n"
        "    try:\n"
        "        fd=opened(path,None)\n"
        "    except FileNotFoundError:\n"
        "        return True\n"
        "    except OSError:\n"
        "        return False\n"
        "    stack=[[None,None]]\n"
        "    try:\n"
        "        while True:\n"
        "            if time.monotonic()>deadline:return False\n"
        "            level=stack[-1]\n"
        "            if level[1] is None:\n"
        "                names=retried(lambda:os.listdir(fd),fd)\n"
        "                subdirs=[]\n"
        "                for count,name in enumerate(names):\n"
        "                    if count%1024==1023 and time.monotonic()>deadline:return False\n"
        "                    try:\n"
        "                        info=os.stat(name,dir_fd=fd,follow_symlinks=False)\n"
        "                    except FileNotFoundError:\n"
        "                        continue\n"
        "                    if stat.S_ISDIR(info.st_mode):subdirs.append(name)\n"
        "                    else:retried(lambda:os.unlink(name,dir_fd=fd),fd)\n"
        "                level[1]=subdirs\n"
        "            if level[1]:\n"
        "                name=level[1].pop()\n"
        "                try:\n"
        "                    retried(lambda:os.rmdir(name,dir_fd=fd),fd)\n"
        "                    continue\n"
        "                except FileNotFoundError:\n"
        "                    continue\n"
        "                except OSError:\n"
        "                    pass\n"
        "                child=opened(name,fd)\n"
        "                os.close(fd)\n"
        "                fd=child\n"
        "                stack.append([name,None])\n"
        "                continue\n"
        "            if len(stack)==1:break\n"
        "            parent=os.open('..',flags,dir_fd=fd)\n"
        "            os.close(fd)\n"
        "            fd=parent\n"
        "            name=stack.pop()[0]\n"
        "            retried(lambda:os.rmdir(name,dir_fd=fd),fd)\n"
        "    except (OSError,ValueError):\n"
        "        return False\n"
        "    finally:\n"
        "        os.close(fd)\n"
        "    if keep_top:return True\n"
        "    try:\n"
        "        os.rmdir(path)\n"
        "    except FileNotFoundError:\n"
        "        pass\n"
        "    except OSError:\n"
        "        return False\n"
        "    return True\n"
    )
    cleaner = (
        remover + "import sys\nsys.exit(0 if remove_tree(sys.argv[1],True,time.monotonic()+float(sys.argv[2]),True) else 1)\n"
    )
    remover_names = {}
    exec(remover, remover_names)  # our own constant source above: the same code runs here and in the cleaner
    remove_tree = remover_names["remove_tree"]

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

    def fenced_blocks(text):
        """The bodies re.findall(r"```(?:python|py|Python)?\\s*\\n(.*?)```", text, re.DOTALL) gives, in one pass: an opening
        fence, its tag, whitespace holding a newline, then the text up to the next fence. Linear, where the regex is
        quadratic on an unclosed fence before a long whitespace run."""
        fence, tags = "`" * 3, ("python", "py", "Python", "")
        blocks = []
        start = text.find(fence)
        while start >= 0:
            after = start + 3
            tag = next(t for t in tags if text.startswith(t, after))
            end = after + len(tag)
            while end < len(text) and text[end].isspace():
                end += 1
            newline = text.rfind("\n", after + len(tag), end)
            if newline < 0:
                start = text.find(fence, start + 1)
                continue
            close = text.find(fence, newline + 1)
            if close < 0:
                break  # nothing closes this body, so no later fence's either
            blocks.append(text[newline + 1 : close])
            start = text.find(fence, close + 3)
        return blocks

    def extract_code(text):
        blocks = fenced_blocks(final_answer(text))
        code = blocks[-1].strip() if blocks else None
        if code and len(code.encode("utf-8", "surrogatepass")) > max_code_bytes:
            return None
        return code

    def tokens_match(got, expected):
        if got == expected:
            return True
        return bool(plain_decimal.match(got) and plain_decimal.match(expected)) and Decimal(got) == Decimal(expected)

    def outputs_match(got, expected):
        got_lines = got.strip().split("\n")
        expected_lines = expected.strip().split("\n")
        if len(got_lines) != len(expected_lines):
            return False
        for got_line, expected_line in zip(got_lines, expected_lines):
            got_tokens, expected_tokens = got_line.split(), expected_line.split()
            if len(got_tokens) != len(expected_tokens) or not all(map(tokens_match, got_tokens, expected_tokens)):
                return False
        return True

    def cache_key():
        return (os.environ.get("PATH", ""), os.geteuid())

    def private_dir(path, mode):
        """path as a directory of this user's that no one else may write (created when missing); raises otherwise."""
        try:
            os.mkdir(path, mode)
        except FileExistsError:
            pass
        info = os.lstat(path)
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid():
            raise RuntimeError(f"{path} is not a directory of uid {os.geteuid()}: the sandbox cannot use it")
        os.chmod(path, mode)
        return path

    def state():
        """(state dir, lock dir) of this process's user: the work dirs live in the first, the locks in the second. The
        trash is made here too, before any program runs: moving a tree there must not need an inode the tree took."""
        root = private_dir(os.path.join(tempfile.gettempdir(), f"code_tests_{os.geteuid()}"), 0o711)
        private_dir(os.path.join(root, "trash"), 0o700)
        return root, private_dir(os.path.join(root, "locks"), 0o700)

    @contextmanager
    def locked(name, block):
        """An exclusive lock on lock file `name`, across threads and processes; None (held by someone) when not block."""
        fd = os.open(os.path.join(state()[1], name), os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | (0 if block else fcntl.LOCK_NB))
            except BlockingIOError:
                yield None
                return
            yield fd
        finally:
            os.close(fd)

    def live_processes(uid):
        """Pids of the processes running as uid (any of its ids), zombies aside."""
        found = []
        wanted = str(uid).encode()
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            try:
                with open(f"/proc/{name}/status", "rb") as handle:
                    fields = dict(line.split(b":", 1) for line in handle.read().splitlines() if b":" in line)
            except (OSError, ValueError):
                continue
            if wanted in fields.get(b"Uid", b"").split() and fields.get(b"State", b"").split()[:1] not in ([b"Z"], [b"X"]):
                found.append(int(name))
        return found

    def kill_uid(uid):
        """SIGKILL every process of uid until none is left (a fork racing the kill is caught on the next pass)."""
        deadline = time.monotonic() + 30.0
        while True:
            alive = live_processes(uid)
            if not alive:
                return
            if time.monotonic() > deadline:
                raise RuntimeError(f"processes of uid {uid} survive SIGKILL: {alive[:10]}")
            for pid in alive:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            time.sleep(0.002)

    @contextmanager
    def slot(drop):
        """The uid a program runs as (-1: this process's own): a free one of the pool, held until the sample ends, with
        nothing of it alive when it is handed out."""
        if not drop:
            yield -1
            return
        for index in range(uid_pool):
            with locked(f"slot-{index}", block=False) as held:
                if held is None:
                    continue
                uid = uid_base + index
                kill_uid(uid)
                yield uid
                return
        raise RuntimeError(f"all {uid_pool} program slots are in use")

    def remove_workdir(path, uid):
        """True once a program's work dir is gone. A tree that cannot be removed within cleanup_s (a program made it too
        deep, too wide or closed to us) is moved into the state dir's trash, where no program can reach it, so the slot
        is reused: False, the run's doing. RuntimeError only when it can be neither removed nor moved."""
        deadline = time.monotonic() + cleanup_s
        if remove_tree(path, uid < 0, deadline):
            return True
        if uid >= 0 and os.path.lexists(path):
            remaining = deadline - time.monotonic()
            emptied = False
            if remaining > 0:
                try:
                    emptied = subprocess.run(
                        [sys.executable, "-I", "-S", "-c", cleaner, path, f"{remaining:.3f}"],
                        user=uid, group=uid, extra_groups=[], env={}, cwd="/", timeout=remaining + 1.0,
                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    ).returncode == 0  # fmt: skip
                except (subprocess.TimeoutExpired, OSError):
                    pass
            if emptied and remove_tree(path, False, time.monotonic() + 1.0):
                return True
        if not os.path.lexists(path):
            return True
        try:
            os.rename(path, os.path.join(state()[0], "trash", secrets.token_hex(16)))
        except (OSError, RuntimeError) as e:
            raise RuntimeError(f"a program's work dir could not be removed or moved: {path}: {e}") from e
        return False

    def empty_trash():
        """Remove what the trash holds, within trash_s, before a sample runs, so a tree one sample left never keeps the
        inodes the next one needs. Best effort and never raises: a tree closed to us stays (the cleaner could not empty it
        either), and a worker already emptying the trash is not waited for."""
        trash = os.path.join(state()[0], "trash")
        try:
            names = os.listdir(trash)
            if not names:
                return
            with locked("trash", block=False) as held:
                if held is None:
                    return
                deadline = time.monotonic() + trash_s
                for name in names:
                    if not remove_tree(os.path.join(trash, name), True, deadline):
                        return
        except OSError:
            return

    def sandbox():
        """(command prefix, drop to a uid of its own, in namespaces): the first candidate, strongest first, under which
        a known program runs and prints what it should; chosen once per PATH and user. Raises when none does: grading
        cannot run here, and that must not score as zeros."""
        cache = globals().setdefault("_code_tests_reward_sandbox", {})
        key = cache_key()
        if cache.get(key) is not None:
            return cache[key]
        as_root = os.geteuid() == 0
        unshare = shutil.which("unshare")
        candidates = []
        if unshare:
            tail = ["--net", "--pid", "--ipc", "--fork", "--kill-child", "--mount-proc"]
            # As root no user namespace is needed (the child drops to its uid); unprivileged, it is what allows the rest.
            if as_root:
                candidates.append(([unshare, *tail], True, True))
            candidates.append(([unshare, "--user", "--map-root-user", *tail], False, True))
            candidates.append(([unshare, "--user", "--map-root-user", "--net"], False, True))
        if as_root:
            candidates.append(([], True, False))
        candidates.append(([], False, False))

        def works(choice):
            try:
                with slot(choice[1]) as uid:
                    within, status, out = run_program(b"print(int(input()) * 2)", b"21", min_stdout_cap, 30.0, 10.0, choice, uid)
            except RuntimeError:
                return False
            return within and status == 0 and out.strip() == b"42"

        for choice in candidates:
            if works(choice):
                cache[key] = choice
                return choice
        raise RuntimeError(f"no sandbox runs a known program here (tried {[choice[0] for choice in candidates]})")

    def run_program(code, stdin_bytes, stdout_cap, wall_s, cpu_s, choice, uid):
        """(finished within the limits, exit status, stdout bytes) of one run in a fresh work dir, removed afterwards
        with every process of the slot's uid; a run whose work dir could only be moved to the trash is over its limits.
        RuntimeError when it cannot start or its work dir can be neither removed nor moved."""
        prefix, drop, in_namespaces = choice
        # RLIMIT_NPROC counts per user: only bounded where the child's user is its own (a fresh namespace, or a slot).
        nproc = child_processes if (in_namespaces or drop) else 0
        workdir = os.path.join(state()[0], secrets.token_hex(16))
        os.mkdir(workdir, 0o700)
        try:
            if drop:
                # Owned by root (which cannot chown without CAP_CHOWN), open to the program's uid; no one else can learn
                # its name (the state dir cannot be listed, and the program's cwd is readable by its own uid alone).
                os.chmod(workdir, 0o777)
            read_end, write_end = os.pipe()  # not inheritable: no other program's process holds the code pipe open
            limits = [memory_bytes, max(1, math.ceil(cpu_s)), file_size_bytes, nproc, open_files, uid if drop else -1]
            argv = [*prefix, sys.executable, "-I", "-X", "utf8", "-c", bootstrap, *map(str, limits), str(read_end)]
            within, status, out = run_once(argv, workdir, stdin_bytes, code, read_end, write_end, stdout_cap, wall_s)
        finally:
            if drop:
                kill_uid(uid)
            removed = remove_workdir(workdir, uid if drop else -1)
        # A work dir the program left beyond removal: that run is over its limits.
        return within and removed, status, out

    def run_once(argv, workdir, stdin_bytes, code, read_end, write_end, stdout_cap, wall_s):
        """(finished within the limits, exit status, stdout after the ack). Owns both ends of the code pipe."""
        deadline = time.monotonic() + wall_s
        try:
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                cwd=workdir,
                env={},
                start_new_session=True,
                close_fds=True,
                pass_fds=(read_end,),
            )
        except BaseException as e:
            os.close(read_end)
            os.close(write_end)
            if isinstance(e, OSError):
                raise RuntimeError(f"a graded program could not start: {e}") from e
            raise
        os.close(read_end)
        code_pipe = os.fdopen(write_end, "wb", buffering=0)
        out = bytearray()
        within = True
        feeds = {proc.stdin: memoryview(stdin_bytes), code_pipe: memoryview(code)}
        selector = selectors.DefaultSelector()
        try:
            for stream, pending in feeds.items():
                if pending:
                    os.set_blocking(stream.fileno(), False)
                    selector.register(stream, selectors.EVENT_WRITE)
                else:
                    stream.close()
            selector.register(proc.stdout, selectors.EVENT_READ)
            while within and selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    within = False
                    break
                for key, _ in selector.select(remaining):
                    stream = key.fileobj
                    if stream in feeds:
                        try:
                            feeds[stream] = feeds[stream][os.write(stream.fileno(), feeds[stream][:read_size]) :]
                        except BlockingIOError:
                            continue
                        except OSError:
                            feeds[stream] = feeds[stream][:0]
                        if not feeds[stream]:
                            selector.unregister(stream)
                            stream.close()
                        continue
                    chunk = os.read(stream.fileno(), read_size)
                    if not chunk:
                        selector.unregister(stream)
                        continue
                    out += chunk
                    if len(out) > stdout_cap + len(started):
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
            for stream in (proc.stdin, proc.stdout, code_pipe):
                try:
                    stream.close()
                except OSError:
                    pass
        if not out.startswith(started):
            if within:
                # It ended before the bootstrap ran the program: the interpreter or the sandbox failed, not the program.
                raise RuntimeError(f"a graded program could not start (exit status {proc.returncode})")
            return within, proc.returncode, b""
        return within, proc.returncode, bytes(out[len(started) :])

    def require_isolation():
        cache = globals().setdefault("_code_tests_reward_isolation", {})
        key = cache_key()
        if key not in cache:
            choice = sandbox()
            full = bool(choice[1])
            program = probe_program.replace("FULL=False", f"FULL={full}").encode()
            with slot(choice[1]) as uid:
                within, status, out = run_program(program, b"", min_stdout_cap, 60.0, 60.0, choice, uid)
            text = out.decode("utf-8", "replace").strip()
            try:
                found = json.loads(text)
            except ValueError:
                found = None
            if not within or status != 0 or not isinstance(found, dict):
                cache[key] = f"the isolation check could not run (status {status}, output {text[:200]!r})"
            elif found["up"] or found["routed"]:
                cache[key] = f"a graded program can reach the network ({text[:200]}; sandbox prefix {choice[0]})"
            elif full and found["writable"]:
                cache[key] = f"a graded program can write outside its work dir: {found['writable']}"
            elif full and found["ipc"]:
                cache[key] = f"a graded program can create IPC objects: {found['ipc']}"
            else:
                cache[key] = None
        if cache[key] is not None:
            raise RuntimeError(f"{require_isolation_env}=1 but {cache[key]}")

    def grade(code, tests, row_key):
        """The sample's score. /tmp out of inodes or space (a lock file or the work dir cannot be made) is the job's own
        programs' doing, nothing else writes there: that sample scores 0 and the next one is graded as usual."""
        try:
            return grade_sample(code, tests, row_key)
        except OSError as e:
            if e.errno in no_space:
                return 0.0
            raise

    def grade_sample(code, tests, row_key):
        choice = sandbox()
        source = code.encode("utf-8", "surrogatepass")
        with locked(f"row-{row_key}", block=True), slot(choice[1]) as uid:
            empty_trash()
            budget_end = time.monotonic() + sample_budget_s
            for test in tests:
                remaining = budget_end - time.monotonic()
                if remaining <= 0:
                    return 0.0
                expected = str(test["output"])
                cap = max(min_stdout_cap, 2 * len(expected.encode("utf-8")) + 4096)
                stdin_bytes = str(test["input"]).encode("utf-8")
                wall_s = min(test_timeout_s, remaining)
                within, status, out = run_program(source, stdin_bytes, cap, wall_s, test_timeout_s, choice, uid)
                if not within or status != 0 or not outputs_match(out.decode("utf-8", "replace"), expected):
                    return 0.0
            return 1.0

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
        # A test with an empty expected output passes a program that prints nothing: the row cannot be graded.
        if any(not str(t["output"]).strip() for t in tests):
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
    seen = {}
    for index, (completion, item) in enumerate(zip(completions, extra_data_list)):
        try:
            tests = row_tests(item)
        except (ValueError, TypeError, AttributeError):
            tests = None
        code = extract_code(as_text(completion))
        if tests is not None and code:
            row_key = hashlib.sha256(json.dumps(tests, sort_keys=True, default=str).encode()).hexdigest()[:32]
            # A row's samples go out one per round (every row's first sample, then every row's second, ...), so the
            # row locks rarely make a worker wait.
            rank = seen[row_key] = seen.get(row_key, -1) + 1
            jobs.append((rank, index, code, tests, row_key))
    jobs.sort(key=lambda job: job[:2])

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
            for (_, index, _, _, _), score in zip(jobs, pool.map(lambda job: grade(*job[2:]), jobs)):
                scores[index] = score
    return scores


# The code tests reward, and the Cascade code stage's code_rules_reward (validator/tasks/rewards/stage_rules.py), whose body
# holds this function's source unchanged and which must be graded the same way (the code grader, per-question vectors).
CODE_TESTS_REWARD_DEF = re.compile(rf"^def (?:{code_tests_reward.__name__}|code_rules_reward)\(", re.MULTILINE)


def code_tests_reward_function(reward_weight: float = 1.0) -> RewardFunction:
    """The code tests reward function as a task carries it: its source, hashed by the task model."""
    return RewardFunction(
        reward_func=inspect.getsource(code_tests_reward), reward_weight=reward_weight, is_generic=False, is_manual=True
    )


def uses_code_tests_reward(reward_functions: list[RewardFunction]) -> bool:
    """True when one of a task's reward functions is the code tests reward or the code stage's code_rules_reward (any
    version of its body)."""
    return any(CODE_TESTS_REWARD_DEF.search(function.reward_func) for function in reward_functions)
