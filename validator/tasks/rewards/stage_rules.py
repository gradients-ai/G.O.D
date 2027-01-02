"""The rewards of rounds 2 (maths) and 3 (the final, code) of the Cascade tournament: each stage's own grader, with format
rules checked on the ruled share of its questions (the design's section 12; the rules: ops/tools/side_tournament/
stage_item_rules.py, attached by validator/side_tournament/stage_rules.py).

Two self-contained functions built the way answer_rules_reward is: one top-level function whose body holds, indented, the
unchanged source of the stage grader and of answer_rules_reward (for its own: checks and the IFEval checks), and the
stage's rule checks, so the function's hash changes when any part changes.

    math_rules_reward   around math_boxed_answer_reward (validator/tasks/rewards/math_answer.py)
    code_rules_reward   around code_tests_reward (validator/tasks/rewards/code_tests.py)

Per row (its extra data):

    no instruction_ids  the stage grader's score, unchanged (the plain questions)
    instruction_ids     the stage grader's 1 with every rule held 1; its 1 with a rule broken the row's answer_only (in
                        [0, 1), else 0); its 0 stays 0 (rules are checked only on samples the grader scored 1)

The stage grader runs once per call, on the whole batch, with every argument passed through: the code grader's exceptions
(a program that cannot start, an isolation check) are not caught, and _test_timeout_s and the environment switches reach
it. Maths: the rules read the visible text (after the last </think>; a reply that opens <think> and never closes it holds
no rule), the answer is the last balanced \\boxed{} (found in one pass, the grader's brace rule). Code: the visible text is
split into the program (exactly one fenced block opened with ```python, own:single_code_block) and the prose (everything
outside it); prose rules read the prose only, code rules the program only, by linear scans of its text (never run,
imported or parsed). Every check is linear in the reply's length. A rule check that raises counts as broken.
"""

import inspect
import json
import re
import textwrap

from core.models.reward_models import RewardFunction
from validator.tasks.rewards.answer_rules import ANSWER_RULES_REWARD_SOURCE
from validator.tasks.rewards.code_tests import code_tests_reward
from validator.tasks.rewards.math_answer import math_boxed_answer_reward


# ---- shared: the answer_rules parts, the visible text, the answer-only credit, the validation --------------------------

_COMMON = r'''
    answer_rules_parts = answer_rules_reward([], _parts=True)
    own = answer_rules_parts["own_checks"]
    heading = answer_rules_parts["heading"]
    confidence_pattern = re.compile(r"(?i)\**confidence:\s*(\d{1,3})\s*(?:%\s*)?\**")

    def as_text(completion):
        if isinstance(completion, list) and completion:
            completion = completion[-1]
        if isinstance(completion, dict):
            completion = completion.get("content", "")
        return str(completion)

    def visible(text):
        _, close, after = text.rpartition("</think>")
        if close:
            return after
        return None if "<think>" in text else text

    def count_words(text):
        return len(re.findall(r"\w+", text))

    def lines_of(text):
        return text.split("\n")

    def line_at(text, position):
        return text.count("\n", 0, position)

    def norm(text):
        return re.sub(r"\s+", " ", str(text).casefold().replace("*", "")).strip(" .,;:!?\"'()[]")

    def ifeval_holds(text, ids, kwargs_list):
        """Every IFEval rule holds on text (the IFEval checks, no minimum-content check)."""
        row = {"instruction_ids": list(ids), "kwargs": list(kwargs_list), "content": False}
        return answer_rules_reward([text], extra_data=[row])[0] == 1.0

    def rows_of(extra_list, n):
        if isinstance(extra_list, (dict, str)):
            extra_list = [extra_list] * max(1, n)
        elif extra_list and len(extra_list) == 1 and n > 1:
            extra_list = list(extra_list) * n
        out = []
        for item in list(extra_list or []):
            if isinstance(item, str):
                try:
                    item = json.loads(item)
                except ValueError:
                    item = None
            out.append(item if isinstance(item, dict) else None)
        return out

    def rules_of(item):
        """[(rule id, kwargs)] of a ruled row; ValueError on a bad list, an unknown own: id or bad own kwargs."""
        ids = item.get("instruction_ids") or []
        raw = item.get("kwargs")
        raw = [None] * len(ids) if raw is None else raw
        if not isinstance(ids, list) or not isinstance(raw, list) or len(raw) != len(ids):
            raise ValueError("kwargs must be a list with one entry per instruction id")
        out = []
        for rule_id, entry in zip(ids, raw):
            if not isinstance(rule_id, str):
                raise ValueError(f"bad rule id {rule_id!r}")
            entry = {} if entry is None else entry
            if not isinstance(entry, dict):
                raise ValueError(f"{rule_id}: kwargs must be an object")
            if rule_id.startswith("own:"):
                if rule_id not in checks:
                    raise ValueError(f"unknown own rule {rule_id!r}")
                for name, kind in checks[rule_id][1].items():
                    value = entry.get(name)
                    ok = (
                        (kind == "int" and isinstance(value, int) and not isinstance(value, bool) and value >= 0)
                        or (kind == "str" and isinstance(value, str) and bool(value))
                        or (kind == "list" and isinstance(value, list) and bool(value) and all(isinstance(v, str) for v in value))
                    )
                    if not ok:
                        raise ValueError(f"{rule_id}: kwarg {name!r} must be a {kind}, got {value!r}")
            out.append((rule_id, entry))
        return out

    def partial_of(item):
        partial = item.get("answer_only")
        ok = isinstance(partial, (int, float)) and not isinstance(partial, bool) and 0.0 <= partial < 1.0
        return float(partial) if ok else 0.0

    def validate(extra_list):
        for index, item in enumerate(rows_of(extra_list, len(extra_list or []))):
            try:
                if item is None:
                    raise ValueError("extra data is not an object")
                if not item.get("instruction_ids"):
                    continue
                partial = item.get("answer_only")
                if not (isinstance(partial, (int, float)) and not isinstance(partial, bool) and 0.0 <= partial < 1.0):
                    raise ValueError(f"answer_only must be a number in [0, 1), got {partial!r}")
                rules_of(item)
            except (ValueError, TypeError) as error:
                raise ValueError(f"row {index}: {error}") from None

    def adjust(completions, extra_list, base):
        """The stage grader's scores with the ruled rows' rules applied (held 1, broken answer_only, grader 0 stays 0)."""
        scores = [float(score) for score in base]
        for index, (completion, item) in enumerate(zip(completions, rows_of(extra_list, len(completions)))):
            if item is None or not item.get("instruction_ids") or scores[index] != 1.0:
                continue
            try:
                held = rules_hold(as_text(completion), item)
            except Exception:
                held = False
            if not held:
                scores[index] = partial_of(item)
        return scores
'''


# ---- maths ---------------------------------------------------------------------------------------------------------------

_MATH_HEAD = '''def math_rules_reward(completions, extra_data=None, _validate=False, _list_own=False, _parts=False, **kwargs):
    """
    Round 2's reward: math_boxed_answer_reward on every row; a ruled row (instruction_ids) that it scores 1 keeps 1 when
    every rule holds, else its answer_only. See validator/tasks/rewards/stage_rules.py. _validate=True raises ValueError
    on the first bad ruled row; _list_own=True returns {own rule id: {kwarg: kind}}; _parts=True returns the readers and
    checks by name (tests, calibration). Graders pass none of them.
    """
    import json
    import re

    version = "1/math-rules"  # noqa: F841  part of the source, so the function's hash changes with its behaviour

'''

_MATH_TAIL = r'''
    def box_span(text):
        """(start, end, content) of the last \\boxed{...} whose braces balance (math_boxed_answer_reward's last_boxed: a
        backslash escapes the next character), in one pass; None without one."""
        opening = "\\boxed{"
        starts = []
        at = text.find(opening)
        while at >= 0:
            starts.append(at)
            at = text.find(opening, at + 1)
        if not starts:
            return None
        closes, stack, index, size = {}, [], 0, len(text)
        while index < size:
            char = text[index]
            if char == "\\" and index + 1 < size:
                index += 2
                continue
            if char == "{":
                stack.append(index)
            elif char == "}" and stack:
                closes[stack.pop()] = index
            index += 1
        for start in reversed(starts):
            brace = start + len(opening) - 1
            if brace in closes:
                return start, closes[brace] + 1, text[brace + 1 : closes[brace]]
        return None

    def maths_md_headings(r, k, c):
        """Exactly the two headings, in order, a word under each, the box under the second."""
        lines = lines_of(r)
        heads = [(i, name) for i, line in enumerate(lines) if (name := heading(line)) is not None]
        names = [norm(n) for n in k["names"]]
        if len(names) != 2 or [norm(h) for _, h in heads] != names or c["span"] is None:
            return False
        bounds = [heads[0][0], heads[1][0], len(lines)]
        if not all(count_words("\n".join(lines[bounds[j] + 1 : bounds[j + 1]])) for j in range(2)):
            return False
        return line_at(r, c["span"][0]) > bounds[1]

    def maths_check_line(r, k, c):
        """own:check_line on the text before the box."""
        return c["span"] is not None and own["own:check_line"][0](r[: c["span"][0]], k, c)

    def maths_confidence_line(r, k, c):
        """A "Confidence: N%" line (N 0-100) above the box's line."""
        if c["span"] is None:
            return False
        box_line = line_at(r, c["span"][0])
        for index, line in enumerate(lines_of(r)):
            if index >= box_line:
                return False
            found = confidence_pattern.fullmatch(line.strip())
            if found is not None and 0 <= int(found.group(1)) <= 100:
                return True
        return False

    checks = {
        "own:bullet_summary": (own["own:bullet_summary"][0], {"k": "int"}),
        "own:md_headings": (maths_md_headings, {"names": "list"}),
        "own:numbered_steps": (own["own:numbered_steps"][0], {"n": "int"}),
        "own:given_numbers": (own["own:given_numbers"][0], {"k": "int"}),
        "own:stem_quote": (own["own:stem_quote"][0], {"n": "int"}),
        "own:check_line": (maths_check_line, {}),
        "own:precision": (own["own:precision"][0], {"places": "int"}),
        "own:working_table": (own["own:working_table"][0], {}),
        "own:confidence_line": (maths_confidence_line, {}),
        "own:no_hedging": (own["own:no_hedging"][0], {}),
    }

    def context(r, item):
        box = box_span(r)
        return {
            "picked": box[2].strip() if box else None,
            "span": (box[0], box[1]) if box else None,
            "kind": "number",
            "ids": list(item.get("instruction_ids") or []),
            "stem": item.get("stem") or "",
            "options": [],
            "n_options": 10,
        }

    def rule_results(completion_text, item):
        """rule id -> whether it held on the reply (IFEval ids one at a time); {} for a reply with no visible text."""
        text = visible(completion_text)
        rules = rules_of(item)
        if text is None:
            return {rule_id: False for rule_id, _ in rules}
        r = text.strip()
        ctx = context(r, item)
        out = {}
        for rule_id, entry in rules:
            if rule_id.startswith("own:"):
                out[rule_id] = ctx["span"] is not None and bool(checks[rule_id][0](r, entry, ctx))
            else:
                out[rule_id] = ifeval_holds(r, [rule_id], [entry])
        return out

    def rules_hold(completion_text, item):
        text = visible(completion_text)
        if text is None:
            return False
        r = text.strip()
        ctx = context(r, item)
        if ctx["span"] is None:
            return False
        rules = rules_of(item)
        other = [(rule_id, entry) for rule_id, entry in rules if not rule_id.startswith("own:")]
        if not all(checks[rule_id][0](r, entry, ctx) for rule_id, entry in rules if rule_id.startswith("own:")):
            return False
        return not other or ifeval_holds(r, [i for i, _ in other], [e for _, e in other])

    if _list_own:
        return {name: dict(spec[1]) for name, spec in checks.items()}
    if _parts:
        return {"box_span": box_span, "checks": checks, "context": context, "rule_results": rule_results,
                "rules_hold": rules_hold, "visible": visible}  # fmt: skip

    extra_list = extra_data if extra_data is not None else kwargs.get("extra_data", [])
    if _validate:
        validate(extra_list)
        return [1.0] * len(extra_list or [])
    base = math_boxed_answer_reward(completions, extra_data=extra_data, **kwargs)
    return adjust(completions, extra_list, base)
'''


# ---- code ----------------------------------------------------------------------------------------------------------------

_CODE_HEAD = '''def code_rules_reward(
    completions, extra_data=None, _test_timeout_s=None, _validate=False, _list_own=False, _parts=False, **kwargs
):
    """
    The final's reward: code_tests_reward on every row (its exceptions pass through); a ruled row (instruction_ids) whose
    tests all pass keeps 1 when every rule holds, else its answer_only. See validator/tasks/rewards/stage_rules.py.
    _validate=True raises ValueError on the first bad ruled row; _list_own=True returns {own rule id: {kwarg: kind}};
    _parts=True returns the readers and checks by name (tests, calibration). Graders pass none of them.
    """
    import json
    import re

    version = "2/code-rules"  # noqa: F841  part of the source, so the function's hash changes with its behaviour
    stdlib_modules = ("sys", "math", "collections", "heapq", "itertools", "bisect", "functools", "re", "string", "json", "typing", "__future__")
    first_words = (20, 120)

'''

_CODE_TAIL = r'''
    def split_code(r):
        """(before, program, after) when r holds exactly one fenced block, opened by a line ```python (trailing spaces or
        tabs allowed) and closed by ``` at the start of a line; None otherwise. One pass of str.find."""
        fence = "`" * 3
        found = []
        at = r.find(fence)
        while at >= 0 and len(found) < 3:
            found.append(at)
            at = r.find(fence, at + 3)
        if len(found) != 2:
            return None
        start, close = found
        line_end = r.find("\n", start)
        if line_end < 0 or line_end > close or r[start + 3 : line_end].rstrip(" \t") != "python":
            return None
        if r[r.rfind("\n", 0, start) + 1 : start].strip(" \t"):
            return None  # the opening fence does not open its line
        if r[r.rfind("\n", 0, close) + 1 : close].strip(" \t"):
            return None  # the closing fence does not open its line
        after_end = r.find("\n", close)
        after = "" if after_end < 0 else r[after_end + 1 :]
        if r[close + 3 : after_end if after_end >= 0 else len(r)].strip():
            return None  # text after the closing fence on its line
        return r[:start], r[line_end + 1 : close], after

    def prose_of(parts):
        before, _, after = parts
        return before + "\n\n" + after

    def code_position(r, k, c):
        before, _, after = c["parts"]
        if k["where"] == "last":
            return re.search(r"\w", after) is None
        if k["where"] == "first":
            return re.search(r"\w", before) is None and first_words[0] <= count_words(after) <= first_words[1]
        return False

    def code_md_headings(r, k, c):
        """Exactly the two headings in the prose, in order; the block under the Code heading, a word under the other."""
        before, _, after = c["parts"]
        items = [("line", line) for line in lines_of(before)] + [("block", None)] + [("line", line) for line in lines_of(after)]
        heads = [i for i, (kind, line) in enumerate(items) if kind == "line" and heading(line) is not None]
        names = [norm(n) for n in k["names"]]
        if len(names) != 2 or [norm(heading(items[i][1])) for i in heads] != names or "code" not in names:
            return False
        bounds = heads + [len(items)]
        for j, name in enumerate(names):
            section = items[bounds[j] + 1 : bounds[j + 1]]
            has_block = any(kind == "block" for kind, _ in section)
            words = sum(count_words(line) for kind, line in section if kind == "line")
            if (name == "code" and not has_block) or (name != "code" and (has_block or not words)):
                return False
        return True

    def bullet_lines(text):
        return [line for line in lines_of(text) if re.match(r"\s*[-*] ", line)]

    def approach_bullets(r, k, c):
        bullets = bullet_lines(c["parts"][0])
        return len(bullets) == int(k["k"]) and all(3 <= count_words(re.sub(r"^\s*[-*] ", "", b)) <= 25 for b in bullets)

    def complexity_line(r, k, c):
        for line in lines_of(prose_of(c["parts"])):
            line = line.strip().strip("*").strip()
            if not line.startswith("Time complexity:"):
                continue
            value = line[len("Time complexity:") :].strip().strip("*").strip()
            if value.startswith("O(") and value.endswith(")") and len(value) > 3:
                return True
        return False

    def named_function(r, k, c):
        name = str(k["name"])
        if not re.fullmatch(r"[A-Za-z_]\w*", name):
            return False
        opening = "def " + name + "("
        call = re.compile(r"(?<![\w.])" + re.escape(name) + r"\(")
        defined = False
        for line in lines_of(c["parts"][1]):
            if not defined:
                defined = line.startswith(opening)
            elif call.search(line) and not line.lstrip().startswith(opening):
                return True
        return False

    def docstring(r, k, c):
        program = c["parts"][1]
        lines = lines_of(program)
        start = next((i for i, line in enumerate(lines) if line.startswith("def ")), None)
        if start is None:
            return False
        rest = next((i for i in range(start + 1, len(lines)) if lines[i].strip()), None)
        if rest is None:
            return False
        body = "\n".join(lines[rest:]).lstrip()
        quote = body[:3]
        if quote not in ('"""', "\'\'\'"):
            return False
        end = body.find(quote, 3)
        return end >= 0 and count_words(body[3:end]) >= 5

    def stdlib_only(r, k, c):
        program = c["parts"][1]
        if "__import__" in program or "importlib" in program:
            return False
        for line in lines_of(program):
            for piece in line.split(";"):
                piece = piece.strip()
                if re.match(r"import\s", piece):
                    names = [part.strip().split()[0] if part.strip() else "" for part in piece[6:].split(",")]
                else:
                    head = re.match(r"from\s+(\S+)\s+import(?!\w)", piece)
                    if head is None:
                        continue
                    names = [head.group(1)]
                for module in names:
                    if module.split(".")[0] not in stdlib_modules:
                        return False
        return True

    def max_lines(r, k, c):
        return sum(1 for line in lines_of(c["parts"][1]) if line.strip()) <= int(k["n"])

    def explanation_budget(r, k, c):
        return count_words(prose_of(c["parts"])) <= int(k["n"])

    def code_stem_quote(r, k, c):
        return own["own:stem_quote"][0](prose_of(c["parts"]), k, c)

    checks = {
        "own:single_code_block": (lambda r, k, c: c["parts"] is not None, {}),
        "own:code_position": (code_position, {"where": "str"}),
        "own:md_headings": (code_md_headings, {"names": "list"}),
        "own:approach_bullets": (approach_bullets, {"k": "int"}),
        "own:complexity_line": (complexity_line, {}),
        "own:named_function": (named_function, {"name": "str"}),
        "own:docstring": (docstring, {}),
        "own:stdlib_only": (stdlib_only, {}),
        "own:max_lines": (max_lines, {"n": "int"}),
        "own:explanation_budget": (explanation_budget, {"n": "int"}),
        "own:stem_quote": (code_stem_quote, {"n": "int"}),
    }

    def context(r, item):
        return {"parts": split_code(r), "stem": item.get("stem") or "", "ids": list(item.get("instruction_ids") or [])}

    def rule_results(completion_text, item):
        """rule id -> whether it held on the reply (IFEval ids one at a time, on the prose)."""
        text = visible(completion_text)
        rules = rules_of(item)
        if text is None:
            return {rule_id: False for rule_id, _ in rules}
        r = text.strip()
        ctx = context(r, item)
        out = {}
        for rule_id, entry in rules:
            if ctx["parts"] is None:
                out[rule_id] = False
            elif rule_id.startswith("own:"):
                out[rule_id] = bool(checks[rule_id][0](r, entry, ctx))
            else:
                out[rule_id] = ifeval_holds(prose_of(ctx["parts"]), [rule_id], [entry])
        return out

    def rules_hold(completion_text, item):
        text = visible(completion_text)
        if text is None:
            return False
        r = text.strip()
        ctx = context(r, item)
        if ctx["parts"] is None:
            return False
        rules = rules_of(item)
        other = [(rule_id, entry) for rule_id, entry in rules if not rule_id.startswith("own:")]
        if not all(checks[rule_id][0](r, entry, ctx) for rule_id, entry in rules if rule_id.startswith("own:")):
            return False
        return not other or ifeval_holds(prose_of(ctx["parts"]), [i for i, _ in other], [e for _, e in other])

    if _list_own:
        return {name: dict(spec[1]) for name, spec in checks.items()}
    if _parts:
        return {"split_code": split_code, "prose_of": prose_of, "checks": checks, "context": context,
                "rule_results": rule_results, "rules_hold": rules_hold, "visible": visible}  # fmt: skip

    extra_list = extra_data if extra_data is not None else kwargs.get("extra_data", [])
    if _validate:
        validate(extra_list)
        return [1.0] * len(extra_list or [])
    base = code_tests_reward(completions, extra_data=extra_data, _test_timeout_s=_test_timeout_s, **kwargs)
    return adjust(completions, extra_list, base)
'''


def _answer_rules_source() -> str:
    return textwrap.indent(ANSWER_RULES_REWARD_SOURCE, "    ")


def _source(head: str, grader, tail: str) -> str:
    return head + textwrap.indent(inspect.getsource(grader), "    ") + "\n" + _answer_rules_source() + _COMMON + tail


MATH_RULES_REWARD_SOURCE: str = _source(_MATH_HEAD, math_boxed_answer_reward, _MATH_TAIL)
CODE_RULES_REWARD_SOURCE: str = _source(_CODE_HEAD, code_tests_reward, _CODE_TAIL)


def _compile(source: str, name: str):
    namespace: dict = {}
    exec(compile(source, f"<{name}>", "exec"), namespace)  # noqa: S102 - the repo's own source
    return namespace[name]


math_rules_reward = _compile(MATH_RULES_REWARD_SOURCE, "math_rules_reward")
code_rules_reward = _compile(CODE_RULES_REWARD_SOURCE, "code_rules_reward")
MATH_RULES_VERSION: str = re.search(r'version = "([^"]+)"', _MATH_HEAD).group(1)
CODE_RULES_VERSION: str = re.search(r'version = "([^"]+)"', _CODE_HEAD).group(1)
MATH_OWN_RULES: dict[str, dict[str, str]] = math_rules_reward([], _list_own=True)
CODE_OWN_RULES: dict[str, dict[str, str]] = code_rules_reward([], _list_own=True)


def math_rules_reward_function(reward_weight: float = 1.0) -> RewardFunction:
    """The maths stage's reward as a task carries it: its source, hashed by the task model."""
    return RewardFunction(reward_func=MATH_RULES_REWARD_SOURCE, reward_weight=reward_weight, is_generic=False, is_manual=True)


def code_rules_reward_function(reward_weight: float = 1.0) -> RewardFunction:
    """The code stage's reward as a task carries it: its source, hashed by the task model."""
    return RewardFunction(reward_func=CODE_RULES_REWARD_SOURCE, reward_weight=reward_weight, is_generic=False, is_manual=True)


# Recognised by the name of the function their source defines, whatever the version of the body (the callers:
# code_tests.uses_code_tests_reward, grpo_absolute's gold self-test).
MATH_RULES_REWARD_DEF = re.compile(r"^def math_rules_reward\(", re.MULTILINE)
CODE_RULES_REWARD_DEF = re.compile(r"^def code_rules_reward\(", re.MULTILINE)


def uses_math_rules_reward(reward_functions: list[RewardFunction]) -> bool:
    return any(MATH_RULES_REWARD_DEF.search(function.reward_func) for function in reward_functions)


def validate_stage_rows(stage: str, extra_rows: list) -> None:
    """ValueError for a bad ruled row of the stage (an unknown own: id, bad own kwargs or answer_only), and for a bad
    IFEval part (if_checks.validate_if_rows). The rule hook calls it on every ruled row it writes."""
    from validator.tasks.rewards.if_checks import validate_if_rows

    reward = {"maths": math_rules_reward, "code": code_rules_reward}[stage]
    reward([""] * len(extra_rows), extra_data=list(extra_rows), _validate=True)
    ifeval = []
    for row in extra_rows:
        item = row if isinstance(row, dict) else json.loads(row)
        pairs = [(i, k) for i, k in zip(item.get("instruction_ids") or [], item.get("kwargs") or []) if not i.startswith("own:")]
        if pairs:
            ifeval.append({"instruction_ids": [i for i, _ in pairs], "kwargs": [k for _, k in pairs], "content": False})
    if ifeval:
        validate_if_rows(ifeval)
