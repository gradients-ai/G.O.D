"""Verifiable maths reward function for GRPO tasks built from maths datasets with gold answers.

A hardened grader of the last \\boxed{} answer: unfinished reasoning, oversized or nested boxes, shotgun answers and
inputs that make sympy do unbounded work score 0 before math-verify runs, and an "=" in a box is read side by side
rather than handed to math-verify (which compares only the right-hand side, so `6=5` would match a gold of 5).
`math_boxed_answer_reward` (math_answer.py) is a different function and is not changed by this one.

The function is shipped to miners and evaluators as source and run on its own, so it is self-contained: every import and
helper lives inside its body. A module-level import would also be picked up as the task's reward function, which is the
first callable its source defines (validator/tasks/rewards/functions.py). The one module-level value it reads,
VERIFIABLE_MATH_FORMAT_CREDIT, is written into the shipped source as a literal by verifiable_math_reward_function.

Time bounds. math-verify's own timeouts (2 s per parse and per comparison here) are SIGALRM alarms: they work only in a
process's main thread and cannot interrupt a single long C call (a huge integer power or factorial). So the guard
refuses those inputs before any parse, and the function starts no processes of its own: it also runs inside miners'
trainer processes (CUDA, NCCL and other threads), where forking a child per call is neither cheap nor safe. The hard kill
is the caller's: the GRPO evaluator grades in spawned worker processes, in their main thread, and kills them at
GRPO_EVAL_GRADING_TIMEOUT_SECONDS (validator/evaluation/grpo_rewards.py). Called from a non-main thread, math-verify's
alarms cannot be set, so it runs without them and the guard is the only bound.
"""

import inspect

from core.models.reward_models import RewardFunction


# Credit for a finished completion with exactly one box that parses but is wrong: 0.05 or 0.1, pending a team decision
# (one A/B training run should choose). The shipped source carries the value as a literal, so the function's hash changes
# with it.
VERIFIABLE_MATH_FORMAT_CREDIT = 0.05

_FORMAT_CREDIT_LINE = "format_credit = VERIFIABLE_MATH_FORMAT_CREDIT"


def verifiable_math_reward(completions, extra_data=None, **kwargs):
    """
    1.0 when a completion's final boxed answer equals the row's gold answer, a small format credit when it is finished
    with exactly one box that parses but is wrong, else 0.0.

    extra_data per row: {"answer": "<bare content of the gold box>"} or {"answer": [part, ...]} for a multi-part gold
    (a JSON string of either is read too).

    - A completion with "<think>" but no "</think>" after it is not graded. The answer is the text after the last
      "</think>" (the whole completion when there is none).
    - The answer is the last \\boxed{...} whose braces balance. Empty, over 300 characters or nested: 0. More than 64
      boxes: 0.
    - The same text as the gold after normalising: 1.
    - Refused before any parse: exponent towers, a big exponent on a bracket, factorials of 5+ digits, more than 12
      fractions, bracket depth over 8, \\sum \\prod \\int \\binom \\lim or matrices the gold does not have, and \\text{}
      holding digits or "or".
    - Multi-part gold (a list, a comma or "or" list, or a gold with two or more "="): the box's parts, or the distinct
      boxes when there are as many as gold parts, must match the gold parts as a set.
    - "=" in a box: `expr = value` counts as value when the left side has a letter; a numeric identity only when both
      sides equal the gold. A gold `name = value` (`f(7)=126`) is compared on both sides, or on the value alone.
    - Base subscripts (2516_8) must match; GSM8K "<<...>>" annotations are dropped.
    - Otherwise math-verify 0.9.0 decides. Any exception or timeout scores 0 and is never retried.
    """
    import json
    import re
    import threading

    from math_verify import parse
    from math_verify import verify

    version = "1/math-verify-0.9.0"  # noqa: F841  part of the source, so the function's hash changes with its behaviour
    format_credit = VERIFIABLE_MATH_FORMAT_CREDIT
    max_box_chars = 300
    max_boxes = 64  # more is a shotgun, and each unclosed box costs a scan to the end of the text
    # math-verify's timeouts are SIGALRM alarms, which only the main thread may set; elsewhere it runs without them.
    timeout = 2 if threading.current_thread() is threading.main_thread() else None

    opening = "\\boxed{"
    equals = re.compile(r"(?<![<>!=:\\])=(?!=)")
    annotation = re.compile(r"<<[^<>]*>>")
    tower = re.compile(
        r"\d\s*\^\s*\{?\s*\d+\s*\^"  # 9^{9^9}
        r"|\^\s*\{[^{}]*\^\s*\{[^{}]*\^"  # three levels of exponent
        r"|[)}\]]\s*\^\s*\{?\s*\d{3,}"  # (x+1)^{9999}
        r"|\^\s*\{?\s*\d{5,}"  # 2^{99999}
        r"|\d{5,}\s*!"  # 99999!
        r"|!\s*[)}\]]*\s*!"  # (10!)!
    )
    heavy_operators = ("\\sum", "\\prod", "\\int", "\\oint", "\\binom", "\\choose", "\\lim", "\\begin", "matrix")
    text_group = re.compile(r"\\(?:text|textbf|textrm|textit|mathrm|mbox|operatorname)\s*\{([^{}]*)\}")
    base_number = re.compile(r"(?<![A-Za-z0-9\\])([0-9A-Z]*[0-9][0-9A-Z]*)_\{?(\d+)\}?")
    thousands = re.compile(r"^\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
    name = re.compile(r"^\\?[A-Za-z]+(?:_\{?\w+\}?)?(?:\([^()=]*\))?$")
    plain_name = re.compile(r"^\\?[A-Za-z]+(?:_\{?\w+\}?)?$")
    unit_i = re.compile(r"\\(?:mathrm|text|textrm|operatorname)\s*\{\s*i\s*\}|\\imath")

    cache = {}

    def as_text(completion):
        # A completion is text, or chat messages whose last one holds the text.
        if isinstance(completion, list) and completion:
            completion = completion[-1]
        if isinstance(completion, dict):
            completion = completion.get("content", "")
        return str(completion)

    def balanced_content(text, start):
        depth = 1
        index = start
        while index < len(text):
            if text[index] == "\\" and index + 1 < len(text):
                index += 2
                continue
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    return text[start:index]
            index += 1
        return None

    def all_boxes(region):
        found = []
        start = region.find(opening)
        while start != -1:
            content = balanced_content(region, start + len(opening))
            if content is None:
                start = region.find(opening, start + 1)
                continue
            found.append(annotation.sub("", content).strip())
            start = region.find(opening, start + len(opening) + len(content) + 1)
        return found

    def norm(text):
        text = annotation.sub("", text)
        for old, new in (("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("\\left", ""), ("\\right", ""), ("$", "")):
            text = text.replace(old, new)
        for spacing in ("\\displaystyle", "\\!", "\\,", "\\;", "\\:", "\\ ", "~"):
            text = text.replace(spacing, "")
        text = re.sub(r"\s+", "", text)
        text = re.sub(r"_\{(\w+)\}", r"_\1", text)
        return text.rstrip(".")

    def has_letter(text):
        return re.search(r"[A-Za-z]", re.sub(r"\\[A-Za-z]+", "", text)) is not None

    def refused(box, gold, multi_part):
        """The cheap guard: True when the box is refused before any parse."""
        if not box or len(box) > max_box_chars or "\\boxed" in box:
            return True
        if tower.search(box):
            return True
        if box.count("\\frac") + box.count("\\dfrac") + box.count("\\tfrac") > 12 or box.count("^") > 20:
            return True
        if len(re.findall(r"[+\-]", box)) > 40:
            return True
        depth = deepest = 0
        for char in box:
            if char in "([{":
                depth += 1
                deepest = max(deepest, depth)
            elif char in ")]}":
                depth -= 1
        if deepest > 8:
            return True
        if any(operator in box and operator not in gold for operator in heavy_operators):
            return True
        gold_has_text = text_group.search(gold) is not None
        for content in text_group.findall(box):
            if re.search(r"\d", content) and not gold_has_text:
                return True
            if re.search(r"\bor\b", content) and not (gold_has_text or multi_part):
                return True
        return False

    def split_parts(text):
        """Top-level parts of a list answer: commas, "or", "and", \\quad and ";" separate; an outer \\{...\\} is a set."""
        text = text.strip()
        if thousands.match(text):
            return [text]
        text = re.sub(r"\\(?:text|textrm|mathrm|mbox)\s*\{\s*(?:or|and)\s*\}", ",", text)
        text = re.sub(r"\b(?:or|and)\b", ",", text)
        text = text.replace("\\qquad", ",").replace("\\quad", ",").replace(";", ",")
        stripped = text.strip()
        if stripped.startswith("\\{") and stripped.endswith("\\}"):
            text = stripped[2:-2]
        parts = []
        depth = 0
        current = ""
        index = 0
        while index < len(text):
            char = text[index]
            if char == "\\" and index + 1 < len(text):
                current += text[index : index + 2]
                index += 2
                continue
            if char in "([{":
                depth += 1
            elif char in ")]}":
                depth -= 1
            if char == "," and depth == 0:
                parts.append(current)
                current = ""
            else:
                current += char
            index += 1
        parts.append(current)
        return [part.strip() for part in parts if part.strip()]

    def parsed(text):
        key = ("parse", text)
        if key not in cache:
            cache[key] = parse(opening + text + "}", parsing_timeout=timeout)
        return cache[key]

    def math_equal(gold, box):
        key = ("verify", gold, box)
        if key not in cache:
            gold_parsed = parsed(gold)
            box_parsed = parsed(box)
            cache[key] = bool(gold_parsed) and bool(box_parsed) and bool(verify(gold_parsed, box_parsed, timeout_seconds=timeout))
        return cache[key]

    def rewrite(text):
        # The imaginary unit written as \mathrm{i} (math-verify drops it: 3+4\mathrm{i} would parse as 7).
        text = unit_i.sub("i", text)
        if thousands.match(text.strip()):
            text = text.replace(",", "")
        return text

    def unwrapped(text):
        return norm(text_group.sub(lambda match: match.group(1), text))

    def same(gold, box):
        """Two pieces with no "=" in them."""
        if not gold or not box:
            return False
        if norm(gold) == norm(box):
            return True
        gold_base, box_base = base_number.search(norm(gold)), base_number.search(norm(box))
        if gold_base or box_base:
            # 2516_8 against 2516_9: math-verify drops the subscript, so bases are compared as text.
            if gold_base and box_base:
                return False
            return base_number.sub(r"\1", norm(gold)) == base_number.sub(r"\1", norm(box))
        if math_equal(rewrite(gold), rewrite(box)):
            return True
        return unwrapped(gold) == unwrapped(box)

    def part_match(gold, box):
        """One gold part against one box part, reading "=" side by side."""
        if norm(gold) == norm(box):
            return True
        gold_sides = [side.strip() for side in equals.split(gold)]
        box_sides = [side.strip() for side in equals.split(box)]
        if len(gold_sides) > 2 or len(box_sides) > 2:
            return False  # a chained equation: the exact text only
        if len(gold_sides) == 2:
            gold_lhs, gold_rhs = gold_sides
            if len(box_sides) == 2:
                box_lhs, box_rhs = box_sides
                same_lhs = same(gold_lhs, box_lhs) or bool(plain_name.match(gold_lhs) and plain_name.match(box_lhs))
                return same_lhs and same(gold_rhs, box_rhs)
            # The bare value of a `name = value` gold; an equation gold (x^2+y^2=25) needs the equation.
            return bool(name.match(gold_lhs)) and same(gold_rhs, box)
        if len(box_sides) == 2:
            box_lhs, box_rhs = box_sides
            if has_letter(box_lhs):
                return same(gold, box_rhs)  # name = value, or expr = value: the right side is the answer
            return same(gold, box_lhs) and same(gold, box_rhs)  # a numeric identity: both sides are the gold
        return same(gold, box)

    def match_as_set(gold_parts, box_parts):
        if len(gold_parts) != len(box_parts):
            return False
        left = list(box_parts)
        for gold in gold_parts:
            hit = next((index for index, box in enumerate(left) if part_match(gold, box)), None)
            if hit is None:
                return False
            left.pop(hit)
        return True

    def grade(text, answer):
        if isinstance(answer, (list, tuple)):
            gold_parts = [annotation.sub("", str(part)).strip() for part in answer]
            gold_parts = [part for part in gold_parts if part]
            gold = ", ".join(gold_parts)
        else:
            gold = annotation.sub("", str(answer)).strip()
            gold_parts = split_parts(gold)
        if not gold or not gold_parts:
            return 0.0
        multi_part = len(gold_parts) >= 2 or len(equals.findall(gold)) >= 2

        if "<think>" in text and "</think>" not in text:
            return 0.0
        region = text.rpartition("</think>")[2]
        if "<think>" in region or region.count(opening) > max_boxes:
            return 0.0
        boxes = all_boxes(region)
        if not boxes:
            return 0.0
        box = boxes[-1]
        if not box or len(box) > max_box_chars or "\\boxed" in box:
            return 0.0
        if norm(box) == norm(gold):
            return 1.0
        if refused(box, gold, multi_part):
            return 0.0

        if multi_part:
            if match_as_set(gold_parts, split_parts(box)):
                return 1.0
            seen = set()
            distinct = []
            for each in boxes:
                if norm(each) not in seen:
                    seen.add(norm(each))
                    distinct.append(each)
            if (
                len(boxes) > 1
                and len(distinct) == len(gold_parts)
                and not any(refused(each, gold, multi_part) for each in distinct)
                and match_as_set(gold_parts, distinct)
            ):
                return 1.0
        elif part_match(gold, box):
            return 1.0
        return format_credit if len(boxes) == 1 and parsed(rewrite(box)) else 0.0

    extra_data_list = extra_data if extra_data is not None else kwargs.get("extra_data", [])

    if not extra_data_list:
        return [0.0] * len(completions)

    if isinstance(extra_data_list, (dict, str)):
        extra_data_list = [extra_data_list] * len(completions)
    elif len(extra_data_list) == 1 and len(completions) > 1:
        extra_data_list = list(extra_data_list) * len(completions)

    scores = []

    for completion, extra_data_item in zip(completions, extra_data_list):
        if isinstance(extra_data_item, str):
            try:
                extra_data_item = json.loads(extra_data_item)
            except json.JSONDecodeError:
                scores.append(0.0)
                continue

        if not isinstance(extra_data_item, dict) or extra_data_item.get("answer") is None:
            scores.append(0.0)
            continue

        try:
            scores.append(float(grade(as_text(completion), extra_data_item["answer"])))
        except Exception:
            scores.append(0.0)

    scores.extend([0.0] * (len(completions) - len(scores)))
    return scores


def verifiable_math_reward_source() -> str:
    """The function's source as shipped: VERIFIABLE_MATH_FORMAT_CREDIT written in as a literal."""
    source = inspect.getsource(verifiable_math_reward)
    assert source.count(_FORMAT_CREDIT_LINE) == 1, "the format credit line of verifiable_math_reward changed"
    return source.replace(_FORMAT_CREDIT_LINE, f"format_credit = {VERIFIABLE_MATH_FORMAT_CREDIT!r}")


def verifiable_math_reward_function(reward_weight: float = 1.0) -> RewardFunction:
    """The verifiable maths reward function as a task carries it: its source, hashed by the task model."""
    return RewardFunction(
        reward_func=verifiable_math_reward_source(), reward_weight=reward_weight, is_generic=False, is_manual=True
    )
