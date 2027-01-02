"""The reward of round 1 of the Cascade tournament: IF questions, checkable IF questions and the MCQ term's items
(validator/side_tournament/stages.py, gates.py).

One self-contained function, answer_rules_reward, whose source holds, indented in its body, the unchanged sources of
mmlu_pro_reward (ops/tools/benchmarks/mmlu_pro.py) and if_constraints_reward (if_checks.py), its own rule checks (the
own_checks table: the rules of the namespace own:, ops/tools/side_tournament/answer_item_rules.py) and its dispatch, so
the IFEval checks stay in one place (if_constraints_reward is also the IFEval crown benchmark's reward and is not edited)
and the function's hash changes when any part changes. Per row (its extra data):

    rules, no answer        if_constraints_reward alone: today's IF grade, content check included
    answer, no rules        letter: mmlu_pro_reward alone (today's MMLU-Pro grade); number: the number check
    answer and rules        1 when the answer is right and every rule holds, answer_only (the row's partial credit, in
                            [0, 1), else 0) when only the answer is right, 0 otherwise

Rules on an answer row: the own: ids are checked by own_checks (check(text, kwargs, ctx); ctx holds picked, the answer
the reply gave, span, where its answer sentence sits, kind, stem, options, n_options and the row's ids); every other id by
if_constraints_reward with the row's content settings. A row with only own: ids never calls the IFEval checks. An
unknown own: id scores the row 0 (validate_answer_rows refuses it at build time). Every check reads picked, never the
gold.

The answer: a letter as mmlu_pro_reward reads it; a number from the last "Final answer" (any case, optional "is", ":" or
"=") or "Answer:" (a colon needed), up to two "*" around the colon and the number, then an optional "$", "\\(" or
"\\boxed{", then an integer, decimal, a/b or \\frac{a}{b} (thousands commas, "$" and a trailing "%" ignored), right
when equal as a fraction or equal after rounding to the gold's decimal places. Under own:json_schema (or the IFEval
detectable_format:json_format) the answer is the object's single key `answer` (any case) and nothing else: a letter, "(C)"
or "The answer is (C)"; a JSON number or a number string. A row with an answer and rules whose completion opens <think>
and never closes it scores 0.

Stdlib only and never raises (a malformed row scores 0), like its two parts.
"""

import inspect
import json
import re
import textwrap

from core.models.reward_models import RewardFunction
from ops.tools.benchmarks.mmlu_pro import mmlu_pro_reward
from validator.tasks.rewards.if_checks import if_constraints_reward
from validator.tasks.rewards.if_checks import validate_if_rows


_HEAD = '''def answer_rules_reward(completions, extra_data=None, _validate=False, _list_own=False, _parts=False, **kwargs):
    """
    Round 1's reward: IF rows (rules only) as if_constraints_reward, letter rows without rules as mmlu_pro_reward, and
    rows with an answer and rules 1 (answer right, every rule held), the row's answer_only (answer right only) or 0.
    See validator/tasks/rewards/answer_rules.py. _validate=True raises ValueError on the first bad answer row (the
    builders use it); _list_own=True returns {own rule id: {kwarg: kind}}; _parts=True returns the answer readers and the
    own checks by name (tests). Graders pass none of them.
    """
    import ast
    import json
    import math
    import re
    from fractions import Fraction

    version = "3/answer-rules"  # noqa: F841  part of the source, so the function's hash changes with its behaviour

'''

_TAIL = r'''
    # Every pattern on a reply is linear: no two unbounded whitespace runs meet (an optional token between two \s* is
    # written (?:token\s*)?), so a long run of spaces or newlines cannot make the engine try every split of it.
    number_text = r"(?:[-+\u2212]\s*)?(?:\\frac\s*\{\s*\d+\s*\}\s*\{\s*\d+\s*\}|\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+)?|\.\d+)"
    number_rule = re.compile(
        r"(?:(?i:final\s+answer)\*{0,2}\s*(?:(?i:is)\s*)?(?:\*{1,2}\s*)?(?:[:=]\s*)?|(?<![A-Za-z])(?i:answer)\*{0,2}\s*:\s*)"
        r"(?:\*{1,2}\s*)?(?:(?:\\\(|\$)\s*)?(?:\\boxed\{\s*)?(?:\$\s*)?(" + number_text + r")"
    )
    # after the number read: it was the front of a longer number (an exponent, a power, a product, a mixed fraction), on
    # the same line (spaces and tabs only: a fraction opening the next line is not part of the answer)
    number_goes_on = re.compile(
        r"[eE][-+]?\d|[ \t]{0,3}(?:\^|\\times|\\cdot|\u00d7|[xX][ \t]{0,3}\d)|[ \t]{1,3}\d+[ \t]{0,3}/[ \t]{0,3}\d"
    )
    letter_value = re.compile(r"\s*(?:(?i:the\s+answer\s+is)\s*(?::\s*)?)?(?:\(\s*)?([A-J])(?:\s*(?:\)\.?|\.))?\s*")
    # mmlu_pro_reward's three letter rules, in its order, written to be linear with the same matches (letter and span);
    # used for where the answer sentence sits. The grade is mmlu_pro_reward's own, on the reply with each whitespace run
    # shortened to one space (one-spaced), which gives its rules the same letter: every space they read is a \s run.
    letter_end = r"(?:\s*\)(?![A-Za-z])|\s*(?![A-Za-z\s])|\s*(?=\s)|(?![A-Za-z]))"
    letter_rules = (
        re.compile(r"(?i:answer\s+is)\s*(?::\s*)?(?:\(\s*)?([A-J])" + letter_end),
        re.compile(r"\\boxed\{\s*(?:\\text\{\s*)?\(?([A-J])\)?\s*\}"),
        re.compile(r"(?i:answer)\s*:\s*(?:\(\s*)?([A-J])" + letter_end),
    )
    json_ids = ("detectable_format:json_format", "own:json_schema")
    hedges = ("maybe", "perhaps", "possibly", "probably", "might", "i think", "i believe", "i guess", "not sure", "it seems")

    def as_text(completion):
        if isinstance(completion, list) and completion:
            completion = completion[-1]
        if isinstance(completion, dict):
            completion = completion.get("content", "")
        return str(completion)

    def one_spaced(completion):
        return re.sub(r"\s+", " ", as_text(completion))

    def visible(text):
        _, close, after = text.rpartition("</think>")
        if close:
            return after
        return None if "<think>" in text else text

    def to_fraction(value):
        value = str(value).replace("\u2212", "-").replace(" ", "").replace(",", "").replace("$", "").rstrip("%")
        found = re.fullmatch(r"([-+]?)\\frac\{(\d+)\}\{(\d+)\}", value)
        if found:
            sign = -1 if found.group(1) == "-" else 1
            return sign * Fraction(int(found.group(2)), int(found.group(3))), 0
        if "/" in value:
            top, _, bottom = value.partition("/")
            return Fraction(top) / Fraction(bottom), 0
        return Fraction(value), len(value.partition(".")[2])

    def half_up(value, places):
        """value rounded to places decimals, a tie away from zero (0.125 -> 0.13, -0.125 -> -0.13)."""
        scale = 10**places
        units = math.floor(abs(value) * scale + Fraction(1, 2))
        return Fraction(units if value >= 0 else -units, scale)

    def number_right(value, gold):
        try:
            got, _ = to_fraction(value)
            want, places = to_fraction(gold)
        except (ValueError, ZeroDivisionError, TypeError):
            return False
        return got == want or (places > 0 and half_up(got, places) == want)

    def json_object(text):
        value = text.strip()
        value = re.sub(r"^```(?:json|JSON)?\s*", "", value)
        if value.endswith("```"):
            value = value[:-3].rstrip()
        try:
            value = json.loads(value)
        except ValueError:
            return None
        return value if isinstance(value, dict) else None

    def json_answer(text):
        value = json_object(text)
        if value is None:
            return None
        found = [v for k, v in value.items() if str(k).strip().lower() == "answer"]
        return found[0] if len(found) == 1 else None

    def n_options_of(item):
        try:
            return int(item.get("n_options") or 10)
        except (TypeError, ValueError):
            return 10

    def json_letter(value, n_options):
        found = letter_value.fullmatch(value) if isinstance(value, str) else None
        if found is None or "ABCDEFGHIJ".index(found.group(1)) >= n_options:
            return None
        return found.group(1)

    def json_number(value):
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            return None
        value = str(value).strip()
        return value if re.fullmatch(number_text + r"\s*%?", value) else None

    def pick(text, item, kind, ids):
        """(picked, span): the answer the reply gives and where its answer sentence sits (None for a JSON answer)."""
        if any(i in ids for i in json_ids):
            value = json_answer(text)
            if kind == "number":
                return json_number(value), None
            return json_letter(value, n_options_of(item)), None
        if kind == "number":
            found = list(number_rule.finditer(text))
            if not found or number_goes_on.match(text, found[-1].end()):
                return None, None  # no answer, or the front of a longer number (1.5e3, 1.5 \\times 10^3, 3 1/2)
            return found[-1].group(1), found[-1].span()
        for rule in letter_rules:
            found = list(rule.finditer(text))
            if found:
                return found[-1].group(1), found[-1].span()
        return None, None

    def answer_right(completion, item, kind, ids, picked):
        gold = item.get("answer")
        if kind == "number":
            return picked is not None and number_right(picked, gold)
        if any(i in ids for i in json_ids):
            return picked is not None and isinstance(gold, str) and picked == gold.strip().upper()
        return mmlu_pro_reward([one_spaced(completion)], extra_data=[item])[0] == 1.0

    # ---- own rules: check(text, kwargs, ctx) -> bool; text is the stripped visible answer

    def norm(text):
        return re.sub(r"\s+", " ", str(text).casefold().replace("*", "")).strip(" .,;:!?\"'()[]")

    def count_words(text):
        return len(re.findall(r"\w+", text))

    def lines_of(text):
        return text.split("\n")

    def line_at(text, position):
        return text.count("\n", 0, position)

    def nonempty(text):
        return [(i, line) for i, line in enumerate(lines_of(text)) if line.strip()]

    def numbers_in(text):
        out = set()
        for token in re.findall(r"-?\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3})", "", text)):
            try:
                out.add(Fraction(token))
            except ValueError:
                pass
        return out

    def cell_number(cell):
        value = re.sub(r"[*$%\s]", "", str(cell)).replace(",", "")
        try:
            return to_fraction(value)[0] if re.fullmatch(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:/\d+)?", value) else None
        except (ValueError, ZeroDivisionError):
            return None

    def tables(text):
        """Every run of table lines (starting with |) as rows of cells, separator rows left out."""
        out, run = [], []
        for line in lines_of(text) + [""]:
            if line.strip().startswith("|"):
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    run.append(cells)
            elif run:
                out.append(run)
                run = []
        return out

    def table_with(text, header):
        for rows in tables(text):
            if [norm(c) for c in rows[0]] == header:
                return rows[1:]
        return None

    def sentence_span(text, span):
        """The answer sentence around span: from the previous sentence end or line start to the next one."""
        start, end = span
        before = max(text.rfind("\n", 0, start), *(text.rfind(p, 0, start) for p in (". ", "! ", "? ")))
        found = re.compile(r"[.!?](?=\s|$)|\n").search(text, end)
        return before + 1, (found.end() if found else len(text))

    def int_words(n):
        ones = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
                "sixteen seventeen eighteen nineteen").split()  # fmt: skip
        tens = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()

        def below_thousand(m):
            parts = []
            if m >= 100:
                parts += [ones[m // 100], "hundred"]
                m %= 100
            if m >= 20:
                parts.append(tens[m // 10])
                m %= 10
            if m:
                parts.append(ones[m])
            return parts

        if n == 0:
            return "zero"
        parts = []
        for value, name in ((10**6, "million"), (1000, "thousand"), (1, "")):
            chunk = n // value % 1000
            if chunk:
                parts += below_thousand(chunk) + ([name] if name else [])
        return " ".join(parts)

    def words_form(text):
        text = re.sub(r"[-\u2010\u2011\u2012\u2013]", " ", str(text).casefold()).replace(",", " ")
        return " " + " ".join(w for w in re.findall(r"[a-z]+", text) if w != "and") + " "

    def safe_value(node, counts):
        if isinstance(node, ast.Expression):
            return safe_value(node.body, counts)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            counts["numbers"] += 1
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = safe_value(node.operand, counts)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            counts["operators"] += 1
            left, right = safe_value(node.left, counts), safe_value(node.right, counts)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            return left / right
        raise ValueError("not an arithmetic expression")

    def own_json_schema(r, k, c):
        value = json_object(r)
        if value is None or set(value) != {"answer", "confidence", "reasoning"}:
            return False
        if c["kind"] == "number":
            answer_ok = json_number(value["answer"]) is not None
        else:
            answer_ok = json_letter(value["answer"], c["n_options"]) is not None
        confidence = value["confidence"]
        confidence_ok = isinstance(confidence, int) and not isinstance(confidence, bool) and 0 <= confidence <= 100
        reasoning = value["reasoning"]
        return answer_ok and confidence_ok and isinstance(reasoning, str) and 5 <= count_words(reasoning) <= 80

    def own_option_table(r, k, c):
        rows = table_with(r, ["option", "verdict", "reason"])
        letters = "ABCDEFGHIJ"[: c["n_options"]]
        if rows is None or len(rows) != len(letters) or c["picked"] is None:
            return False
        correct = []
        for index, row in enumerate(rows):
            if len(row) != 3 or norm(row[0]).upper() != letters[index] or count_words(row[2]) < 3:
                return False
            verdict = norm(row[1])
            if verdict not in ("correct", "incorrect"):
                return False
            if verdict == "correct":
                correct.append(letters[index])
        return correct == [c["picked"]]

    def own_bullet_summary(r, k, c):
        bullets = [i for i, line in enumerate(lines_of(r)) if re.match(r"^\s*[-*] ", line)]
        if len(bullets) != int(k["k"]) or c["span"] is None:
            return False
        lines = lines_of(r)
        if not all(3 <= count_words(re.sub(r"^\s*[-*] ", "", lines[i])) <= 25 for i in bullets):
            return False
        at = line_at(r, c["span"][0])
        return at > bullets[-1] and not re.match(r"^\s*[-*] ", lines[at])

    def heading(line):
        """The name of a "## name" / "### name" line (what ^#{2,3}\\s+(.+?)\\s*$ reads, by hand), else None."""
        hashes = len(line) - len(line.lstrip("#"))
        rest = line[hashes:]
        if hashes not in (2, 3) or not re.match(r"\s", rest):
            return None
        name = rest.strip()
        if name:
            return name
        return rest[-1] if len(rest) >= 2 else None

    def own_md_headings(r, k, c):
        lines = lines_of(r)
        heads = [(i, name) for i, line in enumerate(lines) if (name := heading(line)) is not None]
        names = [norm(n) for n in k["names"]]
        if [norm(h) for _, h in heads] != names or len(names) != 2 or c["span"] is None:
            return False
        bounds = [heads[0][0], heads[1][0], len(lines)]
        if not all(count_words("\n".join(lines[bounds[j] + 1 : bounds[j + 1]])) for j in range(2)):
            return False
        return bounds[0] < line_at(r, c["span"][0]) < bounds[1]

    def own_final_line(r, k, c):
        lines = nonempty(r)
        if not lines or c["picked"] is None:
            return False
        line = lines[-1][1].replace("*", "").strip()
        head = re.match(r"(?i)answer:", line)
        value = line[head.end() :].strip() if head else ""
        if not value:
            return False
        if c["kind"] == "number":
            return re.fullmatch(number_text + r"\s*%?", value) is not None and number_right(value, c["picked"])
        letter = re.fullmatch(r"\(?([A-J])\)?\.?", value)
        return letter is not None and letter.group(1) == c["picked"]

    def own_option_text(r, k, c):
        options, picked = c["options"], c["picked"]
        if not options or picked is None or "ABCDEFGHIJ".index(picked) >= len(options):
            return False
        text = norm(r)
        chosen = "ABCDEFGHIJ".index(picked)

        def quoted(option):  # as whole words
            return re.search(r"(?<!\w)" + re.escape(norm(option)) + r"(?!\w)", text) is not None

        return quoted(options[chosen]) and not any(quoted(o) for i, o in enumerate(options) if i != chosen)

    def own_precision(r, k, c):
        value = str(c["picked"] or "").replace(",", "").replace("$", "").replace(" ", "").rstrip("%")
        if not value or "/" in value or "frac" in value:
            return False
        places = int(k["places"])
        if places == 0:
            return "." not in value
        return re.fullmatch(r"[-+\u2212]?\d*\.\d{" + str(places) + "}", value) is not None

    def own_check_line(r, k, c):
        if c["picked"] is None:
            return False
        for line in lines_of(r):
            line = line.strip().strip("*").strip()
            if not line.casefold().startswith("check:"):
                continue
            body = line[6:].strip().strip("*").strip().rstrip(".")
            found = re.fullmatch(r"([0-9+\-*/(). ]{3,200})=\s*(-?\d[\d,]*(?:\.\d+)?)", body)
            if found is None or "**" in found.group(1) or "//" in found.group(1):
                continue
            counts = {"numbers": 0, "operators": 0}
            try:
                value = safe_value(ast.parse(found.group(1).strip(), mode="eval"), counts)
            except (SyntaxError, ValueError, ZeroDivisionError, RecursionError, TypeError):
                continue
            if counts["numbers"] < 2 or counts["operators"] < 1:
                continue
            stated = found.group(2).replace(",", "")
            places = len(stated.partition(".")[2])
            holds = value == Fraction(stated) or (places > 0 and half_up(value, places) == Fraction(stated))
            if holds and number_right(stated, c["picked"]):
                return True
        return False

    def own_numbered_steps(r, k, c):
        lines = lines_of(r)
        steps = [(i, m) for i, line in enumerate(lines) if (m := re.match(r"^\s*(\d+)[.)]\s+\S", line))]
        n = int(k["n"])
        if [int(m.group(1)) for _, m in steps] != list(range(1, n + 1)) or c["span"] is None:
            return False
        if not all(count_words(lines[i][m.end() - 1 :]) >= 3 for i, m in steps):
            return False
        return line_at(r, c["span"][0]) > steps[-1][0]

    def own_working_table(r, k, c):
        rows = table_with(r, ["step", "calculation", "result"])
        if rows is None or not 2 <= len(rows) <= 6 or c["picked"] is None:
            return False
        values = [cell_number(row[2]) if len(row) == 3 else None for row in rows]
        if any(v is None for v in values):
            return False
        try:
            return values[-1] == to_fraction(c["picked"])[0]
        except (ValueError, ZeroDivisionError):
            return False

    def own_given_numbers(r, k, c):
        stem = numbers_in(c["stem"] or "")
        for line in lines_of(r):
            line = line.strip().strip("*").strip()
            if line.casefold().startswith("given:"):
                found = numbers_in(line[6:])
                if len(found) >= int(k["k"]) and found <= stem:
                    return True
        return False

    def own_bold_answer(r, k, c):
        spans = list(re.finditer(r"\*\*[^*\n]+\*\*", r))
        if len(spans) != 1 or c["span"] is None:
            return False
        return spans[0].start() <= c["span"][0] and c["span"][1] <= spans[0].end()

    def own_answer_first(r, k, c):
        lines = nonempty(r)
        return c["span"] is not None and len(lines) >= 2 and line_at(r, c["span"][0]) == lines[0][0]

    def own_as_fraction(r, k, c):
        if c["picked"] is None:
            return False
        try:
            want = to_fraction(c["picked"])[0]
        except (ValueError, ZeroDivisionError):
            return False
        text = r
        if c["span"] is not None:
            start, end = c["span"]
            text = r[:start] + " " * (end - start) + r[end:]
        pairs = [(m.group(1), m.group(2), m.group(3)) for m in re.finditer(r"(-?)(?<!\d)(\d+)\s*/\s*(\d+)", text)]
        pairs += [(m.group(1), m.group(2), m.group(3)) for m in re.finditer(r"(-?)\\frac\{(\d+)\}\{(\d+)\}", text)]
        for sign, top, bottom in pairs:
            a, b = int(top), int(bottom)
            if b > 0 and math.gcd(a, b) == 1 and (-1 if sign else 1) * Fraction(a, b) == want:
                return True
        return False

    def own_answer_in_words(r, k, c):
        try:
            value = to_fraction(c["picked"])[0] if c["picked"] is not None else None
        except (ValueError, ZeroDivisionError):
            return False
        if value is None or value.denominator != 1 or not 0 <= value < 10**9:
            return False
        return words_form(int_words(int(value))) in words_form(r)

    def quotes(text):
        """What "([^"\\n]+)"|\u201c([^\u201d\\n]+)\u201d finds, in its order, by one scan per line."""
        out = []
        for line in lines_of(text):
            i, open_straight, open_curly = 0, True, True  # False once no closing mark is left on the line
            while i < len(line):
                mark = line[i]
                close = '"' if mark == '"' else "\u201d" if mark == "\u201c" else None
                if close is None or not (open_straight if mark == '"' else open_curly):
                    i += 1
                    continue
                j = line.find(close, i + 1)
                if j < 0:
                    if mark == '"':
                        open_straight = False
                    else:
                        open_curly = False
                    i += 1
                elif j == i + 1:
                    i += 1
                else:
                    out.append(line[i + 1 : j])
                    i = j + 1
        return out

    def own_stem_quote(r, k, c):
        stem = " " + " ".join(re.findall(r"\w+", str(c["stem"] or "").casefold())) + " "
        for found in quotes(r):
            quoted = re.findall(r"\w+", found.casefold())
            if len(quoted) >= int(k["n"]) and " " + " ".join(quoted) + " " in stem:
                return True
        return False

    def own_sentence_budget(r, k, c):
        if c["span"] is None:
            return False
        start, end = sentence_span(r, c["span"])
        rest = r[:start] + " " + r[end:]
        rest = re.sub(r"(?i)\b(e\.g|i\.e)\.", "eg", rest)
        rest = re.sub(r"(?<=\d)\.(?=\d)", "", rest)
        found = [p for p in re.split(r"[.!?](?=\s|$)", rest) if re.search(r"\w", p)]
        return 1 <= len(found) <= int(k["n"])

    def own_confidence_line(r, k, c):
        lines = nonempty(r)
        start = 0
        for index, line in enumerate(lines_of(r)):
            at, start = start, start + len(line) + 1
            found = re.fullmatch(r"(?i)\**confidence:\s*(\d{1,3})\s*(?:%\s*)?\**", line.strip())
            if found is None or not 0 <= int(found.group(1)) <= 100:
                continue
            if "own:final_line" in c["ids"]:
                if lines and index < lines[-1][0]:
                    return True
            elif c["span"] is not None and at >= c["span"][1]:
                return True
        return False

    def own_no_hedging(r, k, c):
        text = r.casefold()
        return not any(re.search(r"(?<!\w)" + re.escape(h) + r"(?!\w)", text) for h in hedges)

    def own_plain_text(r, k, c):
        if any(mark in r for mark in ("**", "__", "`", "|")):
            return False
        return not any(re.match(r"\s*(?:#|- |\* |\d+\. )", line) for line in lines_of(r))

    own_checks = {
        "own:json_schema": (own_json_schema, {}),
        "own:option_table": (own_option_table, {}),
        "own:bullet_summary": (own_bullet_summary, {"k": "int"}),
        "own:md_headings": (own_md_headings, {"names": "list"}),
        "own:final_line": (own_final_line, {}),
        "own:option_text": (own_option_text, {}),
        "own:precision": (own_precision, {"places": "int"}),
        "own:check_line": (own_check_line, {}),
        "own:numbered_steps": (own_numbered_steps, {"n": "int"}),
        "own:working_table": (own_working_table, {}),
        "own:given_numbers": (own_given_numbers, {"k": "int"}),
        "own:bold_answer": (own_bold_answer, {}),
        "own:answer_first": (own_answer_first, {}),
        "own:as_fraction": (own_as_fraction, {}),
        "own:answer_in_words": (own_answer_in_words, {}),
        "own:stem_quote": (own_stem_quote, {"n": "int"}),
        "own:sentence_budget": (own_sentence_budget, {"n": "int"}),
        "own:confidence_line": (own_confidence_line, {}),
        "own:no_hedging": (own_no_hedging, {}),
        "own:plain_text": (own_plain_text, {}),
    }

    if _list_own:
        return {name: dict(spec[1]) for name, spec in own_checks.items()}
    if _parts:
        return {"number_rule": number_rule, "letter_value": letter_value, "letter_rules": letter_rules, "pick": pick,
                "json_object": json_object, "heading": heading, "quotes": quotes, "own_checks": own_checks}  # fmt: skip

    def split_rules(item):
        """(own [(id, kwargs)], the row for if_constraints_reward or None); ValueError on a bad own rule."""
        ids = item.get("instruction_ids") or []
        raw = item.get("kwargs")
        raw = [None] * len(ids) if raw is None else raw
        if not isinstance(ids, list) or not isinstance(raw, list) or len(raw) != len(ids):
            raise ValueError("kwargs must be a list with one entry per instruction id")
        own, other_ids, other_kwargs = [], [], []
        for rule_id, entry in zip(ids, raw):
            if not isinstance(rule_id, str) or not rule_id.startswith("own:"):
                other_ids.append(rule_id)
                other_kwargs.append(entry)
                continue
            if rule_id not in own_checks:
                raise ValueError(f"unknown own rule {rule_id!r}")
            entry = {} if entry is None else entry
            if not isinstance(entry, dict):
                raise ValueError(f"{rule_id}: kwargs must be an object")
            for name, kind in own_checks[rule_id][1].items():
                value = entry.get(name)
                ok = (kind == "int" and isinstance(value, int) and not isinstance(value, bool) and value >= 0) or (
                    kind == "list" and isinstance(value, list) and bool(value) and all(isinstance(v, str) for v in value)
                )
                if not ok:
                    raise ValueError(f"{rule_id}: kwarg {name!r} must be a {kind}, got {value!r}")
            own.append((rule_id, entry))
        other = None
        if other_ids:
            other = {"instruction_ids": other_ids, "kwargs": other_kwargs, "content": item.get("content", {})}
        return own, other

    extra_list = extra_data if extra_data is not None else kwargs.get("extra_data", [])
    if isinstance(extra_list, (dict, str)):
        extra_list = [extra_list] * max(1, len(completions))
    elif extra_list and len(extra_list) == 1 and len(completions) > 1:
        extra_list = list(extra_list) * len(completions)
    extra_list = list(extra_list or [])

    if _validate:
        for index, item in enumerate(extra_list):
            try:
                item = json.loads(item) if isinstance(item, str) else item
                if not isinstance(item, dict):
                    raise ValueError("extra data is not an object")
                if item.get("answer") in (None, "") or not item.get("instruction_ids"):
                    continue
                if item.get("answer_kind", "letter") not in ("letter", "number"):
                    raise ValueError(f"unknown answer kind {item.get('answer_kind')!r}")
                partial = item.get("answer_only")
                if not (isinstance(partial, (int, float)) and not isinstance(partial, bool) and 0.0 <= partial < 1.0):
                    raise ValueError(f"answer_only must be a number in [0, 1), got {partial!r}")
                own, other = split_rules(item)
                if other is not None:
                    if_constraints_reward([""], extra_data=[other], _validate=True)
            except (ValueError, TypeError) as error:
                raise ValueError(f"row {index}: {error}") from None
        return [1.0] * len(extra_list)

    scores = []
    for completion, item in zip(completions, extra_list):
        try:
            if isinstance(item, str):
                item = json.loads(item)
            if not isinstance(item, dict):
                scores.append(0.0)
                continue
            ids = item.get("instruction_ids") or []
            has_answer = item.get("answer") not in (None, "")
            kind = item.get("answer_kind") or "letter"
            if not has_answer:
                scores.append(float(if_constraints_reward([completion], extra_data=[item])[0]))
                continue
            if not ids and kind == "letter":
                scores.append(float(mmlu_pro_reward([one_spaced(completion)], extra_data=[item])[0]))
                continue
            text = visible(as_text(completion))
            if kind not in ("letter", "number") or text is None:
                scores.append(0.0)
                continue
            text = text.strip()
            picked, span = pick(text, item, kind, ids)
            if not answer_right(completion, item, kind, ids, picked):
                scores.append(0.0)
                continue
            if not ids:
                scores.append(1.0)
                continue
            own, other = split_rules(item)
            ctx = {
                "picked": picked,
                "span": span,
                "kind": kind,
                "ids": list(ids),
                "stem": item.get("stem") or "",
                "options": [str(o) for o in (item.get("options") or [])],
                "n_options": n_options_of(item),
            }
            held = all(own_checks[rule_id][0](text, entry, ctx) for rule_id, entry in own)
            if held and other is not None:
                held = if_constraints_reward([completion], extra_data=[other])[0] == 1.0
            if held:
                scores.append(1.0)
                continue
            partial = item.get("answer_only")
            ok = isinstance(partial, (int, float)) and not isinstance(partial, bool) and 0.0 <= partial < 1.0
            scores.append(float(partial) if ok else 0.0)
        except Exception:
            scores.append(0.0)

    scores.extend([0.0] * (len(completions) - len(scores)))
    return scores
'''


def _source() -> str:
    parts = (inspect.getsource(mmlu_pro_reward), inspect.getsource(if_constraints_reward))
    return _HEAD + "\n".join(textwrap.indent(part, "    ") for part in parts) + _TAIL


ANSWER_RULES_REWARD_SOURCE: str = _source()
_namespace: dict = {}
exec(compile(ANSWER_RULES_REWARD_SOURCE, "<answer_rules_reward>", "exec"), _namespace)  # noqa: S102 - the repo's own source
answer_rules_reward = _namespace["answer_rules_reward"]
REWARD_VERSION: str = re.search(r'version = "([^"]+)"', _HEAD).group(1)
OWN_RULES: dict[str, dict[str, str]] = answer_rules_reward([], _list_own=True)  # own rule id -> {kwarg: kind}


class UnknownOwnRuleError(ValueError):
    pass


def validate_answer_rows(extra_rows: list[dict | str]) -> None:
    """Raise for a bad answer row (answer and rules): UnknownOwnRuleError for an unknown own: id, ValueError for bad
    own kwargs, a bad answer kind or answer_only, or a bad IFEval part (validate_if_rows' errors). Rows without an answer
    go through validate_if_rows as IF rows. The builders call it on every row they write."""
    plain = []
    for row in extra_rows:
        item = row
        if isinstance(item, str):
            item = json.loads(item)
        if not isinstance(item, dict) or item.get("answer") in (None, ""):
            plain.append(row)
    if plain:
        validate_if_rows(plain)
    try:
        answer_rules_reward([""] * len(extra_rows), extra_data=list(extra_rows), _validate=True)
    except ValueError as error:
        if "unknown own rule" in str(error):
            raise UnknownOwnRuleError(str(error)) from None
        raise


def answer_rules_reward_function(reward_weight: float = 1.0) -> RewardFunction:
    """The answer-rules reward as a task carries it: its source, hashed by the task model."""
    return RewardFunction(reward_func=ANSWER_RULES_REWARD_SOURCE, reward_weight=reward_weight, is_generic=False, is_manual=True)


ANSWER_RULES_REWARD_DEF = re.compile(r"^def answer_rules_reward\(", re.MULTILINE)


def uses_answer_rules_reward(reward_functions: list[RewardFunction]) -> bool:
    """True when one of a task's reward functions is the answer-rules reward (any version of its body)."""
    return any(ANSWER_RULES_REWARD_DEF.search(function.reward_func) for function in reward_functions)
