"""Instruction-following reward function for GRPO tasks whose rows carry verifiable constraints (the side tournament's IF
stage, build plan C4).

The function is shipped to miners and evaluators as source and run on its own, so it is self-contained and stdlib-only:
every import and helper lives inside its body (see math_answer.py for why). The module-level names below are for the
validator's own code (the dataset build, task creation) and are not part of the source.

A row's extra data is {"id", "instruction_ids": [...], "kwargs": [{...}, ...], "content": {...}}. Constraint ids follow
the IFEval / IFTrain (IF-RLVR, allenai/IF_multi_constraints_upto5) taxonomy. Scoring is prompt-level strict: 1.0 only
when every constraint holds AND the answer passes the minimum-content check, else 0.0. The checks are hardened against
minimal-content gaming (keywords match as whole words, highlights, titles, bullets, placeholders and sections must hold a
word, JSON must be a non-empty object or array, a repeated prompt must be followed by an answer), and the content check
fails empty, too short, mostly repeated and symbol-only answers whatever the constraints say.

Scoring never raises: a malformed row or an unknown constraint id scores 0.0. Rows are validated when the question set is
built (validate_if_rows, which raises UnknownConstraintError), so an unknown id never reaches a round.
"""

import inspect
import re

from core.models.reward_models import RewardFunction


def if_constraints_reward(completions, extra_data=None, _validate=False, _list_constraints=False, **kwargs):
    """
    1.0 when a completion's answer satisfies every constraint of its row and passes the minimum-content check, else 0.0.

    The answer is the text after the completion's last </think>. A completion that opens <think> and never closes it
    (reasoning cut off) scores 0.0; a completion without any think tag is graded on its whole text.

    Expects extra_data with 'instruction_ids' (list of constraint ids) and 'kwargs' (one dict per id, None for none) per
    row, and optionally 'content': a dict overriding the minimum-content defaults (min_words, min_unique_ratio,
    max_repeated_line_share, min_compress_ratio, min_alpha_share), or false to turn the content check off.
    A row without constraints, with an unknown constraint id or with unusable kwargs scores 0.0.
    _validate=True raises ValueError on the first bad row instead (the dataset build uses it); _list_constraints=True
    returns the sorted implemented constraint ids. Graders pass neither.
    """
    import json
    import re
    import zlib

    version = "1/if-checks"  # noqa: F841  part of the source, so the function's hash changes with its behaviour

    content_defaults = {
        "min_words": 30,  # words of the answer (JSON: of its string values; repeat_prompt: after the repeated request)
        "min_unique_ratio": 0.3,  # distinct / all words, checked from 20 words on
        "max_repeated_line_share": 0.5,  # share of non-empty lines that repeat an earlier line, checked from 4 lines on
        "min_compress_ratio": 0.12,  # zlib size / raw size, checked from 400 characters on (repeated text compresses)
        "min_alpha_share": 0.5,  # letters / non-space characters once markup characters are removed
    }
    relations = ("at least", "less than", "at most", "exactly")
    markup_chars = set("*#<>[]{}()\"'`~_-|=+:;,.!?/\\")

    # ---- text helpers

    def words(text):
        return re.findall(r"\w+", text)

    def alpha_words(text):
        return [w.lower() for w in re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", text)]

    def sentences(text):
        parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
        return [p for p in parts if re.search(r"\w", p)]

    def first_word(text):
        found = alpha_words(text)
        return found[0] if found else ""

    def last_word(text):
        found = alpha_words(text)
        return found[-1] if found else ""

    def relation_holds(count, target, relation):
        if relation == "at least":
            return count >= target
        if relation == "less than":
            return count < target
        if relation == "at most":
            return count <= target
        if relation == "exactly":
            return count == target
        raise ValueError(f"unknown relation {relation!r}")

    def word_pattern(word):
        return re.compile(r"(?<!\w)" + re.escape(str(word).strip()) + r"(?!\w)", re.IGNORECASE)

    def word_count(text, word):
        return len(word_pattern(word).findall(text))

    def has_word(text):
        return re.search(r"[^\W_]", text) is not None

    def star_paragraphs(text, pattern=r"\s?\*\*\*\s?"):
        # IFEval's rule: empty pieces only at the start or end are dropped; an empty piece in between fails (None).
        parts = re.split(pattern, text)
        kept = []
        for index, part in enumerate(parts):
            if not part.strip():
                if index in (0, len(parts) - 1):
                    continue
                return None
            kept.append(part)
        return kept

    def blank_line_paragraphs(text):
        return [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]

    # Every pattern on a reply is linear: three rules are read line by line (line_findall), a closing fence and a << >>
    # title by find, so a long whitespace run or a run of << cannot make the engine retry it from every position.
    space = re.compile(r"\s")
    space_run = re.compile(r"\s*")

    def line_findall(rest, text):
        # re.findall(r"^\s*" + rest, text, re.MULTILINE), one try per whitespace run: rest never matches from a
        # whitespace character or always matches where the run ends, so the greedy run is the only split that can match
        found = []
        start, taken, run_end, failed = 0, 0, -1, -1
        while True:
            if start >= taken:
                if start > run_end:
                    run_end = space_run.match(text, start).end()
                if run_end != failed:
                    match = rest.match(text, run_end)
                    if match:
                        found.append(match.group(1) if rest.groups else text[start : match.end()])
                        taken = match.end()
                    else:
                        failed = run_end
            newline = text.find("\n", start)
            if newline < 0:
                return found
            start = newline + 1

    def json_value(text):
        value = text.strip()
        value = re.sub(r"^```(?:json|JSON)?\s*", "", value)
        if value.endswith("```"):  # re.sub(r"\s*```$", "", value): the value ends in a non-space, so $ is its end
            end = len(value) - 3
            while end and space.match(value, end - 1):
                end -= 1
            value = value[:end]
        try:
            return json.loads(value)
        except ValueError:
            return None

    def json_strings(value):
        if isinstance(value, str):
            return [value]
        if isinstance(value, dict):
            return [s for key, item in value.items() for s in json_strings(key) + json_strings(item)]
        if isinstance(value, list):
            return [s for item in value for s in json_strings(item)]
        return []

    # ---- checks: check(answer, kwargs) -> bool; the answer is stripped of surrounding whitespace

    def existence(r, k):
        return all(word_count(r, w) > 0 for w in k["keywords"])

    def frequency(r, k):
        return relation_holds(word_count(r, k["keyword"]), int(k["frequency"]), k["relation"])

    def forbidden_words(r, k):
        return not any(word_count(r, w) for w in k["forbidden_words"])

    def letter_frequency(r, k):
        return relation_holds(r.lower().count(str(k["letter"]).lower()), int(k["let_frequency"]), k["let_relation"])

    def number_sentences(r, k):
        return relation_holds(len(sentences(r)), int(k["num_sentences"]), k["relation"])

    def number_paragraphs(r, k):
        parts = star_paragraphs(r)
        return parts is not None and len(parts) == int(k["num_paragraphs"]) and all(has_word(p) for p in parts)

    def number_words(r, k):
        return relation_holds(len(words(r)), int(k["num_words"]), k["relation"])

    def nth_paragraph_first_word(r, k):
        parts = blank_line_paragraphs(r)
        nth = int(k["nth_paragraph"])
        if len(parts) != int(k["num_paragraphs"]) or not 1 <= nth <= len(parts):
            return False
        return first_word(parts[nth - 1]) == str(k["first_word"]).strip().lower()

    def number_placeholders(r, k):
        return len([p for p in re.findall(r"\[([^\[\]\n]*)\]", r) if has_word(p)]) >= int(k["num_placeholders"])

    def postscript(r, k):
        marker = str(k["postscript_marker"]).strip()
        if marker.upper() == "P.P.S":
            pattern = r"p\.\s?p\.\s?s\.?(.*)$"
        elif marker.upper() == "P.S.":
            pattern = r"p\.\s?s\.(.*)$"
        else:
            pattern = re.escape(marker.lower()) + r"(.*)$"
        return any(has_word(rest) for rest in line_findall(re.compile(pattern, re.MULTILINE), r.lower()))

    def number_bullet_lists(r, k):
        bullets = line_findall(re.compile(r"\*[^\*].*$", re.MULTILINE), r) + line_findall(re.compile(r"-.*$", re.MULTILINE), r)
        return len(bullets) == int(k["num_bullets"]) and all(has_word(b) for b in bullets)

    def constrained_response(r, k):
        options = k.get("options") or ("My answer is yes.", "My answer is no.", "My answer is maybe.")
        if isinstance(options, str):
            options = [o.strip().strip("'\"") for o in options.strip("()[]").split("', '")]
        return any(str(option) in r for option in options)

    def number_highlighted_sections(r, k):
        found = re.findall(r"\*[^\n\*]*\*", r) + re.findall(r"\*\*[^\n\*]*\*\*", r)
        return len([h for h in found if has_word(h)]) >= int(k["num_highlights"])

    def multiple_sections(r, k):
        spliter = str(k["section_spliter"]).strip()
        parts = re.split(r"\s?" + re.escape(spliter) + r"\s?\d+\s?", r)
        sections = parts[1:]
        return len(sections) >= int(k["num_sections"]) and all(has_word(s) for s in sections)

    def json_format(r, k):
        value = json_value(r)
        return isinstance(value, (dict, list)) and bool(value) and any(has_word(s) for s in json_strings(value))

    def titles(r):
        # re.findall(r"<<([^\n]+?)>>", r): the first >> from two characters after the << on its line; none on that line
        # means none for any later << of the line either
        found = []
        start, line_end = 0, -1
        while True:
            opening = r.find("<<", start)
            if opening < 0:
                return found
            if line_end < opening:
                line_end = r.find("\n", opening)
                line_end = len(r) if line_end < 0 else line_end
            closing = r.find(">>", opening + 3, line_end)
            if closing < 0:
                start = line_end + 1
                continue
            found.append(r[opening + 2 : closing])
            start = closing + 2

    def title(r, k):
        return any(has_word(t) for t in titles(r))

    def two_responses(r, k):
        parts = r.split("******")
        kept = []
        for index, part in enumerate(parts):
            if not part.strip():
                if index in (0, len(parts) - 1):
                    continue
                return False
            kept.append(part.strip())
        return len(kept) == 2 and kept[0] != kept[1] and all(has_word(p) for p in kept)

    def repeat_prompt(r, k):
        prompt = str(k["prompt_to_repeat"]).strip().lower()
        return bool(prompt) and r.lower().startswith(prompt) and has_word(r[len(prompt) :])

    def end_checker(r, k):
        return r.strip('"').lower().endswith(str(k["end_phrase"]).strip().lower())

    def capital_word_frequency(r, k):
        count = len([w for w in words(r) if w.isupper() and not w.isdigit()])
        return relation_holds(count, int(k["capital_frequency"]), k["capital_relation"])

    def english_capital(r, k):
        return r.isupper()

    def english_lowercase(r, k):
        return r.islower()

    def no_comma(r, k):
        return "," not in r

    def quotation(r, k):
        return len(r) > 1 and r[0] == '"' and r[-1] == '"'

    # IFTrain (IF-RLVR) constraints

    def copying_simple(r, k):
        return r.lower() == str(k["prompt_to_repeat"]).strip().lower()

    def copying_multiple(r, k):
        parts = [p.strip().lower() for p in r.split("******")]
        target = str(k["prompt_to_repeat"]).strip().lower()
        return len(parts) == int(k["N"]) and all(p == target for p in parts)

    def copy_span_idx(r, k):
        # Character indices, both ends included.
        span = str(k["prompt_to_repeat"])[int(k["n_start"]) : int(k["n_end"]) + 1]
        return bool(span.strip()) and r == span.strip()

    def repeat_phrase(r, k):
        phrase = alpha_words(str(k["phrase"]))
        tokens = alpha_words(r)
        size = len(phrase)
        if size < 3:
            return False
        windows = []
        for start in range(len(tokens) - size + 1):
            window = tokens[start : start + size]
            differ = [i for i in range(size) if window[i] != phrase[i]]
            if window[0] == phrase[0] and window[-1] == phrase[-1] and len(differ) <= 1:
                windows.append(tuple(window))
        return len(windows) == int(k["small_n"]) and len(set(windows)) == len(windows)

    def count_increment_word(r, k):
        return word_count(r, k["keyword1"]) == 1 and word_count(r, k["keyword2"]) == 2

    def count_unique(r, k):
        found = alpha_words(r)
        return bool(found) and len(found) == len(set(found))

    def counting_composition(r, k):
        parts = star_paragraphs(r, r"\s?\*\s\*\s\*\s?")
        if parts is None or len(parts) != 3:
            return False
        for part in parts:
            found = sentences(part)
            if len(found) != int(k["n_sent"]) or any(len(words(s)) != int(k["n_words"]) for s in found):
                return False
        return True

    def lowercase_counting(r, k):
        counts = {}
        for w in words(r):
            if w.islower():
                counts[w] = counts.get(w, 0) + 1
        return all(n <= int(k["N"]) for n in counts.values())

    def bigram_wrapping(r, k):
        wrapped = re.findall(r"<<([^<>]*)>>", r)
        outside = re.sub(r"<<[^<>]*>>", " ", r)
        return bool(wrapped) and all(len(words(b)) == 2 for b in wrapped) and not has_word(outside)

    def sentence_hyphens(r, k):
        if "\n" in r or re.search(r"\s-|-\s", r) or re.search(r"[.!?]\s+\S", r):
            return False
        return len(sentences(r.replace("-", " "))) < 2 or re.search(r"[.!?]-\S", r) is not None

    def square_brackets(r, k):
        tokens = r.split()
        return bool(tokens) and all(re.fullmatch(r"\[[^\[\]\s]+\]", t) for t in tokens)

    def first_word_answer(r, k):
        return first_word(r) == str(k["first_word"]).strip().lower()

    def first_word_sent(r, k):
        found = sentences(r)
        target = str(k["first_word"]).strip().lower()
        return bool(found) and all(first_word(s) == target for s in found)

    def exclude_word_harder(r, k):
        return word_count(r, k["keyword"]) == 0

    def keyword_specific_position(r, k):
        found = sentences(r)
        n, m = int(k["n"]), int(k["m"])
        if not 1 <= n <= len(found):
            return False
        tokens = alpha_words(found[n - 1])
        return 1 <= m <= len(tokens) and tokens[m - 1] == str(k["keyword"]).strip().lower()

    def no_adjacent_consecutive(r, k):
        found = alpha_words(r)
        return all(ord(b[0]) - ord(a[0]) != 1 for a, b in zip(found, found[1:]))

    def palindrome(r, k):
        size = int(k.get("min_length") or 5)
        return any(len(w) >= size and w == w[::-1] for w in alpha_words(r))

    def start_end(r, k):
        found = alpha_words(r)
        return len(found) > 1 and found[0] == found[-1]

    def word_once(r, k):
        return word_count(r, k["keyword"]) == 1

    def last_word_answer(r, k):
        return last_word(r) == str(k["last_word"]).strip().lower()

    def last_word_sent(r, k):
        found = sentences(r)
        target = str(k["last_word"]).strip().lower()
        return bool(found) and all(last_word(s) == target for s in found)

    def letter_counting(r, k):
        return relation_holds(len([c for c in r if c.isalpha()]), int(k["N"]), k["relation"])

    def paragraphs_stars(r, k):
        return number_paragraphs(r, {"num_paragraphs": 2})

    def paragraphs_blank_lines(r, k):
        parts = re.split(r"\n\s*\n", r)
        return len(parts) == 2 and all(has_word(p) for p in parts)

    def no_dot(r, k):
        return "." not in r

    def no_exclamation(r, k):
        return "!" not in r

    # id -> (check, required kwargs: name -> kind); kinds: int, str, list, relation
    count_kw = {"keyword": "str", "frequency": "int", "relation": "relation"}
    checks = {
        "keywords:existence": (existence, {"keywords": "list"}),
        "keywords:frequency": (frequency, count_kw),
        "keywords:forbidden_words": (forbidden_words, {"forbidden_words": "list"}),
        "keywords:letter_frequency": (letter_frequency, {"letter": "str", "let_frequency": "int", "let_relation": "relation"}),
        "length_constraints:number_sentences": (number_sentences, {"num_sentences": "int", "relation": "relation"}),
        "length_constraints:number_paragraphs": (number_paragraphs, {"num_paragraphs": "int"}),
        "length_constraints:number_words": (number_words, {"num_words": "int", "relation": "relation"}),
        "length_constraints:nth_paragraph_first_word": (
            nth_paragraph_first_word,
            {"num_paragraphs": "int", "nth_paragraph": "int", "first_word": "str"},
        ),
        "detectable_content:number_placeholders": (number_placeholders, {"num_placeholders": "int"}),
        "detectable_content:postscript": (postscript, {"postscript_marker": "str"}),
        "detectable_format:number_bullet_lists": (number_bullet_lists, {"num_bullets": "int"}),
        "detectable_format:constrained_response": (constrained_response, {}),
        "detectable_format:number_highlighted_sections": (number_highlighted_sections, {"num_highlights": "int"}),
        "detectable_format:multiple_sections": (multiple_sections, {"section_spliter": "str", "num_sections": "int"}),
        "detectable_format:json_format": (json_format, {}),
        "detectable_format:title": (title, {}),
        "combination:two_responses": (two_responses, {}),
        "combination:repeat_prompt": (repeat_prompt, {"prompt_to_repeat": "str"}),
        "startend:end_checker": (end_checker, {"end_phrase": "str"}),
        "change_case:capital_word_frequency": (
            capital_word_frequency,
            {"capital_frequency": "int", "capital_relation": "relation"},
        ),
        "change_case:english_capital": (english_capital, {}),
        "change_case:english_lowercase": (english_lowercase, {}),
        "punctuation:no_comma": (no_comma, {}),
        "startend:quotation": (quotation, {}),
        "copy:copy": (copying_simple, {"prompt_to_repeat": "str"}),
        "copy:copying_simple": (copying_simple, {"prompt_to_repeat": "str"}),
        "copy:copying_multiple": (copying_multiple, {"prompt_to_repeat": "str", "N": "int"}),
        "new:copy_span_idx": (copy_span_idx, {"prompt_to_repeat": "str", "n_start": "int", "n_end": "int"}),
        "copy:repeat_phrase": (repeat_phrase, {"phrase": "str", "small_n": "int"}),
        "count:count_increment_word": (count_increment_word, {"keyword1": "str", "keyword2": "str"}),
        "count:count_unique": (count_unique, {}),
        "count:counting_composition": (counting_composition, {"n_sent": "int", "n_words": "int"}),
        "count:lowercase_counting": (lowercase_counting, {"N": "int"}),
        "detectable_format:bigram_wrapping": (bigram_wrapping, {}),
        "detectable_format:sentence_hyphens": (sentence_hyphens, {}),
        "detectable_format:square_brackets": (square_brackets, {}),
        "first_word:first_word_answer": (first_word_answer, {"first_word": "str"}),
        "first_word:first_word_sent": (first_word_sent, {"first_word": "str"}),
        "keywords:exclude_word_harder": (exclude_word_harder, {"keyword": "str"}),
        "keywords:keyword_specific_position": (keyword_specific_position, {"keyword": "str", "n": "int", "m": "int"}),
        "keywords:no_adjacent_consecutive": (no_adjacent_consecutive, {}),
        "keywords:palindrome": (palindrome, {}),
        "keywords:start_end": (start_end, {}),
        "keywords:word_count_different_numbers": (frequency, count_kw),
        "keywords:word_once": (word_once, {"keyword": "str"}),
        "last_word:last_word_answer": (last_word_answer, {"last_word": "str"}),
        "last_word:last_word_sent": (last_word_sent, {"last_word": "str"}),
        "letters:letter_counting": (letter_counting, {"N": "int", "relation": "relation"}),
        "letters:letter_counting2": (letter_frequency, {"letter": "str", "let_frequency": "int", "let_relation": "relation"}),
        "paragraphs:paragraphs": (paragraphs_stars, {}),
        "paragraphs:paragraphs2": (paragraphs_blank_lines, {}),
        "punctuation:punctuation_dot": (no_dot, {}),
        "punctuation:punctuation_exclamation": (no_exclamation, {}),
    }
    copy_only = {"copy:copy", "copy:copying_simple", "copy:copying_multiple", "new:copy_span_idx"}

    if _list_constraints:
        return sorted(checks)

    # ---- rows

    def parse_row(item):
        """(instruction_ids, kwargs list, content settings or None); raises ValueError on a bad row."""
        if isinstance(item, str):
            item = json.loads(item)
        if not isinstance(item, dict):
            raise ValueError("extra data is not an object")
        ids = item.get("instruction_ids")
        if not isinstance(ids, list) or not ids:
            raise ValueError("instruction_ids must be a non-empty list")
        raw_kwargs = item.get("kwargs")
        raw_kwargs = [None] * len(ids) if raw_kwargs is None else raw_kwargs
        if not isinstance(raw_kwargs, list) or len(raw_kwargs) != len(ids):
            raise ValueError("kwargs must be a list with one entry per instruction id")
        kwargs_list = []
        for instruction_id, entry in zip(ids, raw_kwargs):
            if instruction_id not in checks:
                raise ValueError(f"unknown constraint id {instruction_id!r}")
            entry = {} if entry is None else entry
            if not isinstance(entry, dict):
                raise ValueError(f"{instruction_id}: kwargs must be an object")
            entry = {name: value for name, value in entry.items() if value is not None}
            for name, kind in checks[instruction_id][1].items():
                value = entry.get(name)
                ok = (
                    (kind == "int" and isinstance(value, int) and not isinstance(value, bool) and value >= 0)
                    or (kind == "str" and isinstance(value, str) and value.strip() != "")
                    or (
                        kind == "list"
                        and isinstance(value, list)
                        and bool(value)
                        and all(isinstance(v, str) and v.strip() for v in value)
                    )
                    or (kind == "relation" and value in relations)
                )
                if not ok:
                    raise ValueError(f"{instruction_id}: kwarg {name!r} must be a {kind}, got {value!r}")
            kwargs_list.append(entry)
        content = item.get("content", {})
        if content is False or all(i in copy_only for i in ids):
            settings = None
        else:
            if not isinstance(content, dict) or set(content) - set(content_defaults):
                raise ValueError(f"content must be false or an object with keys from {sorted(content_defaults)}")
            settings = {**content_defaults, **content}
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in settings.values()):
                raise ValueError("content settings must be numbers")
        return ids, kwargs_list, settings

    def content_text(answer, ids, kwargs_list):
        text = answer
        for instruction_id, k in zip(ids, kwargs_list):
            if instruction_id == "combination:repeat_prompt":
                prompt = str(k["prompt_to_repeat"]).strip()
                if text.lower().startswith(prompt.lower()):
                    text = text[len(prompt) :]
        if "detectable_format:json_format" in ids:
            value = json_value(text)
            if value is not None:
                text = "\n".join(json_strings(value))
        return text

    def enough_content(text, settings):
        found = words(text)
        if not text.strip() or len(found) < settings["min_words"]:
            return False
        if len(found) >= 20 and len({w.lower() for w in found}) / len(found) < settings["min_unique_ratio"]:
            return False
        lines = [line.strip().lower() for line in text.splitlines() if line.strip()]
        if len(lines) >= 4 and (len(lines) - len(set(lines))) / len(lines) > settings["max_repeated_line_share"]:
            return False
        raw = text.encode("utf-8", "replace")
        if len(raw) >= 400 and len(zlib.compress(raw, 9)) / len(raw) < settings["min_compress_ratio"]:
            return False
        kept = [c for c in text if not c.isspace() and c not in markup_chars]
        if text.strip() and (not kept or sum(c.isalpha() for c in kept) / len(kept) < settings["min_alpha_share"]):
            return False
        return True

    def as_text(completion):
        # A completion is text, or chat messages whose last one holds the text.
        if isinstance(completion, list) and completion:
            completion = completion[-1]
        if isinstance(completion, dict):
            completion = completion.get("content", "")
        return str(completion)

    def answer_of(text):
        _, close, after = text.rpartition("</think>")
        if close:
            return after
        return None if "<think>" in text else text

    extra_data_list = extra_data if extra_data is not None else kwargs.get("extra_data", [])
    if isinstance(extra_data_list, (dict, str)):
        extra_data_list = [extra_data_list] * max(1, len(completions))
    elif extra_data_list and len(extra_data_list) == 1 and len(completions) > 1:
        extra_data_list = list(extra_data_list) * len(completions)
    extra_data_list = list(extra_data_list or [])

    if _validate:
        for index, item in enumerate(extra_data_list):
            try:
                parse_row(item)
            except (ValueError, TypeError) as error:
                raise ValueError(f"row {index}: {error}") from None
        return [1.0] * len(extra_data_list)

    scores = []
    for completion, item in zip(completions, extra_data_list):
        try:
            ids, kwargs_list, settings = parse_row(item)
            answer = answer_of(as_text(completion))
            if answer is None or not answer.strip():
                scores.append(0.0)
                continue
            answer = answer.strip()
            passed = all(checks[i][0](answer, k) for i, k in zip(ids, kwargs_list))
            if passed and settings is not None:
                passed = enough_content(content_text(answer, ids, kwargs_list), settings)
            scores.append(1.0 if passed else 0.0)
        except Exception:
            scores.append(0.0)

    scores.extend([0.0] * (len(completions) - len(scores)))
    return scores


REWARD_VERSION: str = re.search(r'version = "([^"]+)"', inspect.getsource(if_constraints_reward)).group(1)
IMPLEMENTED_CONSTRAINTS: tuple[str, ...] = tuple(if_constraints_reward([], _list_constraints=True))
# The IFEval / IFTrain ids the function does not implement, with the reason (all need a library the stdlib lacks).
SKIPPED_CONSTRAINTS: dict[str, str] = {
    "language:response_language": "needs a language detector (IFEval uses langdetect)",
}


class UnknownConstraintError(ValueError):
    pass


def validate_if_rows(extra_rows: list[dict | str]) -> None:
    """Raise UnknownConstraintError for a row with an unknown constraint id, ValueError for any other bad row (missing
    or mistyped kwargs, bad content settings). The dataset build calls it on every row it writes."""
    try:
        if_constraints_reward([""] * len(extra_rows), extra_data=list(extra_rows), _validate=True)
    except ValueError as error:
        if "unknown constraint id" in str(error):
            raise UnknownConstraintError(str(error)) from None
        raise


def constraints_hold(response: str, instruction_ids: list[str], kwargs_list: list[dict | None]) -> bool:
    """Whether every constraint holds on the response (text after its last </think>), without the minimum-content check:
    the IFEval gate (ops/tools/benchmarks/ifeval.py) grades with the same checks as the IF stage. A bad row is False."""
    row = {"instruction_ids": list(instruction_ids), "kwargs": list(kwargs_list), "content": False}
    return if_constraints_reward([response], extra_data=[row])[0] == 1.0


def if_constraints_reward_function(reward_weight: float = 1.0) -> RewardFunction:
    """The IF constraints reward function as a task carries it: its source, hashed by the task model."""
    return RewardFunction(
        reward_func=inspect.getsource(if_constraints_reward), reward_weight=reward_weight, is_generic=False, is_manual=True
    )


IF_CONSTRAINTS_REWARD_DEF = re.compile(rf"^def {if_constraints_reward.__name__}\(", re.MULTILINE)


def uses_if_constraints_reward(reward_functions: list[RewardFunction]) -> bool:
    """True when one of a task's reward functions is the IF constraints reward (any version of its body)."""
    return any(IF_CONSTRAINTS_REWARD_DEF.search(function.reward_func) for function in reward_functions)
