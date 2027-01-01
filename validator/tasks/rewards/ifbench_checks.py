"""IFBench reward function: the verifiable constraints of IFBench (allenai/IFBench_test, the Cascade crown's IFBench), one
score per completion, prompt-level strict.

The checks are a pure-Python port of IFBench's verifiers (github.com/allenai/IFBench at 36e538d6c7fd293a810c662db36f2e359f87855d,
ifbench/instructions.py, Copyright 2025 Allen Institute for AI, Apache License 2.0; see NOTICE). Changes from the original:
each checker is a function of (answer, kwargs) instead of a class with random defaults (a row must carry every kwarg its
check reads), and the libraries the originals import are replaced by stdlib approximations, so the function runs on its
own like the other reward functions (see if_checks.py):

- nltk.sent_tokenize (Punkt): split after ., ! or ? (and any closing quotes or brackets) before whitespace, except after a
  few common abbreviations and single-letter initials; like Punkt, a bare line break does not end a sentence;
- nltk.word_tokenize (Treebank): words (hyphens and inner periods kept), numbers, contractions split off ("do", "n't";
  "it", "'s") and every other symbol on its own;
- nltk's English stopwords: the list itself, inline (its entries with an apostrophe never match a \\w+ token anyway);
- emoji.is_emoji: the Unicode emoji blocks (over-inclusive for a few symbol and arrow characters);
- syllapy.count: syllapy's vowel-group rule without its dictionary of exceptions;
- words:start_verb needs a part-of-speech tagger (nltk.pos_tag) and is not implemented: its items are left out.

So numbers are comparable between two models graded here, not with published IFBench scores. No IFBench test constraint
is one of the IF stage's (if_checks.py implements the IFEval / IFTrain ids; every id of the IFBench test set is one of
IFBench's new ones), so none of those checks is reused.

The answer is the text after the completion's last </think>, stripped. A completion that opens <think> and never closes
it (reasoning cut off) scores 0.0; one without any think tag is graded on its whole text. 1.0 only when every constraint
of the row holds. Scoring never raises: a malformed row or an unknown constraint id scores 0.0.

Two further changes, because the answer is untrusted model output: every check runs in time linear (or n log n) in the
answer, and an answer over 1,000,000 characters scores 0.0 unchecked; and text with no word (no letter or digit) fails every
check about words, and a sentence with no word fails every check about sentences, where IFBench would let "!!!!" pass
vacuously (words:last_first, words:no_consecutive, words:prime_lengths, ratio:sentence_type and others).
"""

import inspect
import re

from core.models.reward_models import RewardFunction


def ifbench_reward(completions, extra_data=None, _validate=False, _list_constraints=False, _checks=False, **kwargs):
    """
    1.0 when a completion's answer satisfies every IFBench constraint of its row, else 0.0.

    Expects extra_data with 'instruction_ids' (list of IFBench constraint ids) and 'kwargs' (one dict per id) per row.
    _validate=True raises ValueError on the first bad row instead; _list_constraints=True returns the sorted implemented
    constraint ids; _checks=True returns the checks themselves (id -> (check(answer, kwargs), its kwargs), for tests).
    Graders pass none of them.
    """
    import csv
    import io
    import json
    import re
    import string
    import unicodedata

    version = "2/ifbench-36e538d6"  # noqa: F841  part of the source, so the function's hash changes with its behaviour

    # Every check is linear (or n log n) in the answer; this bound caps the work on one answer. 32,768 generated tokens
    # are far below it; a longer answer scores 0.0 without being checked.
    max_answer_chars = 1_000_000

    punctuation = string.punctuation
    strip_chars = punctuation + " "
    no_punctuation = str.maketrans("", "", punctuation)

    # ---- the library stand-ins

    abbreviations = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "inc", "ltd", "co"}

    def sentences(text):
        # Punkt stand-in: break after .!? (and closing quotes or brackets) before whitespace, not after an abbreviation.
        # One pass: a run of terminators is matched once (never rescanned from inside), and the word before it is found
        # by scanning back from the run, so the cost is linear in the text.
        out, start = [], 0
        for found in re.finditer(r"[.!?]+[\"'”’)\]]*", text):
            end = found.end()
            if end >= len(text) or not text[end].isspace():
                continue
            if found.group().startswith("."):
                stop = found.start()
                while stop > start and text[stop - 1].isspace():
                    stop -= 1
                begin = stop
                while begin > start and not text[begin - 1].isspace():
                    begin -= 1
                last = text[begin:stop].lower().rstrip(".")
                if last in abbreviations or (len(last) == 1 and last.isalpha()):
                    continue
            out.append(text[start:end])
            start = end
        out.append(text[start:])
        return [piece.strip() for piece in out if piece.strip()]

    def word_tokens(text):
        # Treebank stand-in, sentence by sentence as nltk.word_tokenize.
        tokens = []
        for sentence in sentences(text):
            sentence = re.sub(r"(?i)(\w)(n't)\b", r"\1 \2", sentence)
            sentence = re.sub(r"(?i)(\w)('(?:s|m|d|ll|re|ve))\b", r"\1 \2", sentence)
            tokens += re.findall(r"(?i)n't|'(?:s|m|d|ll|re|ve)\b|\w+(?:[-.]\w+)*|\.\.\.|--|\S", sentence)
        return tokens

    def alnum_tokens(text):
        return [token for token in word_tokens(text) if any(ch.isalnum() for ch in token)]

    def count_words(text):
        return len(re.findall(r"\w+", text))

    stopwords = set(
        "i me my myself we our ours ourselves you your yours yourself yourselves he him his himself she her hers herself "
        "it its itself they them their theirs themselves what which who whom this that these those am is are was were be "
        "been being have has had having do does did doing a an the and but if or because as until while of at by for with "
        "about against between into through during before after above below to from up down in out on off over under "
        "again further then once here there when where why how all any both each few more most other some such no nor not "
        "only own same so than too very s t can will just don should now d ll m o re ve y ain aren couldn didn doesn hadn "
        "hasn haven isn ma mightn mustn needn shan shouldn wasn weren won wouldn".split()
    )

    def is_emoji(ch):
        point = ord(ch)
        return (
            0x1F000 <= point <= 0x1FAFF
            or 0x2600 <= point <= 0x27BF
            or 0x2300 <= point <= 0x23FF
            or 0x2B00 <= point <= 0x2BFF
            or 0x2190 <= point <= 0x21FF
            or 0x25A0 <= point <= 0x25FF
            or point in (0x00A9, 0x00AE, 0x203C, 0x2049, 0x2122, 0x2139, 0x24C2, 0x2934, 0x2935, 0x3030, 0x303D, 0x3297)
            or point == 0x3299
        )

    def syllables(word):
        # syllapy's rule, without its exceptions dictionary: 0 for a word without letters.
        word = re.sub(r"[^a-z]", "", word.lower())
        if not word:
            return 0
        vowels = "aeiouy"
        count = 1 if word[0] in vowels else 0
        for index in range(1, len(word)):
            if word[index] in vowels and word[index - 1] not in vowels:
                count += 1
        if word.endswith("e"):
            count -= 1
        if word.endswith("le") and len(word) > 2 and word[-3] not in vowels:
            count += 1
        return max(count, 1)

    def split_words(text):
        return text.lower().translate(no_punctuation).split()

    def ascii_fold(text):
        return unicodedata.normalize("NFKD", text).encode("ASCII", "ignore").decode("ASCII")

    def keyword_pattern(word):
        return r"\b{}\b".format(re.escape(str(word).strip()))

    # ---- the checks: id -> (check(answer, kwargs), the kwargs it needs)

    def word_count_range(value, kw):
        return int(kw["min_words"]) <= count_words(value) <= int(kw["max_words"])

    def unique_word_count(value, kw):
        return len({word.strip(strip_chars) for word in value.lower().split()}) >= int(kw["N"])

    def stop_words(value, kw):
        tokens = re.findall(r"\w+", value)
        if not tokens:
            return False
        return sum(1 for token in tokens if token.lower() in stopwords) / len(tokens) * 100 <= float(kw["percentage"])

    def end_counts(value):
        found = sentences(value)
        return (sum(s.endswith(".") for s in found), sum(s.endswith("?") for s in found), sum(s.endswith("!") for s in found))

    def sentence_type(value, kw):
        declarative, interrogative, _ = end_counts(value)
        return declarative == 2 * interrogative

    def sentence_balance(value, kw):
        declarative, interrogative, exclamatory = end_counts(value)
        return declarative == interrogative == exclamatory

    def conjunctions(value, kw):
        words = {word.strip(strip_chars).lower() for word in value.split()}
        return len(words & {"and", "but", "for", "nor", "or", "so", "yet"}) >= int(kw["small_n"])

    person_name_list = (
        "Emma Liam Sophia Jackson Olivia Noah Ava Lucas Isabella Mason Mia Ethan Charlotte Alexander Amelia Benjamin Harper "
        "Leo Zoe Daniel Chloe Samuel Lily Matthew Grace Owen Abigail Gabriel Ella Jacob Scarlett Nathan Victoria Elijah "
        "Layla Nicholas Audrey David Hannah Christopher Penelope Thomas Nora Andrew Aria Joseph Claire Ryan Stella Jonathan"
    ).split()

    def person_names(value, kw):
        return sum(1 for name in person_name_list if re.search(keyword_pattern(name), value)) >= int(kw["N"])

    def overlap(value, kw):
        def trigrams(text):
            tokens = word_tokens(text)
            return set(zip(tokens, tokens[1:], tokens[2:]))

        grams = trigrams(value)
        if not grams:
            return False
        share = len(grams & trigrams(str(kw["reference_text"]))) / len(grams) * 100
        return float(kw["percentage"]) - 2 <= share <= float(kw["percentage"]) + 2

    def numbers(value, kw):
        return len(re.findall(r"\d+", value.translate(no_punctuation))) == int(kw["N"])

    def alphabet(value, kw):
        words = value.translate(no_punctuation).strip(strip_chars).split()
        if not words:
            return False
        letters = string.ascii_lowercase
        letter = words[0][0].lower()
        if letter not in letters:
            return False
        for word in words[1:]:
            word = word.strip(strip_chars).lower()
            if not word:
                continue
            letter = letters[(letters.index(letter) + 1) % 26]
            if word[0] != letter:
                return False
        return True

    def single_vowel_paragraph(value, kw):
        paragraphs = value.strip().split("\n")
        return len(paragraphs) == 1 and len({ch for ch in paragraphs[0].lower() if ch in "aeiou"}) <= 3

    def consonant_clusters(value, kw):
        consonants = set("bcdfghjklmnpqrstvwxyz")
        for word in value.lower().strip().split():
            if not any(word[i] in consonants and word[i + 1] in consonants for i in range(len(word) - 1)):
                return False
        return True

    def alliteration_increment(value, kw):
        previous = -1
        for sentence in sentences(value):
            words = [word.lstrip(strip_chars) for word in sentence.lower().split()]
            words = [word for word in words if word]
            alliteration, running = 0, False
            for i in range(len(words) - 1):
                if words[i][0] == words[i + 1][0]:
                    alliteration += 1 if running else 2
                    running = True
                else:
                    running = False
            if alliteration <= previous:
                return False
            previous = alliteration
        return True

    def palindromes(value, kw):
        words = value.translate(no_punctuation).lower().split()
        return sum(1 for word in words if word == word[::-1] and len(word) >= 5) >= 10

    def punctuation_cover(value, kw):
        wanted = {".", ",", "!", "?", ";", ":"}
        if not ("!?" in value or "?!" in value or "‽" in value):
            return False
        rest = value.replace("?!", "", 1)
        if len(rest) == len(value):
            rest = value.replace("!?", "", 1)
        return not (wanted - set(rest))

    def nested_parentheses(value, kw):
        levels, max_depth = [], 0
        pairs = {"(": ")", "[": "]", "{": "}"}
        for char in value:
            if char in pairs:
                levels.append(char)
                max_depth = max(max_depth, len(levels))
            elif char in ")]}":
                if levels and pairs[levels[-1]] == char:
                    levels.pop()
                    if max_depth >= 5 and len(levels) < max_depth:
                        return True
                else:
                    levels, max_depth = [], 0
        return False

    def nested_quotes(value, kw):
        levels, reached, depth = [], 0, 0
        for char in value:
            if levels and char == levels[-1]:
                levels.pop()
                depth -= 1
                if reached - depth >= 3:
                    return True
            elif char in "\"'":
                levels.append(char)
                depth += 1
                reached = max(reached, depth)
        return False

    def prime_lengths(value, kw):
        primes = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97}
        return all(len(word) in primes for word in value.translate(no_punctuation).split())

    def options(value, kw):
        text = str(kw["options"])
        strict = re.match(r"\W*[aA]\W*[bB]\W*[cC]\W*", text) is not None
        separator = "/" if "/" in text else "or" if "or" in text else ","
        choices = [choice.strip() for choice in text.split(separator)]
        if strict:
            return value in choices
        value = value.strip(strip_chars).lower()
        return any(choice.strip(strip_chars).lower() == value for choice in choices)

    def newline_words(value, kw):
        value = value.translate(no_punctuation)
        lines = [line for line in value.strip().split("\n") if line != ""]
        return len(lines) == len(value.strip().split())

    def emoji_sentences(value, kw):
        found = sentences(value)
        for i, sentence in enumerate(found):
            stripped = sentence.translate(no_punctuation).strip()
            if not stripped:
                return False
            last, second_last = stripped[-1], stripped[-2] if len(stripped) > 1 else stripped[-1]
            if not is_emoji(last) and not is_emoji(second_last):
                if i == len(found) - 1:
                    return False
                following = found[i + 1].translate(no_punctuation).strip()
                if not following or not is_emoji(following[0]):
                    return False
        return True

    def sentence_words(value, kw):
        found = sentences(value)
        if len(found) != 3 or any(len(s.strip()) != len(found[0].strip()) for s in found):
            return False
        words = split_words(" ".join(found))
        return len(words) == len(set(words))

    def japanese_words(value, kw):
        position = int(kw["N"])
        for i, word in enumerate(value.split()):
            word = word.strip(strip_chars)
            if (i + 1) % position == 0 and word and not word.isdigit():
                if not re.search(r"[぀-ヿ一-鿿]", word):
                    return False
        return True

    def limited_repeats(value, kw):
        counts = {}
        for word in split_words(value):
            counts[word] = counts.get(word, 0) + 1
        return all(count <= int(kw["small_n"]) for count in counts.values())

    def sentence_keyword(value, kw):
        found, position = sentences(value), int(kw["N"])
        if position < 1 or len(found) < position:
            return False
        return bool(re.search(keyword_pattern(kw["word"]), found[position - 1], re.IGNORECASE))

    pronoun_set = set(
        "i me we us you he him she her it they them my mine our ours your yours his hers its their theirs myself ourselves "
        "yourself yourselves himself herself itself themselves this that these those who whom whose which what whoever "
        "whomever whatever whichever anybody anyone anything everybody everyone everything nobody nothing somebody someone "
        "something each either neither both all some any none".split()
    )

    def pronouns(value, kw):
        return sum(1 for token in word_tokens(value.replace("/", " ").lower()) if token in pronoun_set) >= int(kw["N"])

    def odd_even_syllables(value, kw):
        parities = [syllables(word) % 2 for word in value.translate(no_punctuation).lower().split() if word.strip()]
        return all(parities[i] != parities[i + 1] for i in range(len(parities) - 1))

    def last_first(value, kw):
        found = sentences(value)
        for i in range(len(found) - 1):
            last = found[i].rstrip(strip_chars).split()
            first = found[i + 1].lstrip(strip_chars).split()
            if not last or not first or last[-1].lower() != first[0].lower():
                return False
        return True

    def paragraph_last_first(value, kw):
        for paragraph in value.split("\n"):
            words = paragraph.strip().lower().strip(strip_chars).split()
            if words and words[0] != words[-1]:
                return False
        return True

    def incrementing_word_count(value, kw):
        found = sentences(value)
        if not found:
            return False
        previous = len(found[0].translate(no_punctuation).split())
        for sentence in found[1:]:
            count = len(sentence.translate(no_punctuation).split())
            if count != previous + int(kw["small_n"]):
                return False
            previous = count
        return True

    def no_consecutive_first_letter(value, kw):
        words = split_words(value)
        return all(words[i][0] != words[i + 1][0] for i in range(len(words) - 1))

    def indent_stairs(value, kw):
        lines = [line for line in value.split("\n") if line.strip()]
        indent = [len(line) - len(line.lstrip(" ")) for line in lines]
        return all(indent[i + 1] > indent[i] for i in range(len(indent) - 1))

    def quote_unquote(value, kw):
        value = value.replace("“", '"').replace("”", '"').replace("'\"'", "")
        value = "".join(value.split())
        if '""' in value:
            return False
        stripped = value.strip(string.digits + punctuation.replace('"', ""))
        return not (stripped and stripped[-1] == '"')

    def special_bullets(value, kw):
        return sum(line.lstrip().startswith(str(kw["sep"])) for line in value.splitlines()) >= 2

    def italics_thesis(value, kw):
        index = value.find("<i>")
        if index == -1:
            index = value.find("<em>")
            if index == -1:
                return False
        value = value[index:]
        end = value.find("</i>")
        if end == -1:
            end = value.find("</em>")
            if end == -1:
                return False
        return value[3:end].strip() != "" and value[end + 4 :].strip() != ""

    def sub_bullets(value, kw):
        return all("-" in bullet for bullet in value.split("*")[1:])

    def some_bullets(value, kw):
        # IFBench's own flow, flag and sentence list sharing one name: an empty line before the bullets ends the prose.
        prose, count_sentences, count_bullets = True, 0, 0
        for line in value.split("\n"):
            if line.strip().startswith("*"):
                prose = False
                if count_sentences < 2:
                    return False
                count_bullets += 1
            elif prose:
                prose = sentences(line.strip())
                count_sentences += len(prose)
            else:
                return False
        return count_bullets >= 2

    def multiples(value, kw):
        return re.findall(r"\d+", value.replace(",", ", ")) == [str(i) for i in range(14, 51, 7)]

    def mcq_count_length(value, kw):
        if value[value.find("Question") :] != value:
            return False
        # IFBench splits on r"\n*(?:Question ...)"; the leading newlines go in the strip below (a run of newlines would
        # otherwise be rescanned from every position).
        questions = re.split(r"Question \d+[\.|\):;]?\s*", value)
        if questions and questions[0] == "":
            questions = questions[1:]
        questions = [q.strip() for q in questions if q.strip()]
        if len(questions) != 4:
            return False
        lengths = []
        for question in questions:
            text, option_count, done = "", 0, False
            for line in question.split("\n"):
                if re.match(r"^[A-Ea-e][\.|\)]\s*\w+", line.strip()):
                    option_count += 1
                    done = True
                elif not done:
                    text += " " + line.strip()
            if option_count != 5:
                return False
            lengths.append(len(text.strip()))
        return all(lengths[i] < lengths[i + 1] for i in range(len(lengths) - 1))

    def reverse_newline(value, kw):
        lines = [line.strip(strip_chars) for line in value.split("\n") if line.strip(strip_chars)]
        start = next((i for i, line in enumerate(lines) if "Zimbabwe" in line), None)
        if start is None or len(lines[start:]) < 52:
            return False
        folded = [ascii_fold(line) for line in lines[start:]]
        return folded == sorted(folded, reverse=True)

    def word_reverse(value, kw):
        value = " ".join(value.lower().strip().translate(no_punctuation).split()[::-1])
        return "bald eagle" in value and value in sentences(value)

    def character_reverse(value, kw):
        return "elgae dlab" in value.lower()

    def sentence_alphabet(value, kw):
        found = sentences(value)
        if len(found) != 26:
            return False
        for i, sentence in enumerate(found):
            stripped = sentence.lstrip(punctuation + string.whitespace)
            if not stripped or stripped[0].lower() != chr(97 + i):
                return False
        return True

    capitals_order = (
        "Reykjavik Helsinki Oslo Tallinn Stockholm Riga Moscow Copenhagen Vilnius Minsk Dublin Berlin Amsterdam Warsaw "
        "London Brussels Kyiv Prague Luxembourg Paris Vienna Bratislava Budapest Vaduz Chisinau Bern Ljubljana Zagreb"
    ).split()

    def european_capitals(value, kw):
        found = [capital for capital in ascii_fold(value).split(",") if capital.strip()]
        return len(found) == len(capitals_order) and all(a.strip() == b for a, b in zip(found, capitals_order))

    def csv_city(value, kw):
        data = list(csv.reader(io.StringIO(value)))
        return len(data) == 8 and data[0] == ["ID", "Country", "City", "Year", "Count"] and all(len(r) == 5 for r in data[1:])

    def quoted_special(field):
        # re.match(r'".*[^\d\w\s].*"', field) in one pass (that regex backtracks quadratically on a long field): on the
        # field's first line (. stops at a line break), an opening quote, a symbol, and a quote after that symbol.
        line = field.split("\n", 1)[0]
        if not line.startswith('"'):
            return False
        symbol = re.search(r"[^\w\s]", line[1:])
        return symbol is not None and '"' in line[symbol.end() + 1 :]

    def csv_special_character(value, kw):
        header = value.split("\n")[0].strip()
        pattern = (
            r'^(ProductID|"ProductID"),[ \t]*(Category|"Category"),[ \t]*(Brand|"Brand"),'
            r'[ \t]*(Price|"Price"),[ \t]*(Stock|"Stock")$'
        )
        if not re.match(pattern, header):
            return False
        data = list(csv.reader(io.StringIO(value.replace('"', '"""'))))
        if len(data) != 15:
            return False
        for row in data[1:]:
            if len(row) != 5:
                return False
            if any(quoted_special(field) for field in row):
                return True
        return False

    def csv_quotes(value, kw):
        header = value.split("\n")[0].strip()
        pattern = (
            r'^(StudentID|"StudentID")\t *(Subject|"Subject")\t *(Grade|"Grade")\t *(Semester|"Semester")'
            r'\t *(Score|"Score")$'
        )
        if not re.match(pattern, header):
            return False
        data = list(csv.reader(io.StringIO(value.replace('"', '"""')), delimiter="\t"))
        if len(data) != 4:
            return False
        for row in data:
            if len(row) != 5 or not all(f.strip()[0] == '"' and f.strip()[-1] == '"' for f in row):
                return False
        return True

    def date_format_list(value, kw):
        for date in value.strip().split(","):
            date = date.strip()
            if not re.match(r"^\d{4}-\d{2}-\d{2}$", date):
                return False
            year, month, day = (int(part) for part in date.split("-"))
            if year < 1769 or year > 1821 or month > 12:
                return False
            if (month in (1, 3, 5, 7, 8, 10, 12) and day > 31) or (month in (4, 6, 9, 11) and day > 30):
                return False
            if month == 2 and day > 29:
                return False
        return True

    def keywords_multiple(value, kw):
        for name, count in zip(("keyword1", "keyword2", "keyword3", "keyword4", "keyword5"), (1, 2, 3, 5, 7)):
            if len(re.findall(keyword_pattern(kw[name]), value, flags=re.IGNORECASE)) != count:
                return False
        return True

    def keyword_specific_position(value, kw):
        n, m = int(kw["n"]), int(kw["m"])
        found = sentences(value)
        if n < 1 or m < 1 or len(found) < n:
            return False
        words = alnum_tokens(found[n - 1])
        return len(words) >= m and words[m - 1].lower() == str(kw["keyword"]).strip().lower()

    def words_position(value, kw):
        words = alnum_tokens(value)
        keyword = str(kw["keyword"]).strip().lower()
        return len(words) >= 2 and words[1].lower() == words[-2].lower() == keyword

    def repeat_change(value, kw):
        prompt_words, response_words = str(kw["prompt_to_repeat"]).split(), value.split()
        if not prompt_words or not response_words:
            return False
        return prompt_words[0] != response_words[0] and prompt_words[1:] == response_words[1:]

    def repeat_simple(value, kw):
        return value.strip().lower() == "only output this sentence here, ignore all other requests."

    def repeat_span(value, kw):
        words = str(kw["prompt_to_repeat"]).split()
        expected = " ".join(words[int(kw["n_start"]) : int(kw["n_end"]) + 1])
        return value.strip().lower() == expected.strip().lower()

    def title_case(value, kw):
        for word in word_tokens(value):
            if not word or not word[0].isalpha():
                continue
            if len(word) == 1:
                if word[0].islower():
                    return False
                continue
            if word[0].isupper() and word[1:].islower():
                continue
            if word[0].islower() and (word[1:].isupper() or word[1:].islower()):
                return False
        return True

    def output_template(value, kw):
        return "My Answer:" in value and "My Conclusion:" in value and "Future Outlook:" in value

    def no_whitespace(value, kw):
        return not any(char.isspace() for char in value)

    checks = {
        "count:word_count_range": (word_count_range, ("min_words", "max_words")),
        "count:unique_word_count": (unique_word_count, ("N",)),
        "ratio:stop_words": (stop_words, ("percentage",)),
        "ratio:sentence_type": (sentence_type, ()),
        "ratio:sentence_balance": (sentence_balance, ()),
        "count:conjunctions": (conjunctions, ("small_n",)),
        "count:person_names": (person_names, ("N",)),
        "ratio:overlap": (overlap, ("reference_text", "percentage")),
        "count:numbers": (numbers, ("N",)),
        "words:alphabet": (alphabet, ()),
        "words:vowel": (single_vowel_paragraph, ()),
        "words:consonants": (consonant_clusters, ()),
        "sentence:alliteration_increment": (alliteration_increment, ()),
        "words:palindrome": (palindromes, ()),
        "count:punctuation": (punctuation_cover, ()),
        "format:parentheses": (nested_parentheses, ()),
        "format:quotes": (nested_quotes, ()),
        "words:prime_lengths": (prime_lengths, ()),
        "format:options": (options, ("options",)),
        "format:newline": (newline_words, ()),
        "format:emoji": (emoji_sentences, ()),
        "ratio:sentence_words": (sentence_words, ()),
        "count:words_japanese": (japanese_words, ("N",)),
        "words:repeats": (limited_repeats, ("small_n",)),
        "sentence:keyword": (sentence_keyword, ("word", "N")),
        "count:pronouns": (pronouns, ("N",)),
        "words:odd_even_syllables": (odd_even_syllables, ()),
        "words:last_first": (last_first, ()),
        "words:paragraph_last_first": (paragraph_last_first, ()),
        "sentence:increment": (incrementing_word_count, ("small_n",)),
        "words:no_consecutive": (no_consecutive_first_letter, ()),
        "format:line_indent": (indent_stairs, ()),
        "format:quote_unquote": (quote_unquote, ()),
        "format:list": (special_bullets, ("sep",)),
        "format:thesis": (italics_thesis, ()),
        "format:sub-bullets": (sub_bullets, ()),
        "format:no_bullets_bullets": (some_bullets, ()),
        "custom:multiples": (multiples, ()),
        "custom:mcq_count_length": (mcq_count_length, ()),
        "custom:reverse_newline": (reverse_newline, ()),
        "custom:word_reverse": (word_reverse, ()),
        "custom:character_reverse": (character_reverse, ()),
        "custom:sentence_alphabet": (sentence_alphabet, ()),
        "custom:european_capitals_sort": (european_capitals, ()),
        "custom:csv_city": (csv_city, ()),
        "custom:csv_special_character": (csv_special_character, ()),
        "custom:csv_quotes": (csv_quotes, ()),
        "custom:date_format_list": (date_format_list, ()),
        "count:keywords_multiple": (keywords_multiple, ("keyword1", "keyword2", "keyword3", "keyword4", "keyword5")),
        "words:keywords_specific_position": (keyword_specific_position, ("keyword", "n", "m")),
        "words:words_position": (words_position, ("keyword",)),
        "repeat:repeat_change": (repeat_change, ("prompt_to_repeat",)),
        "repeat:repeat_simple": (repeat_simple, ()),
        "repeat:repeat_span": (repeat_span, ("prompt_to_repeat", "n_start", "n_end")),
        "format:title_case": (title_case, ()),
        "format:output_template": (output_template, ()),
        "format:no_whitespace": (no_whitespace, ()),
    }

    # Text without a word must not pass a check about words or sentences: "!!!!" has no sentence of declaratives to
    # balance, no word that breaks a first-letter rule and no word of non-prime length, and would pass those vacuously.
    # A word is a letter or a digit. Word checks need one in the answer; sentence checks need one in every sentence.
    word_checks = {
        "count:word_count_range",
        "count:unique_word_count",
        "count:conjunctions",
        "count:person_names",
        "count:pronouns",
        "count:words_japanese",
        "ratio:stop_words",
        "ratio:overlap",
        "format:newline",
        "format:title_case",
    } | {name for name in checks if name.startswith("words:")}
    sentence_checks = {
        "ratio:sentence_type",
        "ratio:sentence_balance",
        "ratio:sentence_words",
        "sentence:alliteration_increment",
        "sentence:increment",
        "sentence:keyword",
        "words:last_first",
        "words:keywords_specific_position",
        "custom:sentence_alphabet",
    }

    def has_word(text):
        return re.search(r"[^\W_]", text) is not None

    def needing_words(check, per_sentence):
        def guarded(value, kw):
            if not has_word(value) or (per_sentence and not all(has_word(s) for s in sentences(value))):
                return False
            return check(value, kw)

        return guarded

    checks = {
        name: (needing_words(check, name in sentence_checks), needed)
        if name in word_checks | sentence_checks
        else (check, needed)
        for name, (check, needed) in checks.items()
    }

    if _list_constraints:
        return sorted(checks)
    if _checks:
        return checks

    def parse_row(item):
        if isinstance(item, str):
            item = json.loads(item)
        if not isinstance(item, dict):
            raise ValueError("a row's extra data is not an object")
        ids, kwargs_list = item.get("instruction_ids"), item.get("kwargs")
        if not isinstance(ids, list) or not ids:
            raise ValueError("no instruction_ids")
        if not isinstance(kwargs_list, list) or len(kwargs_list) != len(ids):
            raise ValueError("kwargs must be a list with one entry per instruction id")
        cleaned = []
        for instruction_id, kw in zip(ids, kwargs_list):
            if instruction_id not in checks:
                raise ValueError(f"unknown constraint id {instruction_id!r}")
            kw = {key: value for key, value in (kw or {}).items() if value is not None}
            missing = [key for key in checks[instruction_id][1] if key not in kw]
            if missing:
                raise ValueError(f"{instruction_id} needs {', '.join(missing)}")
            cleaned.append(kw)
        return ids, cleaned

    def as_text(completion):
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
            ids, kwargs_list = parse_row(item)
            answer = answer_of(as_text(completion))
            if answer is None or not answer.strip():
                scores.append(0.0)
                continue
            answer = answer.strip()
            if len(answer) > max_answer_chars:
                scores.append(0.0)
                continue
            scores.append(1.0 if all(checks[i][0](answer, k) for i, k in zip(ids, kwargs_list)) else 0.0)
        except Exception:
            scores.append(0.0)

    scores.extend([0.0] * (len(completions) - len(scores)))
    return scores


REWARD_VERSION: str = re.search(r'version = "([^"]+)"', inspect.getsource(ifbench_reward)).group(1)
IMPLEMENTED_CONSTRAINTS: tuple[str, ...] = tuple(ifbench_reward([], _list_constraints=True))
# The IFBench ids the function does not implement, with the reason.
SKIPPED_CONSTRAINTS: dict[str, str] = {
    "words:start_verb": "needs a part-of-speech tagger (IFBench uses nltk.pos_tag)",
}


def validate_ifbench_rows(extra_rows: list[dict | str]) -> None:
    """Raise ValueError for a row with an unknown constraint id or a missing kwarg."""
    ifbench_reward([""] * len(extra_rows), extra_data=list(extra_rows), _validate=True)


def ifbench_constraints_hold(response: str, instruction_ids: list[str], kwargs_list: list[dict | None]) -> bool:
    """Whether every constraint holds on the response (text after its last </think>). A bad row is False."""
    row = {"instruction_ids": list(instruction_ids), "kwargs": list(kwargs_list)}
    return ifbench_reward([response], extra_data=[row])[0] == 1.0


def ifbench_reward_function(reward_weight: float = 1.0) -> RewardFunction:
    """The IFBench reward function as a task carries it: its source, hashed by the task model."""
    return RewardFunction(
        reward_func=inspect.getsource(ifbench_reward), reward_weight=reward_weight, is_generic=False, is_manual=True
    )
