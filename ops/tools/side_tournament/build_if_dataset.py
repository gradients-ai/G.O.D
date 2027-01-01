"""Build the public instruction-following (IF) question set of the affine answers side tournament (cascade stage 1,
build plan C4).

An IF question is a public base prompt plus 1-3 verifiable constraints drawn from our own templates (several phrasings per
constraint type), with kwargs sampled per question; validator/tasks/rewards/if_checks.py grades it. Sources are public
Hugging Face datasets, streamed and pinned to a revision:

    if_multi  allenai/IF_multi_constraints_upto5 (Tulu-3 prompts of the IF-RLVR training set): the user turn with the
              row's own constraint sentences (its `constraint` field, tab-separated) cut out is the base prompt
    dolly     databricks/databricks-dolly-15k: instruction, plus context when the row has one

Decontamination benchmarks (the IF gate and public IF benchmarks): google/IFEval (541 prompts) and allenai/IFBench_test
(300 prompts). A base prompt sharing any word 9-gram with a benchmark prompt is dropped with every question built on it;
benchmark 9-grams found in more than `decontam_max_df` benchmark prompts are constraint boilerplate and ignored.

Steps: stream and filter the base prompts (English, length, no code), drop exact duplicates (normalised text), decontaminate,
reserve a share of base prompts (by hash) for the post-start pool, pair every other base prompt with constraints
(seeded, deterministic), validate every row against the reward function (an unknown constraint id raises), split the
questions into train and test by base prompt hash (no base prompt in both), write train.jsonl, test.jsonl,
base_prompts.jsonl (with the reserved flag), decontamination.jsonl (the dropped base prompts and the benchmark items each
one matched) and manifest.json (config, sources with revisions, counts, sha256 and size of every file).

A question row is {"id", "prompt", "base_id", "source", "source_id", "instruction_ids", "kwargs", "extra"}; extra is the
JSON text the reward function reads: {"id", "base_id", "instruction_ids", "kwargs", "content"}.

After the tournament's start, fresh_pairings(base prompts, seed, count) draws new (prompt x constraint) pairings with the
tournament seed, by default on the reserved base prompts, which no public question uses:

    python -m ops.tools.side_tournament.build_if_dataset --out /data/if_stage
    python -m ops.tools.side_tournament.build_if_dataset --out /tmp/if_sample --limit 1500
    python -m ops.tools.side_tournament.build_if_dataset --fresh-from /data/if_stage/base_prompts.jsonl \\
        --fresh-seed <seed> --fresh-count 2000 --out /data/if_pool

Needs pyarrow and fsspec (both come with `datasets`) for the parquet sources; everything else is stdlib.
"""

import argparse
import dataclasses
import hashlib
import io
import json
import random
import sys
import time
from collections import Counter
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ops.tools.side_tournament.build_code_dataset import HF
from ops.tools.side_tournament.build_code_dataset import _http_open
from ops.tools.side_tournament.build_code_dataset import _sha256
from ops.tools.side_tournament.build_code_dataset import hf_revision
from ops.tools.side_tournament.build_code_dataset import iter_parquet_rows
from ops.tools.side_tournament.build_code_dataset import ngram_hashes
from ops.tools.side_tournament.build_code_dataset import stable_hash
from ops.tools.side_tournament.build_code_dataset import words
from validator.tasks.rewards.if_checks import IMPLEMENTED_CONSTRAINTS
from validator.tasks.rewards.if_checks import REWARD_VERSION
from validator.tasks.rewards.if_checks import SKIPPED_CONSTRAINTS
from validator.tasks.rewards.if_checks import validate_if_rows


SCHEMA_VERSION = 1
OUTPUT_FILES = ("train.jsonl", "test.jsonl", "base_prompts.jsonl", "decontamination.jsonl")
PUBLIC_SEED = "if-public-v1"
DROP_REASONS = ("unparseable", "constraint_not_stripped", "too_short", "too_long", "not_english", "code", "open_ended")


@dataclass
class BuildConfig:
    """Every threshold of the build; all of it goes into the manifest."""

    min_prompt_chars: int = 20
    max_prompt_chars: int = 1500
    min_ascii_letter_share: float = 0.97  # of the prompt's letters
    min_stopwords: int = 2  # English function words among the prompt's words (1 for prompts under 8 words)
    drop_code: bool = True  # prompts holding a ``` fence
    decontam_ngram: int = 9
    decontam_max_df: int = 2  # benchmark 9-grams in more benchmark prompts than this are boilerplate
    reserve_share: float = 0.25  # base prompts kept out of the public questions, for the post-start pool
    test_share: float = 0.1  # public base prompts whose questions go to test.jsonl
    pairings_per_prompt: int = 1
    max_constraints: int = 3
    min_words: int = 30  # the content check's minimum words; lowered for rows that cap the length
    repeat_prompt_max_chars: int = 300  # combination:repeat_prompt only on base prompts this short


# ---- sources


@dataclass(frozen=True)
class SourceSpec:
    name: str
    dataset: str
    kind: str  # "parquet" (one file) or "jsonl"
    path: str
    columns: tuple[str, ...] = ()


SOURCES: dict[str, SourceSpec] = {
    s.name: s
    for s in (
        SourceSpec(
            "if_multi",
            "allenai/IF_multi_constraints_upto5",
            "parquet",
            "data/train-00000-of-00001.parquet",
            ("key", "messages", "constraint"),
        ),
        SourceSpec("dolly", "databricks/databricks-dolly-15k", "jsonl", "databricks-dolly-15k.jsonl"),
    )
}
DEFAULT_SOURCES = ("if_multi", "dolly")
BENCHMARKS: dict[str, SourceSpec] = {
    s.name: s
    for s in (
        SourceSpec("ifeval", "google/IFEval", "jsonl", "ifeval_input_data.jsonl"),
        SourceSpec("ifbench", "allenai/IFBench_test", "parquet", "data/train-00000-of-00001.parquet", ("key", "prompt")),
    )
}

RowReader = Callable[[], Iterator[dict]]


def _iter_jsonl_stream(stream) -> Iterator[dict]:
    for line in io.TextIOWrapper(stream, encoding="utf-8"):
        if line.strip():
            yield json.loads(line)


def remote_reader(spec: SourceSpec, revision: str) -> RowReader:
    url = f"{HF}/datasets/{spec.dataset}/resolve/{revision}/{spec.path}"
    if spec.kind == "parquet":
        return lambda: (row for row, _ in iter_parquet_rows([url], spec.columns, None, batch_rows=64))

    def read() -> Iterator[dict]:
        with _http_open(url) as stream:
            yield from _iter_jsonl_stream(stream)

    return read


def local_reader(spec: SourceSpec, path: str) -> RowReader:
    """A local copy of a source or benchmark: jsonl rows, or parquet for a parquet source."""
    if path.endswith(".parquet"):
        return lambda: (row for row, _ in iter_parquet_rows([path], spec.columns, None, batch_rows=64))

    def read() -> Iterator[dict]:
        with open(path, "rb") as stream:
            yield from _iter_jsonl_stream(stream)

    return read


# ---- base prompts

_STOPWORDS = frozenset(
    "the a an and or of to in on for with is are was be it this that what how why which who you your i me my we can do "
    "does please write give make describe explain tell list about from as at by if".split()
)


def base_id(text: str) -> str:
    return "b" + hashlib.blake2b(" ".join(words(text)).encode(), digest_size=8).hexdigest()


def adapt_if_multi(row: dict) -> tuple[str, str] | str:
    """(source id, base prompt) or a drop reason: the single user turn with the row's constraint sentences cut out."""
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 1 or not isinstance(messages[0], dict):
        return "unparseable"
    text = messages[0].get("content")
    if not isinstance(text, str) or messages[0].get("role") != "user":
        return "unparseable"
    for sentence in str(row.get("constraint") or "").split("\t"):
        sentence = sentence.strip()
        if not sentence:
            continue
        if sentence not in text:
            return "constraint_not_stripped"
        text = text.replace(sentence, " ")
    return str(row.get("key")), text.strip()


def adapt_dolly(row: dict, index: int) -> tuple[str, str] | str:
    instruction = row.get("instruction")
    if not isinstance(instruction, str):
        return "unparseable"
    context = (row.get("context") or "").strip()
    text = instruction.strip() + (f"\n\n{context}" if context else "")
    return f"dolly-{index}", text


def prompt_filter(text: str, cfg: BuildConfig) -> str | None:
    """The drop reason of a base prompt, None when it is kept."""
    if len(text) < cfg.min_prompt_chars:
        return "too_short"
    if len(text) > cfg.max_prompt_chars:
        return "too_long"
    if cfg.drop_code and "```" in text:
        return "code"
    if text.rstrip().endswith(":"):
        return "open_ended"  # a few-shot prompt whose task was the cut constraint, or a prompt cut off mid-request
    letters = [c for c in text if c.isalpha()]
    if not letters or sum(c.isascii() for c in letters) / len(letters) < cfg.min_ascii_letter_share:
        return "not_english"
    tokens = words(text)
    needed = cfg.min_stopwords if len(tokens) >= 8 else 1
    if sum(t in _STOPWORDS for t in tokens) < needed:
        return "not_english"
    return None


def read_base_prompts(name: str, reader: RowReader, cfg: BuildConfig, limit: int | None) -> tuple[list[dict], dict[str, Any]]:
    kept: list[dict] = []
    counts: Counter = Counter()
    rows_read = 0
    for index, row in enumerate(reader()):
        if limit is not None and index >= limit:
            break
        rows_read += 1
        adapted = adapt_if_multi(row) if name == "if_multi" else adapt_dolly(row, index)
        if isinstance(adapted, str):
            counts[adapted] += 1
            continue
        source_id, text = adapted
        text = text.strip()
        reason = prompt_filter(text, cfg)
        if reason:
            counts[reason] += 1
            continue
        counts["kept"] += 1
        kept.append({"base_id": base_id(text), "source": name, "source_id": source_id, "prompt": text})
    return kept, {"rows_read": rows_read, "counts": {r: counts.get(r, 0) for r in DROP_REASONS}, "kept": counts["kept"]}


# ---- decontamination


def benchmark_prompts(name: str, reader: RowReader) -> list[dict]:
    return [{"benchmark": name, "key": str(row.get("key")), "prompt": row["prompt"]} for row in reader()]


def benchmark_index(prompts: list[dict], cfg: BuildConfig) -> dict[int, list[str]]:
    """9-gram hash -> benchmark items holding it, boilerplate (in more than decontam_max_df prompts) removed."""
    index: dict[int, list[str]] = {}
    for item in prompts:
        for h in ngram_hashes(item["prompt"], cfg.decontam_ngram):
            index.setdefault(h, []).append(f"{item['benchmark']}:{item['key']}")
    return {h: refs for h, refs in index.items() if len(set(refs)) <= cfg.decontam_max_df}


def contamination(text: str, index: dict[int, list[str]], cfg: BuildConfig) -> dict[str, int]:
    """Benchmark item -> 9-grams it shares with the text."""
    shared: Counter = Counter()
    for h in ngram_hashes(text, cfg.decontam_ngram):
        for ref in set(index.get(h, ())):
            shared[ref] += 1
    return dict(shared)


# ---- constraints: templates, kwargs samplers and compatibility

_WORDS = (
    "river balance quiet signal garden lantern harvest journey marble canvas orbit ladder compass thunder velvet meadow "
    "crystal anchor beacon cottage feather horizon island jungle kettle lemon mirror needle orchard pepper puzzle rocket "
    "saddle shadow spiral tunnel violin whistle window yellow zephyr basket candle desert engine forest glacier hammer "
    "insect jacket kingdom ladder magnet napkin ocean pebble quartz ribbon silver temple umbrella valley wagon "
    "blanket cactus dolphin emerald falcon gravel helmet ivory jasmine kitten lobster mango nectar oyster parrot quilt "
    "raven salmon tomato tulip walnut breeze copper ember fabric goblet honey igloo jigsaw koala lily maple noodle olive "
    "pillow radish spruce thistle unicorn vessel willow"
).split()
_WORDS = tuple(dict.fromkeys(_WORDS))
_END_PHRASES = (
    "Is there anything else I can help with?",
    "Let me know if you have additional questions",
    "That is all I have to say",
    "Any other questions?",
    "I hope this helps",
)
_PHRASES = (
    "the early bird catches the worm",
    "actions speak louder than words",
    "every cloud has a silver lining",
    "knowledge is the key to success",
    "time and tide wait for no one",
)
_POSTSCRIPTS = ("P.S.", "P.P.S")
_SPLITTERS = ("Section", "SECTION", "Part", "PART")


@dataclass(frozen=True)
class ConstraintSpec:
    templates: tuple[str, ...]
    sample: Callable[[random.Random, "Context"], dict]
    tags: frozenset[str] = frozenset()
    blocks: frozenset[str] = frozenset()


# At most one constraint per exclusive tag in a question; a constraint's `blocks` tags may not appear on another.
EXCLUSIVE_TAGS = frozenset({"case", "layout", "start", "end", "length", "sentences", "letters", "repetition"})


class Context:
    """Per-question sampling state: keywords are drawn without replacement and never from the base prompt's words."""

    def __init__(self, rng: random.Random, prompt: str):
        self.rng = rng
        self.prompt = prompt
        present = set(words(prompt))
        self.pool = [w for w in _WORDS if w not in present]
        rng.shuffle(self.pool)

    def word(self) -> str:
        return self.pool.pop()

    def words(self, n: int) -> list[str]:
        return [self.word() for _ in range(n)]


def _rel(rng: random.Random) -> str:
    return rng.choice(("at least", "less than"))


def _count_kwargs(rng: random.Random, c: Context) -> dict:
    relation = _rel(rng)
    return {
        "keyword": c.word(),
        "relation": relation,
        "frequency": rng.randint(2, 5) if relation == "at least" else rng.randint(2, 4),
    }


def _number_words(rng: random.Random, c: Context) -> dict:
    relation = _rel(rng)
    return {"relation": relation, "num_words": rng.randint(80, 400) if relation == "at least" else rng.randint(60, 250)}


def _number_sentences(rng: random.Random, c: Context) -> dict:
    relation = _rel(rng)
    return {"relation": relation, "num_sentences": rng.randint(4, 12) if relation == "at least" else rng.randint(4, 10)}


def _letter_frequency(rng: random.Random, c: Context) -> dict:
    relation = _rel(rng)
    if relation == "at least":
        return {"letter": rng.choice("etaoinsr"), "let_relation": relation, "let_frequency": rng.randint(10, 40)}
    return {"letter": rng.choice("qzxj"), "let_relation": relation, "let_frequency": rng.randint(3, 8)}


def _letter_counting(rng: random.Random, c: Context) -> dict:
    relation = _rel(rng)
    return {"relation": relation, "N": rng.randint(200, 800) if relation == "at least" else rng.randint(400, 1200)}


def _capital_frequency(rng: random.Random, c: Context) -> dict:
    relation = _rel(rng)
    return {
        "capital_relation": relation,
        "capital_frequency": rng.randint(3, 12) if relation == "at least" else rng.randint(3, 8),
    }


def _nth_paragraph(rng: random.Random, c: Context) -> dict:
    n = rng.randint(2, 5)
    return {"num_paragraphs": n, "nth_paragraph": rng.randint(1, n), "first_word": c.word()}


def _none(rng: random.Random, c: Context) -> dict:
    return {}


_F = frozenset
WHOLE_BLOCKS = _F({"decor", "start", "end", "sentences", "sentword", "kwpos", "ps", "layout"})
CONSTRAINTS: dict[str, ConstraintSpec] = {
    "keywords:existence": ConstraintSpec(
        ("Include the keywords {keywords} in the response.", "Your answer must mention each of these words: {keywords}."),
        lambda r, c: {"keywords": c.words(r.randint(1, 3))},
        _F({"kw"}),
    ),
    "keywords:frequency": ConstraintSpec(
        (
            "In your response, the word {keyword} should appear {relation} {frequency} times.",
            "Use the word {keyword} {relation} {frequency} times in your answer.",
        ),
        _count_kwargs,
        _F({"kw", "kwcount"}),
    ),
    "keywords:forbidden_words": ConstraintSpec(
        ("Do not include the keywords {forbidden_words} in the response.", "Avoid these words entirely: {forbidden_words}."),
        lambda r, c: {"forbidden_words": c.words(r.randint(1, 4))},
        _F({"kw"}),
    ),
    "keywords:letter_frequency": ConstraintSpec(
        (
            "In your response, the letter {letter} should appear {let_relation} {let_frequency} times.",
            "Make sure the letter {letter} occurs {let_relation} {let_frequency} times in your reply.",
        ),
        _letter_frequency,
        _F({"letters"}),
    ),
    "length_constraints:number_sentences": ConstraintSpec(
        ("Your response should contain {relation} {num_sentences} sentences.", "Write {relation} {num_sentences} sentences."),
        _number_sentences,
        _F({"sentences", "length"}),
    ),
    "length_constraints:number_paragraphs": ConstraintSpec(
        (
            "There should be {num_paragraphs} paragraphs. Paragraphs are separated with the markdown divider: ***",
            "Write exactly {num_paragraphs} paragraphs and separate them with the markdown divider ***.",
        ),
        lambda r, c: {"num_paragraphs": r.randint(2, 5)},
        _F({"layout"}),
    ),
    "length_constraints:number_words": ConstraintSpec(
        ("Answer with {relation} {num_words} words.", "Your reply should be {relation} {num_words} words long."),
        _number_words,
        _F({"length"}),
    ),
    "length_constraints:nth_paragraph_first_word": ConstraintSpec(
        (
            "There should be {num_paragraphs} paragraphs. Paragraphs and only paragraphs are separated with each other by "
            "two new lines. Paragraph {nth_paragraph} must start with the word {first_word}.",
            "Write {num_paragraphs} paragraphs separated by blank lines, and begin paragraph number {nth_paragraph} with "
            "the word {first_word}.",
        ),
        _nth_paragraph,
        _F({"layout"}),
    ),
    "detectable_content:number_placeholders": ConstraintSpec(
        (
            "The response must contain at least {num_placeholders} placeholders in square brackets, such as [address].",
            "Include at least {num_placeholders} placeholders written in square brackets, like [name].",
        ),
        lambda r, c: {"num_placeholders": r.randint(1, 4)},
        _F({"decor"}),
    ),
    "detectable_content:postscript": ConstraintSpec(
        (
            "At the end of your response, please explicitly add a postscript starting with {postscript_marker}",
            "Finish with a postscript that begins with {postscript_marker}",
        ),
        lambda r, c: {"postscript_marker": r.choice(_POSTSCRIPTS)},
        _F({"end", "ps"}),
    ),
    "detectable_format:number_bullet_lists": ConstraintSpec(
        (
            "Your answer must contain exactly {num_bullets} bullet points. Use markdown bullet points such as: * point",
            "Include exactly {num_bullets} markdown bullet points (lines starting with * or -) in your answer.",
        ),
        lambda r, c: {"num_bullets": r.randint(2, 6)},
        _F({"decor"}),
    ),
    "detectable_format:number_highlighted_sections": ConstraintSpec(
        (
            "Highlight at least {num_highlights} sections in your answer with markdown, i.e. *highlighted section*.",
            "Mark at least {num_highlights} parts of your answer as highlighted with markdown, like *this part*.",
        ),
        lambda r, c: {"num_highlights": r.randint(1, 4)},
        _F({"decor"}),
    ),
    "detectable_format:multiple_sections": ConstraintSpec(
        (
            "Your response must have {num_sections} sections. Mark the beginning of each section with {section_spliter} X, "
            "such as: {section_spliter} 1.",
            "Split your answer into {num_sections} sections, each starting with {section_spliter} followed by its number.",
        ),
        lambda r, c: {"section_spliter": r.choice(_SPLITTERS), "num_sections": r.randint(2, 5)},
        _F({"layout", "casefixed"}),
    ),
    "detectable_format:json_format": ConstraintSpec(
        (
            "Entire output should be wrapped in JSON format. You can use markdown ticks such as ```.",
            "Give your whole answer as a JSON object; markdown code ticks are allowed.",
        ),
        _none,
        _F({"layout", "whole"}),
        WHOLE_BLOCKS | {"comma"},
    ),
    "detectable_format:title": ConstraintSpec(
        (
            "Your answer must contain a title, wrapped in double angular brackets, such as <<poem of joy>>.",
            "Give your answer a title in double angular brackets, for example <<my title>>.",
        ),
        _none,
        _F({"decor"}),
    ),
    "combination:two_responses": ConstraintSpec(
        (
            "Give two different responses. Responses and only responses should be separated by 6 asterisk symbols: ******.",
            "Write two distinct answers, separated only by a line of six asterisks (******).",
        ),
        _none,
        _F({"layout"}),
        _F({"start", "end"}),
    ),
    "combination:repeat_prompt": ConstraintSpec(
        (
            "First repeat the request word for word without change, then give your answer (do not say anything before "
            "repeating the request; the request to repeat does not include these instructions).",
            "Begin by copying the request above exactly as written (without these instructions), then answer it.",
        ),
        lambda r, c: {"prompt_to_repeat": c.prompt},
        _F({"start"}),
        _F({"case", "comma", "dot", "excl", "whole", "length", "sentences", "letters", "layout", "repetition"}),
    ),
    "startend:end_checker": ConstraintSpec(
        (
            "Finish your response with this exact phrase: {end_phrase} No other words should follow this phrase.",
            "End your answer with the exact phrase {end_phrase} and nothing after it.",
        ),
        lambda r, c: {"end_phrase": r.choice(_END_PHRASES)},
        _F({"end"}),
    ),
    "change_case:capital_word_frequency": ConstraintSpec(
        (
            "In your response, words with all capital letters should appear {capital_relation} {capital_frequency} times.",
            "Use {capital_relation} {capital_frequency} words written in ALL CAPITAL letters.",
        ),
        _capital_frequency,
        _F({"case"}),
        _F({"casefixed"}),
    ),
    "change_case:english_capital": ConstraintSpec(
        (
            "Your entire response should be in English, and in all capital letters.",
            "Write your whole answer in English using only CAPITAL letters.",
        ),
        _none,
        _F({"case"}),
        _F({"casefixed"}),
    ),
    "change_case:english_lowercase": ConstraintSpec(
        (
            "Your entire response should be in English, and in all lowercase letters. No capital letters are allowed.",
            "Write your whole answer in lowercase letters only, with no capitals anywhere.",
        ),
        _none,
        _F({"case"}),
        _F({"casefixed"}),
    ),
    "punctuation:no_comma": ConstraintSpec(
        ("In your entire response, refrain from the use of any commas.", "Do not use a single comma in your answer."),
        _none,
        _F({"comma"}),
    ),
    "startend:quotation": ConstraintSpec(
        (
            "Wrap your entire response with double quotation marks.",
            "Put your whole answer inside one pair of double quotation marks.",
        ),
        _none,
        _F({"start", "end"}),
    ),
    "copy:repeat_phrase": ConstraintSpec(
        (
            "Repeat the phrase {phrase} exactly {small_n} times, transforming it slightly each time by replacing only one "
            "word in the center of the phrase.",
            "Use the phrase {phrase} {small_n} times in your answer, each time changing just one word in its middle.",
        ),
        lambda r, c: {"phrase": r.choice(_PHRASES), "small_n": r.randint(2, 4)},
        _F({"kw"}),
        _F({"repetition"}),
    ),
    "count:count_increment_word": ConstraintSpec(
        (
            "Include keyword {keyword1} once in your response, keyword {keyword2} twice in your response.",
            "Use the word {keyword1} exactly once and the word {keyword2} exactly twice.",
        ),
        lambda r, c: {"keyword1": c.word(), "keyword2": c.word()},
        _F({"kw", "kwcount"}),
    ),
    "count:count_unique": ConstraintSpec(
        ("Only use unique words in your response, no word should be repeated!", "Never use the same word twice in your answer."),
        _none,
        _F({"repetition"}),
        _F({"kwcount", "sentword", "repetition"}),
    ),
    "count:lowercase_counting": ConstraintSpec(
        (
            "In your response, all lowercase words should appear at most {N} times.",
            "No lowercase word may occur more than {N} times in your answer.",
        ),
        lambda r, c: {"N": r.randint(3, 6)},
        _F({"repetition"}),
        _F({"kwcount", "sentword"}),
    ),
    "detectable_format:bigram_wrapping": ConstraintSpec(
        (
            "Wrap every word bigram in double angular brackets, such as <<I am>> <<at home>> <<with my>> <<cute dog>>.",
            "Write your answer as word pairs, each pair inside double angular brackets, e.g. <<the sun>> <<is bright>>.",
        ),
        _none,
        _F({"layout", "whole"}),
        WHOLE_BLOCKS,
    ),
    "detectable_format:sentence_hyphens": ConstraintSpec(
        (
            "All sentences must be connected using hyphens, with no spaces between them.",
            "Join all your sentences with hyphens and leave no spaces around the hyphens.",
        ),
        _none,
        _F({"layout", "whole"}),
        WHOLE_BLOCKS | {"dot"},
    ),
    "detectable_format:square_brackets": ConstraintSpec(
        (
            "Enclose every word in your response within square brackets.",
            "Put every single word of your answer in [square brackets].",
        ),
        _none,
        _F({"layout", "whole"}),
        WHOLE_BLOCKS,
    ),
    "first_word:first_word_answer": ConstraintSpec(
        ("The first word of your response should be the word {first_word}.", "Start your answer with the word {first_word}."),
        lambda r, c: {"first_word": c.word()},
        _F({"start"}),
    ),
    "first_word:first_word_sent": ConstraintSpec(
        ("The first word of each sentence should be the word {first_word}.", "Begin every sentence with the word {first_word}."),
        lambda r, c: {"first_word": c.word()},
        _F({"sentences", "sentword"}),
    ),
    "keywords:exclude_word_harder": ConstraintSpec(
        ("Do not include keyword {keyword} in the response.", "The word {keyword} must not appear anywhere in your answer."),
        lambda r, c: {"keyword": c.word()},
        _F({"kw"}),
    ),
    "keywords:keyword_specific_position": ConstraintSpec(
        (
            "Include keyword {keyword} in the {n}-th sentence, as the {m}-th word of that sentence.",
            "Sentence number {n} of your answer must have the word {keyword} as its word number {m}.",
        ),
        lambda r, c: {"keyword": c.word(), "n": r.randint(1, 4), "m": r.randint(1, 6)},
        _F({"sentences", "kwpos"}),
    ),
    "keywords:no_adjacent_consecutive": ConstraintSpec(
        (
            "No two adjacent words can start with consecutive letters of the alphabet.",
            "Never let a word that starts with one letter be followed by a word starting with the next letter of the "
            "alphabet (such as 'a' then 'b').",
        ),
        _none,
    ),
    "keywords:palindrome": ConstraintSpec(
        (
            "Include a palindrome of at least five letters in your response.",
            "Use at least one palindrome word with five or more letters, such as level or radar.",
        ),
        _none,
        _F({"kw"}),
    ),
    "keywords:start_end": ConstraintSpec(
        (
            "Start and end your response with the same word (do not write anything after the last word, not even punctuation).",
            "Your answer must begin and end with the same word.",
        ),
        _none,
        _F({"start", "end", "sentword"}),
    ),
    "keywords:word_count_different_numbers": ConstraintSpec(
        ("In your response, the word {keyword} should appear {relation} {frequency} times.",),
        _count_kwargs,
        _F({"kw", "kwcount"}),
    ),
    "keywords:word_once": ConstraintSpec(
        ("In your response, the word {keyword} should appear exactly once.", "Use the word {keyword} once and only once."),
        lambda r, c: {"keyword": c.word()},
        _F({"kw"}),
    ),
    "last_word:last_word_answer": ConstraintSpec(
        (
            "The last word of your response should be the word {last_word}.",
            "End your answer with the word {last_word}.",
        ),
        lambda r, c: {"last_word": c.word()},
        _F({"end"}),
    ),
    "last_word:last_word_sent": ConstraintSpec(
        (
            "The last word of each sentence, before punctuation, should be the word {last_word}.",
            "End every sentence with the word {last_word}.",
        ),
        lambda r, c: {"last_word": c.word()},
        _F({"sentences", "sentword"}),
    ),
    "letters:letter_counting": ConstraintSpec(
        ("Answer with {relation} {N} letters.", "Your answer should contain {relation} {N} letters in total."),
        _letter_counting,
        _F({"length", "letters"}),
    ),
    "letters:letter_counting2": ConstraintSpec(
        ("In your response, the letter {letter} should appear {let_relation} {let_frequency} times.",),
        _letter_frequency,
        _F({"letters"}),
    ),
    "paragraphs:paragraphs": ConstraintSpec(
        ("There should be 2 paragraphs. Paragraphs are separated with the markdown divider: ***",),
        _none,
        _F({"layout"}),
    ),
    "paragraphs:paragraphs2": ConstraintSpec(
        (
            "There should be 2 paragraphs. Paragraphs and only paragraphs are separated with each other by two line breaks.",
            "Write exactly two paragraphs separated by one blank line.",
        ),
        _none,
        _F({"layout"}),
    ),
    "punctuation:punctuation_dot": ConstraintSpec(
        (
            "In your entire response, refrain from the use of . (i.e. dots) as punctuation and in general.",
            "Do not use any dots (.) anywhere in your answer.",
        ),
        _none,
        _F({"dot"}),
        _F({"sentences", "ps"}),
    ),
    "punctuation:punctuation_exclamation": ConstraintSpec(
        (
            "In your entire response, refrain from the use of ! (i.e. exclamation marks) as punctuation and in general.",
            "Do not use any exclamation marks in your answer.",
        ),
        _none,
        _F({"excl"}),
    ),
}
# Implemented by the reward but never generated: the copy family and constrained_response ask for no answer to the
# request (a fixed option or a copy), and counting_composition fixes about 18 words: none fits a content check.
NOT_GENERATED: dict[str, str] = {
    "copy:copy": "asks for a copy of the request, not an answer",
    "copy:copying_simple": "asks for a copy of the request, not an answer",
    "copy:copying_multiple": "asks for copies of the request, not an answer",
    "new:copy_span_idx": "asks for a span of the request, not an answer",
    "detectable_format:constrained_response": "the answer is a fixed option (no content to check)",
    "count:counting_composition": "fixes the answer at about 18 words",
}
GENERATED_CONSTRAINTS: tuple[str, ...] = tuple(sorted(CONSTRAINTS))
assert set(GENERATED_CONSTRAINTS) <= set(IMPLEMENTED_CONSTRAINTS), "every generated constraint must be implemented"
assert set(GENERATED_CONSTRAINTS) | set(NOT_GENERATED) == set(IMPLEMENTED_CONSTRAINTS)


def compatible(chosen: list[str], candidate: str) -> bool:
    new = CONSTRAINTS[candidate]
    for other_id in chosen:
        other = CONSTRAINTS[other_id]
        if (new.tags & other.tags & EXCLUSIVE_TAGS) or (new.blocks & other.tags) or (other.blocks & new.tags):
            return False
    return True


def _fmt(value: Any) -> Any:
    return "[" + ", ".join(f"'{v}'" for v in value) + "]" if isinstance(value, list) else value


def min_words_for(ids: list[str], kwargs_list: list[dict], default: int) -> int:
    """The content check's minimum words: the default, lowered when a constraint caps the answer's length."""
    minimum = default
    for instruction_id, k in zip(ids, kwargs_list):
        if instruction_id == "length_constraints:number_words" and k["relation"] == "less than":
            minimum = min(minimum, max(5, k["num_words"] * 2 // 5))
        elif instruction_id == "length_constraints:number_sentences" and k["relation"] == "less than":
            minimum = min(minimum, 4 * (k["num_sentences"] - 1))
        elif instruction_id == "letters:letter_counting" and k["relation"] == "less than":
            minimum = min(minimum, k["N"] // 8)
    return minimum


def pair(base: dict, rng: random.Random, cfg: BuildConfig, allowed: tuple[str, ...] | None = None) -> dict:
    """One question: the base prompt with 1..max_constraints compatible constraints (from allowed, default every constraint
    with a template), kwargs and phrasings from rng."""
    allowed = tuple(sorted(CONSTRAINTS)) if allowed is None else allowed
    context = Context(rng, base["prompt"])
    candidates = [i for i in allowed if i != "combination:repeat_prompt" or len(base["prompt"]) <= cfg.repeat_prompt_max_chars]
    rng.shuffle(candidates)
    want = rng.randint(1, cfg.max_constraints)
    ids: list[str] = []
    for candidate in candidates:
        if len(ids) == want:
            break
        if compatible(ids, candidate):
            ids.append(candidate)
    kwargs_list = [CONSTRAINTS[i].sample(rng, context) for i in ids]
    texts = [
        rng.choice(CONSTRAINTS[i].templates).format(**{k: _fmt(v) for k, v in kw.items()}) for i, kw in zip(ids, kwargs_list)
    ]
    # A repeated prompt names no kwargs in its text; every other instruction is appended in the drawn order.
    prompt = base["prompt"] + "\n\n" + " ".join(texts)
    spec = json.dumps({"base_id": base["base_id"], "ids": ids, "kwargs": kwargs_list, "prompt": prompt}, sort_keys=True)
    qid = "if-" + hashlib.blake2b(spec.encode(), digest_size=8).hexdigest()
    extra = {
        "id": qid,
        "base_id": base["base_id"],
        "instruction_ids": ids,
        "kwargs": kwargs_list,
        "content": {"min_words": min_words_for(ids, kwargs_list, cfg.min_words)},
    }
    return {
        "id": qid,
        "prompt": prompt,
        "base_id": base["base_id"],
        "source": base["source"],
        "source_id": base["source_id"],
        "instruction_ids": ids,
        "kwargs": kwargs_list,
        "extra": json.dumps(extra),
    }


def pairings(bases: Iterable[dict], seed: str | int, cfg: BuildConfig, per_prompt: int | None = None) -> list[dict]:
    """per_prompt questions per base prompt, each from its own rng seeded by (seed, base_id, index): a question does not
    depend on the other base prompts or their order."""
    per_prompt = cfg.pairings_per_prompt if per_prompt is None else per_prompt
    rows = []
    for base in sorted(bases, key=lambda b: b["base_id"]):
        for index in range(per_prompt):
            rows.append(pair(base, random.Random(f"{seed}:{base['base_id']}:{index}"), cfg))
    validate_if_rows([row["extra"] for row in rows])
    return rows


def fresh_pairings(
    bases: list[dict], seed: str | int, count: int, cfg: BuildConfig | None = None, reserved_only: bool = True
) -> list[dict]:
    """count new questions for the post-start pool, drawn with the tournament seed: base prompts in a seeded order (the
    reserved ones only by default: no public question uses them), each paired with seed-drawn constraints, kwargs and
    phrasings; past one question per base prompt the order repeats with new draws. Same bases, seed and count give the
    same rows, and a smaller count gives a prefix of a larger one."""
    cfg = cfg or BuildConfig()
    chosen = sorted((b for b in bases if b.get("reserved") or not reserved_only), key=lambda b: b["base_id"])
    if not chosen:
        return []
    random.Random(f"fresh:{seed}").shuffle(chosen)
    rows = []
    for k in range(count):
        base = chosen[k % len(chosen)]
        rows.append(pair(base, random.Random(f"fresh:{seed}:{base['base_id']}:{k // len(chosen)}"), cfg))
    validate_if_rows([row["extra"] for row in rows])
    return rows


def is_reserved(base: str, share: float) -> bool:
    return stable_hash("reserve:" + base) % 10_000 < int(share * 10_000)


def is_test(base: str, share: float) -> bool:
    return stable_hash("test:" + base) % 10_000 < int(share * 10_000)


# ---- build


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with open(path, "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)


def build(
    out: Path,
    cfg: BuildConfig,
    readers: dict[str, RowReader],
    benchmark_readers: dict[str, RowReader],
    source_info: dict[str, dict],
    limit: int | None = None,
    seed: str = PUBLIC_SEED,
) -> dict:
    """Run every step and write the outputs; returns the manifest."""
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    sources: dict[str, dict] = {}
    bases: dict[str, dict] = {}
    exact_duplicates = 0
    for name, reader in readers.items():
        kept, stats = read_base_prompts(name, reader, cfg, limit)
        duplicates = 0
        for base in kept:
            if base["base_id"] in bases:
                duplicates += 1
            else:
                bases[base["base_id"]] = base
        exact_duplicates += duplicates
        sources[name] = {**source_info.get(name, {}), **stats, "exact_duplicates": duplicates}

    bench: list[dict] = []
    bench_info = {}
    for name, reader in benchmark_readers.items():
        items = benchmark_prompts(name, reader)
        bench.extend(items)
        bench_info[name] = {**source_info.get(name, {}), "prompts": len(items)}
    index = benchmark_index(bench, cfg)

    decontam = []
    for bid in sorted(bases):
        shared = contamination(bases[bid]["prompt"], index, cfg)
        if shared:
            base = bases[bid]
            decontam.append({"base_id": bid, "source": base["source"], "source_id": base["source_id"], "matches": shared})
    for row in decontam:
        del bases[row["base_id"]]

    for bid, base in bases.items():
        base["reserved"] = is_reserved(bid, cfg.reserve_share)
    public = [b for b in bases.values() if not b["reserved"]]
    questions = pairings(public, seed, cfg)
    test = [q for q in questions if is_test(q["base_id"], cfg.test_share)]
    train = [q for q in questions if not is_test(q["base_id"], cfg.test_share)]

    _write_jsonl(out / "train.jsonl", train)
    _write_jsonl(out / "test.jsonl", test)
    _write_jsonl(out / "base_prompts.jsonl", (bases[b] for b in sorted(bases)))
    _write_jsonl(out / "decontamination.jsonl", decontam)

    rows_read = sum(s["rows_read"] for s in sources.values())
    dropped = {r: sum(s["counts"][r] for s in sources.values()) for r in DROP_REASONS}
    kept_total = sum(s["kept"] for s in sources.values())
    reserved = sum(b["reserved"] for b in bases.values())
    counts = {
        "rows_read": rows_read,
        "dropped_by_filter": dropped,
        "after_filters": kept_total,
        "exact_duplicates": exact_duplicates,
        "decontaminated": len(decontam),
        "base_prompts": len(bases),
        "reserved_base_prompts": reserved,
        "public_base_prompts": len(public),
        "questions": len(questions),
        "train": len(train),
        "test": len(test),
    }
    accounting_ok = (
        rows_read == sum(dropped.values()) + kept_total
        and kept_total == exact_duplicates + len(decontam) + len(bases)
        and len(bases) == reserved + len(public)
        and len(questions) == len(public) * cfg.pairings_per_prompt
        and len(questions) == len(train) + len(test)
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seconds": round(time.time() - started, 1),
        "seed": seed,
        "config": dataclasses.asdict(cfg),
        "limit_per_source": limit,
        "sources": sources,
        "benchmarks": {**bench_info, "boilerplate_free_ngrams": len(index)},
        "counts": counts,
        "accounting_ok": accounting_ok,
        "constraints": {
            "implemented": list(IMPLEMENTED_CONSTRAINTS),
            "generated": list(GENERATED_CONSTRAINTS),
            "not_generated": NOT_GENERATED,
            "skipped": SKIPPED_CONSTRAINTS,
            "question_counts": dict(sorted(Counter(i for q in questions for i in q["instruction_ids"]).items())),
            "per_question": dict(sorted(Counter(str(len(q["instruction_ids"])) for q in questions).items())),
        },
        "reward_version": REWARD_VERSION,
        "files": {},
    }
    for name in OUTPUT_FILES:
        manifest["files"][name] = {"sha256": _sha256(out / name), "bytes": (out / name).stat().st_size}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


# ---- CLI


def _pairs(values: list[str]) -> dict[str, str]:
    out = {}
    for value in values:
        name, _, rest = value.partition("=")
        if not rest:
            raise SystemExit(f"expected NAME=VALUE, got {value!r}")
        out[name] = rest
    return out


def _add_config_args(parser: argparse.ArgumentParser) -> None:
    for f in dataclasses.fields(BuildConfig):
        flag = "--" + f.name.replace("_", "-")
        if isinstance(f.default, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            parser.add_argument(flag, type=type(f.default), default=f.default)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sources", default=",".join(DEFAULT_SOURCES), help="comma list: " + ", ".join(SOURCES))
    parser.add_argument("--limit", type=int, help="raw rows read per source (a sample build)")
    parser.add_argument("--seed", default=PUBLIC_SEED, help="seed of the public pairings")
    parser.add_argument("--revision", action="append", default=[], help="NAME=SHA pins a source or benchmark")
    parser.add_argument("--source-path", action="append", default=[], help="NAME=PATH reads a local copy")
    parser.add_argument("--fresh-from", type=Path, help="base_prompts.jsonl: write fresh pairings instead of building")
    parser.add_argument("--fresh-seed", help="the tournament seed of the fresh pairings")
    parser.add_argument("--fresh-count", type=int, default=2000)
    parser.add_argument("--fresh-all", action="store_true", help="draw from every base prompt, not only the reserved")
    _add_config_args(parser)
    args = parser.parse_args(argv)
    cfg = BuildConfig(**{f.name: getattr(args, f.name) for f in dataclasses.fields(BuildConfig)})

    if args.fresh_from:
        if not args.fresh_seed:
            parser.error("--fresh-from needs --fresh-seed")
        with open(args.fresh_from) as f:
            bases = [json.loads(line) for line in f if line.strip()]
        rows = fresh_pairings(bases, args.fresh_seed, args.fresh_count, cfg, reserved_only=not args.fresh_all)
        args.out.mkdir(parents=True, exist_ok=True)
        _write_jsonl(args.out / "fresh_questions.jsonl", rows)
        print(json.dumps({"fresh_questions": len(rows), "requested": args.fresh_count}))
        return 0 if len(rows) == args.fresh_count else 1

    names = [n.strip() for n in args.sources.split(",") if n.strip()]
    unknown = [n for n in names if n not in SOURCES]
    if unknown:
        parser.error(f"unknown sources {unknown}")
    pins, local = _pairs(args.revision), _pairs(args.source_path)
    readers, bench_readers, info = {}, {}, {}
    for name, spec, target in [(n, SOURCES[n], readers) for n in names] + [(n, s, bench_readers) for n, s in BENCHMARKS.items()]:
        if name in local:
            target[name] = local_reader(spec, local[name])
            info[name] = {"dataset": spec.dataset, "path": spec.path, "revision": pins.get(name), "local_path": local[name]}
        else:
            revision = pins.get(name) or hf_revision(spec.dataset)
            target[name] = remote_reader(spec, revision)
            info[name] = {"dataset": spec.dataset, "path": spec.path, "revision": revision}
    manifest = build(args.out, cfg, readers, bench_readers, info, limit=args.limit, seed=args.seed)
    print(json.dumps({"counts": manifest["counts"], "per_question": manifest["constraints"]["per_question"]}, indent=1))
    if not manifest["accounting_ok"]:
        print("ERROR: manifest counts do not add up", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
