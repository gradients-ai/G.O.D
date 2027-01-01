"""The IF question set builder: base prompts x constraint templates, 9-gram decontamination against the IF benchmarks,
train/test/manifest files with hashes, and fresh pairings for the post-start pool. No network: sources are in-memory."""

import hashlib
import json
import random

import pytest

from ops.tools.side_tournament import build_if_dataset as b
from validator.tasks.rewards.if_checks import IMPLEMENTED_CONSTRAINTS
from validator.tasks.rewards.if_checks import UnknownConstraintError
from validator.tasks.rewards.if_checks import if_constraints_reward


TOPICS = [
    f"{a} {n}" for a in ("red", "tall", "quiet", "old", "busy", "green") for n in ("bridge", "market", "school", "farm", "mill")
]
PLANTED = (
    "Write a detailed essay about the migration patterns of arctic terns across the southern ocean during the long "
    "winter months and explain why scientists study them"
)
BOILERPLATE = "Your entire response should be in English, and in all capital letters."


def prompt(topic: str) -> str:
    return f"Please explain how the {topic} works in a small town and why the people there care about it so much."


def if_multi_rows() -> list[dict]:
    rows = []
    for i, topic in enumerate(TOPICS):
        constraint = "Do not use any commas in your response."
        rows.append(
            {"key": f"k{i}", "messages": [{"role": "user", "content": f"{prompt(topic)} {constraint}"}], "constraint": constraint}
        )
    rows.append({"key": "planted", "messages": [{"role": "user", "content": PLANTED + "."}], "constraint": ""})
    rows.append({"key": "bad", "messages": "not a list", "constraint": ""})
    rows.append({"key": "cut", "messages": [{"role": "user", "content": "Tell me about the sea."}], "constraint": "Missing."})
    return rows


def dolly_rows() -> list[dict]:
    return [
        {"instruction": "What is the history of the lighthouse on the rocky northern coast?", "context": ""},
        {"instruction": "Summarise this text for me in your own words please.", "context": "The mill was built in 1820."},
        {"instruction": "Hi", "context": ""},  # too short
        {"instruction": prompt(TOPICS[0]), "context": ""},  # exact duplicate of an if_multi base prompt
    ]


def bench() -> dict:
    ifeval = [
        {"key": "1", "prompt": f"{PLANTED}. {BOILERPLATE}"},
        {"key": "2", "prompt": f"Write a poem about the moon over the sleepy harbour at night. {BOILERPLATE}"},
        {"key": "3", "prompt": f"Describe a walk through an autumn forest full of colour and sound. {BOILERPLATE}"},
    ]
    ifbench = [{"key": "9", "prompt": "List three facts about volcanoes that most children would find surprising and fun."}]
    return {"ifeval": lambda: iter(ifeval), "ifbench": lambda: iter(ifbench)}


def run_build(tmp_path, **cfg):
    readers = {"if_multi": lambda: iter(if_multi_rows()), "dolly": lambda: iter(dolly_rows())}
    config = b.BuildConfig(**{"reserve_share": 0.2, "test_share": 0.2, **cfg})
    manifest = b.build(tmp_path, config, readers, bench(), {"if_multi": {"revision": "abc"}})
    return manifest, config


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class TestDecontamination:
    def test_a_planted_benchmark_prompt_is_dropped_and_listed(self, tmp_path):
        manifest, _ = run_build(tmp_path)
        decontam = read_jsonl(tmp_path / "decontamination.jsonl")
        assert [(d["source"], d["source_id"]) for d in decontam] == [("if_multi", "planted")]
        assert "ifeval:1" in decontam[0]["matches"]
        assert manifest["counts"]["decontaminated"] == 1
        texts = [r["prompt"] for name in ("train.jsonl", "test.jsonl", "base_prompts.jsonl") for r in read_jsonl(tmp_path / name)]
        assert texts and not any("arctic terns" in t for t in texts)

    def test_boilerplate_ngrams_do_not_decontaminate(self):
        cfg = b.BuildConfig()
        prompts = [{"benchmark": "ifeval", "key": str(i), "prompt": f"Topic number {i} here. {BOILERPLATE}"} for i in range(3)]
        index = b.benchmark_index(prompts, cfg)
        assert b.contamination(f"Tell me about trains. {BOILERPLATE}", index, cfg) == {}
        cfg_loose = b.BuildConfig(decontam_max_df=5)
        assert b.contamination(BOILERPLATE, b.benchmark_index(prompts, cfg_loose), cfg_loose)

    def test_a_short_overlap_is_kept(self):
        cfg = b.BuildConfig()
        index = b.benchmark_index(
            [{"benchmark": "ifbench", "key": "9", "prompt": "one two three four five six seven eight nine"}], cfg
        )
        assert b.contamination("one two three four five six seven eight", index, cfg) == {}
        assert b.contamination("zero one two three four five six seven eight nine ten", index, cfg) == {"ifbench:9": 1}


class TestBuild:
    def test_files_and_manifest_hashes(self, tmp_path):
        manifest, _ = run_build(tmp_path)
        on_disk = json.loads((tmp_path / "manifest.json").read_text())
        assert on_disk == manifest
        assert set(manifest["files"]) == set(b.OUTPUT_FILES)
        for name, info in manifest["files"].items():
            data = (tmp_path / name).read_bytes()
            assert info == {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        assert manifest["accounting_ok"]
        assert manifest["sources"]["if_multi"]["revision"] == "abc"
        assert manifest["benchmarks"]["ifeval"]["prompts"] == 3 and manifest["benchmarks"]["ifbench"]["prompts"] == 1

    def test_counts_add_up(self, tmp_path):
        manifest, _ = run_build(tmp_path)
        counts = manifest["counts"]
        assert counts["rows_read"] == len(if_multi_rows()) + len(dolly_rows())
        assert counts["dropped_by_filter"]["unparseable"] == 1
        assert counts["dropped_by_filter"]["constraint_not_stripped"] == 1
        assert counts["dropped_by_filter"]["too_short"] == 1
        assert counts["exact_duplicates"] == 1
        train, test = read_jsonl(tmp_path / "train.jsonl"), read_jsonl(tmp_path / "test.jsonl")
        assert counts["train"] == len(train) and counts["test"] == len(test) and train and test
        assert counts["questions"] == counts["public_base_prompts"] == len(train) + len(test)
        assert 0 < counts["reserved_base_prompts"] < counts["base_prompts"]

    def test_the_source_constraint_is_cut_from_the_base_prompt(self, tmp_path):
        run_build(tmp_path)
        bases = read_jsonl(tmp_path / "base_prompts.jsonl")
        assert not any("commas in your response" in base["prompt"] for base in bases if base["source"] == "if_multi")

    def test_train_test_and_reserved_do_not_share_base_prompts(self, tmp_path):
        run_build(tmp_path)
        train = {r["base_id"] for r in read_jsonl(tmp_path / "train.jsonl")}
        test = {r["base_id"] for r in read_jsonl(tmp_path / "test.jsonl")}
        reserved = {r["base_id"] for r in read_jsonl(tmp_path / "base_prompts.jsonl") if r["reserved"]}
        assert not (train & test) and not (train & reserved) and not (test & reserved)

    def test_rows_carry_what_the_reward_reads_and_only_implemented_constraints(self, tmp_path):
        run_build(tmp_path)
        for r in read_jsonl(tmp_path / "train.jsonl") + read_jsonl(tmp_path / "test.jsonl"):
            extra = json.loads(r["extra"])
            assert extra["id"] == r["id"] and r["id"].startswith("if-")
            assert extra["instruction_ids"] == r["instruction_ids"] and extra["kwargs"] == r["kwargs"]
            assert 1 <= len(r["instruction_ids"]) <= 3 and len(set(r["instruction_ids"])) == len(r["instruction_ids"])
            assert set(r["instruction_ids"]) <= set(b.GENERATED_CONSTRAINTS) <= set(IMPLEMENTED_CONSTRAINTS)
            assert r["prompt"].startswith(
                next(x["prompt"] for x in read_jsonl(tmp_path / "base_prompts.jsonl") if x["base_id"] == r["base_id"])
            )
            assert if_constraints_reward([""], extra_data=[r["extra"]]) == [0.0]

    def test_the_build_is_deterministic(self, tmp_path):
        first, _ = run_build(tmp_path / "a")
        second, _ = run_build(tmp_path / "b")
        for name in b.OUTPUT_FILES:
            assert first["files"][name] == second["files"][name]


class TestPairings:
    def bases(self, n=40, reserved_every=2) -> list[dict]:
        topics = [f"{t} {i}" for i in range(n // len(TOPICS) + 1) for t in TOPICS][:n]
        return [
            {
                "base_id": b.base_id(prompt(t)),
                "source": "x",
                "source_id": str(i),
                "prompt": prompt(t),
                "reserved": i % reserved_every == 0,
            }
            for i, t in enumerate(topics)
        ]

    def test_every_generated_constraint_is_compatible_and_sampled_validly(self):
        cfg = b.BuildConfig()
        rows = b.pairings(self.bases(), "s", cfg, per_prompt=30)
        seen = {i for r in rows for i in r["instruction_ids"]}
        assert seen == set(b.GENERATED_CONSTRAINTS)
        for r in rows:
            for k, other in enumerate(r["instruction_ids"]):
                assert b.compatible([x for j, x in enumerate(r["instruction_ids"]) if j != k], other)

    def test_fresh_pairings_use_reserved_prompts_and_are_a_prefix(self):
        bases = self.bases()
        reserved = {x["base_id"] for x in bases if x["reserved"]}
        small = b.fresh_pairings(bases, "tournament-seed", 10)
        large = b.fresh_pairings(bases, "tournament-seed", 50)
        assert large[:10] == small and len(large) == 50
        assert {r["base_id"] for r in large} == reserved  # past one per base prompt the order repeats with new draws
        assert b.fresh_pairings(bases, "other-seed", 10) != small
        assert {r["base_id"] for r in b.fresh_pairings(bases, "s", 40, reserved_only=False)} == {x["base_id"] for x in bases}

    def test_an_unknown_constraint_id_raises_when_rows_are_built(self, monkeypatch):
        spec = b.ConstraintSpec(("Do something new.",), lambda r, c: {})
        monkeypatch.setattr(b, "CONSTRAINTS", {"new:not_implemented": spec})
        with pytest.raises(UnknownConstraintError):
            b.pairings(self.bases(4), "s", b.BuildConfig(), per_prompt=1)
        row = b.pair(self.bases(1)[0], random.Random(0), b.BuildConfig())
        with pytest.raises(UnknownConstraintError):
            b.validate_if_rows([row["extra"]])

    def test_length_caps_lower_the_content_minimum(self):
        assert b.min_words_for(["length_constraints:number_words"], [{"relation": "less than", "num_words": 60}], 30) == 24
        assert b.min_words_for(["length_constraints:number_words"], [{"relation": "at least", "num_words": 60}], 30) == 30


class TestCli:
    def test_main_reads_local_copies(self, tmp_path):
        data = tmp_path / "data"
        data.mkdir()
        paths = {}
        for name, rows in (
            ("if_multi", if_multi_rows()),
            ("dolly", dolly_rows()),
            ("ifeval", [{"key": 1, "prompt": f"{PLANTED}."}]),
            ("ifbench", [{"key": "9", "prompt": "List facts about volcanoes."}]),
        ):
            paths[name] = data / f"{name}.jsonl"
            paths[name].write_text("".join(json.dumps(r) + "\n" for r in rows))
        out = tmp_path / "out"
        argv = ["--out", str(out), "--revision", "if_multi=abc"]
        for name, path in paths.items():
            argv += ["--source-path", f"{name}={path}"]
        assert b.main(argv) == 0
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["counts"]["decontaminated"] == 1
        assert manifest["sources"]["if_multi"]["revision"] == "abc"

        fresh = tmp_path / "fresh"
        assert (
            b.main(
                ["--out", str(fresh), "--fresh-from", str(out / "base_prompts.jsonl"), "--fresh-seed", "7", "--fresh-count", "5"]
            )
            == 0
        )
        assert len(read_jsonl(fresh / "fresh_questions.jsonl")) == 5
