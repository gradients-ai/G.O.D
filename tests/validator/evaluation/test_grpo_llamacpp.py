"""grpo_llamacpp: continuous batching over llama.cpp sequences, on a fake backend and a fake llama_cpp module.

What is graded must not depend on the engine: one sample per request in request order, the request's seed, the stops,
the loop rule, the token cap and the time limit, as grpo_vllm.VllmSampler applies them.
"""

import subprocess
import sys
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace

import pytest

import validator.evaluation.constants as vcst
from core.models.grpo_eval_models import GrpoLoopRule
from validator.evaluation import grpo_llamacpp
from validator.evaluation.grpo_generation import GrpoGenerationRequest
from validator.evaluation.grpo_generation import generation_settings


STOP = 7
SETTINGS = generation_settings().model_copy(update={"max_new_tokens": 6})


class FakeBackend:
    """A llama.cpp context stand-in. A sequence's tokens are scripted by its dist seed (default: 1, 2, 3, then STOP).

    It checks what llama.cpp would refuse or get wrong: batches over n_batch, positions that do not continue the
    sequence, a sample read from a batch index without logits, and a slot used before start or after release.
    """

    def __init__(self, scripts=None, n_slots=2, n_batch=8, n_vocab=100, clock=None):
        self.scripts = scripts or {}
        self.n_slots, self.n_batch, self.n_vocab = n_slots, n_batch, n_vocab
        self.clock = clock
        self.seeds: dict[int, int] = {}
        self.drawn: dict[int, int] = {}
        self.next_position: dict[int, int] = {}
        self.batches: list[list[tuple[int, int, int, bool]]] = []
        self.started: list[tuple[int, int]] = []
        self.released: list[int] = []

    def start(self, slot, seed, settings):
        assert slot not in self.seeds, f"slot {slot} started twice"
        self.seeds[slot], self.drawn[slot], self.next_position[slot] = seed, 0, 0
        self.started.append((slot, seed))

    def decode(self, tokens, positions, slots, logits):
        assert 0 < len(tokens) <= self.n_batch
        for position, slot in zip(positions, slots):
            assert position == self.next_position[slot], (slot, position, self.next_position[slot])
            self.next_position[slot] += 1
        self.batches.append(list(zip(tokens, positions, slots, logits)))
        if self.clock is not None:
            self.clock["now"] += 1

    def sample(self, slot, batch_index):
        token, _, batch_slot, wants_logits = self.batches[-1][batch_index]
        assert wants_logits and batch_slot == slot
        script = self.scripts.get(self.seeds[slot], [1, 2, 3, STOP])
        drawn = script[self.drawn[slot] % len(script)]
        self.drawn[slot] += 1
        return drawn

    def release(self, slot):
        del self.seeds[slot]
        self.released.append(slot)


class FakeDecoder:
    def decode(self, token_ids, skip_special_tokens=False):
        assert skip_special_tokens is SETTINGS.skip_special_tokens
        return "".join(f"<{token}>" for token in token_ids)


def _requests(n, prompt=(5, 6), seed0=600):
    return [
        GrpoGenerationRequest(row_index=i // 2, sample_index=i % 2, prompt_token_ids=list(prompt), seed=seed0 + i)
        for i in range(n)
    ]


def _generate(backend, requests, settings=SETTINGS, deadline_unix=None):
    return grpo_llamacpp.generate_samples(backend, FakeDecoder(), requests, settings, [STOP], deadline_unix)


def test_every_request_gets_one_sample_in_request_order_with_its_own_seed():
    backend = FakeBackend(scripts={601: [9, STOP], 603: [4, 4, 4, 4, 4, 4, 4]}, n_slots=2)
    requests = _requests(5)

    samples = _generate(backend, requests)

    assert [sample.text for sample in samples] == ["<1><2><3>", "<9>", "<1><2><3>", "<4>" * 6, "<1><2><3>"]
    # The stop token is counted but, as vLLM's detokenizer does, left out of the text.
    assert [sample.n_tokens for sample in samples] == [4, 2, 4, 6, 4]
    assert [sample.capped for sample in samples] == [False, False, False, True, False]
    assert sorted(seed for _, seed in backend.started) == [grpo_llamacpp.llama_seed(r.seed) for r in requests]
    # Five requests through two slots: a finished sample's slot takes the next request.
    assert len(backend.started) == 5 and {slot for slot, _ in backend.started} == {0, 1}
    assert len(backend.released) == 5 and backend.seeds == {}


def test_running_samples_go_first_and_a_long_prompt_is_fed_across_batches_with_logits_on_its_last_token():
    backend = FakeBackend(n_slots=2, n_batch=4)
    short = GrpoGenerationRequest(row_index=0, sample_index=0, prompt_token_ids=[5], seed=1)
    long = GrpoGenerationRequest(row_index=1, sample_index=0, prompt_token_ids=list(range(10, 20)), seed=2)

    samples = _generate(backend, [short, long])

    first, second, third = backend.batches[:3]
    # Batch 1: the short prompt (logits on it) and the first 3 tokens of the long one (no logits).
    assert [(t, p, s, lg) for t, p, s, lg in first] == [(5, 0, 0, True), (10, 0, 1, False), (11, 1, 1, False), (12, 2, 1, False)]
    # Batch 2: the short sample's sampled token first, then 3 more prompt tokens.
    assert second[0] == (1, 1, 0, True) and [entry[0] for entry in second[1:]] == [13, 14, 15]
    assert not any(entry[3] for entry in second[1:])
    assert third[0] == (2, 2, 0, True) and [entry[0] for entry in third[1:]] == [16, 17, 18]
    # The long prompt's last token carries the logits of its first sample.
    assert any(entry == (19, 9, 1, True) for entry in backend.batches[3])
    assert [sample.text for sample in samples] == ["<1><2><3>", "<1><2><3>"]


def test_a_looping_sample_stops_where_the_rule_fires_and_its_slot_is_freed():
    settings = SETTINGS.model_copy(update={"max_new_tokens": 100, "loop_stop": GrpoLoopRule(ngram_tokens=2, repeats=3)})
    backend = FakeBackend(scripts={600: [8, 9]}, n_slots=1)

    samples = _generate(backend, _requests(2), settings=settings)

    # 8 9 8 9 8 9: the bigram (8, 9) completes its third occurrence at token 6.
    assert (samples[0].looped, samples[0].capped, samples[0].n_tokens) == (True, False, 6)
    assert samples[0].text == "<8><9>" * 3
    assert samples[1].text == "<1><2><3>" and not samples[1].looped
    assert backend.released == [0, 0]


def test_without_a_loop_rule_a_repeating_sample_runs_to_the_cap():
    settings = SETTINGS.model_copy(update={"loop_stop": None})
    backend = FakeBackend(scripts={600: [8, 9]}, n_slots=1)

    (sample,) = _generate(backend, _requests(1), settings=settings)

    assert (sample.looped, sample.capped, sample.n_tokens) == (False, True, SETTINGS.max_new_tokens)


def test_at_the_time_limit_running_and_waiting_samples_are_kept_unfinished_in_place(monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr(grpo_llamacpp.time, "time", lambda: clock["now"])
    long = [4] * 50
    backend = FakeBackend(scripts={601: long, 602: long, 603: long}, n_slots=2, clock=clock)
    settings = SETTINGS.model_copy(update={"max_new_tokens": 100, "loop_stop": None})

    # One decode per second: sample 0 stops at the 4th, the limit falls after the 6th.
    samples = _generate(backend, _requests(4), settings=settings, deadline_unix=clock["now"] + 6)

    assert [(sample.unfinished, sample.capped) for sample in samples] == [(False, False)] + [(True, False)] * 3
    assert samples[0].text == "<1><2><3>"
    assert samples[3].n_tokens == 0 and samples[3].text == ""
    assert samples[1].n_tokens > 0
    assert backend.seeds == {}


def test_a_shard_that_finished_nothing_by_the_time_limit_fails(monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr(grpo_llamacpp.time, "time", lambda: clock["now"])
    backend = FakeBackend(scripts={600: [4] * 50}, n_slots=1, clock=clock)
    settings = SETTINGS.model_copy(update={"max_new_tokens": 100, "loop_stop": None})

    with pytest.raises(RuntimeError, match="no sample"):
        _generate(backend, _requests(1), settings=settings, deadline_unix=clock["now"] + 3)


def test_a_prompt_token_outside_the_files_vocabulary_is_refused_before_any_decode():
    backend = FakeBackend(n_vocab=10)

    with pytest.raises(ValueError, match="outside the file's vocabulary"):
        _generate(backend, _requests(1, prompt=(5, 10)))
    assert backend.batches == []


@pytest.mark.parametrize("seed", [0, 1, 0xFFFFFFFE, 0xFFFFFFFF, 0x1_0000_0000, 0xFFFF_FFFF_FFFF])
def test_a_seed_never_becomes_llama_cpps_random_seed(seed):
    reduced = grpo_llamacpp.llama_seed(seed)

    assert 0 <= reduced < grpo_llamacpp.LLAMA_DEFAULT_SEED
    assert reduced == grpo_llamacpp.llama_seed(seed)


def test_the_sampler_stops_on_the_input_models_eos_as_vllm_does():
    tokenizer = SimpleNamespace(eos_token_id=248046)
    sampler = grpo_llamacpp.LlamaCppSampler(backend=FakeBackend(), tokenizer=tokenizer)

    assert sampler.stop_token_ids([248044, 248046]) == [248044, 248046]
    assert sampler.stop_token_ids([3]) == [3, 248046]
    assert grpo_llamacpp.LlamaCppSampler(FakeBackend(), SimpleNamespace(eos_token_id=None)).stop_token_ids([3]) == [3]


class FakeLlamaCpp(ModuleType):
    """The llama_cpp calls LlamaCppBackend makes, recorded."""

    def __init__(self, decode_status=0):
        super().__init__("llama_cpp")
        self.calls: list[tuple] = []
        self.decode_status = decode_status
        self.model_params = SimpleNamespace(n_gpu_layers=0, load_mtp=True)
        self.context_params = SimpleNamespace(
            n_ctx=0, n_batch=0, n_ubatch=0, n_seq_max=0, kv_unified=True, n_rs_seq=1, no_perf=False
        )

    def __getattr__(self, name):
        if not name.startswith("llama_"):
            raise AttributeError(name)

        def call(*args):
            self.calls.append((name, *args))
            return self._returns(name, args)

        return call

    def _returns(self, name, args):
        if name == "llama_model_default_params":
            return self.model_params
        if name == "llama_context_default_params":
            return self.context_params
        if name == "llama_vocab_n_tokens":
            return 248320
        if name == "llama_batch_init":
            n = args[0]
            return SimpleNamespace(
                n_tokens=0, token=[0] * n, pos=[0] * n, n_seq_id=[0] * n, seq_id=[[0] for _ in range(n)], logits=[0] * n
            )
        if name == "llama_decode":
            return self.decode_status
        if name == "llama_sampler_sample":
            return 42
        if name.startswith("llama_sampler_init_"):
            return (name.removeprefix("llama_sampler_init_"), *args)
        return f"<{name}>"


@pytest.fixture
def fake_llama(monkeypatch):
    module = FakeLlamaCpp()
    monkeypatch.setitem(sys.modules, "llama_cpp", module)
    return module


def test_the_context_holds_one_full_length_kv_stream_per_slot_with_every_layer_on_the_gpu(fake_llama):
    backend = grpo_llamacpp.LlamaCppBackend("/m/model.gguf", max_model_len=1000, n_slots=4)

    assert (fake_llama.model_params.n_gpu_layers, fake_llama.model_params.load_mtp) == (-1, False)
    params = fake_llama.context_params
    assert (params.n_ctx, params.n_seq_max, params.kv_unified) == (4000, 4, False)
    assert (params.n_batch, params.n_ubatch) == (vcst.QUANT_LLAMACPP_N_BATCH, vcst.QUANT_LLAMACPP_N_BATCH)
    assert backend.n_vocab == 248320 and backend.n_slots == 4


def test_each_sequence_samples_top_k_then_top_p_then_temperature_then_its_seeded_draw(fake_llama):
    backend = grpo_llamacpp.LlamaCppBackend("/m/model.gguf", max_model_len=100, n_slots=2)

    backend.start(1, seed=12345, settings=SETTINGS)

    added = [call[2] for call in fake_llama.calls if call[0] == "llama_sampler_chain_add"]
    assert added == [("top_k", SETTINGS.top_k), ("top_p", SETTINGS.top_p, 1), ("temp", SETTINGS.temperature), ("dist", 12345)]
    # The slot's memory is cleared before it is used.
    assert ("llama_memory_seq_rm", "<llama_get_memory>", 1, -1, -1) in fake_llama.calls


def test_a_batch_is_written_token_by_token_and_a_failed_decode_raises(fake_llama):
    backend = grpo_llamacpp.LlamaCppBackend("/m/model.gguf", max_model_len=100, n_slots=2)

    backend.decode([5, 6, 9], [0, 1, 3], [0, 0, 1], [False, True, True])

    batch = backend._batch
    assert batch.n_tokens == 3
    assert (batch.token[:3], batch.pos[:3], batch.n_seq_id[:3], batch.logits[:3]) == ([5, 6, 9], [0, 1, 3], [1, 1, 1], [0, 1, 1])
    assert [ids[0] for ids in batch.seq_id[:3]] == [0, 0, 1]
    fake_llama.decode_status = 1
    with pytest.raises(RuntimeError, match="llama_decode returned 1"):
        backend.decode([5], [0], [0], [True])


def test_the_sampler_module_imports_no_llama_cpp_torch_or_vllm():
    script = (
        "import sys\n"
        "import validator.evaluation.grpo_llamacpp\n"
        "print(sorted(name for name in ('llama_cpp', 'torch', 'vllm', 'transformers') if name in sys.modules))\n"
    )
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run([sys.executable, "-c", script], cwd=root, capture_output=True, text=True, check=True)

    assert result.stdout.strip() == "[]"
