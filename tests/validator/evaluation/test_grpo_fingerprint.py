import hashlib

import pytest

from core.models.reward_models import RewardFunction
from validator.evaluation.fingerprint import eval_set_fingerprint
from validator.evaluation.grpo_generation import GrpoEvalRow
from validator.evaluation.grpo_generation import generation_settings
from validator.evaluation.grpo_scoring import canonical_settings_json
from validator.evaluation.grpo_scoring import grpo_eval_set_fingerprint


SOURCE = "def reward(completions, **kwargs):\n    return [1.0 for _ in completions]\n"
FUNCTIONS = [RewardFunction(reward_func=SOURCE, reward_weight=1.0)]
ROWS = [
    GrpoEvalRow(prompt="Q1", extra='{"answer": "1"}', extra_raw='{"answer": "1"}'),
    GrpoEvalRow(prompt="Q2", extra='{"answer": "2"}', extra_raw='{"answer": "2"}'),
]
TEMPLATE_SHA = hashlib.sha256(b"template").hexdigest()


def _fingerprint(functions=FUNCTIONS, settings=None, system_prompt="Solve it.", template=TEMPLATE_SHA, rows=ROWS) -> str:
    return grpo_eval_set_fingerprint(functions, settings or generation_settings(), system_prompt, template, rows)


def test_is_32_hex_and_stable():
    assert len(_fingerprint()) == 32
    assert _fingerprint() == _fingerprint()


def test_construction_is_the_plan_parts_in_order():
    settings = generation_settings()
    parts = [
        f"reward_function={hashlib.sha256(SOURCE.encode()).hexdigest()}".encode(),
        b"weight=1.0",
        f"generation={canonical_settings_json(settings)}".encode(),
        b"system_prompt=Solve it.",
        f"chat_template={TEMPLATE_SHA}".encode(),
        b"Q1",
        b'{"answer": "1"}',
        b"Q2",
        b'{"answer": "2"}',
    ]

    assert _fingerprint() == eval_set_fingerprint(parts)


def test_changes_with_a_reward_functions_source_and_weight():
    other_source = [RewardFunction(reward_func=SOURCE.replace("1.0", "0.5"), reward_weight=1.0)]
    other_weight = [RewardFunction(reward_func=SOURCE, reward_weight=0.5)]

    assert len({_fingerprint(), _fingerprint(functions=other_source), _fingerprint(functions=other_weight)}) == 3


def test_function_order_matters():
    second = RewardFunction(reward_func=SOURCE.replace("1.0", "0.0"), reward_weight=0.0)

    assert _fingerprint(functions=[FUNCTIONS[0], second]) != _fingerprint(functions=[second, FUNCTIONS[0]])


@pytest.mark.parametrize(
    "field,value",
    [
        ("samples_per_prompt", 8),
        ("temperature", 0.7),
        ("top_p", 1.0),
        ("top_k", -1),
        ("max_new_tokens", 16384),
        ("enable_thinking", False),
        ("skip_special_tokens", True),
        ("seed_rule", "another rule"),
    ],
)
def test_changes_with_each_generation_setting(field, value):
    changed = generation_settings().model_copy(update={field: value})

    assert _fingerprint(settings=changed) != _fingerprint()


def test_changes_with_the_system_prompt_and_the_chat_template():
    assert _fingerprint(system_prompt="Other.") != _fingerprint()
    assert _fingerprint(system_prompt=None) != _fingerprint()
    assert _fingerprint(template="none") != _fingerprint()


def test_changes_with_row_order_a_prompt_and_the_extra_data():
    changed_extra = [ROWS[0].model_copy(update={"extra_raw": '{"answer": "3"}'}), ROWS[1]]
    changed_prompt = [ROWS[0].model_copy(update={"prompt": "Q1 "}), ROWS[1]]

    assert _fingerprint(rows=list(reversed(ROWS))) != _fingerprint()
    assert _fingerprint(rows=changed_extra) != _fingerprint()
    assert _fingerprint(rows=changed_prompt) != _fingerprint()
    assert _fingerprint(rows=ROWS[:1]) != _fingerprint()


def test_unchanged_by_stored_metadata_of_a_function():
    # Ids, flags and a stale stored hash are not the function's identity: its source is.
    stored = [
        RewardFunction(reward_func=SOURCE, reward_weight=1.0, reward_id="r-1", func_hash="stale", is_generic=True, is_manual=True)
    ]

    assert _fingerprint(functions=stored) == _fingerprint()


def test_changes_with_the_loop_rule():
    settings = generation_settings()
    rule = settings.loop_stop
    longer = settings.model_copy(update={"loop_stop": rule.model_copy(update={"ngram_tokens": rule.ngram_tokens + 1})})
    more = settings.model_copy(update={"loop_stop": rule.model_copy(update={"repeats": rule.repeats + 1})})
    none = settings.model_copy(update={"loop_stop": None})

    fingerprints = {_fingerprint(settings=s) for s in (settings, longer, more, none)}
    assert len(fingerprints) == 4


def test_changes_with_the_token_budget():
    settings = generation_settings()
    budget = settings.token_budget
    larger = settings.model_copy(
        update={"token_budget": budget.model_copy(update={"tokens_per_sample": budget.tokens_per_sample + 1})}
    )
    regrouped = settings.model_copy(update={"token_budget": budget.model_copy(update={"groups": budget.groups + 1})})
    none = settings.model_copy(update={"token_budget": None})

    fingerprints = {_fingerprint(settings=s) for s in (settings, larger, regrouped, none)}
    assert len(fingerprints) == 4
