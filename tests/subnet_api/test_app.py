import asyncio
from contextlib import asynccontextmanager

import httpx
import pytest

from subnet_api.app import create_app
from subnet_api.settings import Settings


API_KEY = "validator-key-for-tests"
HOTKEY = "5F3sa2TJAWMqDhXG6jhV4N8ko9SxwGy8TpaNS1repo5EYjQX"
TASK_ID = "7f9c2c4e-3c1b-4d55-9a57-1f0f3b6c9b10"

TASK = {
    "is_organic": True,
    "task_id": TASK_ID,
    "status": "success",
    "model_id": "unsloth/Llama-3.2-3B-Instruct",
    "ds": "org/dataset",
    "account_id": "4d0b7a49-0c76-4f7e-9e0b-6c3e7a9f3d21",
    "hours_to_complete": 2,
    "created_at": "2026-10-01T00:00:00Z",
    "task_type": "DpoTask",
    "training_start_point": "default",
    "backend": "some-new-backend",
    "field_prompt": "prompt",
    "field_chosen": "chosen",
    "field_rejected": "rejected",
    "file_format": "hf",
    "result_model_name": None,
    "validator_secret_token": "must-not-leak",
}

DETAILS = {
    "tournament_id": "tourn_abc",
    "tournament_type": "text",
    "status": "completed",
    "base_winner_hotkey": HOTKEY,
    "winner_hotkey": HOTKEY,
    "diff_report": "internal",
    "participants": [
        {
            "hotkey": HOTKEY,
            "final_position": 1,
            "training_repo": "https://github.com/miner/private",
            "training_commit_hash": "abc123",
            "backup_repo": "private/backup",
        }
    ],
    "rounds": [],
    "final_scores": [{"hotkey": HOTKEY, "score": 1.0}],
    "text_tournament_weight": 0.5,
    "image_tournament_weight": 0.2,
}


class FakeValidator:
    def __init__(self) -> None:
        self.calls: list[httpx.Request] = []
        self.routes: dict[str, httpx.Response] = {}
        self.delay = 0.0

    def respond(self, path: str, status_code: int = 200, json=None) -> None:
        self.routes[path] = httpx.Response(status_code, json=json)

    async def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        if self.delay:
            await asyncio.sleep(self.delay)
        response = self.routes.get(request.url.path)
        if response is None:
            return httpx.Response(404, json={"detail": "Not Found"})
        return httpx.Response(response.status_code, content=response.content, headers=response.headers)


@asynccontextmanager
async def client(validator: FakeValidator, cache_seconds: float = 30):
    settings = Settings(validator_url="http://validator.test", validator_api_key=API_KEY, cache_seconds=cache_seconds)
    app = create_app(settings, transport=httpx.MockTransport(validator.handler))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api:
            yield api


@pytest.mark.asyncio
async def test_paths_are_rewritten_and_key_is_sent() -> None:
    validator = FakeValidator()
    validator.respond(
        f"/transfer/balance/{HOTKEY}",
        json={"coldkey": HOTKEY, "balance_rao": 5, "total_sent_rao": 5, "transfer_count": 1},
    )
    validator.respond("/v1/tournaments/latest/details", json={"text": DETAILS})
    async with client(validator) as api:
        balance = await api.get(f"/tournament/balance/{HOTKEY}")
        latest = await api.get("/tournament/latest/details")
    assert balance.status_code == 200 and balance.json()["balance_rao"] == 5
    assert latest.status_code == 200
    assert [c.url.path for c in validator.calls] == [f"/transfer/balance/{HOTKEY}", "/v1/tournaments/latest/details"]
    assert all(c.headers["authorization"] == f"Bearer {API_KEY}" for c in validator.calls)
    assert API_KEY not in balance.text + latest.text


@pytest.mark.asyncio
async def test_tournament_details_drop_private_participant_fields() -> None:
    validator = FakeValidator()
    validator.respond("/v1/tournaments/tourn_abc/details", json=DETAILS)
    async with client(validator) as api:
        response = await api.get("/tournament/tourn_abc/details")
    assert response.status_code == 200
    body = response.json()
    assert body["participants"] == [{"hotkey": HOTKEY, "eliminated_in_round_id": None, "final_position": 1}]
    assert "diff_report" not in body
    assert "private" not in response.text and "abc123" not in response.text


@pytest.mark.asyncio
async def test_audit_tasks_keep_type_fields_and_drop_unknown_ones() -> None:
    validator = FakeValidator()
    hotkey_task = TASK | {"hotkey_details": [{"hotkey": HOTKEY, "quality_score": 0.9, "repo": "org/model", "rank": 1}]}
    validator.respond("/auditing/tasks", json=[TASK, TASK | {"task_type": "SomeFutureTask"}])
    validator.respond(f"/auditing/tasks/{TASK_ID}", json=hotkey_task)
    async with client(validator) as api:
        listed = await api.get("/auditing/tasks", params={"limit": 5})
        single = await api.get(f"/auditing/tasks/{TASK_ID}")
    assert listed.status_code == 200
    dpo, future = listed.json()
    assert dpo["field_chosen"] == "chosen" and dpo["backend"] == "some-new-backend"
    assert future["task_type"] == "SomeFutureTask" and "field_chosen" not in future
    assert single.json()["hotkey_details"][0]["repo"] == "org/model"
    assert listed.headers.get("content-encoding") == "gzip"
    assert "must-not-leak" not in listed.text + single.text
    assert validator.calls[0].url.params["limit"] == "5"


@pytest.mark.asyncio
async def test_fees_and_weights_accept_responses_without_environment_fields() -> None:
    validator = FakeValidator()
    validator.respond("/tournament/fees", json={"text_tournament_fee_rao": 1, "image_tournament_fee_rao": 2})
    validator.respond(
        "/v1/performance/latest-tournament-weights",
        json={
            "burn_data": {
                "text_burn_proportion": 0.2,
                "image_burn_proportion": 0.3,
                "text_tournament_weight": 0.4,
                "image_tournament_weight": 0.5,
                "burn_weight": 0.1,
            },
            "text_top_miners": [{"hotkey": HOTKEY, "rank": 1, "weight": 0.4}],
            "image_top_miners": [],
        },
    )
    async with client(validator) as api:
        fees = await api.get("/tournament/fees")
        weights = await api.get("/v1/performance/latest-tournament-weights")
    assert fees.status_code == 200 and fees.json()["environment_tournament_fee_rao"] is None
    assert weights.status_code == 200 and weights.json()["text_top_miners"][0]["rank"] == 1


@pytest.mark.asyncio
async def test_tournament_schedule_routes_relay_public_fields_only() -> None:
    validator = FakeValidator()
    validator.respond(
        "/v1/tournaments/active",
        json={
            "text": {
                "tournament_id": "tourn_abc",
                "tournament_type": "text",
                "status": "active",
                "participants": [{"hotkey": HOTKEY, "training_repo": "https://github.com/miner/private"}],
                "created_at": "2026-11-16T00:00:00Z",
            },
            "image": None,
            "quant": {"tournament_id": "tourn_q", "tournament_type": "quant", "status": "active", "participants": []},
            "cascade": {"tournament_id": "tourn_c", "tournament_type": "cascade", "status": "active", "participants": []},
        },
    )
    validator.respond(
        "/v1/tournaments/next-dates",
        json={
            "text": {"tournament_type": "text", "tournament_status": "active", "current_round_number": 2, "interval_hours": 24},
            "image": {
                "tournament_type": "image",
                "tournament_status": "waiting",
                "next_start_date": "2026-11-20T14:00:00Z",
                "scheduled_day_of_week": 3,
                "scheduled_hour": 14,
                "scheduled_minute": 0,
            },
            "quant": {"tournament_type": "quant", "tournament_status": "waiting", "next_start_date": "2026-11-23T16:00:00Z"},
        },
    )
    validator.respond(
        "/v1/tournaments/history",
        json={
            "tournaments": [
                {
                    "tournament_id": "tourn_abc",
                    "tournament_type": "text",
                    "status": "completed",
                    "winner_hotkey": HOTKEY,
                    "created_at": "2026-11-10T00:00:00Z",
                    "diff_report": "internal",
                }
            ]
        },
    )
    async with client(validator) as api:
        active = await api.get("/tournament/active")
        next_dates = await api.get("/tournament/next-dates")
        history = await api.get("/tournament/history")

    assert [c.url.path for c in validator.calls] == [
        "/v1/tournaments/active",
        "/v1/tournaments/next-dates",
        "/v1/tournaments/history",
    ]
    assert active.status_code == 200
    assert active.json()["text"]["participants"] == [{"hotkey": HOTKEY}]
    assert active.json()["image"] is None and active.json()["environment"] is None
    assert next_dates.status_code == 200
    assert next_dates.json()["text"]["current_round_number"] == 2
    assert next_dates.json()["image"]["scheduled_hour"] == 14
    # Compression (quant) is passed through on both, not dropped.
    assert active.json()["quant"]["tournament_id"] == "tourn_q"
    assert active.json()["cascade"]["tournament_id"] == "tourn_c"
    assert next_dates.json()["quant"]["next_start_date"] == "2026-11-23T16:00:00Z"
    assert history.status_code == 200
    assert history.json()["tournaments"][0]["winner_hotkey"] == HOTKEY
    assert "private" not in active.text and "internal" not in history.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    ["/tournament/balance/not-a-key", "/auditing/tasks/not-a-uuid", "/auditing/tasks?limit=1000", "/tournament/bad%20id/details"],
)
async def test_bad_input_is_rejected_without_calling_validator(path: str) -> None:
    validator = FakeValidator()
    async with client(validator) as api:
        response = await api.get(path)
    assert response.status_code in (404, 422)
    assert validator.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("upstream", "expected"),
    [(404, 404), (400, 400), (401, 502), (403, 502), (500, 502), (503, 502)],
)
async def test_validator_errors_are_mapped(upstream: int, expected: int) -> None:
    validator = FakeValidator()
    validator.respond("/auditing/scores-url", upstream, json={"detail": "No scores url found"})
    async with client(validator) as api:
        response = await api.get("/auditing/scores-url")
    assert response.status_code == expected
    if expected >= 500:
        assert response.json() == {"detail": "Validator request failed"}


@pytest.mark.asyncio
async def test_unreachable_or_malformed_validator_returns_502() -> None:
    async def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    settings = Settings(validator_url="http://validator.test", validator_api_key=API_KEY)
    app = create_app(settings, transport=httpx.MockTransport(unreachable))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api:
            down = await api.get("/tournament/fees")
    assert down.status_code == 502

    validator = FakeValidator()
    validator.respond("/tournament/fees", json={"unexpected": True})
    async with client(validator) as api:
        malformed = await api.get("/tournament/fees")
    assert malformed.status_code == 502


@pytest.mark.asyncio
async def test_responses_are_cached_and_concurrent_misses_share_one_request() -> None:
    validator = FakeValidator()
    validator.delay = 0.05
    validator.respond("/tournament/fees", json={"text_tournament_fee_rao": 1, "image_tournament_fee_rao": 2})
    async with client(validator) as api:
        results = await asyncio.gather(*(api.get("/tournament/fees") for _ in range(10)))
        again = await api.get("/tournament/fees")
    assert all(r.status_code == 200 for r in [*results, again])
    assert len(validator.calls) == 1


@pytest.mark.asyncio
async def test_failures_are_not_cached() -> None:
    validator = FakeValidator()
    validator.respond("/tournament/fees", 500, json={})
    async with client(validator) as api:
        first = await api.get("/tournament/fees")
        validator.respond("/tournament/fees", json={"text_tournament_fee_rao": 1, "image_tournament_fee_rao": 2})
        second = await api.get("/tournament/fees")
    assert (first.status_code, second.status_code) == (502, 200)


def test_settings_require_validator_url_and_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VALIDATOR_URL", raising=False)
    monkeypatch.setenv("VALIDATOR_API_KEY", API_KEY)
    with pytest.raises(RuntimeError):
        Settings.from_env()
    monkeypatch.setenv("VALIDATOR_URL", "http://validator.test/")
    settings = Settings.from_env()
    assert settings.validator_url == "http://validator.test"
    assert API_KEY not in repr(settings)


def test_optional_settings_are_namespaced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VALIDATOR_URL", "http://validator.test")
    monkeypatch.setenv("VALIDATOR_API_KEY", API_KEY)
    monkeypatch.setenv("CACHE_SECONDS", "999")
    monkeypatch.setenv("SUBNET_API_CACHE_SECONDS", "5")
    monkeypatch.setenv("SUBNET_API_CORS_ORIGINS", "https://sn56.io, https://example.com")
    settings = Settings.from_env()
    assert settings.cache_seconds == 5
    assert settings.cors_origins == ("https://sn56.io", "https://example.com")


PAIRED = {
    "n_examples": 100,
    "n_decided": 80,
    "challenger_example_wins": 50,
    "boss_example_wins": 30,
    "win_rate": 0.625,
    "win_rate_lower_bound": 0.55,
    "mean_gap_nats": 0.02,
    "mean_gap_lower_bound": 0.01,
    "challenger_won": True,
    "is_draw": False,
    "reason": "won",
    "required_win_rate": 0.6,
    "required_mean_gap_nats": 0.01,
    "deadzone_nats": 0.005,
    "unit": "nats",
}
# A GRPO task's comparison: points of score, no dead zone, no win-rate test.
PAIRED_PASS_RATE = PAIRED | {"unit": "pass_rate", "deadzone_nats": 0.0, "required_win_rate": 0.0}


@pytest.mark.asyncio
async def test_tournament_details_pass_the_paired_detail_through() -> None:
    task = {
        "task_id": TASK_ID,
        "participant_scores": [],
        "paired_example_wins": {
            "hotkey_a": "a", "hotkey_b": "b", "hotkey_a_wins": 3, "hotkey_b_wins": 2, "ties": 1, "n_examples": 6,
            "deadzone_nats": 0.005, "internal": "dropped",
        },  # fmt: skip
        "boss_comparisons": [
            {"hotkey": "a", "outcome": "win", "paired": PAIRED},
            {"hotkey": "b", "outcome": "beyond", "paired": None},
            {"hotkey": "c", "outcome": "win", "paired": PAIRED_PASS_RATE},
            {"hotkey": "d", "outcome": "win", "paired": {k: v for k, v in PAIRED.items() if k != "unit"}},
        ],
    }
    round_ = {"round_id": "r1", "round_number": 1, "round_type": "knockout", "is_final_round": False, "status": "completed", "tasks": [task]}
    details = DETAILS | {
        "rounds": [round_],
        "boss_round_performance": [
            {
                "task_id": TASK_ID, "task_type": "InstructTextTask", "threshold_used": 0.01, "challenger_won": True,
                "paired_comparison": PAIRED,
            }
        ],
    }  # fmt: skip
    validator = FakeValidator()
    validator.respond("/v1/tournaments/tourn_abc/details", json=details)
    async with client(validator) as api:
        body = (await api.get("/tournament/tourn_abc/details")).json()

    served = body["rounds"][0]["tasks"][0]
    assert served["paired_example_wins"]["deadzone_nats"] == 0.005 and "internal" not in served["paired_example_wins"]
    assert served["paired_example_wins"]["unit"] == "nats"
    assert served["boss_comparisons"][0]["paired"] == PAIRED
    assert served["boss_comparisons"][1]["paired"] is None
    assert served["boss_comparisons"][2]["paired"] == PAIRED_PASS_RATE
    assert served["boss_comparisons"][3]["paired"] == PAIRED  # a comparison stored without a unit reads as nats
    assert body["boss_round_performance"][0]["paired_comparison"] == PAIRED


@pytest.mark.asyncio
async def test_tournament_details_pass_each_freeform_task_rule_through() -> None:
    nats = {
        "task_id": TASK_ID, "participant_scores": [], "task_type": "QuantFreeformTask", "penalty_unit": "nats",
        "knee": None, "cap": None, "penalty_curvature": None, "budget_nats": 0.04, "cap_nats": 0.08, "penalty_curvature_nats": 2500.0,
    }  # fmt: skip
    round_ = {"round_id": "r1", "round_number": 1, "round_type": "group", "is_final_round": False, "status": "completed", "tasks": [nats]}
    validator = FakeValidator()
    validator.respond("/v1/tournaments/tourn_abc/details", json=DETAILS | {"rounds": [round_]})
    async with client(validator) as api:
        body = (await api.get("/tournament/tourn_abc/details")).json()

    served = body["rounds"][0]["tasks"][0]
    assert {key: served[key] for key in nats if key not in ("task_id", "participant_scores", "task_type")} == {
        "penalty_unit": "nats", "knee": None, "cap": None, "penalty_curvature": None,
        "budget_nats": 0.04, "cap_nats": 0.08, "penalty_curvature_nats": 2500.0,
    }  # fmt: skip


@pytest.mark.asyncio
async def test_tournament_details_pass_the_place_shares_and_boss_head_to_heads_through() -> None:
    details = DETAILS | {
        "place_shares": [
            {"position": 1, "hotkey": HOTKEY, "share": 0.675, "bonus_wins": 0},
            {"position": 2, "hotkey": "b", "share": 0.25, "bonus_wins": 3, "internal": "dropped"},
        ],
        "boss_head_to_heads": [{"hotkey": "b", "final_position": 2, "task_id": TASK_ID, "round_number": 1, "outcome": "win"}],
    }
    validator = FakeValidator()
    validator.respond("/v1/tournaments/tourn_abc/details", json=details)
    async with client(validator) as api:
        body = (await api.get("/tournament/tourn_abc/details")).json()

    assert body["place_shares"][1] == {
        "position": 2, "hotkey": "b", "share": 0.25, "bonus_wins": 3, "affine_bonus_wins": 0, "affine_prizes": 0,
    }  # fmt: skip
    assert body["boss_head_to_heads"] == [
        details["boss_head_to_heads"][0] | {"is_affine_task": False, "affine_top_scorer": False}
    ]


@pytest.mark.asyncio
async def test_tournament_details_pass_the_affine_task_prize_through() -> None:
    affine_row = {
        "hotkey": "d", "final_position": None, "task_id": TASK_ID, "round_number": 3, "outcome": "win",
        "is_affine_task": True, "affine_top_scorer": True,
    }  # fmt: skip
    details = DETAILS | {
        "place_shares": [
            {"position": 1, "hotkey": HOTKEY, "share": 0.75, "bonus_wins": 0},
            {"position": 2, "hotkey": "b", "share": 0.15, "bonus_wins": 3, "affine_bonus_wins": 1, "affine_prizes": 0},
            {"position": None, "hotkey": "d", "share": 0.10, "affine_prizes": 1},
        ],
        "boss_head_to_heads": [affine_row],
    }
    validator = FakeValidator()
    validator.respond("/v1/tournaments/tourn_abc/details", json=details)
    async with client(validator) as api:
        body = (await api.get("/tournament/tourn_abc/details")).json()

    assert body["boss_head_to_heads"] == [affine_row]
    assert body["place_shares"][1]["affine_bonus_wins"] == 1
    assert body["place_shares"][2] == {
        "position": None, "hotkey": "d", "share": 0.10, "bonus_wins": 0, "affine_bonus_wins": 0, "affine_prizes": 1,
    }  # fmt: skip


CASCADE = {
    "week_one": False,
    "boss_hotkey": "z",
    "boss_tournament_id": "tourn_prev",
    "stages": [
        {
            "round_number": 1,
            "stage": "if",
            "status": "published",
            "n_questions": 500,
            "start_model": {"repo": "start", "revision": None},
            "entrants": [{"hotkey": HOTKEY, "score": 0.8, "rank": 1, "advanced": True, "rejected": False, "answers_url": "x"}],
            "winner_hotkey": HOTKEY,
            "gates_passed": True,
            "gates": {"private": "detail"},
        }
    ],
    "final": {
        "challenger_hotkey": HOTKEY,
        "comparisons": [
            {"benchmark": "ifeval", "label": "IFEval", "delta": 0.02, "lower_bound": 0.004, "outcome": "win", "reason": "x"}
        ],
        "wins": 1,
        "needed": 3,
        "of": 5,
        "verdict": "pending",
    },
    "prize": {
        "emission_share": 0.2,
        "final": True,
        "places": [
            {"position": 1, "hotkey": HOTKEY, "share": 0.95, "bonus_wins": 0},
            {"position": 2, "hotkey": "b", "share": 0.15, "bonus_wins": 2},
        ],
        "of_total": 0.2,
    },
}


@pytest.mark.asyncio
async def test_tournament_details_pass_the_cascade_block_through_its_allowlist() -> None:
    details = DETAILS | {"tournament_type": "cascade", "cascade_tournament_weight": 0.2, "cascade": CASCADE}
    validator = FakeValidator()
    validator.respond("/v1/tournaments/tourn_abc/details", json=details)
    validator.respond("/v1/tournaments/latest/details", json={"cascade": details})
    async with client(validator) as api:
        body = (await api.get("/tournament/tourn_abc/details")).json()
        latest = (await api.get("/tournament/latest/details")).json()

    block = body["cascade"]
    assert body["cascade_tournament_weight"] == 0.2
    assert block["stages"][0]["entrants"][0] == {
        "hotkey": HOTKEY,
        "score": 0.8,
        "rank": 1,
        "advanced": True,
        "rejected": False,
    }
    assert "gates" not in block["stages"][0]
    assert block["final"]["comparisons"][0] == {
        "benchmark": "ifeval",
        "label": "IFEval",
        "challenger_score": None,
        "boss_score": None,
        "delta": 0.02,
        "lower_bound": 0.004,
        "outcome": "win",
        "crown_outcome": None,
    }
    assert block["prize"]["places"][1] == {
        "position": 2, "hotkey": "b", "share": 0.15, "bonus_wins": 2, "affine_bonus_wins": 0, "affine_prizes": 0,
    }  # fmt: skip
    assert block["prize"]["of_total"] == 0.2
    assert latest["cascade"]["cascade"]["boss_hotkey"] == "z"


@pytest.mark.asyncio
async def test_cascade_questions_are_streamed_with_the_validators_cache_headers() -> None:
    validator = FakeValidator()
    body = b'{"stage": "if", "questions": [{"id": "if-1", "prompt": "p", "extra": {}}], "n_questions": 1}'
    headers = {"content-type": "application/json", "etag": '"if-v"', "cache-control": "public, max-age=86400"}
    validator.routes["/v1/cascade/questions"] = httpx.Response(200, content=body, headers=headers)
    async with client(validator) as api:
        first = await api.get("/cascade/questions", params={"stage": "if"})
        second = await api.get("/cascade/questions", params={"stage": "if"})
        bad = await api.get("/cascade/questions", params={"stage": "r3"})

    assert first.status_code == 200 and first.json()["n_questions"] == 1
    assert first.headers["etag"] == '"if-v"' and "max-age" in first.headers["cache-control"]
    assert second.status_code == 200
    assert bad.status_code == 422
    assert [c.url.params["stage"] for c in validator.calls] == ["if", "if"]  # streamed, never cached here


@pytest.mark.asyncio
async def test_cascade_questions_pass_revalidation_and_errors_through() -> None:
    validator = FakeValidator()
    validator.routes["/v1/cascade/questions"] = httpx.Response(304, headers={"etag": '"if-v"'})
    async with client(validator) as api:
        not_modified = await api.get("/cascade/questions", params={"stage": "if"}, headers={"If-None-Match": '"if-v"'})
    assert not_modified.status_code == 304
    assert validator.calls[0].headers["if-none-match"] == '"if-v"'

    validator = FakeValidator()
    validator.respond("/v1/cascade/questions", status_code=503, json={"detail": "down"})
    async with client(validator) as api:
        failed = await api.get("/cascade/questions", params={"stage": "maths"})
    assert failed.status_code == 502


@pytest.mark.asyncio
async def test_cascade_pool_seeds_pass_through_and_a_404_before_completion_stays_a_404() -> None:
    seeds = {
        "tournament_id": "tourn_c",
        "stages": [{"stage": "if", "seed": "s" * 64, "build_id": None, "source_ref": "side-if:v1",
                    "pool_excluded_sha256": "e" * 64, "candidates_sha256": "c" * 64, "split_sizes": {"r1": 500},
                    "extra": "dropped"}],
    }  # fmt: skip
    validator = FakeValidator()
    validator.respond("/v1/cascade/pool-seeds", json=seeds)
    async with client(validator) as api:
        shown = await api.get("/cascade/pool-seeds", params={"tournament_id": "tourn_c"})
        bad = await api.get("/cascade/pool-seeds", params={"tournament_id": "../x"})
    assert shown.status_code == 200
    assert shown.json()["stages"][0]["seed"] == "s" * 64 and "extra" not in shown.json()["stages"][0]
    assert shown.json()["stages"][0]["candidates_sha256"] == "c" * 64
    assert bad.status_code == 422

    validator = FakeValidator()
    validator.respond("/v1/cascade/pool-seeds", status_code=404, json={"detail": "not completed"})
    async with client(validator) as api:
        hidden = await api.get("/cascade/pool-seeds", params={"tournament_id": "tourn_c"})
    assert hidden.status_code == 404


@pytest.mark.asyncio
async def test_cascade_stage_files_are_streamed_and_a_404_before_completion_stays_a_404() -> None:
    body = b'{"prompt": "p"}\n'
    headers = {"content-type": "application/octet-stream", "etag": '"if-v-questions"', "cache-control": "public"}
    validator = FakeValidator()
    validator.routes["/v1/cascade/stage-files"] = httpx.Response(200, content=body, headers=headers)
    params = {"tournament_id": "tourn_c", "stage": "if", "file": "questions"}
    async with client(validator) as api:
        served = await api.get("/cascade/stage-files", params=params)
        bad = [
            await api.get("/cascade/stage-files", params=params | {"file": "answers"}),
            await api.get("/cascade/stage-files", params=params | {"file": "train"}),
            await api.get("/cascade/stage-files", params=params | {"stage": "r3"}),
            await api.get("/cascade/stage-files", params=params | {"tournament_id": "../x"}),
        ]
    assert served.status_code == 200 and served.content == body and served.headers["etag"] == '"if-v-questions"'
    assert [r.status_code for r in bad] == [422, 422, 422, 422]
    assert [dict(c.url.params) for c in validator.calls] == [params]

    validator = FakeValidator()
    validator.respond("/v1/cascade/stage-files", status_code=404, json={"detail": "not completed"})
    async with client(validator) as api:
        hidden = await api.get("/cascade/stage-files", params=params)
    assert hidden.status_code == 404
