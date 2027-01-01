from core.models.payload_models import TrainingRepoResponse


OLD = {"github_repo": "https://github.com/o/r", "commit_hash": "a" * 40, "github_token": None, "requested_datasets": None}


def test_old_miner_response_still_parses():
    r = TrainingRepoResponse(**OLD)
    assert r.answers_sha256 is None and r.answers_url is None


def test_new_fields_parse():
    r = TrainingRepoResponse(**OLD, answers_sha256="b" * 64, answers_url="https://x.example/a.json")
    assert r.answers_sha256 == "b" * 64 and r.answers_url == "https://x.example/a.json"


def test_stage_answers_parse_and_are_left_out_when_unset():
    r = TrainingRepoResponse(
        **OLD, stage_answers={"maths": {"answers_sha256": "b" * 64, "answers_url": "https://x.example/m.json"}}
    )
    assert r.stage_answers["maths"].answers_url == "https://x.example/m.json"
    assert r.model_dump()["stage_answers"]["maths"]["answers_sha256"] == "b" * 64
    assert "stage_answers" not in TrainingRepoResponse(**OLD).model_dump()  # every other response is unchanged
    assert "stage_answers" not in TrainingRepoResponse(**OLD).model_dump_json()
