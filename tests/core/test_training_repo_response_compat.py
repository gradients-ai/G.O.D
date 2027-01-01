from core.models.payload_models import TrainingRepoResponse


OLD = {"github_repo": "https://github.com/o/r", "commit_hash": "a" * 40, "github_token": None, "requested_datasets": None}


def test_response_has_no_answers_fields():
    r = TrainingRepoResponse(**OLD)
    assert set(r.model_dump()) == set(OLD)


def test_a_miner_still_sending_the_old_answers_fields_parses_and_they_are_ignored():
    r = TrainingRepoResponse(
        **OLD,
        answers_sha256="b" * 64,
        answers_url="https://x.example/a.json",
        stage_answers={"maths": {"answers_sha256": "b" * 64, "answers_url": "https://x.example/m.json"}},
    )
    assert set(r.model_dump()) == set(OLD)
