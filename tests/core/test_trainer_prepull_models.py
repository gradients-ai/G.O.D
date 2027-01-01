import pytest
from pydantic import ValidationError

from core.models.payload_models import TRAINER_PREPULL_MAX_IMAGES
from core.models.payload_models import TrainerPrepullRequest
from core.models.payload_models import TrainerPrepullResponse
from core.models.payload_models import TrainerPrepullStatus


DIGEST = "0123456789abcdef" * 4


@pytest.mark.parametrize(
    "ref",
    [
        f"registry.example:5000/god/trainers@sha256:{DIGEST}",
        f"registry.example/god/trainers@sha256:{DIGEST}",
        f"10.0.0.7:5000/god/trainers@sha256:{DIGEST}",
    ],
)
def test_a_prebuilt_image_ref_is_accepted(ref):
    assert TrainerPrepullRequest(image_refs=[ref]).image_refs == [ref]


@pytest.mark.parametrize(
    "ref",
    [
        "registry.example:5000/god/trainers@sha256:abc",  # short digest
        f"registry.example:5000/god/trainers@sha256:{DIGEST.upper()}",
        f"registry.example:5000/god/trainers:latest@sha256:{DIGEST}",
        f"registry.example:5000/other/repo@sha256:{DIGEST}",
        "registry.example:5000/god/trainers:latest",
        f"god/trainers@sha256:{DIGEST}",  # no registry host
        f"https://registry.example/god/trainers@sha256:{DIGEST}",
        f"registry.example:5000/god/trainers@sha256:{DIGEST} --all",
        "",
    ],
)
def test_anything_else_is_rejected(ref):
    with pytest.raises(ValidationError):
        TrainerPrepullRequest(image_refs=[ref])


def test_at_most_80_refs():
    refs = [f"r{i}.example/god/trainers@sha256:{DIGEST}" for i in range(TRAINER_PREPULL_MAX_IMAGES + 1)]
    assert TRAINER_PREPULL_MAX_IMAGES == 80
    assert len(TrainerPrepullRequest(image_refs=refs[:-1]).image_refs) == 80
    with pytest.raises(ValidationError):
        TrainerPrepullRequest(image_refs=refs)


def test_duplicate_refs_are_collapsed():
    ref = f"registry.example/god/trainers@sha256:{DIGEST}"
    assert TrainerPrepullRequest(image_refs=[ref, ref]).image_refs == [ref]


def test_response_statuses_round_trip():
    payload = {"statuses": {"a": "queued", "b": "pulling", "c": "pulled", "d": "failed", "e": "skipped_disk"}}
    response = TrainerPrepullResponse.model_validate(payload)
    assert response.statuses["e"] == TrainerPrepullStatus.SKIPPED_DISK
    assert response.model_dump(mode="json") == payload
    with pytest.raises(ValidationError):
        TrainerPrepullResponse.model_validate({"statuses": {"a": "done"}})
