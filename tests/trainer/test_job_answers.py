"""A side tournament job's answers file: placed by its downloader in the job's own directory, mounted read-only in its
training container only, named in ANSWERS_PATH. A request without an answers url runs exactly as before."""

import os
from pathlib import Path

import pytest

import trainer.constants as cst
from core.models.dataset_models import FileFormat
from core.models.dataset_models import GrpoDatasetType
from core.models.payload_models import TrainerProxyRequest
from core.models.payload_models import TrainRequestText
from core.models.task_models import TaskType
from trainer import runtime
from trainer.containers import downloader
from trainer.job_answers import job_answers_host_dir
from trainer.job_answers import job_answers_volume
from trainer.job_checkpoints import JobCheckpointsError


TASK_ID = "0b1c2d3e-0000-4000-8000-000000000001"
HOTKEY_A = "5Aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
HOTKEY_B = "5Bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
ANSWERS_URL = "https://minio.example/side/answers.json?X-Amz-Signature=secret"


class FakeVolume:
    def __init__(self, mountpoint: Path):
        self.attrs = {"Mountpoint": str(mountpoint)}


class FakeContainer:
    name = "fake"
    status = "exited"

    def wait(self) -> dict:
        return {"StatusCode": 0}

    def logs(self) -> bytes:
        return b""

    def reload(self) -> None:
        return None

    def remove(self, force: bool = False, v: bool = False) -> None:
        return None


class FakeDockerClient:
    """Volumes live under root/<volume name>; `volumes.create` is recorded; every `containers.run` call is recorded."""

    def __init__(self, root: Path, existing: tuple[str, ...] = (cst.CHECKPOINTS_VOLUME_NAME, cst.CACHE_VOLUME_NAME)):
        self.root = root
        self.existing = set(existing)
        self.created: list[str] = []
        self.volumes = self
        self.containers = self
        self.runs: list[dict] = []

    def get(self, name: str) -> FakeVolume:
        if name not in self.existing:
            raise runtime.docker.errors.NotFound(f"no volume {name}")
        return FakeVolume(self.root / name)

    def create(self, name: str) -> FakeVolume:
        self.created.append(name)
        self.existing.add(name)
        (self.root / name).mkdir(exist_ok=True)
        return FakeVolume(self.root / name)

    def run(self, **kwargs) -> FakeContainer:
        self.runs.append(kwargs)
        return FakeContainer()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeDockerClient:
    fake = FakeDockerClient(tmp_path)
    for name in fake.existing:
        (tmp_path / name).mkdir()
    monkeypatch.setattr(runtime.docker, "from_env", lambda: fake)
    monkeypatch.setattr(runtime, "ensure_internal_network", lambda: None)
    monkeypatch.setattr(runtime, "stream_container_logs", lambda *args: None)
    return fake


def _answers_dir(client: FakeDockerClient, hotkey: str) -> Path:
    return client.root / cst.JOB_ANSWERS_VOLUME_NAME / TASK_ID / hotkey


async def _run_text(hotkey: str, with_answers: bool | None = None, side_stage: str | None = None) -> None:
    kwargs = {} if with_answers is None else {"with_answers": with_answers}
    if side_stage is not None:
        kwargs["side_stage"] = side_stage
    await runtime.run_trainer_container_text(
        task_id=TASK_ID,
        hotkey=hotkey,
        tag="tag",
        model="org/model",
        dataset="s3://bucket/train.json",
        dataset_type=GrpoDatasetType(),
        task_type=TaskType.GRPOTASK,
        file_format=FileFormat.S3,
        expected_repo_name="repo-1",
        hours_to_complete=1.0,
        **kwargs,
    )


def _download(answers_url: str | None = None, hotkey: str = HOTKEY_A):
    kwargs = {} if answers_url is None else {"answers_url": answers_url}
    return runtime.run_downloader_container(
        task_id=TASK_ID,
        model="org/model",
        dataset_url="s3://bucket/train.json",
        task_type=TaskType.GRPOTASK,
        hotkey=hotkey,
        file_format=FileFormat.S3,
        **kwargs,
    )


class TestNoAnswersUrl:
    def test_the_payload_has_no_answers_field(self):
        request = TrainRequestText(
            model="org/model",
            task_id=TASK_ID,
            hours_to_complete=2.0,
            dataset="s3://bucket/train.json",
            dataset_type=GrpoDatasetType(),
            file_format=FileFormat.S3,
        )
        proxy = TrainerProxyRequest(training_data=request, github_repo="https://github.com/miner/repo", gpu_ids=[0], hotkey="hk")

        assert "answers_url" not in request.model_dump()
        assert "answers_url" not in proxy.model_dump()["training_data"]
        assert "answers_url" not in proxy.model_dump_json()

    def test_the_downloader_runs_as_before_and_no_volume_is_created(self, client: FakeDockerClient):
        assert _download() == (0, None)

        [run] = client.runs
        assert run["volumes"] == {cst.CACHE_VOLUME_NAME: {"bind": "/cache", "mode": "rw"}}
        assert "--answers-url" not in run["command"]
        assert client.created == []

    async def test_the_training_container_mounts_and_env_are_unchanged(self, client: FakeDockerClient):
        await _run_text(HOTKEY_A)

        [run] = client.runs
        assert set(run["volumes"]) == {str(client.root / cst.CHECKPOINTS_VOLUME_NAME / TASK_ID / HOTKEY_A), cst.CACHE_VOLUME_NAME}
        assert cst.ANSWERS_PATH_ENV not in run["environment"]
        assert cst.SIDE_STAGE_ENV not in run["environment"]
        assert client.created == []


class TestAnswersUrl:
    def test_an_old_trainer_model_ignores_the_field(self):
        """A trainer built before the field parses the payload: TrainRequestText ignores unknown fields."""
        payload = {
            "model": "org/model",
            "task_id": TASK_ID,
            "hours_to_complete": 2.0,
            "dataset": "s3://bucket/train.json",
            "dataset_type": GrpoDatasetType().model_dump(),
            "file_format": "s3",
            "answers_url": ANSWERS_URL,
            "some_future_field": 1,
        }
        assert TrainRequestText.model_validate(payload).answers_url == ANSWERS_URL
        assert ANSWERS_URL not in repr(TrainRequestText.model_validate(payload))

    def test_the_downloader_mounts_only_the_jobs_answers_dir_read_write(self, client: FakeDockerClient):
        assert _download(ANSWERS_URL) == (0, None)

        [run] = client.runs
        assert run["volumes"] == {
            cst.CACHE_VOLUME_NAME: {"bind": "/cache", "mode": "rw"},
            str(_answers_dir(client, HOTKEY_A)): {"bind": cst.JOB_ANSWERS_DIR, "mode": "rw"},
        }
        command = run["command"]
        assert command[command.index("--answers-url") + 1] == ANSWERS_URL
        assert client.created == [cst.JOB_ANSWERS_VOLUME_NAME]

    async def test_the_training_container_sees_its_own_file_read_only_and_the_env_names_it(self, client: FakeDockerClient):
        await _run_text(HOTKEY_A, with_answers=True)

        [run] = client.runs
        assert run["volumes"][str(_answers_dir(client, HOTKEY_A))] == {"bind": cst.JOB_ANSWERS_DIR, "mode": "ro"}
        assert run["environment"][cst.ANSWERS_PATH_ENV] == cst.JOB_ANSWERS_FILE_PATH
        assert "--answers" not in " ".join(run["command"])
        assert cst.JOB_ANSWERS_FILE_PATH.startswith(cst.JOB_ANSWERS_DIR + "/")
        assert not cst.JOB_ANSWERS_DIR.startswith(cst.CACHE_ROOT_PATH)

    async def test_the_side_stage_is_named_in_the_env_only(self, client: FakeDockerClient):
        await _run_text(HOTKEY_A, with_answers=True, side_stage="if")

        [run] = client.runs
        assert run["environment"][cst.SIDE_STAGE_ENV] == "if"
        assert run["environment"][cst.ANSWERS_PATH_ENV] == cst.JOB_ANSWERS_FILE_PATH
        assert "if" not in run["command"] and "--side-stage" not in " ".join(run["command"])

    def test_the_side_stage_is_sent_only_when_given(self):
        fields = dict(
            model="org/model",
            task_id=TASK_ID,
            hours_to_complete=2.0,
            dataset="s3://bucket/train.json",
            dataset_type=GrpoDatasetType(),
            file_format=FileFormat.S3,
        )
        assert "side_stage" not in TrainRequestText(**fields).model_dump()
        assert "side_stage" not in TrainRequestText(**fields, side_stage=None).model_dump_json()
        assert TrainRequestText(**fields, side_stage="code").model_dump()["side_stage"] == "code"
        assert TrainRequestText.model_validate(TrainRequestText(**fields, side_stage="code").model_dump()).side_stage == "code"

    async def test_two_jobs_of_one_task_mount_different_answers_dirs(self, client: FakeDockerClient):
        await _run_text(HOTKEY_A, with_answers=True)
        await _run_text(HOTKEY_B, with_answers=True)

        mounts = [
            {source for source, spec in run["volumes"].items() if spec["bind"] == cst.JOB_ANSWERS_DIR} for run in client.runs
        ]
        assert mounts == [{str(_answers_dir(client, HOTKEY_A))}, {str(_answers_dir(client, HOTKEY_B))}]

    def test_a_path_like_hotkey_or_a_symlinked_dir_is_refused(self, client: FakeDockerClient, tmp_path: Path):
        with pytest.raises(JobCheckpointsError):
            job_answers_volume(client, TASK_ID, "../other", "ro")
        outside = tmp_path / "outside"
        outside.mkdir()
        task_dir = job_answers_host_dir(client, TASK_ID, HOTKEY_A).parent
        task_dir.mkdir(parents=True)
        os.symlink(outside, task_dir / HOTKEY_B)
        with pytest.raises(JobCheckpointsError):
            job_answers_host_dir(client, TASK_ID, HOTKEY_B)

    async def test_the_downloader_places_the_file_whole(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        dest = tmp_path / "answers" / "answers.json"
        seen: list[str] = []

        async def fake_download(url: str, save_path: str) -> str:
            seen.append(url)
            Path(save_path).write_text('[{"id": "q1", "answer": "42"}]')
            return save_path

        monkeypatch.setattr(downloader, "download_s3_file", fake_download)
        path = await downloader.download_job_answers(ANSWERS_URL, str(dest))

        assert path == str(dest)
        assert seen == [ANSWERS_URL]
        assert dest.read_text() == '[{"id": "q1", "answer": "42"}]'
        assert [p.name for p in dest.parent.iterdir()] == ["answers.json"]
        assert oct(dest.stat().st_mode & 0o777) == oct(downloader.CACHE_FILE_MODE)


class TestStartTrainingTask:
    """start_training_task hands the url to the downloader and the mount to the training container, and clears the job's
    answers directory before and after; without a url none of that happens."""

    @pytest.fixture
    def recorder(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict:
        rec: dict = {"downloads": [], "text": [], "cleared": [], "completed": []}

        async def _noop(*args, **kwargs):
            return None

        def download(**kwargs):
            rec["downloads"].append(kwargs)
            return 0, None

        async def run_text(**kwargs):
            rec["text"].append(kwargs)
            return FakeContainer()

        async def clear(client, job_dir):
            rec["cleared"].append(job_dir)

        async def complete(task_id, hotkey, success=True):
            rec["completed"].append(success)

        fake = FakeDockerClient(tmp_path)
        for name in fake.existing:
            (tmp_path / name).mkdir()
        monkeypatch.setattr(runtime.docker, "from_env", lambda: fake)
        monkeypatch.setattr(runtime, "create_volumes_if_dont_exist", _noop)
        monkeypatch.setattr(runtime, "run_downloader_container", download)
        monkeypatch.setattr(runtime, "pull_prebuilt_image", lambda image_ref, log_labels=None: ("tag", None))
        monkeypatch.setattr(runtime, "run_trainer_container_text", run_text)
        monkeypatch.setattr(runtime, "clear_job_checkpoints", clear)
        monkeypatch.setattr(runtime, "update_container_name", _noop)
        monkeypatch.setattr(runtime, "update_training_started_at", _noop)
        monkeypatch.setattr(runtime, "upload_repo_to_hf", _noop)
        monkeypatch.setattr(runtime, "log_task", _noop)
        monkeypatch.setattr(runtime, "complete_task", complete)
        rec["client"] = fake
        return rec

    @staticmethod
    def _request(answers_url: str | None, side_stage: str | None = None) -> TrainerProxyRequest:
        return TrainerProxyRequest(
            training_data=TrainRequestText(
                model="org/model",
                task_id=TASK_ID,
                hours_to_complete=1.0,
                expected_repo_name="repo-1",
                dataset="s3://bucket/train.json",
                dataset_type=GrpoDatasetType(),
                file_format=FileFormat.S3,
                answers_url=answers_url,
                side_stage=side_stage,
            ),
            github_repo="https://github.com/miner/repo",
            gpu_ids=[0],
            hotkey=HOTKEY_A,
            prebuilt_image="registry.example:5000/god/trainers@sha256:abc",
        )

    async def test_without_a_url_nothing_changes(self, recorder: dict):
        await runtime.start_training_task(self._request(None), "/repo")

        assert recorder["downloads"][0]["answers_url"] is None
        assert recorder["text"][0]["with_answers"] is False
        assert recorder["text"][0]["side_stage"] is None
        answers_root = recorder["client"].root / cst.JOB_ANSWERS_VOLUME_NAME
        assert not any(str(path).startswith(str(answers_root)) for path in recorder["cleared"])
        assert recorder["client"].created == []
        assert recorder["completed"] == [True]

    async def test_with_a_url_the_file_is_fetched_mounted_and_cleared(self, recorder: dict):
        await runtime.start_training_task(self._request(ANSWERS_URL), "/repo")

        answers_dir = _answers_dir(recorder["client"], HOTKEY_A)
        assert recorder["downloads"][0]["answers_url"] == ANSWERS_URL
        assert recorder["text"][0]["with_answers"] is True
        assert recorder["text"][0]["side_stage"] is None
        assert recorder["cleared"].count(answers_dir) == 2  # before the download and after the job
        assert recorder["completed"] == [True]

    async def test_the_side_stage_reaches_the_training_container(self, recorder: dict):
        await runtime.start_training_task(self._request(ANSWERS_URL, side_stage="maths"), "/repo")

        assert recorder["text"][0]["side_stage"] == "maths"
