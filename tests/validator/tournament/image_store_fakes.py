"""In-memory stand-in for validator.db.sql.tournament_images: one row per (scope, source, variant), each with its age
(since created, and since last updated for the building-deadline query)."""

from types import SimpleNamespace

from validator.db.sql import tournament_images as images_sql
from validator.db.sql import tournaments as tournament_sql
from validator.tournament.models import TournamentImage
from validator.tournament.models import TournamentImageStatus


CONFIG = SimpleNamespace(psql_db=None)


class FakeImageStore:
    def __init__(self) -> None:
        self.rows: dict[tuple[str, str, str], TournamentImage] = {}
        self.age_hours: dict[tuple[str, str, str], float] = {}
        self.order: list[tuple[str, str, str]] = []  # insertion order stands in for created_at
        self.tournament_types: dict = {}  # scope -> TournamentType, for the scopes a test makes a tournament

    def install(self, monkeypatch) -> "FakeImageStore":
        for name in (
            "add_pending_images",
            "add_reused_image",
            "get_reusable_image",
            "get_scope_images",
            "get_latest_hotkey_image",
            "get_images_with_status",
            "get_image",
            "get_stale_building_images",
            "mark_image_ready",
            "mark_image_failed",
            "claim_rebuild",
            "release_rebuild",
            "record_rebuild",
        ):
            monkeypatch.setattr(images_sql, name, getattr(self, name))
        monkeypatch.setattr(tournament_sql, "get_tournament", self.get_tournament)
        return self

    async def get_tournament(self, tournament_id, _db):
        kind = self.tournament_types.get(tournament_id)
        return SimpleNamespace(tournament_type=kind) if kind is not None else None

    @staticmethod
    def _key(image: TournamentImage) -> tuple[str, str, str]:
        return image.scope, image.source, image.variant.value

    def put(self, image: TournamentImage, age_hours: float = 0.0) -> TournamentImage:
        key = self._key(image)
        if key not in self.rows:
            self.order.append(key)
        self.rows[key] = image
        self.age_hours[key] = age_hours
        return image

    def scope_rows(self, scope: str) -> list[TournamentImage]:
        return [self.rows[k] for k in self.order if k[0] == scope]

    async def add_pending_images(self, images, _db):
        for image in images:
            if self._key(image) not in self.rows:
                self.put(image)

    async def add_reused_image(self, image, donor, _db):
        if self._key(image) in self.rows:
            return False
        reused = image.model_copy(
            update={
                "status": TournamentImageStatus.READY,
                "image_ref": donor.image_ref,
                "reused_from_scope": donor.scope,
                "github_token": None,
            }
        )
        self.put(reused)
        return True

    async def get_reusable_image(self, source, variant, max_age_hours, _db):
        candidates = [
            self.rows[k]
            for k in reversed(self.order)
            if k[1] == source
            and k[2] == variant.value
            and self.rows[k].commit_hash is not None
            and self.rows[k].status != TournamentImageStatus.FAILED
            and self.rows[k].reused_from_scope is None
            and self.age_hours[k] < max_age_hours
        ]
        candidates.sort(key=lambda row: row.status != TournamentImageStatus.READY)
        return candidates[0] if candidates else None

    async def get_scope_images(self, scope, _db):
        return self.scope_rows(scope)

    async def get_latest_hotkey_image(self, hotkey, scope_prefix, variant, max_age_hours, _db):
        for k in reversed(self.order):
            row = self.rows[k]
            if (
                row.hotkey == hotkey
                and row.scope.startswith(scope_prefix)
                and k[2] == variant.value
                and self.age_hours[k] < max_age_hours
            ):
                return row
        return None

    async def get_images_with_status(self, status, _db):
        return [self.rows[k] for k in self.order if self.rows[k].status == status]

    async def get_image(self, scope, source, variant, _db):
        return self.rows.get((scope, source, variant.value))

    async def get_stale_building_images(self, max_age_seconds, _db):
        return [
            self.rows[k]
            for k in self.order
            if self.rows[k].status == TournamentImageStatus.BUILDING and self.age_hours[k] * 3600 > max_age_seconds
        ]

    async def mark_image_ready(self, image, image_ref, _db):
        key = self._key(image)
        self.rows[key] = self.rows[key].model_copy(update={"status": TournamentImageStatus.READY, "image_ref": image_ref})
        return True

    async def mark_image_failed(self, image, error, failure_class, _db):
        key = self._key(image)
        self.rows[key] = self.rows[key].model_copy(
            update={"status": TournamentImageStatus.FAILED, "error": error, "failure_class": failure_class}
        )
        return True

    async def claim_rebuild(self, image, error, _db):
        key = self._key(image)
        self.rows[key] = self.rows[key].model_copy(
            update={"rebuild_attempts": self.rows[key].rebuild_attempts + 1, "error": error}
        )
        return True

    async def release_rebuild(self, image, _db):
        key = self._key(image)
        self.rows[key] = self.rows[key].model_copy(update={"rebuild_attempts": image.rebuild_attempts})
        return True

    async def record_rebuild(self, image, build_number, _db):
        key = self._key(image)
        self.rows[key] = self.rows[key].model_copy(update={"build_number": build_number})
        self.age_hours[key] = 0.0
        return True
