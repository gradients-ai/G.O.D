"""Rows of tournament_images: the trainer image built once per (scope, source, variant) before training."""

import validator.db.constants as cst
from validator.db.database import PSQLDB
from validator.tournament.models import ImageFailureClass
from validator.tournament.models import TournamentImage
from validator.tournament.models import TournamentImageStatus
from validator.tournament.models import TrainerImageVariant


_COLUMNS = (
    f"{cst.IMAGE_SCOPE}, {cst.IMAGE_SOURCE}, {cst.IMAGE_VARIANT}, {cst.IMAGE_REPO}, {cst.IMAGE_COMMIT_HASH}, "
    f"{cst.IMAGE_GITHUB_TOKEN}, {cst.IMAGE_HOTKEY}, {cst.IMAGE_STATUS}, {cst.IMAGE_BUILD_NUMBER}, "
    f"{cst.IMAGE_BUILD_ATTEMPTS}, {cst.IMAGE_REF}, {cst.IMAGE_ERROR}, {cst.IMAGE_REUSED_FROM_SCOPE}, {cst.IMAGE_DOCKERFILE}, "
    f"{cst.IMAGE_REBUILD_ATTEMPTS}, {cst.IMAGE_FAILURE_CLASS}, {cst.UPDATED_AT}"
)
_KEY = f"{cst.IMAGE_SCOPE} = $1 AND {cst.IMAGE_SOURCE} = $2 AND {cst.IMAGE_VARIANT} = $3"
_UNFINISHED = (TournamentImageStatus.PENDING.value, TournamentImageStatus.BUILDING.value)


def _row_to_image(row) -> TournamentImage:
    return TournamentImage(
        scope=row[cst.IMAGE_SCOPE],
        source=row[cst.IMAGE_SOURCE],
        variant=TrainerImageVariant(row[cst.IMAGE_VARIANT]),
        repo=row[cst.IMAGE_REPO],
        commit_hash=row[cst.IMAGE_COMMIT_HASH],
        github_token=row[cst.IMAGE_GITHUB_TOKEN],
        hotkey=row[cst.IMAGE_HOTKEY],
        status=TournamentImageStatus(row[cst.IMAGE_STATUS]),
        build_number=row[cst.IMAGE_BUILD_NUMBER],
        build_attempts=row[cst.IMAGE_BUILD_ATTEMPTS],
        image_ref=row[cst.IMAGE_REF],
        error=row[cst.IMAGE_ERROR],
        reused_from_scope=row[cst.IMAGE_REUSED_FROM_SCOPE],
        dockerfile=row[cst.IMAGE_DOCKERFILE],
        rebuild_attempts=row[cst.IMAGE_REBUILD_ATTEMPTS],
        failure_class=ImageFailureClass(row[cst.IMAGE_FAILURE_CLASS]) if row[cst.IMAGE_FAILURE_CLASS] else None,
        updated_at=row[cst.UPDATED_AT],
    )


async def add_pending_images(images: list[TournamentImage], psql_db: PSQLDB) -> None:
    """Add each image as pending unless a row with its key exists; existing rows are left as they are."""
    if not images:
        return
    async with await psql_db.connection() as connection:
        await connection.executemany(
            f"""
            INSERT INTO {cst.TOURNAMENT_IMAGES_TABLE} ({cst.IMAGE_SCOPE}, {cst.IMAGE_SOURCE}, {cst.IMAGE_VARIANT},
                {cst.IMAGE_REPO}, {cst.IMAGE_COMMIT_HASH}, {cst.IMAGE_GITHUB_TOKEN}, {cst.IMAGE_HOTKEY}, {cst.IMAGE_STATUS})
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            ON CONFLICT ({cst.IMAGE_SCOPE}, {cst.IMAGE_SOURCE}, {cst.IMAGE_VARIANT}) DO NOTHING
            """,
            [
                (i.scope, i.source, i.variant.value, i.repo, i.commit_hash, i.github_token, i.hotkey, i.status.value)
                for i in images
            ],
        )


async def add_reused_image(image: TournamentImage, donor: TournamentImage, psql_db: PSQLDB) -> bool:
    """Add `image` as ready with the donor's image_ref, unless a row with its key exists. True when it was added."""
    async with await psql_db.connection() as connection:
        result = await connection.execute(
            f"""
            INSERT INTO {cst.TOURNAMENT_IMAGES_TABLE} ({cst.IMAGE_SCOPE}, {cst.IMAGE_SOURCE}, {cst.IMAGE_VARIANT},
                {cst.IMAGE_REPO}, {cst.IMAGE_COMMIT_HASH}, {cst.IMAGE_HOTKEY}, {cst.IMAGE_STATUS}, {cst.IMAGE_REF},
                {cst.IMAGE_REUSED_FROM_SCOPE})
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
            ON CONFLICT ({cst.IMAGE_SCOPE}, {cst.IMAGE_SOURCE}, {cst.IMAGE_VARIANT}) DO NOTHING
            """,
            image.scope,
            image.source,
            image.variant.value,
            image.repo,
            image.commit_hash,
            image.hotkey,
            TournamentImageStatus.READY.value,
            donor.image_ref,
            donor.scope,
        )
    return result.endswith(" 1")


async def get_reusable_image(
    source: str, variant: TrainerImageVariant, max_age_hours: float, psql_db: PSQLDB
) -> TournamentImage | None:
    """A recent image of this source and variant built in any scope, to serve another scope: one built from a pinned
    commit (never the default branch), not failed, not itself reused, created within max_age_hours. A ready one first."""
    async with await psql_db.connection() as connection:
        row = await connection.fetchrow(
            f"""
            SELECT {_COLUMNS} FROM {cst.TOURNAMENT_IMAGES_TABLE}
            WHERE {cst.IMAGE_SOURCE} = $1 AND {cst.IMAGE_VARIANT} = $2
              AND {cst.IMAGE_COMMIT_HASH} IS NOT NULL
              AND {cst.IMAGE_STATUS} != $3
              AND {cst.IMAGE_REUSED_FROM_SCOPE} IS NULL
              AND {cst.CREATED_AT} > NOW() - make_interval(secs => $4)
            ORDER BY ({cst.IMAGE_STATUS} = $5) DESC, {cst.CREATED_AT} DESC
            LIMIT 1
            """,
            source,
            variant.value,
            TournamentImageStatus.FAILED.value,
            float(max_age_hours * 3600),
            TournamentImageStatus.READY.value,
        )
    return _row_to_image(row) if row else None


async def get_scope_images(scope: str, psql_db: PSQLDB) -> list[TournamentImage]:
    async with await psql_db.connection() as connection:
        rows = await connection.fetch(
            f"SELECT {_COLUMNS} FROM {cst.TOURNAMENT_IMAGES_TABLE} WHERE {cst.IMAGE_SCOPE} = $1 ORDER BY {cst.CREATED_AT}",
            scope,
        )
    return [_row_to_image(row) for row in rows]


async def get_latest_hotkey_image(
    hotkey: str, scope_prefix: str, variant: TrainerImageVariant, max_age_hours: float, psql_db: PSQLDB
) -> TournamentImage | None:
    """The newest row of this hotkey and variant in a scope starting with scope_prefix, created within max_age_hours."""
    async with await psql_db.connection() as connection:
        row = await connection.fetchrow(
            f"""
            SELECT {_COLUMNS} FROM {cst.TOURNAMENT_IMAGES_TABLE}
            WHERE {cst.IMAGE_HOTKEY} = $1 AND starts_with({cst.IMAGE_SCOPE}, $2) AND {cst.IMAGE_VARIANT} = $3
              AND {cst.CREATED_AT} > NOW() - make_interval(secs => $4)
            ORDER BY {cst.CREATED_AT} DESC
            LIMIT 1
            """,
            hotkey,
            scope_prefix,
            variant.value,
            float(max_age_hours * 3600),
        )
    return _row_to_image(row) if row else None


async def get_images_with_status(status: TournamentImageStatus, psql_db: PSQLDB) -> list[TournamentImage]:
    async with await psql_db.connection() as connection:
        rows = await connection.fetch(
            f"SELECT {_COLUMNS} FROM {cst.TOURNAMENT_IMAGES_TABLE} WHERE {cst.IMAGE_STATUS} = $1 ORDER BY {cst.CREATED_AT}",
            status.value,
        )
    return [_row_to_image(row) for row in rows]


async def get_stale_building_images(max_age_seconds: float, psql_db: PSQLDB) -> list[TournamentImage]:
    """Building rows last updated (marked building) more than max_age_seconds ago."""
    async with await psql_db.connection() as connection:
        rows = await connection.fetch(
            f"""
            SELECT {_COLUMNS} FROM {cst.TOURNAMENT_IMAGES_TABLE}
            WHERE {cst.IMAGE_STATUS} = $1 AND {cst.UPDATED_AT} < NOW() - make_interval(secs => $2)
            ORDER BY {cst.CREATED_AT}
            """,
            TournamentImageStatus.BUILDING.value,
            float(max_age_seconds),
        )
    return [_row_to_image(row) for row in rows]


async def get_image(scope: str, source: str, variant: TrainerImageVariant, psql_db: PSQLDB) -> TournamentImage | None:
    async with await psql_db.connection() as connection:
        row = await connection.fetchrow(
            f"SELECT {_COLUMNS} FROM {cst.TOURNAMENT_IMAGES_TABLE} WHERE {_KEY}", scope, source, variant.value
        )
    return _row_to_image(row) if row else None


async def count_unfinished(scope: str, source: str, psql_db: PSQLDB) -> int:
    """Images of this snapshot (any variant) still pending or building."""
    async with await psql_db.connection() as connection:
        return await connection.fetchval(
            f"""
            SELECT COUNT(*) FROM {cst.TOURNAMENT_IMAGES_TABLE}
            WHERE {cst.IMAGE_SCOPE} = $1 AND {cst.IMAGE_SOURCE} = $2 AND {cst.IMAGE_STATUS} = ANY($3)
            """,
            scope,
            source,
            list(_UNFINISHED),
        )


async def _update(
    image: TournamentImage,
    assignments: str,
    values: list,
    psql_db: PSQLDB,
    guard: str = "",
    guard_values: list | None = None,
    touch: bool = True,
) -> bool:
    """Update the image's row; `guard` adds conditions (numbered after `values`). True when a row was updated.
    `touch=False` leaves updated_at as it is."""
    stamp = f", {cst.UPDATED_AT} = NOW()" if touch else ""
    async with await psql_db.connection() as connection:
        result = await connection.execute(
            f"UPDATE {cst.TOURNAMENT_IMAGES_TABLE} SET {assignments}{stamp} WHERE {_KEY}{guard}",
            image.scope,
            image.source,
            image.variant.value,
            *values,
            *(guard_values or []),
        )
    return _updated(result)


def _updated(result) -> bool:
    """Whether an asyncpg status such as 'UPDATE 1' counts at least one row."""
    try:
        return int(str(result).rsplit(" ", 1)[-1]) > 0
    except ValueError:
        return False


def _building_guard(first: int) -> str:
    """The row is still building on the build the caller read (a row deleted and queued again meanwhile is not)."""
    return f" AND {cst.IMAGE_STATUS} = ${first} AND {cst.IMAGE_BUILD_NUMBER} = ${first + 1}"


async def mark_image_building(image: TournamentImage, build_number: int, dockerfile: str, psql_db: PSQLDB) -> None:
    """The snapshot is taken and the build started: the miner's token is no longer needed. The Dockerfile is kept for a
    rebuild."""
    await _update(
        image,
        f"""{cst.IMAGE_STATUS} = $4, {cst.IMAGE_BUILD_NUMBER} = $5, {cst.IMAGE_DOCKERFILE} = $6, {cst.IMAGE_ERROR} = NULL,
            {cst.IMAGE_GITHUB_TOKEN} = NULL""",
        [TournamentImageStatus.BUILDING.value, build_number, dockerfile],
        psql_db,
    )


async def claim_rebuild(image: TournamentImage, error: str, psql_db: PSQLDB) -> bool:
    """Count a rebuild of the image's failed build before it is started, and keep the failure in `error`. False when the
    row is no longer building on that build or the rebuild was already counted. updated_at is left as it is."""
    return await _update(
        image,
        f"{cst.IMAGE_REBUILD_ATTEMPTS} = {cst.IMAGE_REBUILD_ATTEMPTS} + 1, {cst.IMAGE_ERROR} = $4",
        [error],
        psql_db,
        _building_guard(5) + f" AND {cst.IMAGE_REBUILD_ATTEMPTS} = $7",
        [TournamentImageStatus.BUILDING.value, image.build_number, image.rebuild_attempts],
        touch=False,
    )


async def release_rebuild(image: TournamentImage, psql_db: PSQLDB) -> bool:
    """Undo claim_rebuild when the rebuild did not start (tried again next cycle). updated_at is left as it is."""
    return await _update(
        image,
        f"{cst.IMAGE_REBUILD_ATTEMPTS} = $4",
        [image.rebuild_attempts],
        psql_db,
        _building_guard(5) + f" AND {cst.IMAGE_REBUILD_ATTEMPTS} = $7",
        [TournamentImageStatus.BUILDING.value, image.build_number, image.rebuild_attempts + 1],
        touch=False,
    )


async def record_rebuild(image: TournamentImage, build_number: int, psql_db: PSQLDB) -> bool:
    """The rebuild claimed with claim_rebuild started: the row stays building on the new pipeline."""
    return await _update(
        image,
        f"{cst.IMAGE_BUILD_NUMBER} = $4",
        [build_number],
        psql_db,
        _building_guard(5) + f" AND {cst.IMAGE_REBUILD_ATTEMPTS} = $7",
        [TournamentImageStatus.BUILDING.value, image.build_number, image.rebuild_attempts + 1],
    )


async def mark_image_ready(image: TournamentImage, image_ref: str, psql_db: PSQLDB) -> bool:
    """The build the row was read with pushed its image. False when the row changed meanwhile."""
    return await _update(
        image,
        f"{cst.IMAGE_STATUS} = $4, {cst.IMAGE_REF} = $5, {cst.IMAGE_ERROR} = NULL",
        [TournamentImageStatus.READY.value, image_ref],
        psql_db,
        _building_guard(6),
        [TournamentImageStatus.BUILDING.value, image.build_number],
    )


async def mark_image_failed(
    image: TournamentImage, error: str, failure_class: ImageFailureClass, psql_db: PSQLDB
) -> bool:
    """Fail the row as it was read: still building on the same build, or still pending (a row that never started).
    False when the row changed meanwhile."""
    if image.status == TournamentImageStatus.BUILDING:
        guard, guard_values = _building_guard(7), [TournamentImageStatus.BUILDING.value, image.build_number]
    else:
        guard, guard_values = f" AND {cst.IMAGE_STATUS} = $7", [image.status.value]
    return await _update(
        image,
        f"{cst.IMAGE_STATUS} = $4, {cst.IMAGE_ERROR} = $5, {cst.IMAGE_FAILURE_CLASS} = $6, {cst.IMAGE_GITHUB_TOKEN} = NULL",
        [TournamentImageStatus.FAILED.value, error, failure_class.value],
        psql_db,
        guard,
        guard_values,
    )


async def record_start_failure(
    image: TournamentImage, error: str, max_attempts: int, failure_class: ImageFailureClass, psql_db: PSQLDB
) -> None:
    """Count a failed attempt to snapshot and start the build; the row fails, with `failure_class`, once it reaches
    max_attempts."""
    await _update(
        image,
        f"""{cst.IMAGE_BUILD_ATTEMPTS} = {cst.IMAGE_BUILD_ATTEMPTS} + 1, {cst.IMAGE_ERROR} = $4,
            {cst.IMAGE_STATUS} = CASE WHEN {cst.IMAGE_BUILD_ATTEMPTS} + 1 >= $5 THEN $6 ELSE {cst.IMAGE_STATUS} END,
            {cst.IMAGE_FAILURE_CLASS} = CASE WHEN {cst.IMAGE_BUILD_ATTEMPTS} + 1 >= $5
                THEN $7 ELSE {cst.IMAGE_FAILURE_CLASS} END,
            {cst.IMAGE_GITHUB_TOKEN} = CASE WHEN {cst.IMAGE_BUILD_ATTEMPTS} + 1 >= $5
                THEN NULL ELSE {cst.IMAGE_GITHUB_TOKEN} END""",
        [error, max_attempts, TournamentImageStatus.FAILED.value, failure_class.value],
        psql_db,
    )
