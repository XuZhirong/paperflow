"""Import portable reading state and annotations without overwriting existing notes."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, Field, model_validator

from ..db import Database, new_id, utc_now_iso
from ..schemas import AnnotationBase, PaperSummary, ReadingStatus
from .bundle import canonical_slug, resolve_input


class BackupAnnotation(AnnotationBase):
    id: str | None = None
    canonical_key: str | None = Field(default=None, validation_alias=AliasChoices("canonical_key", "paper_id"))
    created_at: str = ""
    updated_at: str = ""


class BackupPaperState(BaseModel):
    canonical_key: str
    reading_status: ReadingStatus | None = None
    reading_progress: float | None = Field(default=None, ge=0, le=1)
    last_scroll_anchor: str | None = None
    starred: bool | None = None
    user_rating: float | None = Field(default=None, ge=0.5, le=5, multiple_of=0.5)
    updated_at: str = ""
    annotations: list[BackupAnnotation] = Field(default_factory=list)


class NotesBackup(BaseModel):
    schema_version: Literal[1, 2] = 1
    paper_states: list[BackupPaperState] = Field(default_factory=list, validation_alias=AliasChoices("paper_states", "papers"))
    annotations: list[BackupAnnotation] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_identities(self) -> NotesBackup:
        for entry in self.paper_states:
            canonical_slug(entry.canonical_key)
        for annotation in self.annotations:
            if not annotation.canonical_key:
                raise ValueError("Top-level backup annotations require a canonical key")
            canonical_slug(annotation.canonical_key)
        return self


class NotesImportResult(BaseModel):
    matched_papers: int
    missing_papers: int
    updated_papers: int
    imported_annotations: int
    skipped_annotations: int


_STATE_FIELDS = {"reading_status", "reading_progress", "last_scroll_anchor", "starred", "user_rating"}
_READING_ORDER = {"unread": 0, "reading": 1, "read": 2, "archived": 3}
_NOTE_FIELDS = tuple(AnnotationBase.model_fields)


def _timestamp(value: str | None) -> float | None:
    if not value:
        return None
    try:
        stamp = datetime.fromisoformat(value)
        return stamp.timestamp() if stamp.tzinfo is not None else None
    except (ValueError, OverflowError, OSError):
        return None


def _reading_changes(paper: PaperSummary, state: BackupPaperState) -> dict[str, Any]:
    read_at = _timestamp(paper.last_opened_at)
    backup_at = _timestamp(state.updated_at)
    if read_at is not None and (backup_at is None or backup_at < read_at):
        return {}

    changes = state.model_dump(include=_STATE_FIELDS, exclude_none=True, exclude_unset=True)
    if not state.starred:
        changes.pop("starred", None)
    if state.reading_status and _READING_ORDER[state.reading_status] < _READING_ORDER[paper.reading_status]:
        changes.pop("reading_status", None)
    if state.reading_progress is not None and state.reading_progress < paper.reading_progress:
        changes.pop("reading_progress", None)
        changes.pop("last_scroll_anchor", None)
    return {field: value for field, value in changes.items() if value != getattr(paper, field)}


async def import_notes(db: Database, backup: NotesBackup) -> NotesImportResult:
    states = {item.canonical_key: item for item in backup.paper_states}
    annotations = {key: list(item.annotations) for key, item in states.items()}
    for note in backup.annotations:
        assert note.canonical_key is not None
        annotations.setdefault(note.canonical_key, []).append(note)
    result = NotesImportResult(
        matched_papers=0, missing_papers=0, updated_papers=0, imported_annotations=0, skipped_annotations=0,
    )
    async with db.write_tx() as conn:
        for key in sorted(states.keys() | annotations.keys()):
            keys = resolve_input(key)
            arxiv = next((identity[6:] for identity in keys if identity.startswith("arxiv:")), None)
            doi = next((identity[4:] for identity in keys if identity.startswith("doi:")), None)
            paper = await db.find_existing_paper(canonical_key=key, arxiv_id=arxiv, doi=doi, _conn=conn)
            notes = annotations.get(key, [])
            if paper is None:
                result.missing_papers += 1
                result.skipped_annotations += len(notes)
                continue
            result.matched_papers += 1
            state = states.get(key)
            if state and (changes := _reading_changes(paper, state)):
                clauses = ", ".join(f"{field} = ?" for field in changes)
                await conn.execute(f"UPDATE papers SET {clauses} WHERE id = ?", (*changes.values(), paper.id))
                result.updated_papers += 1

            if not notes:
                continue
            columns = ", ".join(_NOTE_FIELDS)
            existing = await conn.execute_fetchall(f"SELECT id, {columns} FROM annotations WHERE paper_id = ?", (paper.id,))
            existing_ids = {row["id"] for row in existing}
            fingerprints = {tuple(row[field] for field in _NOTE_FIELDS) for row in existing}
            imported = 0
            now = utc_now_iso()
            for note in notes:
                fingerprint = tuple(getattr(note, field) for field in _NOTE_FIELDS)
                if note.id in existing_ids or fingerprint in fingerprints or note.start_offset > note.end_offset:
                    result.skipped_annotations += 1
                    continue
                identifier = note.id
                if not identifier or await conn.execute_fetchall("SELECT 1 FROM annotations WHERE id = ?", (identifier,)):
                    identifier = new_id("ann_")
                values = (identifier, paper.id, *fingerprint, note.created_at or now, note.updated_at or now)
                placeholders = ", ".join("?" for _ in values)
                await conn.execute(
                    f"INSERT INTO annotations (id, paper_id, {columns}, created_at, updated_at) VALUES ({placeholders})",
                    values,
                )
                fingerprints.add(fingerprint)
                existing_ids.add(identifier)
                imported += 1
            if imported:
                await db.reindex_paper_fts(paper.id, conn=conn)
                result.imported_annotations += imported
    return result
