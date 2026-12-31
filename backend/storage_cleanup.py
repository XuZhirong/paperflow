"""Zero-UX-loss storage cleanup: asset pruning, startup janitor, and one-time library compaction."""

from __future__ import annotations

import argparse
import gzip
import html
import json
import logging
import os
import re
import shutil
import sqlite3
import time
import uuid
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from .config import get_data_dir, get_paper_dir

logger = logging.getLogger(__name__)

_ALWAYS_PRESERVED_NAMES: frozenset[str] = frozenset({"scoped.css", "tex_macros.json"})
_ALWAYS_PRESERVED_PREFIXES: tuple[str, ...] = ("icon.", "org_icon.", "cover.")
_IN_FLIGHT_PIPELINE_STATES: frozenset[str] = frozenset(
    {"queued", "resolving", "prescanning", "translating", "polishing"}
)
_TEMP_DIR_PREFIXES: tuple[str, ...] = (".babel-stage-", ".babel_", ".refresh-", ".community-")
_ASSET_REF_RE = re.compile(
    r"""(?:^|["'(\s=,;])(?:/api/papers/[^/"'\s<>()]+)?/?assets/([^\s"'<>()?#;,\\]+)""",
    re.IGNORECASE,
)


def _is_protected_asset_name(name: str) -> bool:
    lower = name.lower()
    return lower in _ALWAYS_PRESERVED_NAMES or lower.startswith(_ALWAYS_PRESERVED_PREFIXES)


def _normalize_asset_candidates(raw_rel: str) -> set[str]:
    """Return safe candidate filenames under `assets/` for a raw URL/path reference."""
    out: set[str] = set()
    cleaned = raw_rel.strip()
    if not cleaned:
        return out
    variants = {cleaned, cleaned.rstrip(",")}
    for variant in list(variants):
        if "%" in variant:
            variants.add(unquote(variant))
    for variant in variants:
        item = variant.lstrip("/")
        if item.startswith("assets/"):
            item = item.removeprefix("assets/")
        if not item or "\x00" in item or "\\" in item:
            continue
        parts = [part for part in item.split("/") if part]
        if not parts or any(part in {".", ".."} for part in parts):
            continue
        out.add("/".join(parts))
    return out


def _extract_asset_names_from_text(text: str | None) -> set[str]:
    if not text or "assets/" not in text.lower():
        return set()
    unescaped = html.unescape(text)
    names: set[str] = set()
    for match in _ASSET_REF_RE.finditer(unescaped):
        names.update(_normalize_asset_candidates(match.group(1)))
    return names


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    if isinstance(obj, sqlite3.Row):
        return obj[name] if name in obj.keys() else default
    return getattr(obj, name, default)


def _parse_json_field(value: Any) -> Any:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return None


def collect_referenced_assets(
    paper_row_or_detail: Any,
    blocks: Iterable[Any],
    *,
    extra_texts: Iterable[str | None] = (),
) -> set[str]:
    """Collect every filename referenced by a paper's metadata, blocks, and extra HTML inside `assets/`."""
    referenced: set[str] = set(_ALWAYS_PRESERVED_NAMES)

    for url_key in ("cover_image_url", "icon_url", "scoped_css_url"):
        raw_url = _field(paper_row_or_detail, url_key)
        if isinstance(raw_url, str) and raw_url.strip():
            referenced.update(_extract_asset_names_from_text(raw_url))

    scoped_css_path = _field(paper_row_or_detail, "scoped_css_path")
    if isinstance(scoped_css_path, str) and scoped_css_path.strip():
        referenced.update(_normalize_asset_candidates(Path(scoped_css_path).name))

    for block in blocks:
        for html_key in ("en_html", "draft_zh_html", "polished_zh_html"):
            raw_html = _field(block, html_key)
            if isinstance(raw_html, str) and raw_html:
                referenced.update(_extract_asset_names_from_text(raw_html))

        dom_attrs = _field(block, "dom_attrs")
        if dom_attrs is None:
            dom_attrs = _parse_json_field(_field(block, "dom_attrs_json"))
        if isinstance(dom_attrs, Mapping):
            visual_asset = dom_attrs.get("visual_asset")
            if isinstance(visual_asset, str) and visual_asset.strip():
                referenced.update(_extract_asset_names_from_text(visual_asset))
                referenced.update(_normalize_asset_candidates(visual_asset))

        placeholders = _field(block, "placeholders")
        if placeholders is None:
            placeholders = _parse_json_field(_field(block, "placeholders_json"))
        if isinstance(placeholders, Iterable) and not isinstance(placeholders, (str, bytes, Mapping)):
            for item in placeholders:
                for pkey in ("raw_html", "text"):
                    val = _field(item, pkey)
                    if isinstance(val, str) and val:
                        referenced.update(_extract_asset_names_from_text(val))

    for text in extra_texts:
        if isinstance(text, str) and text:
            referenced.update(_extract_asset_names_from_text(text))

    return referenced


def prune_unreferenced_paper_assets(
    paper_dir: Path,
    referenced_names: set[str],
    *,
    dry_run: bool = False,
) -> tuple[int, int]:
    """Delete unreferenced regular files directly inside `paper_dir / 'assets'`.

    Never follows symlinks, never touches files outside `assets/`, and always preserves
    `icon.*`, `cover.*`, `scoped.css`, `tex_macros.json`, and every name in `referenced_names`.
    """
    assets_dir = paper_dir / "assets"
    if not assets_dir.exists() or assets_dir.is_symlink() or not assets_dir.is_dir():
        return 0, 0

    assets_root = assets_dir.resolve()
    removed_count = 0
    freed_bytes = 0
    for entry in assets_dir.iterdir():
        try:
            if entry.is_symlink() or not entry.is_file():
                continue
            if _is_protected_asset_name(entry.name) or entry.name in referenced_names:
                continue
            resolved = entry.resolve()
            if resolved.parent != assets_root:
                continue
            size = entry.stat().st_size
            if not dry_run:
                entry.unlink()
            removed_count += 1
            freed_bytes += size
        except OSError as exc:
            logger.debug("Skipping asset prune for %s: %s", entry, exc)
    return removed_count, freed_bytes


def _write_tex_macros_if_missing(paper_dir: Path, archive_path: Path) -> None:
    macro_path = paper_dir / "tex_macros.json"
    if macro_path.is_file():
        return
    try:
        from .sources.tex_engine import extract_tex_context

        ctx = extract_tex_context(archive_path)
        if ctx and ctx.macros:
            tmp_path = paper_dir / f".tex_macros.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
            tmp_path.write_text(json.dumps(ctx.macros, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp_path, macro_path)
    except Exception as exc:
        logger.debug("Skipping tex_macros.json extraction before archive cleanup (%s): %s", archive_path, exc)


def cleanup_completed_tex_source(
    paper_dir: Path,
    tex_source_path: str | None = None,
    *,
    dry_run: bool = False,
) -> tuple[bool, int, bool]:
    """Delete `paper_dir / 'source.tar.gz'` once ingest is completed (after ensuring `tex_macros.json`).

    Returns `(removed_file, freed_bytes, should_clear_db_path)`.
    Never touches TeX files outside `paper_dir` or non-`source.tar.gz` custom files.
    """
    if not paper_dir.exists() or paper_dir.is_symlink() or not paper_dir.is_dir():
        return False, 0, False

    paper_root = paper_dir.resolve()
    archive = paper_dir / "source.tar.gz"
    db_points_to_archive = False
    if tex_source_path:
        try:
            db_target = Path(tex_source_path).resolve()
            db_points_to_archive = db_target == (paper_root / "source.tar.gz")
        except OSError:
            db_points_to_archive = Path(tex_source_path).name == "source.tar.gz"

    if archive.exists() and not archive.is_symlink() and archive.is_file():
        try:
            if archive.resolve().parent != paper_root:
                return False, 0, False
            size = archive.stat().st_size
            if not dry_run:
                _write_tex_macros_if_missing(paper_dir, archive)
                archive.unlink(missing_ok=True)
            clear_db = bool(tex_source_path and (db_points_to_archive or not Path(tex_source_path).is_file()))
            return True, size, clear_db
        except OSError as exc:
            logger.debug("Failed to remove completed source.tar.gz at %s: %s", archive, exc)
            return False, 0, False

    if db_points_to_archive:
        return False, 0, True
    return False, 0, False


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path, followlinks=False):
        root_path = Path(root)
        for name in files:
            candidate = root_path / name
            try:
                if not candidate.is_symlink():
                    total += candidate.lstat().st_size
            except OSError:
                continue
    return total


def _remove_dir_safe(target: Path, expected_parent: Path, *, dry_run: bool) -> tuple[bool, int]:
    try:
        if target.is_symlink() or not target.is_dir():
            return False, 0
        if target.resolve().parent != expected_parent:
            return False, 0
        size = _dir_size_bytes(target)
        if not dry_run:
            shutil.rmtree(target)
        return True, size
    except OSError as exc:
        logger.debug("Skipping directory cleanup for %s: %s", target, exc)
        return False, 0


def _clean_stale_uploads_dir(
    uploads_dir: Path,
    *,
    dry_run: bool,
    upload_max_age_sec: float,
    now_ts: float,
) -> tuple[int, int]:
    if not uploads_dir.exists() or uploads_dir.is_symlink() or not uploads_dir.is_dir():
        return 0, 0
    uploads_root = uploads_dir.resolve()
    removed = 0
    freed = 0
    for entry in uploads_dir.iterdir():
        try:
            if entry.is_symlink() or not entry.is_file():
                continue
            if entry.resolve().parent != uploads_root:
                continue
            stat = entry.stat()
            if upload_max_age_sec > 0 and (now_ts - stat.st_mtime) < upload_max_age_sec:
                continue
            if not dry_run:
                entry.unlink()
            removed += 1
            freed += stat.st_size
        except OSError as exc:
            logger.debug("Skipping stale upload cleanup for %s: %s", entry, exc)
    return removed, freed


def cleanup_stale_storage(
    data_dir: Path,
    known_paper_ids: set[str] | None,
    *,
    dry_run: bool = False,
    upload_max_age_sec: float = 0.0,
) -> dict[str, int]:
    """Remove leaked temp dirs, stale uploads, orphaned `pap_*` dirs, and stray 0-byte legacy DB."""
    stats = {
        "temp_dirs_removed": 0,
        "uploads_removed": 0,
        "orphan_papers_removed": 0,
        "empty_db_removed": 0,
        "freed_bytes": 0,
    }
    root = Path(data_dir).expanduser()
    if not root.exists() or root.is_symlink() or not root.is_dir():
        return stats
    root_resolved = root.resolve()
    now_ts = time.time()

    # 1. Leaked temp dirs directly under data_dir
    for entry in root.iterdir():
        if entry.name.startswith(_TEMP_DIR_PREFIXES):
            ok, size = _remove_dir_safe(entry, root_resolved, dry_run=dry_run)
            if ok:
                stats["temp_dirs_removed"] += 1
                stats["freed_bytes"] += size

    # 2. Leaked temp dirs & orphaned paper dirs under data_dir / "papers"
    papers_dir = root / "papers"
    if papers_dir.exists() and not papers_dir.is_symlink() and papers_dir.is_dir():
        papers_root = papers_dir.resolve()
        for entry in papers_dir.iterdir():
            if entry.is_symlink() or not entry.is_dir():
                continue
            if entry.name.startswith(_TEMP_DIR_PREFIXES):
                ok, size = _remove_dir_safe(entry, papers_root, dry_run=dry_run)
                if ok:
                    stats["temp_dirs_removed"] += 1
                    stats["freed_bytes"] += size
                continue
            if known_paper_ids is not None and entry.name.startswith("pap_") and entry.name not in known_paper_ids:
                ok, size = _remove_dir_safe(entry, papers_root, dry_run=dry_run)
                if ok:
                    stats["orphan_papers_removed"] += 1
                    stats["freed_bytes"] += size
                continue
            # Scan per-paper dir for leaked staging subdirectories
            if not entry.name.startswith("."):
                paper_resolved = entry.resolve()
                if paper_resolved.parent != papers_root:
                    continue
                for child in entry.iterdir():
                    if child.name.startswith(_TEMP_DIR_PREFIXES):
                        ok, size = _remove_dir_safe(child, paper_resolved, dry_run=dry_run)
                        if ok:
                            stats["temp_dirs_removed"] += 1
                            stats["freed_bytes"] += size

    # 3. Stale upload staging files
    for uploads_dir in (root / "uploads", root / "papers" / ".uploads"):
        cnt, size = _clean_stale_uploads_dir(
            uploads_dir,
            dry_run=dry_run,
            upload_max_age_sec=upload_max_age_sec,
            now_ts=now_ts,
        )
        stats["uploads_removed"] += cnt
        stats["freed_bytes"] += size

    # 4. Stray 0-byte legacy paper_reader.db
    legacy_db = root / "paper_reader.db"
    try:
        if (
            legacy_db.exists()
            and not legacy_db.is_symlink()
            and legacy_db.is_file()
            and legacy_db.resolve().parent == root_resolved
            and legacy_db.stat().st_size == 0
        ):
            if not dry_run:
                legacy_db.unlink()
            stats["empty_db_removed"] += 1
    except OSError as exc:
        logger.debug("Skipping legacy empty DB cleanup for %s: %s", legacy_db, exc)

    return stats


def _sqlite_total_bytes(db_path: Path) -> int:
    total = 0
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{db_path}{suffix}")
        try:
            if candidate.is_file() and not candidate.is_symlink():
                total += candidate.stat().st_size
        except OSError:
            continue
    return total


def cleanup_library_storage(
    data_dir: Path,
    db_path: Path | None = None,
    *,
    apply: bool = False,
) -> dict[str, int]:
    """Run a safe dry-run or live one-time storage optimization over an existing PaperFlow library."""
    root = Path(data_dir).expanduser().resolve()
    resolved_db = Path(db_path).expanduser().resolve() if db_path is not None else (root / "paperflow.db")
    dry_run = not apply

    summary: dict[str, int] = {
        "temp_dirs_removed": 0,
        "uploads_removed": 0,
        "orphan_papers_removed": 0,
        "empty_db_removed": 0,
        "mono_pdfs_removed": 0,
        "mono_pdf_bytes_freed": 0,
        "dead_assets_removed": 0,
        "dead_asset_bytes_freed": 0,
        "tex_archives_removed": 0,
        "tex_archive_bytes_freed": 0,
        "cache_rows_compressed": 0,
        "cache_bytes_saved": 0,
        "db_bytes_before": 0,
        "db_bytes_after": 0,
        "db_bytes_saved": 0,
        "total_bytes_freed": 0,
    }

    if not resolved_db.is_file():
        stale = cleanup_stale_storage(root, known_paper_ids=None, dry_run=dry_run)
        summary.update(stale)
        summary["total_bytes_freed"] = stale["freed_bytes"]
        return summary

    summary["db_bytes_before"] = _sqlite_total_bytes(resolved_db)
    conn = sqlite3.connect(resolved_db, timeout=10.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        paper_cols = {
            str(row["name"]) for row in conn.execute("PRAGMA table_info(papers)").fetchall()
        }
        has_jobs = (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'jobs'"
            ).fetchone()
            is not None
        )
        has_diagrams = (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'paper_diagrams'"
            ).fetchone()
            is not None
        )
        diagram_cols = (
            {str(row["name"]) for row in conn.execute("PRAGMA table_info(paper_diagrams)").fetchall()}
            if has_diagrams
            else set()
        )
        has_diagram_visual_html = "visual_html" in diagram_cols

        if apply:
            try:
                conn.execute("BEGIN EXCLUSIVE")
            except sqlite3.OperationalError as exc:
                raise RuntimeError(
                    "Database is busy; stop the running PaperFlow server before running --apply."
                ) from exc
            try:
                if has_jobs:
                    active_jobs = conn.execute(
                        "SELECT COUNT(*) FROM jobs WHERE status IN ('queued', 'running')"
                    ).fetchone()[0]
                    if active_jobs:
                        raise RuntimeError(
                            "PaperFlow has active background jobs; stop the server or wait for jobs to finish before running --apply."
                        )
            except BaseException:
                conn.execute("ROLLBACK")
                raise

        select_cols = [
            "id",
            "pipeline_state" if "pipeline_state" in paper_cols else "'' AS pipeline_state",
            "mono_pdf_path" if "mono_pdf_path" in paper_cols else "NULL AS mono_pdf_path",
            "tex_source_path" if "tex_source_path" in paper_cols else "NULL AS tex_source_path",
            "cover_image_url" if "cover_image_url" in paper_cols else "NULL AS cover_image_url",
            "icon_url" if "icon_url" in paper_cols else "NULL AS icon_url",
            "scoped_css_path" if "scoped_css_path" in paper_cols else "NULL AS scoped_css_path",
        ]
        try:
            papers_rows = conn.execute(f"SELECT {', '.join(select_cols)} FROM papers").fetchall()
            known_paper_ids = {str(row["id"]) for row in papers_rows}

            stale = cleanup_stale_storage(root, known_paper_ids, dry_run=dry_run)
        finally:
            if apply and conn.in_transaction:
                conn.execute("ROLLBACK")
        summary["temp_dirs_removed"] = stale["temp_dirs_removed"]
        summary["uploads_removed"] = stale["uploads_removed"]
        summary["orphan_papers_removed"] = stale["orphan_papers_removed"]
        summary["empty_db_removed"] = stale["empty_db_removed"]
        stale_freed = stale["freed_bytes"]

        mono_clear_ids: list[str] = []
        tex_clear_ids: list[str] = []

        for row in papers_rows:
            paper_id = str(row["id"])
            pipeline_state = str(row["pipeline_state"] or "")
            try:
                paper_dir = get_paper_dir(paper_id, data_dir=root)
            except ValueError:
                continue

            # 1. Unused mono.pdf
            mono_file = paper_dir / "mono.pdf"
            if mono_file.exists() and not mono_file.is_symlink() and mono_file.is_file():
                try:
                    if mono_file.resolve().parent == paper_dir.resolve():
                        size = mono_file.stat().st_size
                        if apply:
                            mono_file.unlink()
                        summary["mono_pdfs_removed"] += 1
                        summary["mono_pdf_bytes_freed"] += size
                except OSError as exc:
                    logger.debug("Skipping mono.pdf cleanup for %s: %s", paper_id, exc)
            if "mono_pdf_path" in paper_cols and row["mono_pdf_path"] is not None:
                mono_clear_ids.append(paper_id)

            # 2. Unreferenced dead assets (only for non-in-flight papers with committed blocks)
            if pipeline_state not in _IN_FLIGHT_PIPELINE_STATES:
                block_rows = conn.execute(
                    """
                    SELECT en_html, draft_zh_html, polished_zh_html, dom_attrs_json, placeholders_json
                    FROM paper_blocks
                    WHERE paper_id = ?
                    """,
                    (paper_id,),
                ).fetchall()
                if block_rows:
                    diagram_texts: list[str | None] = []
                    if has_diagram_visual_html:
                        diagram_texts = [
                            drow["visual_html"]
                            for drow in conn.execute(
                                "SELECT visual_html FROM paper_diagrams WHERE paper_id = ?",
                                (paper_id,),
                            ).fetchall()
                        ]
                    referenced = collect_referenced_assets(row, block_rows, extra_texts=diagram_texts)
                    removed_cnt, freed = prune_unreferenced_paper_assets(paper_dir, referenced, dry_run=dry_run)
                    summary["dead_assets_removed"] += removed_cnt
                    summary["dead_asset_bytes_freed"] += freed

            # 3. Completed source.tar.gz archives
            if pipeline_state == "completed":
                removed_tex, freed_tex, clear_db = cleanup_completed_tex_source(
                    paper_dir,
                    row["tex_source_path"],
                    dry_run=dry_run,
                )
                if removed_tex:
                    summary["tex_archives_removed"] += 1
                    summary["tex_archive_bytes_freed"] += freed_tex
                if clear_db and "tex_source_path" in paper_cols:
                    tex_clear_ids.append(paper_id)

        # 4. Compress uncompressed discover_feed_cache rows
        cache_updates: list[tuple[bytes, str]] = []
        cache_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'discover_feed_cache'"
        ).fetchone()
        if cache_table is not None:
            cache_rows = conn.execute("SELECT cache_key, payload_json FROM discover_feed_cache").fetchall()
            for crow in cache_rows:
                raw = crow["payload_json"]
                if isinstance(raw, memoryview):
                    raw = bytes(raw)
                if isinstance(raw, (bytes, bytearray)):
                    if raw[:2] == b"\x1f\x8b":
                        continue
                    raw_bytes = bytes(raw)
                else:
                    raw_bytes = str(raw).encode("utf-8")
                compressed = gzip.compress(raw_bytes, compresslevel=6, mtime=0)
                summary["cache_rows_compressed"] += 1
                summary["cache_bytes_saved"] += max(0, len(raw_bytes) - len(compressed))
                cache_updates.append((compressed, str(crow["cache_key"])))

        if apply:
            if mono_clear_ids or tex_clear_ids or cache_updates:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    if mono_clear_ids:
                        conn.executemany(
                            "UPDATE papers SET mono_pdf_path = NULL WHERE id = ?",
                            [(pid,) for pid in mono_clear_ids],
                        )
                    if tex_clear_ids:
                        conn.executemany(
                            "UPDATE papers SET tex_source_path = NULL WHERE id = ?",
                            [(pid,) for pid in tex_clear_ids],
                        )
                    if cache_updates:
                        conn.executemany(
                            "UPDATE discover_feed_cache SET payload_json = ? WHERE cache_key = ?",
                            cache_updates,
                        )
                    conn.execute("COMMIT")
                except BaseException:
                    conn.execute("ROLLBACK")
                    raise

            # Upgrade existing DB to incremental auto_vacuum and reclaim space
            conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
            conn.execute("VACUUM")
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()

    summary["db_bytes_after"] = _sqlite_total_bytes(resolved_db)
    summary["db_bytes_saved"] = max(0, summary["db_bytes_before"] - summary["db_bytes_after"])
    summary["total_bytes_freed"] = (
        stale_freed
        + summary["mono_pdf_bytes_freed"]
        + summary["dead_asset_bytes_freed"]
        + summary["tex_archive_bytes_freed"]
        + (summary["db_bytes_saved"] if apply else summary["cache_bytes_saved"])
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect or clean up PaperFlow local storage without UX loss."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Path to PaperFlow data directory (default: configured PAPERFLOW_DATA_DIR or ./data).",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Optional explicit SQLite DB path (default: <data-dir>/paperflow.db).",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Report reclaimable files and bytes without deleting or modifying anything (default).",
    )
    mode.add_argument(
        "--apply",
        action="store_true",
        help="Apply cleanup, compress cache rows, and VACUUM the database.",
    )
    args = parser.parse_args(argv)
    data_dir = args.data_dir if args.data_dir is not None else get_data_dir()
    apply_changes = bool(args.apply)
    result = cleanup_library_storage(data_dir, args.db_path, apply=apply_changes)
    print(json.dumps({"mode": "apply" if apply_changes else "dry_run", **result}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
