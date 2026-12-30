"""Export a read-only local PaperFlow library for community seeding."""

from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from ..config import get_data_dir
from ..db import Database
from .bundle import GitHubLogin, canonical_json
from .export import eligible_key, export_paper_bundle, read_snapshot

_CATALOG_FIELDS = {
    "canonical_key", "arxiv_id", "arxiv_version", "doi", "title", "title_zh", "authors", "year", "venue", "tags",
    "one_line_summary", "primary_org", "org_domain", "icon_rel_path", "icon_kind", "cover_rel_path", "ai_rating",
    "citation_count", "slug", "revision", "published_prefix", "contributor", "has_origin_pdf", "has_dual_pdf",
}


def _parse_allow_keys(raw: list[str] | None) -> set[str] | None:
    if not raw:
        return None
    keys = {item.strip() for chunk in raw for item in chunk.split(",") if item.strip()}
    return keys or None


def _matched_allow_keys(row, key: str, allow_keys: set[str]) -> set[str]:
    candidates = {row["id"], key}
    if row["arxiv_id"]:
        candidates.add(row["arxiv_id"])
        candidates.add(f"arxiv:{row['arxiv_id']}")
    if row["doi"]:
        candidates.add(row["doi"])
        candidates.add(f"doi:{row['doi']}")
    return {selector for selector in allow_keys if selector in candidates or f"arxiv:{selector}" in candidates}


async def seed_export(
    output: Path,
    contributor: str,
    *,
    db_path: Path,
    data_dir: Path,
    allow_keys: set[str] | None = None,
) -> int:
    contributor = TypeAdapter(GitHubLogin).validate_python(contributor)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Seed output directory must be empty")
    output.parent.mkdir(parents=True, exist_ok=True)
    db = Database(db_path, data_dir=data_dir)
    async with read_snapshot(db_path) as conn:
        candidates = await conn.execute_fetchall(
            """SELECT id, arxiv_id, doi, canonical_key, pipeline_state FROM papers
               WHERE pipeline_state IN ('completed', 'partial') ORDER BY canonical_key""",
        )

    selected = []
    matched_selectors: set[str] = set()
    for row in candidates:
        key = eligible_key(row["arxiv_id"], row["doi"], row["pipeline_state"], row["canonical_key"])
        if key is None:
            continue
        if allow_keys is not None:
            hits = _matched_allow_keys(row, key, allow_keys)
            if not hits:
                continue
            matched_selectors.update(hits)
        selected.append(row)
    if allow_keys is not None:
        unmatched = sorted(allow_keys - matched_selectors)
        if unmatched:
            raise ValueError(f"Unmatched --only selector(s): {', '.join(unmatched)}")

    print(f"{'Paper':<38} {'Raw (MiB)':>10} {'Bundle (MiB)':>13} {'Saved':>8}")
    papers = []
    raw_total = bundle_total = 0
    with tempfile.TemporaryDirectory(prefix=".paperflow-seed-", dir=output.parent) as temporary:
        staging = Path(temporary) / "seed"
        published = staging / "published"
        published.mkdir(parents=True)
        for row in selected:
            scratch = Path(temporary) / "edition"
            exported = await export_paper_bundle(db, row["id"], scratch, contributor=contributor)
            slug, revision = exported.bundle.slug, exported.bundle.revision
            destination = published / slug / revision
            mirror = staging / "manifests" / slug / "manifest.json"
            if mirror.exists():
                raise ValueError(f"Duplicate eligible paper for {slug}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            mirror.parent.mkdir(parents=True, exist_ok=True)
            manifest = scratch / "manifest.json"
            manifest.rename(mirror)
            scratch.rename(destination)
            papers.append(exported.catalog_item().model_dump(mode="json", include=_CATALOG_FIELDS))
            raw = exported.raw_bytes
            compressed = sum(file.size for file in exported.files)
            raw_total += raw
            bundle_total += compressed
            print(f"{slug:<38} {raw / 2**20:>10.2f} {compressed / 2**20:>13.2f} {1 - compressed / raw:>7.1%}", flush=True)
        (published / "catalog.json").write_bytes(canonical_json({"schema_version": 1, "papers": papers}))
        staging.replace(output)
    savings = 1 - bundle_total / raw_total if raw_total else 0
    print(f"{f'Total ({len(papers)} papers)':<38} {raw_total / 2**20:>10.2f} {bundle_total / 2**20:>13.2f} {savings:>7.1%}")
    return len(papers)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contributor", required=True, help="GitHub login credited in the seed bundles")
    parser.add_argument("--db", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--only", action="append", help="Allowlist of paper_id, arxiv_id, or canonical_key (repeatable or comma-separated)")
    args = parser.parse_args()
    db_path = args.db or (args.data_dir or get_data_dir()) / "paperflow.db"
    data_dir = args.data_dir or db_path.parent
    try:
        asyncio.run(seed_export(args.output, args.contributor, db_path=db_path, data_dir=data_dir, allow_keys=_parse_allow_keys(args.only)))
    except (OSError, ValueError, ValidationError) as exc:
        print(f"Seed export failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
