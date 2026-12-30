"""Offline ingestion and database regressions for paper identity matching."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pymupdf
import pytest
from fastapi import FastAPI

from backend.db import Database
from backend.routes import discover_router, papers_router
from backend.routes.papers import _find_existing_paper
from backend.schemas import JobState, JobType, PaperIngestResultItem
from backend.security import SafeFetchResult
from backend.sources import ResolvedInput

TITLE = "Efficient Long Context Inference for Language Models"
DOI = "10.1145/12345.67890-A"


@pytest.fixture
async def db(tmp_path: Path) -> AsyncIterator[Database]:
    database = Database(tmp_path / "paperflow.db")
    await database.init_db()
    try:
        yield database
    finally:
        await database.close()


@pytest.fixture
def app(db: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    app = FastAPI()
    app.include_router(papers_router)
    app.include_router(discover_router)
    app.state.db = db
    app.state.data_dir = tmp_path
    app.state.scheduler = SimpleNamespace(
        screen_pdf_import=AsyncMock(return_value=True),
        enqueue_job=AsyncMock(side_effect=db.create_job),
    )
    monkeypatch.setattr("backend.sources.resolver._match_non_arxiv_to_arxiv", AsyncMock(return_value=None))
    monkeypatch.setattr("backend.sources.resolver.query_crossref_doi", AsyncMock(return_value=None))
    monkeypatch.setattr("backend.sources.resolver.query_semantic_scholar_by_doi", AsyncMock(return_value=None))
    return app


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as test_client:
        yield test_client


def _pdf_bytes(title: str, body: str, *, doi: str | None = None) -> bytes:
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 55), title, fontsize=16)
        page.insert_text((40, 88), body, fontsize=11)
        if doi:
            page.insert_text((40, 110), f"DOI: {doi}", fontsize=11)
        return doc.tobytes()


async def _upload(client: httpx.AsyncClient, content: bytes) -> PaperIngestResultItem:
    response = await client.post(
        "/api/papers/upload", files={"file": ("local.pdf", content, "application/pdf")},
    )
    assert response.is_success, response.text
    return PaperIngestResultItem.model_validate(response.json())


async def _ingest(
    client: httpx.AsyncClient, raw_input: str, *, force_retranslate: bool = False,
) -> list[PaperIngestResultItem]:
    response = await client.post(
        "/api/papers/ingest", json={"inputs": [raw_input], "force_retranslate": force_retranslate},
    )
    assert response.is_success, response.text
    return [PaperIngestResultItem.model_validate(item) for item in response.json()["items"]]


@pytest.mark.parametrize("raw_input", [DOI.lower(), f"https://doi.org/{DOI}", f"DOI: {DOI}"])
async def test_ingesting_doi_reuses_arxiv_paper(db: Database, client: httpx.AsyncClient, raw_input: str) -> None:
    paper = await db.create_paper(
        canonical_key="arxiv:2501.12948", arxiv_id="2501.12948",
        input_raw="2501.12948", input_kind="arxiv_id", doi=f" https://DX.DOI.ORG/{DOI} ",
    )
    job = await db.create_job(paper.id)

    [item] = await _ingest(client, raw_input)

    assert (item.status, item.deduplicated, item.paper_id, item.job_id) == ("existing", True, paper.id, job.id)
    assert [p.id for p in await db.list_papers()] == [paper.id]
    found = await db.get_paper_by_doi(f"doi: {DOI.lower()}")
    assert found is not None and found.id == paper.id


@pytest.mark.parametrize("match_on", ["doi", "title"])
async def test_different_pdf_bytes_reuse_existing_upload(
    db: Database, client: httpx.AsyncClient, tmp_path: Path, match_on: str,
) -> None:
    original = _pdf_bytes(TITLE, "Original copy", doi=DOI if match_on == "doi" else None)
    duplicate = _pdf_bytes(
        "Alternate title" if match_on == "doi" else "EFFICIENT LONG-CONTEXT INFERENCE FOR LANGUAGE MODELS!",
        "Re-exported copy", doi=DOI.lower() if match_on == "doi" else None,
    )
    assert hashlib.sha256(original).digest() != hashlib.sha256(duplicate).digest()

    first = await _upload(client, original)
    second = await _upload(client, duplicate)

    assert first.status == "queued" and not first.deduplicated and first.paper_id and first.job_id
    assert (second.status, second.deduplicated, second.paper_id, second.job_id) == (
        "existing", True, first.paper_id, first.job_id,
    )
    assert [p.id for p in await db.list_papers()] == [first.paper_id]
    paper = await db.get_paper(first.paper_id)
    assert paper and paper.canonical_key == f"sha256:{hashlib.sha256(original).hexdigest()}"
    assert paper.origin_pdf_path and Path(paper.origin_pdf_path).read_bytes() == original
    assert not list((tmp_path / "papers" / ".uploads").iterdir())


@pytest.mark.parametrize("title", ["Technical Report", "A Report on a Test", "Supercalifragilisticexperiment"])
async def test_short_or_generic_title_does_not_merge_uploads(
    db: Database, client: httpx.AsyncClient, title: str,
) -> None:
    first = await _upload(client, _pdf_bytes(title, "Unrelated experiment A"))
    second = await _upload(client, _pdf_bytes(title, "Unrelated experiment B"))

    assert first.status == second.status == "queued"
    assert not first.deduplicated and not second.deduplicated
    assert first.paper_id and second.paper_id and first.paper_id != second.paper_id
    assert len(await db.list_papers()) == 2


async def test_title_lookup_requires_enough_cjk_characters_and_an_unambiguous_match(db: Database) -> None:
    title = "面向大规模语言模型的推理方法"
    paper = await db.create_paper(canonical_key="pdf:first", input_raw="first.pdf", input_kind="pdf_upload", title=title)
    found = await db.get_paper_by_normalized_title(f"  {title}！")
    assert found is not None and found.id == paper.id
    await db.create_paper(canonical_key="pdf:second", input_raw="second.pdf", input_kind="pdf_upload", title=title)
    assert await db.get_paper_by_normalized_title(title) is None
    short_title = "机器学习技术报告"
    await db.create_paper(canonical_key="pdf:short", input_raw="short.pdf", input_kind="pdf_upload", title=short_title)
    assert await db.get_paper_by_normalized_title(short_title) is None


async def test_same_title_does_not_override_different_dois(db: Database, client: httpx.AsyncClient) -> None:
    first = await _upload(client, _pdf_bytes(TITLE, "First experiment", doi="10.1145/first"))
    second = await _upload(client, _pdf_bytes(TITLE, "Second experiment", doi="10.1145/second"))

    assert second.status == "queued" and not second.deduplicated
    assert first.paper_id and second.paper_id and first.paper_id != second.paper_id
    assert len(await db.list_papers()) == 2


@pytest.mark.parametrize("stored_field", ["source_url", "original_url"])
@pytest.mark.parametrize("fetch_succeeds", [True, False])
async def test_url_variants_reuse_existing_pdf(
    db: Database, client: httpx.AsyncClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    stored_field: str, fetch_succeeds: bool,
) -> None:
    url = "https://papers.example.org/Archive/Paper.pdf?id=A22&year=2025"
    variant = "http://www.papers.example.org/Archive/Paper.pdf/?year=2025&utm_source=rss&id=A22&fbclid=x#page=2"
    paper = await db.create_paper(
        canonical_key="sha256:old", input_raw="local.pdf", input_kind="pdf_upload", **{stored_field: url},
    )
    fetch = AsyncMock(return_value=SafeFetchResult(
        variant, variant, 200, {}, "application/pdf", _pdf_bytes(TITLE, "Different PDF bytes"),
    )) if fetch_succeeds else AsyncMock(side_effect=httpx.ConnectError("publisher unavailable"))
    monkeypatch.setattr("backend.sources.resolver.safe_fetch", fetch)

    [item] = await _ingest(client, variant)

    assert (item.status, item.deduplicated, item.paper_id) == ("existing", True, paper.id)
    assert len(await db.list_papers()) == 1
    assert not list((tmp_path / "uploads").glob("*.pdf"))
    assert await db.get_paper_by_urls([url.replace("A22", "a22"), url.replace("Archive", "archive")]) is None
    assert await db.get_paper_by_urls(["file://papers.example.org/Archive/Paper.pdf", "https://[bad"]) is None


async def test_upload_can_match_pdf_url_on_resolved_metadata(
    db: Database, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paper = await db.create_paper(
        canonical_key="url:library", input_raw="paper", input_kind="html_url",
        source_url="https://publisher.example.org/papers/Paper.pdf",
    )

    async def resolve(raw_input: str, *, upload_pdf_path: Path, data_dir: Path) -> ResolvedInput:
        return ResolvedInput(
            raw_input, "pdf_upload", "sha256:unseen", origin_pdf_path=upload_pdf_path,
            pdf_url="http://www.publisher.example.org/papers/Paper.pdf#page=2",
        )

    monkeypatch.setattr("backend.sources.resolve_input", resolve)
    item = await _upload(client, _pdf_bytes(TITLE, "Mirror copy"))

    assert (item.status, item.deduplicated, item.paper_id) == ("existing", True, paper.id)
    assert len(await db.list_papers()) == 1


async def test_html_page_can_deduplicate_on_long_title(
    db: Database, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paper = await db.create_paper(canonical_key="pdf:existing", input_raw="existing.pdf", input_kind="pdf_upload", title=TITLE)
    url = "https://publisher.example.org/new-mirror"
    html = f'<meta name="citation_title" content="{TITLE}">'.encode()
    monkeypatch.setattr("backend.sources.resolver.safe_fetch", AsyncMock(return_value=SafeFetchResult(
        url, url, 200, {}, "text/html", html,
    )))

    [item] = await _ingest(client, url)

    assert (item.status, item.deduplicated, item.paper_id) == ("existing", True, paper.id)


async def test_batch_canonicalizes_arxiv_versions_in_input_order(
    db: Database, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    id_lookup = AsyncMock(return_value={"arxiv_id": "2501.12948", "arxiv_version": "v3", "title": TITLE})
    monkeypatch.setattr("backend.sources.resolver.query_arxiv_by_id", id_lookup)
    bare_id = "2501.12948"
    versioned_url = "https://arxiv.org/abs/2501.12948v2"

    first, second = await _ingest(client, f" {bare_id}\n\n{versioned_url} ")

    assert first.input_raw == bare_id and second.input_raw == versioned_url
    assert first.status == "queued" and not first.deduplicated and first.paper_id and first.job_id
    assert (second.status, second.deduplicated, second.paper_id, second.job_id) == (
        "existing", True, first.paper_id, first.job_id,
    )
    assert [p.id for p in await db.list_papers()] == [first.paper_id]


async def test_forced_retranslation_in_batch_queues_each_paper_once(
    db: Database, client: httpx.AsyncClient, app: FastAPI, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paper = await db.create_paper(
        canonical_key="arxiv:2501.12948", input_raw="2501.12948", input_kind="arxiv_id",
        arxiv_id="2501.12948", doi=DOI,
    )
    monkeypatch.setattr("backend.sources.resolver.query_arxiv_by_id", AsyncMock(return_value=None))
    scheduler = app.state.scheduler
    scheduler.preempt_auto_dual_pdf = AsyncMock(return_value=None)

    async def finish_immediately(paper_id: str, *, job_type: JobType, stage_label: str) -> JobState:
        job = await db.create_job(paper_id, job_type=job_type, stage_label=stage_label)
        await db.update_job(job.id, status="completed")
        return job

    scheduler.enqueue_job.side_effect = finish_immediately
    first, duplicate = await _ingest(client, f"2501.12948\n{DOI}", force_retranslate=True)

    assert (first.status, first.deduplicated, first.paper_id) == ("queued", True, paper.id)
    assert (duplicate.status, duplicate.deduplicated, duplicate.paper_id) == ("existing", True, paper.id)
    scheduler.enqueue_job.assert_awaited_once_with(paper.id, job_type="retranslate_html", stage_label="排队重新翻译")


async def test_batch_reuses_first_paper_by_doi_and_unreachable_url_variant(
    db: Database, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    arxiv_id = "2501.12948"
    original_url = "https://papers.example.org/Paper"
    variant = "http://www.papers.example.org/Paper/?utm_campaign=share"
    lookup = AsyncMock(return_value={"arxiv_id": arxiv_id, "arxiv_version": "v2", "title": TITLE, "doi": DOI})

    async def fetch(url: str, **kwargs: object) -> SafeFetchResult:
        if url == original_url:
            return SafeFetchResult(f"https://arxiv.org/abs/{arxiv_id}", url, 200, {}, "text/html", b"")
        raise httpx.ConnectError("URL variant unavailable")

    monkeypatch.setattr("backend.sources.resolver.query_arxiv_by_id", lookup)
    monkeypatch.setattr("backend.sources.resolver.safe_fetch", fetch)
    first, second, third = await _ingest(client, f"{original_url}\n{DOI}\n{variant}")

    assert first.status == "queued" and not first.deduplicated and first.paper_id and first.job_id
    for item in (second, third):
        assert (item.status, item.deduplicated, item.paper_id, item.job_id) == (
            "existing", True, first.paper_id, first.job_id,
        )
    assert [p.id for p in await db.list_papers()] == [first.paper_id]


async def test_lookup_prefers_canonical_arxiv_doi_url_then_title(db: Database) -> None:
    url = "https://papers.example.org/paper"
    title_paper = await db.create_paper(canonical_key="sha256:title", input_raw="title.pdf", input_kind="pdf_upload", title=TITLE)
    url_paper = await db.create_paper(canonical_key="url:source", input_raw=url, input_kind="html_url", original_url=url)
    doi_paper = await db.create_paper(canonical_key="sha256:doi", input_raw="doi.pdf", input_kind="pdf_upload", doi=DOI)
    arxiv_paper = await db.create_paper(canonical_key="sha256:arxiv", input_raw="arxiv.pdf", input_kind="pdf_upload", arxiv_id="2501.12948")
    canonical_paper = await db.create_paper(canonical_key="doi:canonical", input_raw="canonical.pdf", input_kind="pdf_upload")

    identifiers = dict(canonical_key=canonical_paper.canonical_key, arxiv_id=arxiv_paper.arxiv_id,
                       doi=DOI, urls=(url,), title_hint=TITLE)
    for identifier, expected in zip(identifiers.copy(), (canonical_paper, arxiv_paper, doi_paper, url_paper, title_paper), strict=True):
        found = await _find_existing_paper(db, **identifiers)
        assert found is not None and found.id == expected.id
        del identifiers[identifier]


async def test_concurrent_pdf_imports_with_distinct_sha256_recheck_before_insert(
    db: Database, client: httpx.AsyncClient, app: FastAPI,
) -> None:
    both_screening = asyncio.Event()
    screens = 0

    async def screen(*args: object) -> bool:
        nonlocal screens
        screens += 1
        if screens == 2:
            both_screening.set()
        await asyncio.wait_for(both_screening.wait(), timeout=3)
        return True

    app.state.scheduler.screen_pdf_import.side_effect = screen
    results = await asyncio.gather(
        _upload(client, _pdf_bytes(TITLE, "Original copy")),
        _upload(client, _pdf_bytes(TITLE, "Different export")),
    )

    assert {(item.status, item.deduplicated) for item in results} == {("queued", False), ("existing", True)}
    [paper] = await db.list_papers()
    assert {item.paper_id for item in results} == {paper.id}
    app.state.scheduler.enqueue_job.assert_awaited_once()


@pytest.mark.parametrize("via", ["doi_url", "canonical_key", "openreview_pdf"])
async def test_discover_import_reuses_cross_source_paper_without_resolving(
    db: Database, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, via: str,
) -> None:
    paper = await db.create_paper(
        canonical_key="arxiv:2501.12948", input_raw="2501.12948", input_kind="arxiv_id",
        arxiv_id="2501.12948", doi=f"doi: {DOI}", original_url="https://openreview.net/forum?id=PaperId",
    )
    payload = {
        "doi_url": {"canonical_key": "url:doi", "paper_url": f"https://doi.org/{DOI.lower()}"},
        "canonical_key": {"canonical_key": f"doi:{DOI.lower()}", "paper_url": "https://publisher.example.org/paper"},
        "openreview_pdf": {"canonical_key": "openreview:PaperId", "pdf_url": "http://www.openreview.net/pdf?id=PaperId"},
    }[via]
    resolve = AsyncMock(side_effect=AssertionError("Existing papers do not need resolution"))
    monkeypatch.setattr("backend.sources.resolve_input", resolve)

    response = await client.post("/api/discover/import", json=payload)

    assert response.is_success, response.text
    body = response.json()
    assert body["deduplicated"] is True and body["paper_id"] == paper.id
    resolve.assert_not_awaited()
    assert len(await db.list_papers()) == 1
