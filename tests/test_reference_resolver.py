"""Offline reference lookups against mocked indexes and a real SQLite library."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from unittest.mock import AsyncMock
from xml.sax.saxutils import escape

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from backend import security
from backend.config import ARXIV_USER_AGENT
from backend.db import Database
from backend.main import create_app
from backend.schemas import ReferenceResolveRequest, ReferenceResolveResponse
from backend.sources import fetcher, reference_resolver
from backend.sources.reference_resolver import resolve_reference

_ARXIV = "https://export.arxiv.org/api/query"
_OPENALEX = "https://api.openalex.org/works"
_CROSSREF = "https://api.crossref.org/works"
_REACT = "ReAct: Synergizing Reasoning and Acting in Language Models"
_REACT_ID = "2210.03629"


@pytest.fixture(autouse=True)
def mock_http(monkeypatch: pytest.MonkeyPatch) -> Iterator[respx.MockRouter]:
    async def resolve(_host: str, _port: int) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr(security, "_default_resolve_host", resolve)
    monkeypatch.setattr(fetcher, "_GLOBAL_ARXIV_LIMITER", fetcher.ArxivRateLimiter(0))
    reference_resolver._remote_cache.clear()
    with respx.mock(assert_all_called=False) as router:
        yield router
    reference_resolver._remote_cache.clear()


@pytest.fixture
async def db(tmp_path: Path) -> AsyncIterator[Database]:
    library = Database(tmp_path / "paperflow.db")
    await library.init_db()
    try:
        yield library
    finally:
        await library.close()


def _atom(title: str = "", *, arxiv_id: str = _REACT_ID, year: int = 2022) -> httpx.Response:
    entry = ""
    if title:
        entry = f"""
        <entry>
          <id>http://arxiv.org/abs/{arxiv_id}v4</id>
          <title>{escape(title)}</title>
          <published>{year}-10-06T00:00:00Z</published>
          <author><name>Shunyu Yao</name></author>
        </entry>"""
    return httpx.Response(200, text=f'<feed xmlns="http://www.w3.org/2005/Atom">{entry}</feed>')


@pytest.mark.parametrize(
    "fields",
    [
        {"arxiv_id": " arXiv:2210.03629v3 "},
        {"url": "https://arxiv.org/abs/2210.03629v2"},
        {"url": "http://arxiv.org/pdf/2210.03629v5.pdf"},
        {"url": "https://arxiv.org/html/2210.03629v1"},
        {"doi": "https://doi.org/10.48550/arXiv.2210.03629v2"},
    ],
)
async def test_parsed_arxiv_does_not_query_indexes(
    db: Database, mock_http: respx.MockRouter, fields: dict[str, str]
) -> None:
    paper = await db.create_paper(
        canonical_key="arxiv:react", input_raw=_REACT_ID, input_kind="arxiv_id",
        title=_REACT, arxiv_id=f"{_REACT_ID}v7",
    )

    result = await resolve_reference(ReferenceResolveRequest(**fields), db)

    assert result.source == "parsed"
    assert result.arxiv_id == result.ingest_input == _REACT_ID
    assert result.arxiv_url == result.preferred_url == f"https://arxiv.org/abs/{_REACT_ID}"
    supplied_url = fields.get("url", "")
    expected_pdf = supplied_url if "/pdf/" in supplied_url else f"https://arxiv.org/pdf/{_REACT_ID}.pdf"
    assert result.pdf_url == expected_pdf
    assert result.preferred_label == f"arXiv:{_REACT_ID}"
    assert (result.existing_paper_id, result.existing_paper_title) == (paper.id, paper.title)
    assert not mock_http.calls


async def test_conference_title_resolves_arxiv_and_rechecks_library(
    db: Database, mock_http: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    atom = mock_http.get(_ARXIV).mock(return_value=_atom(_REACT))
    alex = mock_http.get(_OPENALEX).mock(return_value=httpx.Response(200, json={"results": [{
        "display_name": _REACT,
        "publication_year": 2023,
        "locations": [{"is_oa": True, "pdf_url": "https://openreview.net/pdf?id=react"}],
    }]}))
    crossref = mock_http.get(_CROSSREF).mock(return_value=httpx.Response(200, json={}))
    paper = await db.create_paper(
        canonical_key="arxiv:old", input_raw=_REACT_ID, input_kind="arxiv_id",
        title="Old title in SQLite", arxiv_id=f"{_REACT_ID}v2",
    )
    reads = AsyncMock(wraps=db.list_papers)
    monkeypatch.setattr(db, "list_papers", reads)
    remote = AsyncMock(wraps=reference_resolver._fetch_candidates)
    monkeypatch.setattr(reference_resolver, "_fetch_candidates", remote)

    result = await resolve_reference(ReferenceResolveRequest(
        title=_REACT, authors="Shunyu Yao, Jeffrey Zhao", year="2022b", venue="ICLR",
    ), db)

    assert result.source == "arxiv"
    assert result.ingest_input == _REACT_ID
    assert result.preferred_url == f"https://arxiv.org/abs/{_REACT_ID}"
    assert result.existing_paper_id == paper.id
    assert reads.await_count == 2
    assert atom.call_count == alex.call_count == 1
    assert atom.calls.last.request.headers["User-Agent"] == ARXIV_USER_AGENT
    assert not crossref.called
    assert len(remote.await_args_list) == 2
    assert all(call.args[0].trust_env for call in remote.await_args_list)


async def test_cached_network_result_reflects_new_and_deleted_library_papers(
    db: Database, mock_http: respx.MockRouter
) -> None:
    atom = mock_http.get(_ARXIV).mock(return_value=_atom(_REACT))
    alex = mock_http.get(_OPENALEX).mock(return_value=httpx.Response(200, json={"results": []}))
    ref = ReferenceResolveRequest(title=_REACT, year="2022")
    assert (await resolve_reference(ref, db)).existing_paper_id is None

    paper = await db.create_paper(
        canonical_key="arxiv:react", input_raw=_REACT_ID, input_kind="arxiv_id",
        title="Another title in the library", arxiv_id=_REACT_ID,
    )
    equivalent_ref = ReferenceResolveRequest(title=_REACT.lower().replace(":", "  "), year="2022b")
    cached = await resolve_reference(equivalent_ref, db)
    assert cached.source == "arxiv" and cached.existing_paper_id == paper.id

    assert await db.delete_paper(paper.id)
    assert (await resolve_reference(ref, db)).existing_paper_id is None
    assert atom.call_count == alex.call_count == 1


async def test_different_years_share_candidates_but_are_scored_independently(
    db: Database, mock_http: respx.MockRouter,
) -> None:
    atom = mock_http.get(_ARXIV).mock(return_value=_atom(_REACT))
    alex = mock_http.get(_OPENALEX).mock(return_value=httpx.Response(200, json={"results": []}))
    mock_http.get(_CROSSREF).mock(return_value=httpx.Response(200, json={"message": {"items": []}}))

    assert (await resolve_reference(ReferenceResolveRequest(title=_REACT, year="2022"), db)).arxiv_id == _REACT_ID
    assert await resolve_reference(ReferenceResolveRequest(title=_REACT, year="2030"), db) == ReferenceResolveResponse()
    assert atom.call_count == alex.call_count == 1


async def test_network_cache_evicts_oldest_key(
    db: Database, mock_http: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reference_resolver, "_CACHE_SIZE", 2)
    atom = mock_http.get(_ARXIV).mock(return_value=_atom())
    mock_http.get(_OPENALEX).mock(return_value=httpx.Response(200, json={"results": []}))
    mock_http.get(_CROSSREF).mock(return_value=httpx.Response(200, json={"message": {"items": []}}))

    titles = [_REACT, "Sparse Attention Benchmarks", "Distributed Inference Systems"]
    for title in titles:
        await resolve_reference(ReferenceResolveRequest(title=title), db)
    assert atom.call_count == len(titles)
    assert len(reference_resolver._remote_cache) == 2

    await resolve_reference(ReferenceResolveRequest(title=_REACT), db)
    assert atom.call_count == 4


@pytest.mark.parametrize("arxiv_reference", [
    {"locations": [{"landing_page_url": "https://arxiv.org/html/2305.11111v2"}]},
    {"ids": {"doi": "https://doi.org/10.48550/arXiv.2305.11111v3"}},
])
async def test_openalex_extracts_arxiv_from_locations_or_ids(
    db: Database, mock_http: respx.MockRouter, arxiv_reference: dict
) -> None:
    pdf = "https://openreview.net/pdf?id=paper"
    mock_http.get(_ARXIV).mock(return_value=_atom())
    mock_http.get(_OPENALEX).mock(return_value=httpx.Response(200, json={"results": [{
        "display_name": _REACT,
        "publication_year": 2025,
        "best_oa_location": {"is_oa": True, "pdf_url": pdf},
        **arxiv_reference,
    }]}))

    result = await resolve_reference(ReferenceResolveRequest(title=_REACT, year="2022b"), db)

    assert result.source == "openalex"
    assert result.preferred_url == "https://arxiv.org/abs/2305.11111"
    assert result.ingest_input == "2305.11111"
    assert result.pdf_url == pdf


async def test_openalex_prefers_oa_pdf_to_landing_and_rematches_new_doi(
    db: Database, mock_http: respx.MockRouter
) -> None:
    title = "Improving Sparse Retrieval for Low Resource Languages"
    doi = "10.1234/Sparse-Retrieval"
    landing = "https://publisher.example/works/sparse-retrieval"
    pdf = "https://aclanthology.org/2024.emnlp-main.100.pdf"
    paper = await db.create_paper(
        canonical_key="doi:sparse", input_raw=doi, input_kind="doi",
        title="A variant title", doi=doi.lower(),
    )
    mock_http.get(_ARXIV).mock(return_value=_atom())
    mock_http.get(_OPENALEX).mock(return_value=httpx.Response(200, json={"results": [{
        "display_name": title,
        "publication_year": 2024,
        "doi": f"https://doi.org/{doi}",
        "primary_location": {
            "landing_page_url": landing,
            "pdf_url": "https://publisher.example/subscription.pdf",
            "is_oa": False,
        },
        "locations": [{"is_oa": True, "pdf_url": pdf}],
    }]}))

    result = await resolve_reference(ReferenceResolveRequest(title=title), db)

    assert result.source == "openalex"
    assert result.arxiv_id is None and result.doi == doi
    assert result.landing_url == landing
    assert result.preferred_url == result.pdf_url == result.ingest_input == pdf
    assert result.preferred_label == "PDF 原文"
    assert result.existing_paper_id == paper.id


async def test_crossref_falls_back_to_doi_and_publisher_page(
    db: Database, mock_http: respx.MockRouter
) -> None:
    title = "A Practical Benchmark for Efficient Video Retrieval"
    doi = "10.1234/benchmark"
    landing = "https://publisher.example/benchmark"
    mock_http.get(_ARXIV).mock(return_value=_atom())
    mock_http.get(_OPENALEX).mock(return_value=httpx.Response(200, json={"results": []}))
    crossref = mock_http.get(_CROSSREF).mock(return_value=httpx.Response(200, json={"message": {"items": [{
        "title": [title],
        "DOI": doi,
        "URL": f"https://doi.org/{doi}",
        "resource": {"primary": {"URL": landing}},
        "issued": {"date-parts": [[2024, 8]]},
    }]}}))

    result = await resolve_reference(ReferenceResolveRequest(title=title, year="2024a"), db)

    assert crossref.call_count == 1
    assert result.source == "crossref"
    assert result.landing_url == result.preferred_url == landing
    assert result.preferred_label == f"DOI:{doi}"
    assert result.doi == result.ingest_input == doi
    assert result.pdf_url is None


async def test_doi_only_lookup_checks_returned_identifier(
    db: Database, mock_http: respx.MockRouter
) -> None:
    doi = "10.1234/citation"
    mock_http.get(_ARXIV).mock(return_value=_atom())
    alex = mock_http.get(_OPENALEX).mock(return_value=httpx.Response(200, json={"results": [{
        "doi": "https://doi.org/10.1234/another-citation",
        "best_oa_location": {"is_oa": True, "pdf_url": "https://example.org/wrong.pdf"},
    }]}))
    crossref = mock_http.get(f"{_CROSSREF}/{doi}").mock(return_value=httpx.Response(404))

    result = await resolve_reference(ReferenceResolveRequest(doi=f"https://doi.org/{doi}"), db)

    assert alex.calls.last.request.url.params["filter"] == f"doi:https://doi.org/{doi}"
    assert crossref.called
    assert result.source == "parsed"
    assert result.preferred_url == f"https://doi.org/{doi}"
    assert result.ingest_input == doi and result.pdf_url is None


async def test_exact_doi_is_enough_for_short_title_without_author(
    db: Database, mock_http: respx.MockRouter,
) -> None:
    doi = "10.1234/sparse"
    mock_http.get(_ARXIV).mock(return_value=_atom())
    mock_http.get(_OPENALEX).mock(return_value=httpx.Response(200, json={"results": [{
        "display_name": "Sparse Attention", "doi": f"https://doi.org/{doi}", "publication_year": 2025,
        "locations": [{"landing_page_url": f"https://arxiv.org/abs/{_REACT_ID}"}],
    }]}))

    result = await resolve_reference(ReferenceResolveRequest(title="Sparse Attention", doi=doi, year="2020"), db)
    assert result.source == "openalex"
    assert result.arxiv_id == result.ingest_input == _REACT_ID


def test_exact_doi_does_not_override_conflicting_arxiv_id() -> None:
    ref = reference_resolver._Reference(
        "sparse attention", "", None, reference_resolver._Links(arxiv_id=_REACT_ID, doi="10.1234/sparse"),
    )
    work = reference_resolver._Reference(
        ref.title, "", None, reference_resolver._Links(arxiv_id="2210.03000", doi="10.1234/sparse"),
    )
    assert reference_resolver._score(ref, work) is None


@pytest.mark.parametrize(("raw", "expected"), [
    ("[4] S. Yao. ReAct. arXiv preprint arXiv:2210.03629v3, 2022.", _REACT_ID),
    ("[4] S. Yao. ReAct. CoRR, abs/2210.03629v3, 2022.", _REACT_ID),
    ("[4] S. Yao. ReAct. CoRR abs/2210.03629, 2022.", _REACT_ID),
    ("[4] S. Yao. ReAct. arXiv e-prints: 2210.03629v2, 2022.", _REACT_ID),
    ("[4] A. Reader. Earlier work. arXiv e-prints, 2103.00020.", "2103.00020"),
    ("[4] A. Reader. Earlier work. arXiv\u20132103.00020v2.", "2103.00020"),
    ("[4] A. Reader. Earlier work. arXiv e-prints hep-th/9901001v2, 1999.", "hep-th/9901001"),
    ("[4] S. Yao. ReAct. https://arxiv.org/abs/2210.03629v2.", _REACT_ID),
    ("[4] S. Yao. ReAct. https://papers.example/react.pdf.", "https://papers.example/react.pdf"),
    ("[4] 《论文标题》，https://papers.example/react.pdf。", "https://papers.example/react.pdf"),
    ("[4] S. Yao. ReAct. https://openreview.net/forum?id=WE_vluYUL-X.", "https://openreview.net/forum?id=WE_vluYUL-X"),
    ("[4] S. Yao. ReAct. doi:10.48550/arXiv.2210.03629v2.", _REACT_ID),
])
async def test_raw_bibliography_fills_direct_links(db: Database, raw: str, expected: str) -> None:
    result = await resolve_reference(ReferenceResolveRequest(raw_text=raw), db)
    assert result.source == "parsed"
    assert result.ingest_input == expected


@pytest.mark.parametrize("raw", [
    "[4] S. Yao, J. Zhao. Learning Sparse Attention. Proceedings of the Workshop, 2022.",
    "[4] S. Yao, B. Jones, and C. Lee. Learning Sparse Attention. Proceedings of the Workshop, 2022.",
    "[4] S. Yao, B. Jones, & C. Lee. Learning Sparse Attention, October 4, 2022.",
    "[4] Yao et al. (2022). S. Yao, B. Jones, and C. Lee. Learning Sparse Attention, Oct. 4 2022a.",
    "[4] Yao, Shunyu (2022). Learning Sparse Attention.",
    '[4] S. Yao et al. "Learning Sparse Attention". Proceedings of the Workshop, 2022.',
])
async def test_raw_bibliography_extracts_title_author_and_year(
    db: Database, mock_http: respx.MockRouter, raw: str,
) -> None:
    atom = mock_http.get(_ARXIV).mock(return_value=_atom("Learning Sparse Attention"))
    mock_http.get(_OPENALEX).mock(return_value=httpx.Response(200, json={"results": []}))
    mock_http.get(_CROSSREF).mock(return_value=httpx.Response(200, json={"message": {"items": []}}))

    assert (await resolve_reference(ReferenceResolveRequest(raw_text=raw), db)).arxiv_id == _REACT_ID
    assert atom.calls.last.request.url.params["search_query"] == 'ti:"learning sparse attention"'
    assert await resolve_reference(ReferenceResolveRequest(raw_text=raw.replace("2022", "2017")), db) == (
        ReferenceResolveResponse()
    )
    assert await resolve_reference(ReferenceResolveRequest(raw_text=raw, authors="A. Smith"), db) == (
        ReferenceResolveResponse()
    )
    assert atom.call_count == 1


def test_raw_bibliography_splits_long_author_list_before_title_limit() -> None:
    names = ", ".join(["A. Smith", *(f"Given{i} Family{i}" for i in range(90)), "and B. Last"])
    assert len(names) > 1024
    ref = reference_resolver._reference_from_text(f"Smith et al. (2024) {names}. A Long Author List, May 3, 2024b.")
    assert (ref.title, ref.surname, ref.year) == ("a long author list", "smith", 2024)
    assert reference_resolver._reference_from_text(
        "Smith (2024). Simply Attention. Analysis follows.",
    ).title == "simply attention"


async def test_exact_unsegmented_chinese_title_can_resolve_remotely(
    db: Database, mock_http: respx.MockRouter,
) -> None:
    title = "长上下文推理"
    mock_http.get(_ARXIV).mock(return_value=_atom())
    alex = mock_http.get(_OPENALEX).mock(return_value=httpx.Response(200, json={"results": [{
        "display_name": title, "doi": "https://doi.org/10.1234/long-context",
    }]}))

    result = await resolve_reference(ReferenceResolveRequest(raw_text=f"《{title}》，2024。"), db)
    assert alex.calls.last.request.url.params["search"] == title
    assert result.source == "openalex" and result.doi == "10.1234/long-context"


@pytest.mark.parametrize("suffix", [
    "../work", "folder/../work", "folder/..", "%2e%2e/work", "x%2f..%2fwork", "%252e%252e/work",
])
@pytest.mark.parametrize("field", ["doi", "url", "raw_text"])
async def test_doi_dot_segments_are_not_exposed_as_links(
    db: Database, mock_http: respx.MockRouter, suffix: str, field: str,
) -> None:
    doi = f"10.1234/{suffix}"
    value = doi if field == "doi" else f"https://doi.org/{doi}"
    assert await resolve_reference(ReferenceResolveRequest(**{field: value}), db) == ReferenceResolveResponse()
    assert not mock_http.calls


async def test_doi_host_with_trailing_dot_is_also_validated(db: Database) -> None:
    url = "https://doi.org./10.1234/folder/.."
    assert await resolve_reference(ReferenceResolveRequest(url=url), db) == ReferenceResolveResponse()


async def test_doi_path_encodes_reserved_characters(db: Database, mock_http: respx.MockRouter) -> None:
    doi = "10.1234/a?b#c,d"
    encoded = "10.1234/a%3Fb%23c%2Cd"
    mock_http.get(_ARXIV).mock(return_value=_atom())
    alex = mock_http.get(_OPENALEX).mock(return_value=httpx.Response(200, json={"results": []}))
    crossref = mock_http.get(f"{_CROSSREF}/{encoded}").mock(return_value=httpx.Response(404))

    result = await resolve_reference(ReferenceResolveRequest(raw_text=f"[3] doi:{doi}."), db)
    assert result.doi == result.ingest_input == doi
    assert result.preferred_url == f"https://doi.org/{encoded}"
    assert alex.calls.last.request.url.params["filter"] == f"doi:https://doi.org/{encoded}"
    assert crossref.calls.last.request.url.raw_path == f"/works/{encoded}".encode()


@pytest.mark.parametrize(("title", "year"), [
    ("A Different Approach to Planning in Language Models", 2022),
    ("Language Models and Acting in Reasoning Synergizing ReAct", 2022),
    (_REACT, 2018),
])
async def test_rejects_wrong_title_or_year(
    db: Database, mock_http: respx.MockRouter, title: str, year: int
) -> None:
    mock_http.get(_ARXIV).mock(return_value=_atom(title, year=year))
    mock_http.get(_OPENALEX).mock(return_value=httpx.Response(200, json={"results": [{
        "title": title, "publication_year": year, "doi": "https://doi.org/10.1234/wrong",
    }]}))
    mock_http.get(_CROSSREF).mock(return_value=httpx.Response(200, json={"message": {"items": [{
        "title": [title], "DOI": "10.1234/wrong", "published": {"date-parts": [[year]]},
    }]}}))

    result = await resolve_reference(ReferenceResolveRequest(title=_REACT, year="2022b"), db)

    assert result == ReferenceResolveResponse()


async def test_short_titles_require_first_surname_even_on_cache_hit(
    db: Database, mock_http: respx.MockRouter
) -> None:
    title = "Learning Sparse Attention"
    atom = mock_http.get(_ARXIV).mock(return_value=_atom(title))
    alex = mock_http.get(_OPENALEX).mock(return_value=httpx.Response(200, json={"results": []}))
    crossref = mock_http.get(_CROSSREF).mock(return_value=httpx.Response(200, json={"message": {"items": []}}))

    match = await resolve_reference(ReferenceResolveRequest(title=title, authors="Yao, Shunyu"), db)
    wrong_author = await resolve_reference(
        ReferenceResolveRequest(title=title, authors="A. Smith, Shunyu Yao"), db,
    )
    no_author = await resolve_reference(ReferenceResolveRequest(title=title), db)

    assert match.source == "arxiv"
    assert wrong_author == no_author == ReferenceResolveResponse()
    assert atom.call_count == alex.call_count == crossref.call_count == 1


async def test_local_translated_title_and_landing_only(
    db: Database, mock_http: respx.MockRouter
) -> None:
    landing = "https://proceedings.mlr.press/v123/paper.html"
    paper = await db.create_paper(
        canonical_key="url:pmlr", input_raw=landing, input_kind="html_url",
        title="An Evaluation of Long Contexts", original_url=landing,
    )
    await db.update_paper(paper.id, title_zh="基于多语言模型的长上下文推理")

    result = await resolve_reference(ReferenceResolveRequest(title="基于多语言模型的长上下文推理。"), db)

    assert result.source == "library"
    assert result.existing_paper_id == paper.id and result.existing_paper_title == paper.title
    assert result.landing_url == result.preferred_url == landing
    assert result.ingest_input is None
    assert result.preferred_label == "原文页面"
    assert not mock_http.calls


async def test_non_paper_website_keeps_external_link_without_ingest_input(
    db: Database, mock_http: respx.MockRouter
) -> None:
    mock_http.get(_ARXIV).mock(return_value=_atom())
    mock_http.get(_OPENALEX).mock(return_value=httpx.Response(200, json={"results": []}))
    mock_http.get(_CROSSREF).mock(return_value=httpx.Response(200, json={"message": {"items": []}}))

    docs_url = "https://rllm-project.readthedocs.io/en/latest/"
    result = await resolve_reference(
        ReferenceResolveRequest(title="rllm documentation", authors="rLLM", year="2026", url=docs_url), db,
    )
    assert result.preferred_url == docs_url
    assert result.preferred_label == "原文页面"
    assert result.ingest_input is None


@pytest.mark.parametrize("url", [
    "javascript:alert(1)",
    "file:///tmp/paper.pdf",
    "https://[invalid",
    "https://example.org:bad/paper.pdf",
    "http://localhost/paper.pdf",
    "http://127.0.0.1/paper.pdf",
])
async def test_excludes_unsafe_supplied_and_provider_urls(
    db: Database, mock_http: respx.MockRouter, url: str
) -> None:
    mock_http.get(_ARXIV).mock(return_value=_atom())
    mock_http.get(_OPENALEX).mock(return_value=httpx.Response(200, json={"results": [{
        "display_name": _REACT,
        "primary_location": {"landing_page_url": url},
        "locations": [{"is_oa": True, "pdf_url": url}],
    }]}))
    mock_http.get(_CROSSREF).mock(return_value=httpx.Response(200, json={"message": {"items": []}}))

    assert await resolve_reference(ReferenceResolveRequest(title=_REACT, url=url), db) == ReferenceResolveResponse()


def test_route_degrades_to_parsed_doi_and_live_library_on_provider_errors(
    tmp_path: Path, mock_http: respx.MockRouter
) -> None:
    doi = "10.1234/Citation"
    mock_http.get(_ARXIV).mock(side_effect=httpx.ReadTimeout("offline"))
    mock_http.get(_OPENALEX).mock(return_value=httpx.Response(200, text="not JSON"))
    crossref = mock_http.get(f"{_CROSSREF}/{doi.lower()}").mock(return_value=httpx.Response(503))
    token = "reference-resolver-test-token"
    app = create_app(data_dir=tmp_path, client_token=token, start_scheduler=False)

    async def seed() -> str:
        paper = await app.state.db.create_paper(
            canonical_key="doi:citation", input_raw=doi, input_kind="doi",
            title="Library title", doi=doi.lower(),
        )
        return paper.id

    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        paper_id = client.portal.call(seed)
        response = client.post(
            "/api/references/resolve", json={"doi": f"https://doi.org/{doi}"},
            headers={"X-PF-Token": token},
        )

    assert crossref.called
    assert response.status_code == 200
    assert response.json() == ReferenceResolveResponse(
        doi=doi, preferred_url=f"https://doi.org/{doi}", preferred_label=f"DOI:{doi}",
        ingest_input=doi, existing_paper_id=paper_id, existing_paper_title="Library title", source="parsed",
    ).model_dump()
