"""Recover in-document destinations for numbered references and detached footnotes."""

from __future__ import annotations

import html
import logging
import re
import tarfile
import zipfile
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote, unquote

from bs4 import BeautifulSoup, NavigableString, Tag

from ..schemas import PaperBlock
from .tex_engine import (
    TexFootnote,
    _clean_latex_inline,
    _read_balanced_group,
    extract_tex_footnotes,
)

logger = logging.getLogger(__name__)

_NUMBER = r"[0-9]+(?:[.．][0-9]+)*(?:[a-zA-Z])?(?![A-Za-z0-9_]|[.．][0-9])"
_APPENDIX = r"[A-Z](?:[.．][0-9]+)*(?![A-Za-z0-9])"
_HAN = r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af]"
_ZH_REFERENCE_BOUNDARY = rf"(?:(?<!{_HAN})|(?<=[见如在据由从到和与及对将把看按依详参附下上中为是即跟同比较第]))"
CROSS_REFERENCE = re.compile(
    rf"(?<![A-Za-z0-9_])(?:(?P<figure>(?:Figure|Fig\.?)\s+)|(?P<table>Table\s+)"
    rf"|(?P<section>(?:Section|Sec\.?)\s+))(?P<number>{_NUMBER})(?![0-9])"
    rf"|{_ZH_REFERENCE_BOUNDARY}(?:图\s*(?P<zh_figure>{_NUMBER})|表\s*(?P<zh_table>{_NUMBER}))"
    rf"|第\s*(?P<zh_section>{_NUMBER})\s*节"
    rf"|(?:(?<![A-Za-z0-9_])Appendix\s+|附录\s*)(?P<appendix>(?-i:{_APPENDIX}))",
    re.IGNORECASE,
)
SKIP_INLINE = frozenset({"code", "pre", "math", "svg", "script", "style", "kbd", "samp", "tt"})
_CAPTION = re.compile(rf"^\s*(?P<kind>Figure|Fig\.?|Table|图|表)\s*(?P<number>{_NUMBER})(?=\s|[:：.．]|$)", re.IGNORECASE)
_SECTION = re.compile(rf"^(?:Section\s+)?({_NUMBER})(?=[\s.:：、]|$)", re.IGNORECASE)
_APPENDIX_HEADER = re.compile(rf"^(?:(Appendix|附录)\s*)?({_APPENDIX})(?=[\s.:：、]|$)")
_DOTTED_ID = re.compile(r"[\w:-]+(?:\.[\w:-]+)+")
_HTML_ID = re.compile(r"\bid\s*=", re.IGNORECASE)
_FOOTNOTE_ID = re.compile(r"footnote([1-9][0-9]{0,8})")
_TEX_URL = re.compile(r"\\(url|href|nolinkurl)(?![A-Za-z@])")
_TEX_URL_ESCAPE = re.compile(r"\\(?:([#&%_])|~\{\}|string\s*~)")
_WORD = re.compile(r"[^\W_]+", re.UNICODE)


def parse_fragment(markup: str) -> BeautifulSoup:
    # html.parser keeps standalone cells, SVG, and block boundaries inside stored fragments.
    return BeautifulSoup(markup, "html.parser")


def internal_href(identifier: str) -> str | None:
    if identifier and not re.search(r"[\s<>\"'\x00-\x1f\x7f\ud800-\udfff]", identifier):
        return "#" + quote(identifier, safe=":._-~")
    return None


def fragment_id(href: object) -> str | None:
    if isinstance(href, str) and href.startswith("#") and len(href) > 1:
        return unquote(href[1:])
    return None


def document_id_owners(blocks: list[PaperBlock]) -> dict[str, list[int]]:
    """Index actual IDs, treating the same block's wrapper/inner ID as one rendered anchor."""
    owners: dict[str, list[int]] = defaultdict(list)
    for index, block in enumerate(blocks):
        inner = []
        if _HTML_ID.search(block.en_html):
            inner = [str(tag["id"]) for tag in parse_fragment(block.en_html).find_all(id=True)]
        if (identifier := block.dom_attrs.get("id")) and identifier not in inner:
            owners[identifier].append(index)
        for identifier in inner:
            owners[identifier].append(index)
    return owners


def document_ids(blocks: list[PaperBlock]) -> dict[str, int]:
    return {identifier: owners[0] for identifier, owners in document_id_owners(blocks).items()}


def cross_reference_key(match: re.Match[str]) -> tuple[str, str]:
    if number := match["number"]:
        kind = next(kind for kind in ("figure", "table", "section") if match[kind])
    elif number := match["appendix"]:
        kind = "appendix"
    else:
        kind, number = next((kind, match["zh_" + kind]) for kind in ("figure", "table", "section") if match["zh_" + kind])
    return kind, number.replace("．", ".").casefold()


def _add_anchor(block: PaperBlock, identifier: str) -> PaperBlock:
    if not block.dom_attrs.get("id"):
        return block.model_copy(update={"dom_attrs": {**block.dom_attrs, "id": identifier}})
    span = f'<span aria-hidden="true" class="pf-anchor-preserve" id="{html.escape(identifier, quote=True)}"></span>'
    return block.model_copy(update={"en_html": span + block.en_html})


def _restore_dotted_anchors(blocks: list[PaperBlock], ids: dict[str, int]) -> None:
    dangling = set()
    for block in blocks:
        for markup in (block.en_html, block.draft_zh_html, block.polished_zh_html):
            if markup and 'href=' in markup:
                dangling.update(
                    target for anchor in parse_fragment(markup).find_all("a", href=True)
                    if (target := fragment_id(anchor["href"])) and target not in ids and _DOTTED_ID.fullmatch(target)
                )
    if not dangling:
        return
    descendants = {}
    for identifier, index in ids.items():
        prefix = identifier
        while "." in prefix:
            prefix = prefix.rsplit(".", 1)[0]
            if prefix in dangling:
                descendants[prefix] = min(index, descendants.get(prefix, index))
    for identifier, index in sorted(descendants.items()):
        child_index = index
        if index:
            prev = blocks[index - 1]
            if (
                "ltx_title_paragraph" in prev.dom_attrs.get("class", "").split()
                or (prev.kind == "heading" and prev.section_level >= 4)
                or prev.dom_tag in {"h5", "h6"}
            ):
                index -= 1
        if index == child_index and blocks[index].kind == "caption":
            # A missing figure/table is recovered separately and owns its caption's parent ID.
            continue
        blocks[index] = _add_anchor(blocks[index], identifier)
        ids[identifier] = index


def _heading_label(block: PaperBlock) -> str:
    if "ltx_tag" in block.en_html and (tag := parse_fragment(block.en_html).select_one(
        ".ltx_tag_section, .ltx_tag_subsection, .ltx_tag_subsubsection, .ltx_tag_appendix, .ltx_tag_paragraph"
    )):
        return tag.get_text(" ", strip=True)
    return (block.en_plain or block.en_text or parse_fragment(block.en_html).get_text()).strip()


def _caption_key(text: str) -> tuple[str, str] | None:
    if match := _CAPTION.match(text):
        kind = "table" if match["kind"].lower() in {"table", "表"} else "figure"
        return kind, match["number"].replace("．", ".").casefold()
    return None


def caption_prefix_length(text: str) -> int:
    if (label := _CAPTION.match(text)) and re.match(r"\s*[:：.．](?![0-9])", text[label.end():]):
        return label.end()
    return 0


@dataclass(slots=True)
class InternalTargets:
    by_label: dict[tuple[str, str], str] = field(default_factory=dict)
    pending: dict[str, int] = field(default_factory=dict)
    used: set[str] = field(default_factory=set)

    def lookup(self, match: re.Match[str]) -> str | None:
        if identifier := self.by_label.get(cross_reference_key(match)):
            self.used.add(identifier)
            return identifier
        return None

    def install(self, blocks: list[PaperBlock]) -> list[PaperBlock]:
        for identifier, index in self.pending.items():
            if identifier in self.used:
                blocks[index] = _add_anchor(blocks[index], identifier)
        return blocks


def repair_internal_targets(blocks: list[PaperBlock]) -> InternalTargets:
    from .pdf_visuals import (
        _extract_caption_text_for_block,
        _extract_orig_id,
        _visual_block_kind,
    )

    ids = document_ids(blocks)
    _restore_dotted_anchors(blocks, ids)
    keys: dict[tuple[str, str], list[int]] = defaultdict(list)
    captions: dict[tuple[str, str], list[int]] = defaultdict(list)
    appendix = False
    for index, block in enumerate(blocks):
        classes = set(block.dom_attrs.get("class", "").split())
        if block.kind == "heading":
            label = _heading_label(block)
            appendix |= "ltx_title_appendix" in classes or bool(re.match(r"^(?:Appendix\b|附录)", label, re.IGNORECASE))
            if (m := _APPENDIX_HEADER.match(label)) and (appendix or m[1]):
                keys["appendix", m[2].replace("．", ".").casefold()].append(index)
            elif m := _SECTION.match(label):
                keys["section", m[1].replace("．", ".").casefold()].append(index)
        elif block.kind == "caption" and block.dom_attrs.get("caption_role") != "subcaption":
            if key := _caption_key(block.en_plain or block.en_text or parse_fragment(block.en_html).get_text()):
                captions[key].append(index)
        elif kind := _visual_block_kind(block):
            caption = _extract_caption_text_for_block(blocks, index, is_table_el=kind == "table")
            caption = caption or (block.en_plain if _CAPTION.match(block.en_plain) else "")
            if (key := _caption_key(caption)) and key[0] == kind:
                keys[key].append(index)
    for key, indices in captions.items():
        keys.setdefault(key, indices)

    targets = InternalTargets()
    for key, indices in keys.items():
        if len(indices) != 1:
            continue
        index = indices[0]
        block = blocks[index]
        identifier = block.dom_attrs.get("id")
        if not identifier and key[0] in {"table", "figure"} and block.kind != "caption":
            identifier = _extract_orig_id(block)
        if not identifier and key[0] in {"section", "appendix"}:
            identifier = block.section_id if block.section_level < 4 else None
        if not identifier or not internal_href(identifier) or ids.get(identifier, index) != index:
            identifier = f"pf-{key[0]}-{block.block_id}"
            while identifier in ids:
                identifier += "-ref"
        if identifier not in ids:
            targets.pending[identifier] = index
            ids[identifier] = index
        targets.by_label[key] = identifier
    return targets


def _context_words(text: str) -> list[str]:
    text = _clean_latex_inline(text).casefold()
    return _WORD.findall(text)


def _shared_edge(left: list[str], right: list[str]) -> int:
    matched = 0
    for a, b in zip(left, right):
        if a != b:
            break
        matched += 1
    return matched


def _match_footnote(
    candidates: list[TexFootnote], identifier: str, mark: str, before: str, after: str,
) -> TexFootnote | None:
    before_words, after_words = _context_words(before), _context_words(after)
    indexed = _FOOTNOTE_ID.fullmatch(identifier)
    ordinal = int(mark) if mark.isascii() and mark.isdigit() and len(mark) < 10 else None
    scores: list[tuple[int, int, TexFootnote]] = []
    for note in candidates:
        left = _shared_edge(before_words[::-1], _context_words(note.before)[::-1])
        right = _shared_edge(after_words, _context_words(note.after))
        mark_agrees = note.mark == mark and (indexed is None or int(indexed[1]) == ordinal)
        if max(left, right) >= 3 or (left and right and left + right >= 3) or mark_agrees:
            scores.append((left + right, int(mark_agrees), note))
    scores.sort(key=lambda item: item[:2], reverse=True)
    if scores and (len(scores) == 1 or scores[0][:2] > scores[1][:2]):
        return scores[0][2]
    return None


def _footnote_html(body: str) -> str:
    from .reference_resolver import _http_url, linkify_reference_text

    def prose(raw: str) -> str:
        if not (text := _clean_latex_inline(raw)):
            return " " if raw else ""
        before = " " if raw[0].isspace() or raw[0] == "~" else ""
        after = " " if raw[-1].isspace() or raw[-1] == "~" else ""
        return before + linkify_reference_text(text) + after

    parts, pos = [], 0
    for match in _TEX_URL.finditer(body):
        if match.start() < pos:
            continue
        url, end = _read_balanced_group(body, match.end())
        if url is None:
            continue
        url = _TEX_URL_ESCAPE.sub(lambda escape: escape[1] or "~", url)
        label = url
        if match[1] == "href":
            label, end = _read_balanced_group(body, end)
            if label is None:
                continue
            label = _clean_latex_inline(label)
        parts.append(prose(body[pos:match.start()]))
        text = html.escape(label)
        if match[1] != "nolinkurl" and (target := _http_url(url)):
            text = f'<a href="{html.escape(target, quote=True)}">{text}</a>'
        parts.append(text)
        pos = end
    parts.append(prose(body[pos:]))
    return "".join(parts).strip()


def _footnote_context(soup: BeautifulSoup, anchor: Tag) -> tuple[str, str]:
    left, right = [], []
    parts = left
    descendants = {id(node) for node in anchor.descendants}
    for node in soup.descendants:
        if node is anchor:
            parts = right
        elif isinstance(node, NavigableString) and id(node) not in descendants:
            parts.append(str(node))
    return "".join(left)[-350:], "".join(right)[:350]


def recover_tex_footnotes(blocks: list[PaperBlock], tex_path: Path) -> list[PaperBlock]:
    from .dom_extractor import _has_translatable_prose, _tokenize_inline_content

    ids = document_ids(blocks)
    refs = []
    for block in blocks:
        if "pf-footnote-ref" not in block.en_html:
            continue
        soup = parse_fragment(block.en_html)
        for anchor in soup.select("a.pf-footnote-ref[href]"):
            identifier = fragment_id(anchor["href"])
            if identifier and identifier not in ids and internal_href(identifier):
                refs.append((block, identifier, anchor.get_text(strip=True), _footnote_context(soup, anchor)))
    if not refs:
        return blocks
    try:
        notes = extract_tex_footnotes(tex_path)
    except (OSError, ValueError, EOFError, tarfile.TarError, zipfile.BadZipFile, zlib.error):
        logger.info("TeX source unavailable for footnote recovery", exc_info=True)
        return blocks

    inserted: dict[str, list[PaperBlock]] = defaultdict(list)
    block_ids = {block.block_id for block in blocks}
    for block, identifier, mark, (before, after) in refs:
        if identifier in ids or not (note := _match_footnote(notes, identifier, mark, before, after)):
            continue
        markup = _footnote_html(note.body)
        if not markup:
            continue
        fragment = parse_fragment(markup)
        text, plain, placeholders = _tokenize_inline_content(fragment)
        translatable = _has_translatable_prose(text)
        block_id = f"fn_{block.block_id}_{identifier}"
        while block_id in block_ids:
            block_id += "_note"
        inserted[block.block_id].append(PaperBlock(
            paper_id=block.paper_id, block_id=block_id, order_index=block.order_index,
            section_id=block.section_id, section_title=block.section_title, section_level=block.section_level,
            kind="footnote", dom_tag="aside", dom_attrs={
                "id": identifier, "class": "pf-footnote", "data-footnote-mark": mark or note.mark,
            },
            en_html=markup, en_text=text if translatable else "", en_plain=plain or fragment.get_text(" ", strip=True),
            placeholders=placeholders if translatable else [], translatable=translatable,
            status="pending" if translatable else "skipped",
        ))
        ids[identifier] = block.order_index
        block_ids.add(block_id)
        notes.remove(note)
    if not inserted:
        return blocks
    out = [item for block in blocks for item in (block, *inserted.get(block.block_id, []))]
    return [
        block if block.order_index == index else block.model_copy(update={"order_index": index})
        for index, block in enumerate(out)
    ]
