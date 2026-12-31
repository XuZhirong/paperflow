"""Safe TeX source archive extractor, macro/term miner, and hierarchical prescan builder."""

from __future__ import annotations

import gzip
import io
import logging
import posixpath
import re
import tarfile
import zipfile
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from threading import Lock

from backend.config import PRESCAN_MAX_CHARS

logger = logging.getLogger(__name__)

# Extraction safety limits (defend against Zip-Slip and decompression bombs)
MAX_TEX_UNCOMPRESSED_BYTES: int = 100 * 1024 * 1024
MAX_SINGLE_TEX_FILE_BYTES: int = 20 * 1024 * 1024
MAX_EXPANDED_CHARS: int = 4_000_000
MAX_INCLUDE_DEPTH: int = 24
MAX_ARCHIVE_MEMBERS: int = 2_000

_TEXT_EXTENSIONS: frozenset[str] = frozenset({".tex", ".sty", ".cls", ".bib", ".bbl", ".def", ".ltx"})
_FIGURE_ASSET_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".png", ".jpg", ".jpeg", ".webp"})
_PDF_MAGIC = b"%PDF-"
_GZIP_MAGIC = b"\x1f\x8b"
_ZIP_MAGIC = b"PK\x03\x04"
_TEX_READ_LOCK = Lock()


class UnsafeArchiveError(ValueError):
    """Raised when an archive violates Zip-Slip path safety or decompression caps."""


@dataclass(slots=True)
class TexContext:
    """Structured context mined from arXiv `.tex` sources for Stage-2 prescan & formula breakdown."""

    full_text: str
    prescan_excerpt: str
    macros: dict[str, str] = field(default_factory=dict)
    term_candidates: list[str] = field(default_factory=list)
    section_titles: list[str] = field(default_factory=list)


@dataclass(slots=True)
class TexStandaloneFigureAsset:
    """Single standalone non-TikZ, non-composite figure asset extracted safely from a `.tex` archive."""

    figure_index: int
    label: str | None
    caption_text: str
    asset_path: str
    asset_ext: str
    data: bytes


# ---------------------------------------------------------------------------
# Magic-Byte Detection & Safe In-Memory Archive Reading
# ---------------------------------------------------------------------------


def _normalize_archive_path(member_name: str) -> str:
    """Validate and normalize a tar/zip member path; reject traversal or absolute paths."""
    raw = member_name.replace("\\", "/").strip()
    if not raw:
        raise UnsafeArchiveError("Archive contains empty member path")
    if raw.startswith("/") or re.match(r"^[A-Za-z]:/", raw):
        raise UnsafeArchiveError(f"Absolute path blocked in TeX archive: {member_name!r}")

    parts = [p for p in raw.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise UnsafeArchiveError(f"Path traversal blocked in TeX archive: {member_name!r}")

    normalized = posixpath.normpath("/".join(parts)) if parts else ""
    if not normalized or normalized == "." or normalized.startswith("..") or normalized.startswith("/"):
        raise UnsafeArchiveError(f"Unsafe normalized path in TeX archive: {member_name!r}")
    return normalized


def _read_bounded_stream(stream: io.BufferedIOBase | io.RawIOBase | gzip.GzipFile, max_bytes: int, total_budget: list[int]) -> bytes:
    """Read from a stream while strictly enforcing per-file and total uncompressed byte caps."""
    chunks: list[bytes] = []
    file_total = 0
    while True:
        chunk = stream.read(65536)
        if not chunk:
            break
        file_total += len(chunk)
        total_budget[0] += len(chunk)
        if file_total > max_bytes:
            raise UnsafeArchiveError(f"Archive member exceeds single-file cap ({max_bytes} bytes)")
        if total_budget[0] > MAX_TEX_UNCOMPRESSED_BYTES:
            raise UnsafeArchiveError(
                f"Archive exceeds total uncompressed size cap ({MAX_TEX_UNCOMPRESSED_BYTES} bytes)"
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _decode_tex_bytes(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1", errors="replace")


def _is_text_candidate_path(norm_path: str) -> bool:
    ext = posixpath.splitext(norm_path)[1].lower()
    if ext in _TEXT_EXTENSIONS:
        return True
    # Some arXiv single-file tarballs omit the .tex suffix on the root file
    return ext == ""


def _is_likely_text(data: bytes) -> bool:
    if not data:
        return False
    if data.startswith(_PDF_MAGIC):
        return False
    sample = data[:4096]
    return b"\x00" not in sample


def _is_figure_asset_path(norm_path: str) -> bool:
    return posixpath.splitext(norm_path)[1].lower() in _FIGURE_ASSET_EXTENSIONS


def _extract_tar_to_memory(
    tar_bytes: bytes,
    total_budget: list[int],
    *,
    media_out: dict[str, bytes] | None = None,
) -> dict[str, str]:
    files: dict[str, str] = {}
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tf:
        members = tf.getmembers()
        if len(members) > MAX_ARCHIVE_MEMBERS:
            raise UnsafeArchiveError(
                f"Archive member count {len(members)} exceeds cap {MAX_ARCHIVE_MEMBERS}"
            )
        for member in members:
            # Always validate member name first, even for directories/symlinks
            raw_name = member.name.rstrip("/")
            if not raw_name or raw_name == ".":
                continue
            norm_path = _normalize_archive_path(raw_name)

            if member.isdir():
                continue
            if member.issym() or member.islnk() or member.isdev():
                # Validate symlink target too so malicious links are caught or never followed
                linkname = (member.linkname or "").replace("\\", "/")
                if linkname.startswith("/") or ".." in linkname.split("/"):
                    raise UnsafeArchiveError(
                        f"Unsafe symlink target in TeX archive: {member.name!r} -> {member.linkname!r}"
                    )
                continue
            if not member.isfile():
                continue

            want_media = media_out is not None and _is_figure_asset_path(norm_path)
            want_text = _is_text_candidate_path(norm_path)

            if not want_text and not want_media:
                # Still guard declared uncompressed size on skipped media so bombs fail early
                if member.size > MAX_TEX_UNCOMPRESSED_BYTES:
                    raise UnsafeArchiveError(
                        f"Oversized binary member in TeX archive: {member.name!r} ({member.size} bytes)"
                    )
                continue
            if member.size > MAX_SINGLE_TEX_FILE_BYTES and not want_text:
                continue

            fh = tf.extractfile(member)
            if fh is None:
                continue
            data = _read_bounded_stream(fh, MAX_SINGLE_TEX_FILE_BYTES, total_budget)
            if want_media and media_out is not None:
                media_out[norm_path] = data
            elif want_text and _is_likely_text(data):
                files[norm_path] = _decode_tex_bytes(data)
    return files


def _extract_zip_to_memory(
    raw_bytes: bytes,
    total_budget: list[int],
    *,
    media_out: dict[str, bytes] | None = None,
) -> dict[str, str]:
    files: dict[str, str] = {}
    with zipfile.ZipFile(io.BytesIO(raw_bytes), mode="r") as zf:
        infos = zf.infolist()
        if len(infos) > MAX_ARCHIVE_MEMBERS:
            raise UnsafeArchiveError(
                f"ZIP archive member count {len(infos)} exceeds cap {MAX_ARCHIVE_MEMBERS}"
            )
        for info in infos:
            raw_name = info.filename.rstrip("/")
            if not raw_name or raw_name == ".":
                continue
            norm_path = _normalize_archive_path(raw_name)
            if info.is_dir():
                continue
            # Reject symlinks encoded in UNIX external attributes (0o120000)
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == 0o120000:
                raise UnsafeArchiveError(f"Symlink entry blocked in ZIP archive: {info.filename!r}")

            want_media = media_out is not None and _is_figure_asset_path(norm_path)
            want_text = _is_text_candidate_path(norm_path)
            if not want_text and not want_media:
                if info.file_size > MAX_TEX_UNCOMPRESSED_BYTES:
                    raise UnsafeArchiveError(
                        f"Oversized binary member in ZIP archive: {info.filename!r}"
                    )
                continue
            if info.file_size > MAX_SINGLE_TEX_FILE_BYTES and not want_text:
                continue
            with zf.open(info, "r") as fh:
                data = _read_bounded_stream(fh, MAX_SINGLE_TEX_FILE_BYTES, total_budget)
            if want_media and media_out is not None:
                media_out[norm_path] = data
            elif want_text and _is_likely_text(data):
                files[norm_path] = _decode_tex_bytes(data)
    return files


def _is_tar_bytes(data: bytes) -> bool:
    if len(data) >= 265 and data[257:262] == b"ustar":
        return True
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:"):
            return True
    except tarfile.TarError:
        return False


def _tex_revision(path: Path) -> tuple[Path, int, int]:
    path = Path(path).resolve()
    info = path.stat()
    return path, info.st_mtime_ns, info.st_size


@lru_cache(maxsize=2)
def _read_tex_bytes(path: Path, mtime_ns: int, size: int) -> tuple[bytes, bool]:
    raw = path.read_bytes()
    if raw.startswith(_GZIP_MAGIC):
        with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as gz:
            return _read_bounded_stream(gz, MAX_TEX_UNCOMPRESSED_BYTES, [0]), True
    return raw, False


@lru_cache(maxsize=4)
def _load_tex_virtual_fs(
    path: Path, mtime_ns: int, size: int, *, include_media: bool = False,
) -> tuple[dict[str, str], dict[str, bytes]]:
    """Load text and optional media, reusing the decompressed archive across consumers."""
    with _TEX_READ_LOCK:
        raw, gzipped = _read_tex_bytes(path, mtime_ns, size)
    media: dict[str, bytes] = {}
    if not raw:
        return {}, media

    if raw.startswith(_PDF_MAGIC):
        logger.info("TeX archive %s is a PDF (no LaTeX source available)", path)
        return {}, media

    total_budget = [0]
    media_out = media if include_media else None

    if raw.startswith(_ZIP_MAGIC):
        return _extract_zip_to_memory(raw, total_budget, media_out=media_out), media

    if _is_tar_bytes(raw):
        return _extract_tar_to_memory(raw, total_budget, media_out=media_out), media

    if _is_likely_text(raw):
        return {"main.tex" if gzipped else path.name: _decode_tex_bytes(raw)}, media

    return {}, media


# ---------------------------------------------------------------------------
# Comment Stripping, Root Detection & Recursive \input / \include Expansion
# ---------------------------------------------------------------------------

_DOCUMENTCLASS_RE = re.compile(r"\\documentclass\b")
_BEGIN_DOC_RE = re.compile(r"\\begin\s*\{document\}")
_END_DOC_RE = re.compile(r"\\end\s*\{document\}")
_INCLUDE_CMD_RE = re.compile(
    r"\\(?:input|include|subfile)(?![A-Za-z@])\s*(?:\{\s*([^}]+?)\s*\}|([A-Za-z0-9_./-]+))"
)


def strip_tex_comments(text: str) -> str:
    """Remove unescaped `%` comments line-by-line while preserving `\\%`."""
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        cut_idx: int | None = None
        i = 0
        n = len(line)
        while i < n:
            if line[i] == "%":
                # Count consecutive preceding backslashes
                bs = 0
                j = i - 1
                while j >= 0 and line[j] == "\\":
                    bs += 1
                    j -= 1
                if bs % 2 == 0:
                    cut_idx = i
                    break
            i += 1
        cleaned_lines.append(line if cut_idx is None else line[:cut_idx])
    return "\n".join(cleaned_lines)


def _select_root_tex(files: dict[str, str]) -> str | None:
    """Identify the primary root `.tex` file containing `\\documentclass`."""
    tex_files = [
        path for path in files if path.lower().endswith((".tex", ".ltx")) or "." not in posixpath.basename(path)
    ]
    if not tex_files:
        return None
    if len(tex_files) == 1:
        return tex_files[0]

    preferred_names = {"main.tex", "paper.tex", "ms.tex", "manuscript.tex", "article.tex"}
    sources = {path: strip_tex_comments(files[path]) for path in tex_files}
    included = {
        path: {
            resolved for match in _INCLUDE_CMD_RE.finditer(source)
            if (resolved := _resolve_include_target(match[1] or match[2], path, files)) and resolved != path
        }
        for path, source in sources.items()
    }
    descendants = set().union(*included.values())
    markers = {
        path: (bool(_DOCUMENTCLASS_RE.search(source)), bool(_BEGIN_DOC_RE.search(source)))
        for path, source in sources.items()
    }

    def score(path: str) -> tuple[bool, bool, bool, bool, bool, bool, bool, int, int]:
        source = sources[path]
        name = posixpath.basename(path).lower()
        supplemental = re.search(r"(?:^|[-_.\s])(?:supp(?:lement\w*)?|appendix)(?=$|[-_.\s])", name)
        docclass, document = markers[path]
        pending, visited = list(included[path]), {path}
        while pending and not (docclass and document):
            child = pending.pop()
            if child in visited or child not in sources:
                continue
            visited.add(child)
            child_class, child_document = markers[child]
            docclass |= child_class
            document |= child_document
            pending.extend(included[child])
        return (
            docclass, document, path not in descendants,
            not supplemental, name in preferred_names, bool(included[path]),
            bool(re.search(r"\\(?:section|title|begin\s*\{abstract\})\b", source)),
            -path.count("/"), len(source),
        )

    return max(tex_files, key=score)


def _resolve_include_target(target: str, current_file: str, files: dict[str, str]) -> str | None:
    """Resolve an `\\input`/`\\include` target (with optional omitted `.tex` suffix)."""
    cleaned = target.strip().strip('"').strip("'").replace("\\", "/")
    if not cleaned or cleaned.startswith("/") or ".." in cleaned.split("/"):
        return None

    cur_dir = posixpath.dirname(current_file)
    candidates: list[str] = []
    for base in ([cur_dir, ""] if cur_dir else [""]):
        joined = posixpath.normpath(posixpath.join(base, cleaned)) if base else posixpath.normpath(cleaned)
        if joined.startswith(".."):
            continue
        candidates.append(joined)
        if not joined.lower().endswith(".tex"):
            candidates.append(f"{joined}.tex")

    for cand in candidates:
        if cand in files:
            return cand

    # Case-insensitive fallback lookup
    lower_map = {k.lower(): k for k in files}
    for cand in candidates:
        matched = lower_map.get(cand.lower())
        if matched is not None:
            return matched
    return None


def _expand_includes(
    root_path: str,
    files: dict[str, str],
    *,
    active_stack: set[str] | None = None,
    depth: int = 0,
    total_chars: list[int] | None = None,
) -> str:
    """Recursively expand `\\input`/`\\include` with cycle protection and character cap."""
    stack = set(active_stack) if active_stack is not None else set()
    budget = total_chars if total_chars is not None else [0]

    if depth > MAX_INCLUDE_DEPTH or root_path in stack or budget[0] >= MAX_EXPANDED_CHARS:
        return ""

    raw_content = files.get(root_path, "")
    stripped = strip_tex_comments(raw_content)
    stack.add(root_path)

    out_parts: list[str] = []
    last_idx = 0
    for match in _INCLUDE_CMD_RE.finditer(stripped):
        chunk = stripped[last_idx : match.start()]
        out_parts.append(chunk)
        budget[0] += len(chunk)
        last_idx = match.end()

        if budget[0] >= MAX_EXPANDED_CHARS:
            break

        target_raw = match.group(1) or match.group(2) or ""
        resolved = _resolve_include_target(target_raw, root_path, files)
        if resolved and resolved not in stack:
            expanded = _expand_includes(
                resolved,
                files,
                active_stack=stack,
                depth=depth + 1,
                total_chars=budget,
            )
            out_parts.append("\n")
            out_parts.append(expanded)
            out_parts.append("\n")
        else:
            # Keep non-resolvable or cyclic references out to avoid noise/infinite loops
            out_parts.append("")

    if budget[0] < MAX_EXPANDED_CHARS:
        tail = stripped[last_idx:]
        remaining = MAX_EXPANDED_CHARS - budget[0]
        out_parts.append(tail[:remaining])
        budget[0] += min(len(tail), remaining)

    stack.remove(root_path)
    return "".join(out_parts)


def _tex_document_body(expanded: str) -> str:
    start = _BEGIN_DOC_RE.search(expanded)
    end = _END_DOC_RE.search(expanded, start.end() if start else 0)
    return expanded[start.end() if start else 0 : end.start() if end else len(expanded)]


@lru_cache(maxsize=4)
def _expanded_tex(path: Path, mtime_ns: int, size: int) -> tuple[dict[str, str], str | None, str]:
    files, _ = _load_tex_virtual_fs(path, mtime_ns, size)
    root = _select_root_tex(files)
    return files, root, _expand_includes(root, files) if root else ""


# ---------------------------------------------------------------------------
# Balanced-Brace Parsing, Macro Mining, Term Candidates & Section Titles
# ---------------------------------------------------------------------------


def _skip_ws(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos].isspace():
        pos += 1
    return pos


def _read_balanced_group(text: str, pos: int, open_ch: str = "{", close_ch: str = "}") -> tuple[str | None, int]:
    """Read a brace/bracket-balanced group starting at `pos`, handling escaped delimiters."""
    pos = _skip_ws(text, pos)
    n = len(text)
    if pos >= n or text[pos] != open_ch:
        return None, pos

    depth = 1
    i = pos + 1
    start = i
    while i < n and depth > 0:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start:i], i + 1
        i += 1
    return None, pos


@dataclass(frozen=True, slots=True)
class TexFootnote:
    mark: str
    body: str
    before: str
    after: str


def extract_tex_footnotes(path: Path) -> list[TexFootnote]:
    """Read footnote bodies in document order without unpacking or running TeX."""
    _, _, expanded = _expanded_tex(*_tex_revision(path))
    body = _tex_document_body(expanded)
    notes = []
    counter, end = 0, 0
    for match in re.finditer(r"(?<!\\)\\footnote(?![A-Za-z@])", body):
        if match.start() < end:
            continue
        mark, pos = _read_balanced_group(body, match.end(), "[", "]")
        content, end = _read_balanced_group(body, pos)
        if content is None:
            continue
        if mark is None:
            counter += 1
            mark = str(counter)
        notes.append(TexFootnote(mark.strip(), content, body[max(0, match.start() - 350):match.start()], body[end:end + 350]))
    return notes


_MACRO_CMD_RE = re.compile(
    r"\\(?P<kind>newcommand|renewcommand|providecommand|DeclareMathOperator|def)(?P<star>\*?)(?![A-Za-z@])"
)


def extract_tex_macros(tex_sources: list[str]) -> dict[str, str]:
    """Extract `\\newcommand`, `\\renewcommand`, `\\DeclareMathOperator`, and simple `\\def` macros."""
    macros: dict[str, str] = {}
    for src in tex_sources:
        cleaned = strip_tex_comments(src)
        n = len(cleaned)
        for match in _MACRO_CMD_RE.finditer(cleaned):
            kind = match.group("kind")
            star = match.group("star")
            pos = _skip_ws(cleaned, match.end())
            if pos >= n:
                continue

            # Parse macro name: either `{\foo}` or `\foo`
            macro_name: str | None = None
            if cleaned[pos] == "{":
                grp, pos = _read_balanced_group(cleaned, pos, "{", "}")
                if grp:
                    macro_name = grp.strip()
            elif cleaned[pos] == "\\":
                name_match = re.match(r"\\[A-Za-z@]+", cleaned[pos:])
                if name_match:
                    macro_name = name_match.group(0)
                    pos += len(macro_name)

            if not macro_name or not macro_name.startswith("\\") or len(macro_name) > 48:
                continue

            if kind == "DeclareMathOperator":
                body, _ = _read_balanced_group(cleaned, pos, "{", "}")
                if body is not None:
                    op_cmd = r"\operatorname*" if star else r"\operatorname"
                    definition = f"{op_cmd}{{{body.strip()}}}"
                    if len(definition) <= 240:
                        macros[macro_name] = definition
                continue

            if kind == "def":
                # Support 0-arg or simple parameter pattern `#1#2{...}`
                pos = _skip_ws(cleaned, pos)
                while pos < n and cleaned[pos] in "#0123456789 \t":
                    pos += 1
                body, _ = _read_balanced_group(cleaned, pos, "{", "}")
                if body is not None:
                    val = " ".join(body.strip().split())
                    if val and len(val) <= 240:
                        macros[macro_name] = val
                continue

            # newcommand / renewcommand / providecommand: skip optional [argc] and [default]
            for _ in range(2):
                pos = _skip_ws(cleaned, pos)
                if pos < n and cleaned[pos] == "[":
                    _, pos = _read_balanced_group(cleaned, pos, "[", "]")
            body, _ = _read_balanced_group(cleaned, pos, "{", "}")
            if body is not None:
                val = " ".join(body.strip().split())
                if val and len(val) <= 280:
                    macros[macro_name] = val
    return macros


_SECTION_CMD_RE = re.compile(
    r"\\(?P<level>chapter|section|subsection|subsubsection)(?P<star>\*?)\s*(?:\[[^\]]*\])?\s*(?=\{)"
)


def _clean_latex_inline(raw: str) -> str:
    """Clean lightweight LaTeX commands inside headings or captions into readable text."""
    text = re.sub(r"\\label\{[^}]*\}", "", raw)
    text = re.sub(r"\\texorpdfstring\{([^}]*)\}\{[^}]*\}", r"\1", text)
    # Unwrap common styling commands iteratively
    for _ in range(3):
        updated = re.sub(
            r"\\(?:textbf|textit|emph|texttt|textsc|textsf|textrm|mathrm|mathbf|underline)\{([^{}]*)\}",
            r"\1",
            text,
        )
        if updated == text:
            break
        text = updated
    text = text.replace("~", " ").replace(r"\&", "&").replace(r"\%", "%").replace(r"\_", "_")
    text = re.sub(r"[{}]", "", text)
    return " ".join(text.split()).strip()


def extract_section_titles(expanded_tex: str) -> list[str]:
    """Extract ordered section/subsection titles from expanded TeX."""
    titles: list[str] = []
    seen: set[str] = set()
    for match in _SECTION_CMD_RE.finditer(expanded_tex):
        grp, _ = _read_balanced_group(expanded_tex, match.end(), "{", "}")
        if not grp:
            continue
        cleaned = _clean_latex_inline(grp)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            titles.append(cleaned)
    return titles


def extract_tex_structure(tex_archive_path: Path) -> tuple[dict[str, int], int]:
    """Count explicit floats and top-level section commands in the expanded document body."""
    _, _, expanded = _expanded_tex(*_tex_revision(tex_archive_path))
    expanded = re.sub(
        r"\\begin\s*\{(verbatim\*?|lstlisting|minted|comment)\}.*?\\end\s*\{\1\}|\\iffalse\b.*?\\fi\b",
        "\n", expanded, flags=re.DOTALL,
    )
    body = _tex_document_body(expanded)
    environments = re.findall(r"\\begin\s*\{(figure|table)\*?\}", body)
    levels = [match["level"] for match in _SECTION_CMD_RE.finditer(body)]
    return {name: environments.count(name) for name in ("figure", "table")}, levels.count(
        "chapter" if "chapter" in levels else "section"
    )


_STYLED_TERM_RE = re.compile(r"\\(?:texttt|textsc|textsf)\s*(?=\{)")
_ACRONYM_DEF_RE = re.compile(r"\(([A-Z][A-Za-z0-9\-]{1,14})\)")
_CAMEL_TERM_RE = re.compile(r"\b([A-Z][a-z]+[A-Z][A-Za-z0-9\-]{1,32})\b")
_UPPER_ACRONYM_RE = re.compile(r"\b([A-Z]{2,8}(?:-[A-Z0-9]{1,6})?)\b")

_COMMON_STOP_ACRONYMS: frozenset[str] = frozenset(
    {
        "THE",
        "AND",
        "FOR",
        "WITH",
        "FROM",
        "THAT",
        "THIS",
        "FIG",
        "TAB",
        "EQ",
        "SEC",
        "APP",
        "PDF",
        "URL",
        "DOI",
        "IEEE",
        "ACM",
        "USA",
        "TABLE",
        "FIGURE",
        "SECTION",
        "APPENDIX",
        "ALGORITHM",
        "THEOREM",
        "LEMMA",
        "PROOF",
        "NOTE",
        "TODO",
    }
)


def extract_term_candidates(expanded_tex: str, *, limit: int = 120) -> list[str]:
    """Mine high-signal domain terms from `\\texttt`/`\\textsc`, parenthetical acronyms, and CamelCase."""
    counts: Counter[str] = Counter()
    first_seen: dict[str, int] = {}
    seq = 0

    def _record(candidate: str, weight: int = 1) -> None:
        nonlocal seq
        cleaned = _clean_latex_inline(candidate).strip(" .,;:!?()[]{}\"'`")
        if not cleaned or len(cleaned) < 2 or len(cleaned) > 48:
            return
        if cleaned.upper() in _COMMON_STOP_ACRONYMS:
            return
        if re.match(r"^(?:https?://|www\.|\d+(?:\.\d+)?$)", cleaned, re.IGNORECASE):
            return
        if "/" in cleaned or "\\" in cleaned or "=" in cleaned:
            return
        if not re.search(r"[A-Za-z]", cleaned):
            return
        if cleaned not in first_seen:
            first_seen[cleaned] = seq
            seq += 1
        counts[cleaned] += weight

    # 1. Explicit \texttt / \textsc / \textsf mentions (high signal)
    for match in _STYLED_TERM_RE.finditer(expanded_tex):
        grp, _ = _read_balanced_group(expanded_tex, match.end(), "{", "}")
        if grp and len(grp) <= 64 and "\n" not in grp:
            _record(grp, weight=3)

    # Strip commands before lexical scanning so LaTeX command names aren't picked up
    plain_scan = re.sub(r"\\[A-Za-z@]+\*?", " ", expanded_tex)

    # 2. Parenthetical acronyms such as `Mixture of Experts (MoE)`
    for match in _ACRONYM_DEF_RE.finditer(plain_scan):
        tok = match.group(1)
        if sum(1 for c in tok if c.isupper()) >= 2:
            _record(tok, weight=4)

    # 3. CamelCase technical identifiers (e.g., FlashAttention, DeepSeek, PagedAttention)
    for match in _CAMEL_TERM_RE.finditer(plain_scan):
        _record(match.group(1), weight=2)

    # 4. Repeated uppercase acronyms (occurring >= 2 times)
    raw_acronyms = Counter(m.group(1) for m in _UPPER_ACRONYM_RE.finditer(plain_scan))
    for acr, freq in raw_acronyms.items():
        if freq >= 2:
            _record(acr, weight=min(freq, 5))

    ranked = sorted(counts.keys(), key=lambda t: (-counts[t], first_seen[t]))
    return ranked[:limit]


# ---------------------------------------------------------------------------
# Noisy Environment Stripping & Hierarchical Anti-OOM Prescan Excerpt
# ---------------------------------------------------------------------------

_TIKZ_ENV_RE = re.compile(
    r"\\begin\s*\{(tikzpicture|pgfpicture|pspicture)\*?\}.*?\\end\s*\{\1\*?\}",
    re.DOTALL,
)
_TABULAR_ENV_RE = re.compile(
    r"\\begin\s*\{(tabular[x*]?|longtable|array)\}.*?\\end\s*\{\1\}",
    re.DOTALL,
)
_BIB_ENV_RE = re.compile(
    r"\\begin\s*\{thebibliography\}.*?\\end\s*\{thebibliography\}",
    re.DOTALL,
)


def _trim_noisy_tables(body: str, excess: int) -> str:
    replacement = "[Tabular data omitted]"
    candidates = sorted(
        (match for match in _TABULAR_ENV_RE.finditer(body)
         if len(match[0]) >= 350 and (match[0].count("&") >= 4 or sum(c.isdigit() for c in match[0]) >= 12)),
        key=lambda match: len(match[0]), reverse=True,
    )
    omitted = []
    for match in candidates:
        omitted.append(match.span())
        excess -= len(match[0]) - len(replacement)
        if excess <= 0:
            break
    parts = []
    offset = 0
    for start, end in sorted(omitted):
        parts.extend((body[offset:start], replacement))
        offset = end
    return "".join([*parts, body[offset:]])


def _extract_command_arg(tex: str, cmd: str) -> str:
    m = re.search(rf"\\{cmd}\s*(?:\[[^\]]*\])?\s*(?=\{{)", tex)
    if not m:
        return ""
    grp, _ = _read_balanced_group(tex, m.end(), "{", "}")
    return _clean_latex_inline(grp) if grp else ""


def _extract_abstract_block(tex: str) -> str:
    m = re.search(r"\\begin\s*\{abstract\}(.*?)\\end\s*\{abstract\}", tex, re.DOTALL)
    if not m:
        return ""
    return re.sub(r"\n{3,}", "\n\n", m.group(1).strip())


def _clean_tex_for_reading(expanded_tex: str) -> tuple[str, str, str]:
    """Strip TikZ, bibliography, and preamble noise.

    Returns `(title, abstract, cleaned_body)`.
    """
    title = _extract_command_arg(expanded_tex, "title")
    abstract = _extract_abstract_block(expanded_tex)

    doc_match = _BEGIN_DOC_RE.search(expanded_tex)
    body = expanded_tex[doc_match.end() :] if doc_match else expanded_tex
    end_doc = re.search(r"\\end\s*\{document\}", body)
    if end_doc:
        body = body[: end_doc.start()]

    body = _TIKZ_ENV_RE.sub("[TikZ figure omitted]", body)
    body = _BIB_ENV_RE.sub("[Bibliography omitted]", body)
    body = re.sub(r"\\(?:maketitle|tableofcontents|newpage|clearpage|vspace\*?\{[^}]*\}|hspace\*?\{[^}]*\})", "", body)
    body = re.sub(r"[ \t]+\n", "\n", body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    return title, abstract, body


def _build_prescan_excerpt(
    *,
    title: str,
    abstract: str,
    body: str,
    section_titles: list[str],
    max_chars: int = PRESCAN_MAX_CHARS,
) -> str:
    """Build a bounded `<= PRESCAN_MAX_CHARS` hierarchical summary for Stage-2 prescan."""
    header_parts: list[str] = []
    if title:
        header_parts.append(f"# Title\n{title}")
    if abstract:
        header_parts.append(f"# Abstract\n{abstract}")
    if section_titles:
        outline = "\n".join(f"- {t}" for t in section_titles[:80])
        header_parts.append(f"# Outline\n{outline}")
    header_block = "\n\n".join(header_parts)

    # Remove duplicate abstract from body for cleaner full inclusion
    body_no_abs = re.sub(r"\\begin\s*\{abstract\}.*?\\end\s*\{abstract\}", "", body, flags=re.DOTALL).strip()

    full_candidate = f"{header_block}\n\n# Body\n{body_no_abs}".strip() if header_block else body_no_abs
    if len(full_candidate) <= max_chars:
        return full_candidate
    body_no_abs = _trim_noisy_tables(body_no_abs, len(full_candidate) - max_chars)
    full_candidate = f"{header_block}\n\n# Body\n{body_no_abs}".strip() if header_block else body_no_abs
    if len(full_candidate) <= max_chars:
        return full_candidate

    # Very long paper (e.g., 2612.35428): hierarchical Title + Abstract + Outline + lead/tail per section
    reserved_header = header_block[: int(max_chars * 0.28)]
    remaining_budget = max_chars - len(reserved_header) - 32
    if remaining_budget <= 200:
        return full_candidate[:max_chars]

    # Split body by top-level \section commands
    sec_splits = list(re.finditer(r"\\(?:section|chapter)\*?\s*(?:\[[^\]]*\])?\s*\{", body_no_abs))
    chunks: list[str] = []
    if not sec_splits:
        head_len = int(remaining_budget * 0.65)
        tail_len = remaining_budget - head_len - 16
        excerpt_body = (
            body_no_abs[:head_len].rstrip()
            + "\n\n[... middle omitted ...]\n\n"
            + body_no_abs[-max(0, tail_len) :].lstrip()
        )
        result = f"{reserved_header}\n\n# Excerpt\n{excerpt_body}"
        return result[:max_chars]

    # Collect section segments
    segments: list[str] = []
    if sec_splits[0].start() > 40:
        segments.append(body_no_abs[: sec_splits[0].start()].strip())
    for idx, match in enumerate(sec_splits):
        start = match.start()
        end = sec_splits[idx + 1].start() if idx + 1 < len(sec_splits) else len(body_no_abs)
        seg = body_no_abs[start:end].strip()
        if seg:
            segments.append(seg)

    per_seg_budget = max(300, remaining_budget // max(1, len(segments)))
    used = 0
    for idx, seg in enumerate(segments):
        # Give slightly extra budget to intro (first) and conclusion (last)
        weight = 1.35 if idx in (0, len(segments) - 1) else 1.0
        seg_cap = min(int(per_seg_budget * weight), remaining_budget - used)
        if seg_cap < 120:
            break
        if len(seg) <= seg_cap:
            snippet = seg
        else:
            lead = int(seg_cap * 0.7)
            tail = max(0, seg_cap - lead - 20)
            snippet = seg[:lead].rstrip() + "\n[...]\n" + (seg[-tail:].lstrip() if tail > 60 else "")
        chunks.append(snippet)
        used += len(snippet) + 2

    combined = f"{reserved_header}\n\n# Section Excerpts\n" + "\n\n".join(chunks)
    if len(combined) > max_chars:
        combined = combined[:max_chars]
    return combined


def extract_tex_context(tex_archive_path: Path) -> TexContext:
    """Safely inspect, unpack, expand, and mine a `.tex` source file or archive."""
    cached = _extract_tex_context(*_tex_revision(tex_archive_path))
    return replace(
        cached, macros=cached.macros.copy(),
        term_candidates=cached.term_candidates.copy(), section_titles=cached.section_titles.copy(),
    )


@lru_cache(maxsize=4)
def _extract_tex_context(path: Path, mtime_ns: int, size: int) -> TexContext:
    files, root_path, expanded = _expanded_tex(path, mtime_ns, size)
    if root_path is None:
        return TexContext(full_text="", prescan_excerpt="")

    # Mine macros from expanded TeX + all bundled .sty/.def/.cls files
    macro_sources = [expanded] + [
        content
        for fname, content in files.items()
        if fname.lower().endswith((".sty", ".def", ".cls"))
    ]
    macros = extract_tex_macros(macro_sources)
    section_titles = extract_section_titles(expanded)
    term_candidates = extract_term_candidates(expanded)

    title, abstract, cleaned_body = _clean_tex_for_reading(expanded)

    full_parts: list[str] = []
    if title:
        full_parts.append(f"Title: {title}")
    if abstract:
        full_parts.append(f"Abstract:\n{abstract}")
    if cleaned_body:
        full_parts.append(cleaned_body)
    full_text = "\n\n".join(full_parts).strip()

    prescan_excerpt = _build_prescan_excerpt(
        title=title,
        abstract=abstract,
        body=cleaned_body,
        section_titles=section_titles,
        max_chars=PRESCAN_MAX_CHARS,
    )

    return TexContext(
        full_text=full_text,
        prescan_excerpt=prescan_excerpt,
        macros=macros,
        term_candidates=term_candidates,
        section_titles=section_titles,
    )


# ---------------------------------------------------------------------------
# Standalone Single-Asset Figure Extractor (Non-TikZ, Non-Composite)
# ---------------------------------------------------------------------------

_FIGURE_ENV_RE = re.compile(
    r"\\begin\s*\{(figure\*?|wrapfigure|SCfigure\*?)\}(.*?)\\end\s*\{\1\}",
    re.DOTALL,
)
_DISALLOWED_STANDALONE_FIGURE_RE = re.compile(
    r"(?:\\begin\s*\{(?:tikzpicture|pgfpicture|pspicture|subfigure|subcaption|subcaptionblock|minipage|tabular[x*]?|array|picture|axis)\*?\}|"
    r"\\(?:subfloat|subcaptionbox|subfig|overpic|input|include)\b)",
    re.IGNORECASE,
)
_INCLUDEGRAPHICS_RE = re.compile(
    r"\\includegraphics\*?\s*(?:\[([^\]]*)\])?\s*(?=\{)",
)
_DISALLOWED_INCLUDEGRAPHICS_OPTS_RE = re.compile(
    r"\b(?:page|trim|clip|viewport|angle|natwidth|natheight)\b|\bbb\s*=",
    re.IGNORECASE,
)
_GRAPHICS_PATH_RE = re.compile(r"\\graphicspath\s*(?=\{)")
_CAPTION_CMD_RE = re.compile(r"\\caption\*?\s*(?:\[[^\]]*\])?\s*(?=\{)")
_LABEL_CMD_RE = re.compile(r"\\label\s*(?=\{)")


def _extract_graphics_paths(expanded_tex: str) -> list[str]:
    dirs: list[str] = []
    for match in _GRAPHICS_PATH_RE.finditer(expanded_tex):
        outer, _ = _read_balanced_group(expanded_tex, match.end(), "{", "}")
        if not outer:
            continue
        pos = 0
        n = len(outer)
        while pos < n:
            pos = _skip_ws(outer, pos)
            if pos >= n:
                break
            if outer[pos] == "{":
                sub, pos = _read_balanced_group(outer, pos, "{", "}")
                if sub:
                    cleaned = sub.strip().replace("\\", "/").strip("/")
                    if cleaned and ".." not in cleaned.split("/") and cleaned not in dirs:
                        dirs.append(cleaned)
            else:
                pos += 1
    return dirs


def _resolve_figure_media_path(
    target_raw: str,
    *,
    root_dir: str,
    graphics_dirs: list[str],
    media: dict[str, bytes],
) -> str | None:
    cleaned = target_raw.strip().strip('"').strip("'").replace("\\", "/")
    if not cleaned or cleaned.startswith("/") or ".." in cleaned.split("/"):
        return None

    search_bases: list[str] = [""]
    if root_dir and root_dir not in search_bases:
        search_bases.append(root_dir)
    for gdir in graphics_dirs:
        if gdir not in search_bases:
            search_bases.append(gdir)
        if root_dir:
            joined_g = posixpath.normpath(posixpath.join(root_dir, gdir))
            if not joined_g.startswith("..") and joined_g not in search_bases:
                search_bases.append(joined_g)

    ext_order = (".pdf", ".png", ".jpg", ".jpeg", ".webp")
    has_ext = posixpath.splitext(cleaned)[1].lower() in _FIGURE_ASSET_EXTENSIONS

    candidates: list[str] = []
    for base in search_bases:
        rel = posixpath.normpath(posixpath.join(base, cleaned)) if base else posixpath.normpath(cleaned)
        if rel.startswith(".."):
            continue
        if has_ext:
            candidates.append(rel)
        else:
            candidates.append(rel)
            for ext in ext_order:
                candidates.append(f"{rel}{ext}")

    for cand in candidates:
        if cand in media:
            return cand

    lower_map = {k.lower(): k for k in media}
    for cand in candidates:
        found = lower_map.get(cand.lower())
        if found is not None:
            return found
    return None


def extract_standalone_tex_figures(tex_archive_path: Path) -> list[TexStandaloneFigureAsset]:
    """Extract single-asset non-TikZ, non-composite figures safely from a `.tex` archive."""
    path = Path(tex_archive_path)
    if not path.exists():
        return []

    revision = _tex_revision(path)
    _, root_path, expanded = _expanded_tex(*revision)
    if root_path is None or not expanded or not _INCLUDEGRAPHICS_RE.search(expanded):
        return []
    _, media = _load_tex_virtual_fs(*revision, include_media=True)
    if not media:
        return []

    root_dir = posixpath.dirname(root_path)
    graphics_dirs = _extract_graphics_paths(expanded)

    body = _tex_document_body(expanded)

    assets: list[TexStandaloneFigureAsset] = []
    fig_idx = 0
    for fig_match in _FIGURE_ENV_RE.finditer(body):
        fig_idx += 1
        fig_body = fig_match.group(2)

        # Strict exclusion: NO TikZ/PGFPlots/subfigures/minipages/tabulars/unexpanded includes
        if _DISALLOWED_STANDALONE_FIGURE_RE.search(fig_body):
            continue

        inc_matches = list(_INCLUDEGRAPHICS_RE.finditer(fig_body))
        if len(inc_matches) != 1:
            continue

        # Let origin.pdf render page selection, clipping, rotation, and bounding-box overrides.
        inc_opts = inc_matches[0].group(1) or ""
        if inc_opts and _DISALLOWED_INCLUDEGRAPHICS_OPTS_RE.search(inc_opts):
            continue

        target_arg, _ = _read_balanced_group(fig_body, inc_matches[0].end(), "{", "}")
        if not target_arg:
            continue

        resolved_path = _resolve_figure_media_path(
            target_arg,
            root_dir=root_dir,
            graphics_dirs=graphics_dirs,
            media=media,
        )
        if resolved_path is None:
            continue

        cap_match = _CAPTION_CMD_RE.search(fig_body)
        if not cap_match:
            continue
        cap_raw, _ = _read_balanced_group(fig_body, cap_match.end(), "{", "}")
        if not cap_raw:
            continue
        caption_text = _clean_latex_inline(cap_raw)
        if not caption_text:
            continue

        label_text: str | None = None
        lbl_match = _LABEL_CMD_RE.search(fig_body)
        if lbl_match:
            lbl_raw, _ = _read_balanced_group(fig_body, lbl_match.end(), "{", "}")
            if lbl_raw:
                label_text = lbl_raw.strip()

        ext = posixpath.splitext(resolved_path)[1].lower()
        data = media[resolved_path]
        if not data:
            continue

        assets.append(
            TexStandaloneFigureAsset(
                figure_index=fig_idx,
                label=label_text,
                caption_text=caption_text,
                asset_path=resolved_path,
                asset_ext=ext,
                data=data,
            )
        )

    return assets
