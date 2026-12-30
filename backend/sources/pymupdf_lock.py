"""Shared re-entrant lock serializing all PyMuPDF (MuPDF C library) calls across threads."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pymupdf

PYMUPDF_LOCK = threading.RLock()


@contextmanager
def open_pdf(*args: Any, **kwargs: Any) -> Iterator[pymupdf.Document]:
    """Synchronize document lifetime; callers lock individual reads and renders."""
    with PYMUPDF_LOCK:
        doc = pymupdf.open(*args, **kwargs)
    try:
        yield doc
    finally:
        with PYMUPDF_LOCK:
            doc.close()
