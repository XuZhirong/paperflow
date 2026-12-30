"""Per-paper bounded pub/sub SSE event bus with overflow resync and heartbeat support."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from typing import Any

from starlette.requests import Request

from .config import SSE_HEARTBEAT_INTERVAL_SEC
from .db import utc_now_iso
from .schemas import SSEEvent, SSEEventType

DEFAULT_SUBSCRIBER_QUEUE_MAXSIZE: int = 128


def format_sse_frame(event: SSEEvent) -> str:
    """Serialize an `SSEEvent` into a spec-compliant Server-Sent Events frame."""
    return f"event: {event.event}\ndata: {event.model_dump_json()}\n\n"


class EventBus:
    """In-process per-paper pub/sub bus backed by independent bounded asyncio queues.

    Slow consumers never block pipeline producers: when a subscriber's bounded queue
    overflows, all stale buffered events for that subscriber are drained and replaced
    with a single `resync` event instructing the client to re-fetch `/state`.
    """

    def __init__(
        self,
        *,
        maxsize: int = DEFAULT_SUBSCRIBER_QUEUE_MAXSIZE,
        heartbeat_interval: float = SSE_HEARTBEAT_INTERVAL_SEC,
    ) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        self.maxsize = maxsize
        self.heartbeat_interval = heartbeat_interval
        self._subscribers: dict[str, set[asyncio.Queue[SSEEvent]]] = {}
        self._seq_counters: dict[str, int] = {}
        self._shutdown_event = asyncio.Event()

    def _next_seq(self, paper_id: str) -> int:
        seq = self._seq_counters.get(paper_id, 0) + 1
        self._seq_counters[paper_id] = seq
        return seq

    def subscriber_count(self, paper_id: str | None = None) -> int:
        """Return active subscriber count globally or for a specific paper."""
        if paper_id is not None:
            return len(self._subscribers.get(paper_id, ()))
        return sum(len(qs) for qs in self._subscribers.values())

    @asynccontextmanager
    async def subscribe(
        self, paper_id: str, *, maxsize: int | None = None
    ) -> AsyncIterator[asyncio.Queue[SSEEvent]]:
        """Register a bounded queue for a paper and clean up automatically on disconnect."""
        queue: asyncio.Queue[SSEEvent] = asyncio.Queue(maxsize=maxsize or self.maxsize)
        bucket = self._subscribers.setdefault(paper_id, set())
        bucket.add(queue)
        try:
            yield queue
        finally:
            bucket.discard(queue)
            if not bucket:
                self._subscribers.pop(paper_id, None)

    async def publish(self, event: SSEEvent) -> SSEEvent:
        """Broadcast an `SSEEvent` to every subscriber listening to `event.paper_id`."""
        seq = event.seq if event.seq > 0 else self._next_seq(event.paper_id)
        timestamp = event.timestamp or utc_now_iso()
        stamped = event.model_copy(update={"seq": seq, "timestamp": timestamp})

        subscribers = self._subscribers.get(event.paper_id)
        if not subscribers:
            return stamped

        for queue in list(subscribers):
            try:
                queue.put_nowait(stamped)
            except asyncio.QueueFull:
                # Drain stale messages so the slow client immediately receives a clean resync signal.
                while True:
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                resync_event = SSEEvent(
                    event="resync",
                    paper_id=event.paper_id,
                    job_id=event.job_id,
                    seq=seq,
                    timestamp=utc_now_iso(),
                    data={"reason": "queue_overflow"},
                )
                # Drop safely if the queue maxsize was modified externally.
                with suppress(asyncio.QueueFull):
                    queue.put_nowait(resync_event)

        return stamped

    async def emit(
        self,
        paper_id: str,
        event_type: SSEEventType,
        data: dict[str, Any] | None = None,
        *,
        job_id: str | None = None,
    ) -> SSEEvent:
        """Convenience helper that builds and publishes a timestamped `SSEEvent`."""
        event = SSEEvent(
            event=event_type,
            paper_id=paper_id,
            job_id=job_id,
            seq=0,
            timestamp=utc_now_iso(),
            data=data or {},
        )
        return await self.publish(event)

    async def stream_sse(
        self,
        paper_id: str,
        *,
        request: Request | None = None,
        heartbeat_interval: float | None = None,
        maxsize: int | None = None,
    ) -> AsyncIterator[str]:
        """Yield formatted SSE frames for a paper, emitting `heartbeat` frames periodically."""
        interval = heartbeat_interval if heartbeat_interval is not None else self.heartbeat_interval
        async with self.subscribe(paper_id, maxsize=maxsize) as queue:
            while not self._shutdown_event.is_set():
                if request is not None and await request.is_disconnected():
                    break

                get_task = asyncio.create_task(queue.get())
                shutdown_task = asyncio.create_task(self._shutdown_event.wait())
                try:
                    done, pending = await asyncio.wait(
                        {get_task, shutdown_task},
                        timeout=interval,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()
                    if pending:
                        await asyncio.gather(*pending, return_exceptions=True)

                    if shutdown_task in done:
                        break

                    if get_task in done:
                        event = get_task.result()
                        yield format_sse_frame(event)
                    else:
                        if request is not None and await request.is_disconnected():
                            break
                        hb = SSEEvent(
                            event="heartbeat",
                            paper_id=paper_id,
                            seq=self._seq_counters.get(paper_id, 0),
                            timestamp=utc_now_iso(),
                            data={},
                        )
                        yield format_sse_frame(hb)
                except asyncio.CancelledError:
                    get_task.cancel()
                    shutdown_task.cancel()
                    await asyncio.gather(get_task, shutdown_task, return_exceptions=True)
                    raise

    async def close(self) -> None:
        """Signal all open SSE generators to exit promptly during server shutdown."""
        self._shutdown_event.set()
        self._subscribers.clear()
