"""Uvicorn entry point that drains PaperFlow SSE streams on shutdown."""

from __future__ import annotations

import argparse
import socket

import uvicorn

from .events import EventBus
from .main import create_app


class PaperFlowServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config, event_bus: EventBus) -> None:
        super().__init__(config)
        self.event_bus = event_bus

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        # Uvicorn waits for active HTTP requests before it calls lifespan shutdown.
        await self.event_bus.close()
        await super().shutdown(sockets=sockets)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--timeout-graceful-shutdown", type=int, default=10)
    args = parser.parse_args()

    event_bus = EventBus()
    app = create_app(event_bus=event_bus)
    config = uvicorn.Config(
        app, host=args.host, port=args.port, timeout_graceful_shutdown=args.timeout_graceful_shutdown,
    )
    PaperFlowServer(config, event_bus).run()


if __name__ == "__main__":
    main()
