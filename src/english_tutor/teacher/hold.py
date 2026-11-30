"""Hold a teacher stream back while the safety check of the same message is still running."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any


class HeldStream:
    """Reads a stream into a buffer until ``screening`` is done, then releases or drops it.

    The teacher call starts at once, so on the usual ``allow`` verdict the learner waits only
    for whichever of the two is slower; on any other verdict nothing it said is shown.
    """

    def __init__(self, stream: AsyncIterator[Any], screening: asyncio.Task[Any]) -> None:
        self.stream = stream
        self.screening = screening
        self.held: list[Any] = []
        self.ended = False
        self._next: asyncio.Task[Any] | None = asyncio.ensure_future(anext(stream))

    async def wait(self) -> None:
        """Buffer stream events until the screening task is done (with or without a result)."""
        while not self.screening.done():
            waiting: set[asyncio.Future[Any]] = {self.screening}
            if self._next is not None:
                waiting.add(self._next)
            await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
            if self._next is not None and self._next.done():
                self._take(self._next)

    def _take(self, task: asyncio.Task[Any]) -> None:
        self._next = None
        try:
            self.held.append(task.result())
        except StopAsyncIteration:
            self.ended = True
            return
        self._next = asyncio.ensure_future(anext(self.stream))

    async def release(self) -> AsyncIterator[Any]:
        """The held events, then the rest of the stream."""
        while self.held:
            yield self.held.pop(0)
        if self._next is not None:
            task, self._next = self._next, None
            try:
                yield await task
            except StopAsyncIteration:
                return
        if not self.ended:
            async for event in self.stream:
                yield event

    async def close(self) -> None:
        """Stop the stream (cancelling its provider calls) and drop what it held."""
        if self._next is not None:
            task, self._next = self._next, None
            task.cancel()
            # the stream's end or error no longer matters: its output is being dropped
            await asyncio.gather(task, return_exceptions=True)
        self.held.clear()
        await self.stream.aclose()  # type: ignore[attr-defined]
