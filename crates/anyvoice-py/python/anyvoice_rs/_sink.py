"""Runs a function given as stream sink on the stream's event loop (used by the Rust side)."""

from __future__ import annotations

import asyncio
import inspect
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from anyvoice_rs import Audio


class SinkCall:
    """One call of the sink, awaited as a task on the stream's loop; cancellable from any thread."""

    def __init__(self, callback: Callable[[Audio], object], audio: Audio) -> None:
        self._callback = callback
        self._audio = audio
        self._task: asyncio.Task[None] | None = None
        self._cancelled = False

    def __await__(self) -> Generator[object, None, None]:
        return self._run().__await__()

    async def _run(self) -> None:
        if self._cancelled:  # cancelled before the task got its first step
            raise asyncio.CancelledError
        self._task = asyncio.current_task()
        result = self._callback(self._audio)
        if inspect.isawaitable(result):
            await result

    def cancel(self, loop: asyncio.AbstractEventLoop) -> None:
        """Cancels the call: thread-safe, a no-op once the loop is closed."""
        if not loop.is_closed():
            loop.call_soon_threadsafe(self._cancel)

    def _cancel(self) -> None:
        self._cancelled = True
        if self._task is not None:
            self._task.cancel()
