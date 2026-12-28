"""The GUI's answer to an interactive node: ask on the canvas, wait for the browser.

The run's thread blocks in :meth:`GuiInteractionHost.ask` while the question is
shown (the widget puts it into ``run_state``); the browser's answer arrives as a
command on another thread and ends the wait.  Stop ends it too.
"""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Callable
from typing import Any

from aiflow.core.cancellation import GraphCancelled
from aiflow.core.interaction import Request


def _showable(payload: Any) -> Any:
    """*payload* as it can be sent to the browser: itself when it is JSON, else
    its ``repr``."""
    try:
        json.dumps(payload)
    except (TypeError, ValueError):
        return repr(payload)
    return payload


class GuiInteractionHost:
    """Answers the questions of one run through the canvas.

    *show* receives the question as a dict (``id``, ``prompt``, ``widget``,
    ``payload``, ``node`` and, when the last answer was refused, ``error``), and
    ``None`` once it is over.  *cancel* is the run's stop event.
    """

    #: How often a waiting run looks at the stop event, in seconds.
    POLL = 0.1

    def __init__(
        self, show: Callable[[dict | None], None], cancel: threading.Event
    ) -> None:
        self._show = show
        self._cancel = cancel
        self._pending: tuple[str, threading.Event, list] | None = None

    def ask(self, request: Request) -> Any:
        ticket = uuid.uuid4().hex
        arrived = threading.Event()
        slot: list = []
        self._pending = (ticket, arrived, slot)
        error = None
        try:
            while True:
                self._show(
                    {
                        "id": ticket,
                        "prompt": request.prompt,
                        "widget": None
                        if request.widget is None
                        else request.widget.to_dict(),
                        "payload": _showable(request.payload),
                        "node": request.node,
                        "error": error,
                    }
                )
                while not arrived.wait(self.POLL):
                    if self._cancel.is_set():
                        raise GraphCancelled(request.node)
                answer = slot[-1]
                arrived.clear()
                if request.widget is None:
                    return answer
                try:
                    return request.widget.validate(answer)
                except ValueError as refused:
                    error = str(refused)
        finally:
            self._pending = None
            self._show(None)

    def answer(self, ticket: str, value: Any) -> bool:
        """Hand the browser's *value* to the question *ticket*; ``False`` when
        that question is not the one being asked."""
        pending = self._pending
        if pending is None or pending[0] != ticket:
            return False
        pending[2].append(value)
        pending[1].set()
        return True
