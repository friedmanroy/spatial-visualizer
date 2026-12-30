"""Undo and redo for the canvas's editing tools (plans/editor-layout.md, phase 4).

One History per viewer window. Each change that can be undone is recorded as a step with
an `undo` and a `redo` function, which put things back exactly - usually by restoring a
snapshot taken before and after the change. Region changes, erasing, text, the export
area and moving a sample are recorded; recoloring and changes of view aren't.

Deleting a sample clears the history: the cells are numbered anew, so older steps would
point at the wrong cells.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from . import session_log

#: how many steps are kept
MAX_STEPS = 50


@dataclass
class Step:
    label: str
    undo: Callable[[], None]
    redo: Callable[[], None]
    merge: object = None


class History:
    """`listeners`: called with no arguments after every change (to update Edit's items)."""

    def __init__(self):
        self.done: list[Step] = []
        self.undone: list[Step] = []
        self.listeners: list[Callable[[], None]] = []
        self._replaying = False

    @property
    def replaying(self) -> bool:
        """Whether an undo or redo is running (its changes aren't recorded again)."""
        return self._replaying

    def record(self, label: str, undo: Callable[[], None], redo: Callable[[], None], merge: object = None):
        """`merge`: a step recorded right after one with the same (non-None) `merge` joins it,
        so typing a label's text is one step, not one per letter."""
        if self._replaying:
            return
        last = self.done[-1] if self.done else None
        if merge is not None and last is not None and last.merge == merge and not self.undone:
            # One step: undoing runs this change's undo and then the earlier one's; redoing
            # runs them the other way round.
            first_undo, first_redo = last.undo, last.redo
            last.undo = lambda: (undo(), first_undo())
            last.redo = lambda: (first_redo(), redo())
            return
        self.done.append(Step(label, undo, redo, merge))
        session_log.action(f"change: {label}")
        del self.done[:-MAX_STEPS]
        self.undone.clear()
        self._notify()

    def track(self, label: str, take: Callable[[], object], put: Callable[[object], None]):
        """A context manager recording the change made inside it: `take()` snapshots the
        state before and after, `put(snapshot)` restores one. Nothing is recorded if the
        two snapshots are the same object or the body raises."""
        history = self

        class _Tracker:
            def __enter__(self):
                self.before = take()
                return self

            def __exit__(self, exc_type, exc, tb):
                if exc_type is None and not history._replaying:
                    after = take()
                    before = self.before
                    history.record(label, lambda: put(before), lambda: put(after))
                return False

        return _Tracker()

    def undo(self) -> str | None:
        """Undoes the last step; returns its label (None if there was nothing to undo)."""
        if not self.done:
            return None
        step = self.done.pop()
        self._run(step.undo)
        self.undone.append(step)
        self._notify()
        return step.label

    def redo(self) -> str | None:
        if not self.undone:
            return None
        step = self.undone.pop()
        self._run(step.redo)
        self.done.append(step)
        self._notify()
        return step.label

    def clear(self):
        self.done.clear()
        self.undone.clear()
        self._notify()

    def next_undo(self) -> str | None:
        return self.done[-1].label if self.done else None

    def next_redo(self) -> str | None:
        return self.undone[-1].label if self.undone else None

    def _run(self, fn):
        self._replaying = True
        try:
            fn()
        finally:
            self._replaying = False

    def _notify(self):
        for listener in self.listeners:
            listener()
