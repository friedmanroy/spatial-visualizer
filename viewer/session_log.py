"""cache/session.log: what happened in a session, for bug reports.

Everything printed (stdout and stderr, so Panel's and Bokeh's own messages and tracebacks too),
uncaught errors, and one line per user action (menu items, tools, dialogs, views, samples,
undo/redo, loading a file). Each line starts with the time and the process id: "Open another
window" starts a second process, and every window appends to the same file. Starting the app
moves the last run's log to session.previous.log, so a user who restarts after a bug can still
send it.
"""
from __future__ import annotations

import logging
import os
import platform
import sys
import threading
import time
import traceback

from .cache import CACHE_DIR

PATH = os.path.join(CACHE_DIR, "session.log")
PREVIOUS_PATH = os.path.join(CACHE_DIR, "session.previous.log")

_lock = threading.Lock()
_file = None


def start(new_run: bool = True):
    """Opens the log and copies stdout and stderr into it. `new_run`: this is the first window
    (not one started by "Open another window"), so the last run's log is set aside first."""
    global _file
    if _file is not None:
        return
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        if new_run and os.path.exists(PATH):
            os.replace(PATH, PREVIOUS_PATH)
        _file = open(PATH, "a", encoding="utf-8", buffering=1)
    except OSError:
        return  # a read-only install: no log, but the app still runs
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = _Tee(old_out, "out"), _Tee(old_err, "err")
    # Logging handlers made before now (Bokeh's, Tornado's) hold the old streams.
    loggers = [logging.getLogger()] + [lg for lg in logging.root.manager.loggerDict.values()
                                       if isinstance(lg, logging.Logger)]
    for lg in loggers:
        for h in lg.handlers:
            if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler):
                if h.stream is old_err:
                    h.setStream(sys.stderr)
                elif h.stream is old_out:
                    h.setStream(sys.stdout)
    sys.excepthook = _excepthook
    threading.excepthook = lambda a: _excepthook(a.exc_type, a.exc_value, a.exc_traceback)
    try:
        import bokeh
        import panel
        versions = f"Panel {panel.__version__}, Bokeh {bokeh.__version__}"
    except Exception:
        versions = ""
    from .version import APP_NAME_AND_VERSION
    _write("start", f"{APP_NAME_AND_VERSION}; Python {platform.python_version()}; {platform.platform()}; "
                    f"{versions}; args {sys.argv[1:]}")


def action(text: str):
    """One line for something the user did."""
    _write("action", text)


def _excepthook(exc_type, exc, tb):
    _write("error", "".join(traceback.format_exception(exc_type, exc, tb)).rstrip())
    sys.__excepthook__(exc_type, exc, tb)


def _write(kind: str, text: str):
    if _file is None:
        return
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with _lock:
        try:
            for line in str(text).splitlines() or [""]:
                _file.write(f"{stamp} [{os.getpid()}] {kind:6} {line}\n")
        except (OSError, ValueError):
            pass


class _Tee:
    """A stream that writes through to `stream` (which may be None, e.g. under pythonw) and
    copies whole lines to the log."""

    def __init__(self, stream, kind: str):
        self._stream = stream
        self._kind = kind
        self._buf = ""

    def write(self, s):
        if self._stream is not None:
            try:
                self._stream.write(s)
            except Exception:
                pass
        self._buf += s.replace("\r", "\n")  # progress lines that rewrite themselves
        if "\n" in self._buf:
            *lines, self._buf = self._buf.split("\n")
            for line in lines:
                if line.strip():
                    _write(self._kind, line)
        return len(s)

    def flush(self):
        if self._stream is not None:
            try:
                self._stream.flush()
            except Exception:
                pass

    def isatty(self):
        return bool(self._stream is not None and self._stream.isatty())

    def __getattr__(self, name):
        return getattr(self._stream, name)


_watched: set[int] = set()


def watch_widgets(root, where: str):
    """Logs every change to the widgets inside the Panel object `root` (values, and button
    clicks), each once however often this is called on overlapping parts."""
    import panel as pn
    try:
        widgets = root.select(pn.widgets.Widget)
    except Exception:
        return
    for w in widgets:
        if id(w) in _watched:
            continue
        _watched.add(id(w))
        label = (w.name or getattr(w, "description", None) or type(w).__name__)
        label = str(label).strip()[:60]
        if isinstance(w, pn.widgets.Button):
            w.on_click(lambda e, label=label: action(f"{where}: clicked {label!r}"))
        elif "value" in w.param:
            w.param.watch(lambda e, label=label: action(f"{where}: {label!r} = {_short(e.new)}"), "value")


def _short(value) -> str:
    text = repr(value)
    return text if len(text) <= 160 else text[:157] + "..."
