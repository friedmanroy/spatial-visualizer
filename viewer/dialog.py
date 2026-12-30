"""Floating dialogs over the page (plans/editor-layout.md, phase 2).

A dialog opens in the middle of the window. It's moved by dragging its title bar and resized
from its bottom-right corner, and keeps its place and size for the session. By default the page
behind it stays usable (e.g. to see the canvas recolor while a dialog is open); a modal one
covers the page with a backdrop until it's closed.

Its contents can be built the first time it opens (`build=`), as the old tabs were.

Dialogs sit under the DE results dialog, Settings, the busy screen and the error dialog, which
can open from inside them. The last one clicked comes to the front.
"""
from __future__ import annotations

from typing import Callable

import panel as pn
import param

from . import session_log

#: the lowest z-index a dialog gets (the DE dialog is at 99990, Settings 99980)
_Z_BASE = 99900


class FloatingBox(pn.custom.JSComponent):
    """The browser side: a positioned box with a title bar around `content`."""

    title = param.String(default="")
    content = pn.custom.Child()
    open = param.Boolean(default=False)
    modal = param.Boolean(default=False)
    #: the box's size; None: as wide as `box_width` and as tall as its content
    box_width = param.Integer(default=460)
    box_height = param.Integer(default=None, allow_None=True)
    #: the box's top-left corner in the window; None: centered when it opens
    left = param.Integer(default=None, allow_None=True)
    top = param.Integer(default=None, allow_None=True)

    _esm = """
export function render({ model, el }) {
  const Z = %(z)d;
  window.__svDialogZ = window.__svDialogZ || Z;
  const backdrop = document.createElement("div");
  backdrop.className = "sv-backdrop";
  const box = document.createElement("div");
  box.className = "sv-box";
  const head = document.createElement("div");
  head.className = "sv-head";
  const title = document.createElement("span");
  title.className = "sv-title";
  const close = document.createElement("button");
  close.className = "sv-close";
  close.textContent = "✕";
  close.title = "Close";
  head.append(title, close);
  const body = document.createElement("div");
  body.className = "sv-body";
  body.append(model.get_child("content"));
  box.append(head, body);
  el.append(backdrop, box);

  const front = () => {
    window.__svDialogZ += 2;
    backdrop.style.zIndex = window.__svDialogZ - 1;
    box.style.zIndex = window.__svDialogZ;
  };
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(v, hi));
  const place = () => {
    box.style.width = model.box_width + "px";
    box.style.height = model.box_height ? model.box_height + "px" : "";
    const w = box.offsetWidth, h = box.offsetHeight;
    const left = model.left ?? Math.round((window.innerWidth - w) / 2);
    const top = model.top ?? Math.round((window.innerHeight - h) / 2);
    // Always reachable: the title bar stays on screen.
    box.style.left = clamp(left, 0, Math.max(0, window.innerWidth - 80)) + "px";
    box.style.top = clamp(top, 0, Math.max(0, window.innerHeight - 40)) + "px";
  };
  const sync = () => {
    title.textContent = model.title;
    const shown = model.open;
    box.style.display = shown ? "flex" : "none";
    backdrop.style.display = shown && model.modal ? "block" : "none";
    if (shown) {
      front();
      requestAnimationFrame(() => {
        place();
        // Contents laid out while hidden (tables, plots) measure themselves again.
        window.dispatchEvent(new Event("resize"));
      });
    }
  };
  close.addEventListener("click", () => { model.open = false; });
  box.addEventListener("mousedown", front);

  // Dragging by the title bar.
  head.addEventListener("mousedown", (e) => {
    if (e.target === close) return;
    e.preventDefault();
    const dx = e.clientX - box.offsetLeft, dy = e.clientY - box.offsetTop;
    const move = (ev) => {
      box.style.left = clamp(ev.clientX - dx, 0, window.innerWidth - 80) + "px";
      box.style.top = clamp(ev.clientY - dy, 0, window.innerHeight - 40) + "px";
    };
    const up = () => {
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", up);
      model.left = box.offsetLeft;
      model.top = box.offsetTop;
    };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
  });

  // Resizing from the corner (CSS resize): the new size is kept once the mouse is let go.
  let before = null;
  box.addEventListener("mousedown", () => { before = [box.offsetWidth, box.offsetHeight]; });
  window.addEventListener("mouseup", () => {
    if (before === null || box.style.display === "none") return;
    const [w0, h0] = before;
    before = null;
    const w = box.offsetWidth, h = box.offsetHeight;
    if (Math.abs(w - w0) > 2 || Math.abs(h - h0) > 2) {
      model.box_width = w;
      model.box_height = h;
    }
  });

  model.on(["open", "modal", "title"], sync);
  model.on(["box_width", "box_height"], () => { if (model.open) place(); });
  sync();
}
""" % {"z": _Z_BASE}

    _stylesheets = ["""
:host { position: absolute; width: 0; height: 0; overflow: visible; }
.sv-backdrop { position: fixed; inset: 0; background: var(--sv-backdrop); display: none; }
.sv-box {
  position: fixed; display: none; flex-direction: column; box-sizing: border-box;
  min-width: 260px; min-height: 120px; max-width: 98vw; max-height: 94vh;
  background: var(--sv-dialog-bg); color: var(--sv-text); border: 1px solid var(--sv-border);
  border-radius: 8px; box-shadow: 0 6px 28px var(--sv-shadow); resize: both; overflow: hidden;
}
.sv-head {
  display: flex; align-items: center; gap: 8px; padding: 8px 10px 8px 16px; cursor: move;
  border-bottom: 1px solid var(--sv-border); background: var(--sv-surface); user-select: none;
  border-radius: 8px 8px 0 0;
}
.sv-title { flex: 1; font-weight: bold; font-size: 14px; }
.sv-close {
  border: none; background: transparent; color: var(--sv-text); cursor: pointer;
  font-size: 15px; padding: 2px 8px; border-radius: 4px;
}
.sv-close:hover { background: var(--sv-surface-hover); }
.sv-body { flex: 1; min-height: 0; overflow: auto; padding: 8px 10px 12px 10px; }
"""]


class Dialog:
    """`layout` goes in the page once; `show()` and `hide()` open and close it.

    `objects`: what it shows; or `build`: a function making it, called the first time it opens.
    `height`: a fixed height (px), for contents that fill whatever room they get (a plot, a
    page); without one, it's as tall as its contents. `on_open`: called each time it opens.
    """

    def __init__(self, title: str, *objects, width: int = 460, height: int | None = None,
                 modal: bool = False, build: Callable[[], pn.viewable.Viewable] | None = None,
                 on_open: Callable[[], None] | None = None):
        sizing = "stretch_both" if height else "stretch_width"
        self.body = pn.Column(*objects, sizing_mode=sizing, margin=0)
        self._build, self._on_open = build, on_open
        self.box = FloatingBox(title=title, content=self.body, modal=modal, box_width=width,
                                box_height=height, margin=0)
        self.layout = self.box

    @property
    def is_open(self) -> bool:
        return self.box.open

    def show(self):
        # Opened first, so contents built now are first drawn at their real size (a table's
        # column widths are worked out then).
        self.box.open = True
        if self._build is not None:
            build, self._build = self._build, None
            self.body[:] = [build()]
        if self._on_open is not None:
            self._on_open()
        title = self.box.title
        session_log.action(f"dialog: {title}")
        session_log.watch_widgets(self.body, f"dialog {title}")

    def hide(self):
        self.box.open = False


def preload() -> pn.viewable.Viewable:
    """A closed, empty dialog for the page's first render: the browser only learns how to
    draw a custom component from a page that has one when it loads, and the dialogs are made
    later (when the viewer opens)."""
    return FloatingBox(content=pn.Column(), margin=0)
