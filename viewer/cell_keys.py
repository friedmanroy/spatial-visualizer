"""Keyboard shortcuts of the interactive code console's cells, as in Jupyter: Shift+Enter runs the
cell and moves to the next one (a new one after the last), Ctrl+Enter (Cmd+Enter on a Mac) runs it
and stays.

The cells' editors are Ace editors (pn.widgets.CodeEditor), which have no hook for keys of their
own. So one listener on the window catches those keys first (in the capture phase, before Ace
would insert a line break), finds which cell they were typed in - its layout carries the CSS class
`svcell-<id>` - and sends (cell id, the editor's text, whether to move on) to Python.
`focus(cell id)` puts the cursor in a cell's editor.
"""
from __future__ import annotations

from typing import Callable

import panel as pn

#: the CSS class marking a cell's layout: CELL_CLASS + its id
CELL_CLASS = "svcell-"


class CellKeys(pn.custom.JSComponent):
    """Invisible: place it in the page once. `on_run(cell_id, code, advance)` is called for each
    Shift+Enter (advance True) or Ctrl/Cmd+Enter (advance False) in a cell's editor."""

    _esm = """
const PREFIX = "%(prefix)s";

function cellOf(path) {
  for (const node of path) {
    if (!node.classList) continue;
    for (const c of node.classList) if (c.startsWith(PREFIX)) return c.slice(PREFIX.length);
  }
  return null;
}

function deepFind(root, test) {
  const stack = [root];
  while (stack.length) {
    const node = stack.pop();
    if (node.nodeType === 1 && test(node)) return node;
    if (node.shadowRoot) stack.push(node.shadowRoot);
    for (const child of node.children || []) stack.push(child);
  }
  return null;
}

export function render({ model, el }) {
  if (window.__svCellKeys) window.removeEventListener("keydown", window.__svCellKeys, true);
  const onKey = (e) => {
    if (e.key !== "Enter" || !(e.shiftKey || e.ctrlKey || e.metaKey) || e.altKey) return;
    const path = e.composedPath();
    const cell = cellOf(path);
    const ace = path.find((n) => n.classList && n.classList.contains("ace_editor"));
    if (cell === null || !ace || !ace.env || !ace.env.editor) return;
    e.preventDefault();
    e.stopPropagation();
    model.send_msg({ cell: cell, code: ace.env.editor.getValue(), advance: e.shiftKey });
  };
  window.__svCellKeys = onKey;
  window.addEventListener("keydown", onKey, true);
  model.on("msg:custom", (msg) => {
    if (msg.focus === undefined) return;
    // (the cell may have only just been added: give it a moment to be drawn)
    let tries = 0;
    const attempt = () => {
      const host = deepFind(document.body, (n) => n.classList && n.classList.contains(PREFIX + msg.focus));
      const ace = host && deepFind(host, (n) => n.classList && n.classList.contains("ace_editor"));
      if (ace && ace.env && ace.env.editor) {
        ace.env.editor.focus();
        host.scrollIntoView({ block: "nearest" });
      } else if (++tries < 20) {
        setTimeout(attempt, 50);
      }
    };
    attempt();
  });
}
""" % {"prefix": CELL_CLASS}

    def __init__(self, on_run: Callable[[str, str, bool], None] | None = None, **params):
        params.setdefault("width", 0)
        params.setdefault("height", 0)
        params.setdefault("margin", 0)
        super().__init__(**params)
        self.on_run = on_run

    def _handle_msg(self, data):
        if self.on_run is not None and isinstance(data, dict) and "cell" in data:
            self.on_run(str(data["cell"]), str(data.get("code", "")), bool(data.get("advance")))

    def focus(self, cell_id):
        """Puts the cursor in the cell's editor."""
        self._send_msg({"focus": str(cell_id)})


def preload() -> pn.viewable.Viewable:
    """An idle CellKeys for the page's first render (the browser only learns how to draw a custom
    component from a page that has one when it loads)."""
    return CellKeys()
