"""The tool column left of the canvas (plans/editor-layout.md, phase 4): the app's own tool
selector, in place of Bokeh's toolbar.

Each view (Spatial, Single cell) offers its own tools (`Tool`). One is active at a time; picking
one calls its `activate`, puts its options in the options bar and its hint in the status bar.
Whatever can be chosen as a tool is found here (pan, zoom, rotate, the lasso and its modes...),
not elsewhere in the window.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import panel as pn

from . import themes

_SVG = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{}</svg>')

#: line icons, 24 x 24, drawn in the text color
ICONS = {name: _SVG.format(body) for name, body in {
    "pan": '<path d="M8 13V5.5a1.5 1.5 0 0 1 3 0V11"/><path d="M11 11V4.5a1.5 1.5 0 0 1 3 0V11"/>'
           '<path d="M14 11V5.5a1.5 1.5 0 0 1 3 0V12"/><path d="M17 9.5a1.5 1.5 0 0 1 3 0V14a7 7 0 0 1-7 7h-1'
           'a6 6 0 0 1-5-2.7L4.2 14.6a1.5 1.5 0 0 1 2.6-1.5L8 15"/>',
    "zoom": '<circle cx="10" cy="10" r="6"/><path d="M14.5 14.5 20 20M10 7.5v5M7.5 10h5"/>',
    "rotate": '<path d="M20 12a8 8 0 1 1-2.3-5.7"/><path d="M20 4v5h-5"/>',
    "lasso": '<ellipse cx="12" cy="9" rx="8" ry="5"/><path d="M7.5 13c-1 2 .3 3.6 2 4.4 1.6.8 1.8 2.4.5 3.6"/>',
    "polygon": '<path d="M5 19 3 9l9-6 9 6-3 10z"/>',
    "edit": '<path d="M4 20l4-1L19 8l-3-3L5 16z"/><path d="M14 7l3 3"/>',
    "field": '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3"/>',
    "wand": '<path d="M4 20 15 9"/><path d="M15 3v3M19 7h2M18 4l1.5-1.5M10 5l1 1M19 12l1 1"/>',
    "ruler": '<path d="M3 17 17 3l4 4L7 21z"/><path d="M7 13l2 2M10 10l2 2M13 7l2 2"/>',
    "text": '<path d="M5 6V4h14v2M12 4v16M9 20h6"/>',
    "export": '<path d="M6 2v16h16"/><path d="M2 6h16v16"/>',
    "eraser": '<path d="M16 3l5 5-11 11H5l-3-3z"/><path d="M9 21h12M7.5 10.5l6 6"/>',
    "move": '<path d="M5 9l-3 3 3 3M9 5l3-3 3 3M15 19l-3 3-3-3M19 9l3 3-3 3M2 12h20M12 2v20"/>',
    "undo": '<path d="M9 14 4 9l5-5"/><path d="M4 9h11a5 5 0 0 1 0 10h-3"/>',
    "redo": '<path d="m15 14 5-5-5-5"/><path d="M20 9H9a5 5 0 0 0 0 10h3"/>',
}.items()}

_BUTTON_CSS = """
:host .bk-btn { padding: 0; display: flex; align-items: center; justify-content: center; border-radius: 6px; }
:host .bk-btn-light { background: transparent; border-color: transparent; }
:host .bk-btn-light:hover { background: var(--sv-surface-hover); }
"""


def held(fn):
    """`fn`, run inside pn.io.hold(): for widget callbacks that change Bokeh models directly."""
    def run(*args, **kwargs):
        with pn.io.hold():
            return fn(*args, **kwargs)
    return run


@dataclass
class Tool:
    """One tool of a view. `activate` / `deactivate`: switch the canvas to / from it.
    `options`: widgets shown in the options bar while it's active. `hint`: shown in the
    status bar. `blocked`: () -> why it can't be used right now (e.g. only in 2-D), or None."""
    id: str
    label: str
    icon: str
    hint: str
    activate: Callable[[], None]
    deactivate: Callable[[], None] | None = None
    options: list = field(default_factory=list)
    blocked: Callable[[], str | None] = lambda: None
    #: a line drawn above it in the column (the start of a group of tools)
    group_start: bool = False


class ToolColumn:
    """The column of tool buttons, with undo / redo at its foot. `on_change(tool)`: called after
    a tool is picked (the frame shows its options and hint)."""

    def __init__(self, on_change: Callable[[Tool | None], None], on_undo, on_redo):
        self.on_change = on_change
        self.tools: dict[str, Tool] = {}
        self.active: str | None = None
        self.buttons: dict[str, pn.widgets.Button] = {}
        self._list = pn.Column(margin=0, sizing_mode="fixed", width=40)
        self.undo_btn = self._button(ICONS["undo"], "Undo (Cmd/Ctrl+Z)")
        self.redo_btn = self._button(ICONS["redo"], "Redo (Shift+Cmd/Ctrl+Z)")
        self.undo_btn.on_click(lambda e: held(on_undo)())
        self.redo_btn.on_click(lambda e: held(on_redo)())
        self.layout = pn.Column(
            self._list, pn.Spacer(sizing_mode="stretch_height"), self.undo_btn, self.redo_btn,
            width=44, sizing_mode="stretch_height", margin=0,
            styles={"background": themes.var("surface"), "border-right": f"1px solid {themes.var('border')}",
                    "padding": "4px 2px"})

    @staticmethod
    def _button(icon: str, description: str) -> pn.widgets.Button:
        return pn.widgets.Button(name="", icon=icon, icon_size="22px", width=36, height=34, margin=(2, 2),
                                 button_type="light",
                                 description=description, stylesheets=[_BUTTON_CSS])

    def set_tools(self, tools: list[Tool], active: str | None = None):
        """Shows these tools (a view's), and activates `active` (else the first)."""
        old = self.tools.get(self.active)
        if old is not None and old.deactivate is not None:
            old.deactivate()
        self.tools = {t.id: t for t in tools}
        self.buttons = {}
        items = []
        for t in tools:
            if t.group_start and items:
                items.append(pn.pane.HTML("", height=1, width=30, margin=(4, 5),
                                          styles={"border-top": f"1px solid {themes.var('border')}"}))
            b = self._button(t.icon, f"{t.label} - {t.hint}")
            b.on_click(lambda e, tid=t.id: self.select(tid))
            self.buttons[t.id] = b
            items.append(b)
        self._list[:] = items
        self.active = None
        for tid, b in self.buttons.items():
            b.disabled = bool(self.tools[tid].blocked())
        if active not in self.tools or self.tools[active].blocked():
            active = next((t.id for t in tools if not t.blocked()), None)
        self.select(active)

    def select(self, tool_id: str | None):
        """Activates the tool (a blocked one says why and isn't picked)."""
        # Held: switching tools changes the plot's Bokeh models, which a button's callback may
        # not do directly (the document isn't locked then: Bokeh refuses the change).
        with pn.io.hold():
            self._select(tool_id)

    def _select(self, tool_id: str | None):
        tool = self.tools.get(tool_id)
        if tool is not None and (why := tool.blocked()):
            self.on_change(None, why)
            return
        old = self.tools.get(self.active)
        if old is not None and old is not tool and old.deactivate is not None:
            old.deactivate()
        self.active = tool_id if tool is not None else None
        for tid, b in self.buttons.items():
            b.button_type = "primary" if tid == self.active else "light"
        if tool is not None:
            tool.activate()
        self.on_change(tool, None)

    def refresh_blocked(self):
        """Grays out the tools that can't be used now (e.g. after switching 2-D / 3-D)."""
        for tid, b in self.buttons.items():
            b.disabled = bool(self.tools[tid].blocked())
        if self.active is not None and self.tools[self.active].blocked():
            fallback = next((t for t in self.tools.values() if not t.blocked()), None)
            self.select(fallback.id if fallback else None)

    def set_history(self, can_undo: str | None, can_redo: str | None):
        self.undo_btn.disabled = can_undo is None
        self.redo_btn.disabled = can_redo is None
        self.undo_btn.description = f"Undo {can_undo} (Cmd/Ctrl+Z)" if can_undo else "Nothing to undo"
        self.redo_btn.description = f"Redo {can_redo} (Shift+Cmd/Ctrl+Z)" if can_redo else "Nothing to redo"


_KEYS_ESM = r"""
export function render({ model, el }) {
  // Undo / redo from the keyboard, anywhere in the window but in a text box.
  const onKey = (e) => {
    if (!(e.metaKey || e.ctrlKey) || e.altKey || (e.key || '').toLowerCase() !== 'z') return;
    const path = e.composedPath ? e.composedPath() : [e.target];
    if (path.some((n) => n && n.tagName && (/^(INPUT|TEXTAREA|SELECT)$/.test(n.tagName) || n.isContentEditable))) return;
    e.preventDefault();
    model.send_msg(e.shiftKey ? 'redo' : 'undo');
  };
  window.addEventListener('keydown', onKey, true);
  model.on('remove', () => window.removeEventListener('keydown', onKey, true));
}
"""


class UndoKeys(pn.custom.JSComponent):
    """Listens for Cmd/Ctrl+Z (undo) and Shift+Cmd/Ctrl+Z (redo); draws nothing."""

    _esm = _KEYS_ESM

    def __init__(self, on_undo=None, on_redo=None, **params):
        super().__init__(width=0, height=0, margin=0, **params)
        self._on_undo, self._on_redo = on_undo, on_redo

    def _handle_msg(self, msg):
        fn = self._on_undo if msg == "undo" else self._on_redo
        if fn is not None:
            held(fn)()


def preload() -> pn.viewable.Viewable:
    """An idle UndoKeys for the page's first render (see dialog.preload)."""
    return UndoKeys()
