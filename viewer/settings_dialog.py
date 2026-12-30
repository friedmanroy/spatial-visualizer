"""The Settings pop-up: app-wide preferences (for now, the color theme).

Placed once in the app's root (like the other overlays); `button()` makes a button that
opens it, for the start page and the viewer. A theme picked here is saved to
cache/settings.json and used by windows opened or reloaded from then on (see viewer.themes).
"""
from __future__ import annotations

import html

import panel as pn

from . import cache, themes
from .error_dialog import OVERLAY_STYLES_BASE

#: below the busy overlay's and the error dialog's
#: near the top rather than centered, so the box doesn't jump as the note under the themes changes length
_STYLES = {**OVERLAY_STYLES_BASE, "z-index": "99980", "background": themes.var("backdrop"),
           "justify-content": "flex-start", "padding-top": "12vh", "box-sizing": "border-box"}
_BOX_STYLES = {
    "background": themes.var("dialog-bg"), "color": themes.var("text"), "padding": "16px 20px",
    "border-radius": "8px", "box-shadow": f"0 4px 24px {themes.var('shadow')}",
}
_NOTE_STYLE = {"font-size": "12px", "color": themes.var("text-muted"), "line-height": "1.4"}


class SettingsDialog:
    def __init__(self):
        self._active = themes.current()  # what this window shows
        saved = themes.preset(cache.get_setting("theme"))
        labels = {p.label: p.key for p in themes.PRESETS.values()}
        self._theme = pn.widgets.RadioBoxGroup(options=labels, value=saved.key, inline=False, margin=(0, 10))
        self._about = pn.pane.HTML("", width=420, styles=_NOTE_STYLE, margin=(4, 10))
        self._note = pn.pane.HTML("", width=420, styles=_NOTE_STYLE, margin=(8, 10, 4, 10))
        reload_btn = pn.widgets.Button(name="Reload this window", button_type="light", width=170, margin=(4, 10))
        reload_btn.js_on_click(code="window.location.reload()")
        self._reload_row = pn.Row(reload_btn, margin=0, visible=False)
        close_btn = pn.widgets.Button(name="Close", width=90, margin=(10, 10, 0, 10))
        close_btn.on_click(lambda e: self.hide())
        box = pn.Column(
            pn.pane.HTML("<h3 style='margin:0'>Settings</h3>", margin=(0, 10, 6, 10)),
            pn.pane.HTML("<b>Theme</b>", margin=(0, 10, 2, 10)),
            self._theme, self._about, self._note, self._reload_row, close_btn,
            styles=_BOX_STYLES, align="center",
        )
        # Shown/hidden through `display`, as the other overlays (see error_dialog).
        self.layout = pn.Column(box, styles={**_STYLES, "display": "none"})
        self._theme.param.watch(self._on_theme, "value")
        self._describe()

    def button(self, **kwargs) -> pn.widgets.Button:
        """A "Settings…" button that opens this dialog."""
        btn = pn.widgets.Button(name="Settings…", button_type="light",
                                description="App-wide preferences, such as the color theme",
                                **{"width": 100, "margin": (5, 5), **kwargs})
        btn.on_click(lambda e: self.show())
        return btn

    def show(self):
        self.layout.styles = {**_STYLES, "display": "flex"}

    def hide(self):
        self.layout.styles = {**_STYLES, "display": "none"}

    def _on_theme(self, event):
        cache.set_setting("theme", event.new)
        self._describe()

    def _describe(self):
        chosen = themes.preset(self._theme.value)
        self._about.object = html.escape(chosen.description)
        pending = chosen.key != self._active.key
        if pending:
            self._note.object = (f"Saved. <b>{html.escape(chosen.label)}</b> applies to windows opened from now "
                                 "on. Reloading this window applies it here too, but goes back to the start "
                                 "page, so the file has to be loaded again.")
        else:
            self._note.object = "This window uses this theme."
        self._reload_row.visible = pending
