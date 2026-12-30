"""A plain dialog over the page: a title, the controls it's given, and a close button.

The menus' dialogs (shell.py) use it. It sits under the DE dialog, the busy screen and
the error dialog, which can open from inside it.
"""
from __future__ import annotations

import panel as pn

from .error_dialog import OVERLAY_STYLES_BASE

_OVERLAY = {**OVERLAY_STYLES_BASE, "z-index": "99970", "justify-content": "center",
            "box-sizing": "border-box"}
_BOX = {"background": "var(--sv-dialog-bg)", "color": "var(--sv-text)", "padding": "14px 18px",
        "border-radius": "8px", "box-shadow": "0 4px 24px var(--sv-shadow)",
        "max-height": "80vh", "overflow-y": "auto"}


class Dialog:
    """`layout` goes in the page once; `show()` and `hide()` open and close it."""

    def __init__(self, title: str, *objects, width: int = 460):
        close = pn.widgets.Button(name="✕", button_type="light", width=32, margin=0,
                                  description="Close")
        close.on_click(lambda event: self.hide())
        heading = pn.pane.HTML(f"<b style='font-size:15px'>{title}</b>", margin=(4, 0),
                               sizing_mode="stretch_width")
        self.body = pn.Column(*objects, sizing_mode="stretch_width", margin=(8, 0, 0, 0))
        box = pn.Column(pn.Row(heading, close, sizing_mode="stretch_width", margin=0), self.body,
                        width=width, margin=0, styles=_BOX, align="center")
        self.layout = pn.Column(box, styles={**_OVERLAY, "display": "none"})

    def show(self):
        self.layout.styles = {**_OVERLAY, "display": "flex"}

    def hide(self):
        self.layout.styles = {**_OVERLAY, "display": "none"}
