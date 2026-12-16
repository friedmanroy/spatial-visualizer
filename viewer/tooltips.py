"""A (?) tooltip icon after widgets that have no `description` of their own (checkboxes,
switches, sliders), so longer explanations stay out of the way until asked for."""
from __future__ import annotations

import panel as pn


def with_tooltip(widget, text: str = "", **row_kw) -> tuple[pn.Row, pn.widgets.TooltipIcon]:
    """(the widget with a (?) icon after it, the icon). Set `icon.value` to change the text;
    the icon hides with the widget and when its text is empty."""
    icon = pn.widgets.TooltipIcon(value=text or " ", margin=(row_kw.pop("icon_top", 8), 0, 0, -8),
                                  visible=bool(text) and widget.visible)

    def sync(*events):
        icon.visible = widget.visible and bool(str(icon.value).strip())

    widget.param.watch(sync, "visible")
    icon.param.watch(sync, "value")
    row = pn.Row(widget, icon, margin=row_kw.pop("margin", 0), **row_kw)
    return row, icon
