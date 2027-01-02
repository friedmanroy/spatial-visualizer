"""A (?) tooltip icon after widgets that have no `description` of their own (checkboxes,
switches, sliders), so longer explanations stay out of the way until asked for."""
from __future__ import annotations

import panel as pn

ICON = 18  #: the (?) icon's height, px
_INPUT = 31  #: a text / number input's or select's box, px
_LABEL = 17  #: the label above an input, px
_BUTTON = 25  #: a button's or button group's height, px
_GAP = 4  #: between the widget and its icon, px

#: widgets whose box is an input with the label (`name`) above it
_LABELLED = (pn.widgets.Select, pn.widgets.TextInput, pn.widgets.AutocompleteInput,
             pn.widgets.IntInput, pn.widgets.FloatInput, pn.widgets.DatePicker)


def _margins(m) -> tuple[int, int, int, int]:
    """(top, right, bottom, left) of a Panel margin."""
    if m is None:
        return (5, 10, 5, 10)
    if isinstance(m, (int, float)):
        return (m, m, m, m)
    if len(m) == 2:
        return (m[0], m[1], m[0], m[1])
    return tuple(m)


def icon_top(widget) -> int:
    """The top margin that puts an icon's middle level with `widget`'s box (the input, not its
    label; the checkbox and its text) when both sit at the top of a row."""
    top = _margins(widget.margin)[0]
    if isinstance(widget, _LABELLED):
        return round(top + (_LABEL if widget.name else 0) + (_INPUT - ICON) / 2)
    if isinstance(widget, (pn.widgets.RadioButtonGroup, pn.widgets.Toggle, pn.widgets.Button)):
        return round(top + (_BUTTON - ICON) / 2)
    return top - 2  # checkboxes and switches (measured: level with the box and its text)


def with_tooltip(widget, text: str = "", **row_kw) -> tuple[pn.Row, pn.widgets.TooltipIcon]:
    """(the widget with a (?) icon after it, the icon). Set `icon.value` to change the text;
    the icon hides with the widget and when its text is empty. `icon_top` overrides where the
    icon sits (the top margin), for widgets other than inputs, selects and checkboxes."""
    top = row_kw.pop("icon_top", None)
    left = _GAP - _margins(widget.margin)[1]
    icon = pn.widgets.TooltipIcon(value=text or " ", margin=(icon_top(widget) if top is None else top, 0, 0, left),
                                  align="start",  # (a TooltipIcon centers itself by default)
                                  visible=bool(text) and widget.visible)

    def sync(*events):
        icon.visible = widget.visible and bool(str(icon.value).strip())

    widget.param.watch(sync, "visible")
    icon.param.watch(sync, "value")
    row = pn.Row(widget, icon, margin=row_kw.pop("margin", 0), **row_kw)
    return row, icon
