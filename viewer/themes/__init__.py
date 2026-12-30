"""Preset color themes for the app's controls and canvas.

Each preset is one stylesheet here (`<key>.css`) declaring CSS custom properties:
Panel's own `--panel-*` colors where the preset changes them, and the app's `--sv-*`
colors, which every hand-written style in the app uses (`var(--sv-text-muted)`, ...)
instead of a fixed color. Custom properties are inherited into Panel's shadow DOM, which
plain style rules don't reach.

A preset is applied once, when a window's session starts (`apply`, from `app.build`), on
top of Panel's light or dark base design; picking another one in Settings takes effect in
windows opened or reloaded after that. Data colors (category palettes, colormaps, the gray
of cells left out) and the exports (saved figures, the HTML export) are the same in every
theme.

What Python draws itself (Bokeh canvas styling, inline SVG) takes the preset's colors from
`Preset.colors`, read from the same stylesheet, so each theme is defined in one place.
"""
from __future__ import annotations

import os
import re
import weakref
from dataclasses import dataclass, field
from functools import cache

import panel as pn
import param
from bokeh.themes import Theme as BokehTheme
from panel.theme.native import Native, NativeDarkTheme, NativeDefaultTheme

_DIR = os.path.dirname(os.path.abspath(__file__))
_VAR_RE = re.compile(r"--sv-([a-z-]+)\s*:\s*([^;]+);")


@dataclass(frozen=True)
class Preset:
    key: str
    label: str
    base: str  # Panel's base theme: "default" (light) or "dark"
    description: str
    colors: dict = field(default_factory=dict, compare=False)  # the stylesheet's --sv-* values, by name

    @property
    def css_path(self) -> str:
        return os.path.join(_DIR, f"{self.key}.css")

    @property
    def dark(self) -> bool:
        return self.base == "dark"


def _preset(key: str, label: str, base: str, description: str) -> Preset:
    with open(os.path.join(_DIR, f"{key}.css"), encoding="utf-8") as f:
        colors = {name: value.strip() for name, value in _VAR_RE.findall(f.read())}
    return Preset(key, label, base, description, colors)


PRESETS: dict[str, Preset] = {p.key: p for p in (
    _preset("light", "Light", "default", "The original look: dark text on white."),
    _preset("dark", "Dark", "dark", "Dark grey controls around a near-black canvas."),
    _preset("graphite", "Graphite", "dark", "Medium grey with softer contrast."),
    _preset("high-contrast", "High contrast", "default",
            "Black on white with strong borders and focus outlines, for projectors and accessibility."),
    _preset("solarized-light", "Solarized light", "default", "A warm cream background."),
)}
DEFAULT = "light"

#: the preset each open session (Bokeh document) started with
_session_presets: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def preset(key: str | None) -> Preset:
    """The preset called `key`, or the default one if there's none by that name."""
    return PRESETS.get(key or DEFAULT, PRESETS[DEFAULT])


def current() -> Preset:
    """The preset of the session running now (the default outside a session)."""
    doc = pn.state.curdoc
    return _session_presets.get(doc, PRESETS[DEFAULT]) if doc is not None else PRESETS[DEFAULT]


def apply(key: str | None) -> Preset:
    """Applies the preset `key` to the session running now. Call before any of its
    components is created: they pick up the design when they're made."""
    p = preset(key)
    pn.config.theme = p.base
    pn.config.design = _design(p.key)
    with open(p.css_path, encoding="utf-8") as f:
        sheet = f.read()
    # At the page's root too: the --sv-* colors are inherited from there, and the page
    # around the app takes the theme's background.
    pn.config.raw_css = [*pn.config.raw_css, sheet,
                         "html, body { background: var(--sv-app-bg); color: var(--sv-text); }"]
    doc = pn.state.curdoc
    if doc is not None:
        _session_presets[doc] = p
        # Panel doesn't hand its design's Bokeh theme to a served page's document: set here,
        # it's applied to every plot model as it joins the page.
        bokeh_theme = _bokeh_theme(p)
        if bokeh_theme is not None:
            doc.theme = bokeh_theme
    return p


def var(name: str) -> str:
    """`var(--sv-<name>)`, for inline styles; e.g. var("text-muted")."""
    return f"var(--sv-{name})"


def color(name: str) -> str:
    """The current preset's value of --sv-<name>, for what Python draws itself."""
    return current().colors[name]


@cache
def _design(key: str) -> type:
    """A Panel design class using preset `key`: Panel's native design, with the preset's
    stylesheet added after the base theme's, and its Bokeh theme for the plots."""
    p = PRESETS[key]
    base = NativeDarkTheme if p.dark else NativeDefaultTheme
    attrs = {
        "__module__": __name__,
        "css": param.Filename(default=p.css_path),
        "_name": p.base,
    }
    bokeh_theme = _bokeh_theme(p)
    if bokeh_theme is not None:
        attrs["bokeh_theme"] = param.ClassSelector(class_=(BokehTheme, str), default=bokeh_theme)
    name = "".join(part.title() for part in key.split("-"))
    theme_cls = type(f"{name}Theme", (base,), attrs)
    design_cls = type(f"{name}Design", (Native,), {"__module__": __name__,
                                                   "_themes": {"default": theme_cls, "dark": theme_cls}})
    # Panel serves the stylesheet at /components/<module>/<class>/..., finding the class by
    # its name in this module.
    globals()[theme_cls.__name__] = theme_cls
    globals()[design_cls.__name__] = design_cls
    return design_cls


def _bokeh_theme(p: Preset) -> BokehTheme | None:
    """Plot, axis, legend and title colors for preset `p`. None for Light, which keeps
    Bokeh's own look as the app always had it."""
    if p.key == DEFAULT:
        return None
    c = p.colors
    text, muted, border = c["text"], c["text-muted"], c["border"]
    return BokehTheme(json={"attrs": {
        "Plot": {"background_fill_color": c["canvas"], "border_fill_color": c["app-bg"],
                 "outline_line_color": border},
        "Axis": {"axis_line_color": muted, "major_tick_line_color": muted, "minor_tick_line_color": muted,
                 "major_label_text_color": text, "axis_label_text_color": text},
        "Grid": {"grid_line_color": border},
        "Title": {"text_color": text},
        "Legend": {"background_fill_color": c["dialog-bg"], "background_fill_alpha": 0.85,
                   "border_line_color": border, "label_text_color": text, "title_text_color": text},
        "ColorBar": {"background_fill_color": c["app-bg"], "major_label_text_color": text,
                     "title_text_color": text, "major_tick_line_color": muted},
    }})


# Made up front, so the stylesheet URLs resolve whichever window asks first.
for _key in PRESETS:
    _design(_key)
