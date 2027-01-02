"""What the tool column's tools do on a canvas (plans/editor-layout.md, phases 4 and 5).

`CanvasTools` is shared by both views; `SpatialTools` adds the tools that only make sense on the
tissue (edit outlines, wand, ruler, text, move sample, the eraser's brush). Each view builds one
and hands its `tools()` to the frame's tool column (tools.ToolColumn).

Drawing tools (lasso, polygon) all send their outline through one handler, which does what the
active tool means with it: draw, grow or cut a region, erase the cells inside, and so on.
"""
from __future__ import annotations

import html
import json
import time
from typing import Callable

import numpy as np
import panel as pn
from bokeh.events import DoubleTap, SelectionGeometry, Tap
from bokeh.models import (BoxSelectTool, BoxZoomTool, ColumnDataSource, CustomJS, LassoSelectTool,
                          PanTool, PointDrawTool, PolySelectTool, WheelZoomTool)

from . import alignment, embeddings, shapes, themes
from .colors import GRAY_RGBA
from .regions import cells_in_polygon
from .state import ALL_SAMPLES
from .tools import ICONS, Tool, held

NEW, ADD, SUBTRACT = "New", "Add to", "Subtract"
FREEFORM, RECTANGLE, ELLIPSE, REGULAR = "Freeform", "Rectangle", "Ellipse", "N-gon"
LASSO_ERASE, BRUSH = "Lasso", "Brush"
#: corners of an ellipse drawn with the polygon tool
ELLIPSE_POINTS = 64
_SMALL = dict(sizing_mode="fixed", margin=(4, 3))


_POLY_DOUBLE_JS = """
const view = poly.document?.views_manager?.find_one(poly);
if (!poly.active || view == null || !view._is_selecting) return;
// The double-click's two clicks each added a corner at the same spot: keep one.
const xs = [], ys = [];
const ox = poly.overlay.xs, oy = poly.overlay.ys;
for (let i = 0; i < ox.length; i++) {
  const n = xs.length;
  if (n && Math.abs(ox[i] - xs[n - 1]) < 1e-9 * (1 + Math.abs(ox[i]))
        && Math.abs(oy[i] - ys[n - 1]) < 1e-9 * (1 + Math.abs(oy[i]))) continue;
  xs.push(ox[i]); ys.push(oy[i]);
}
if (xs.length < 3) return;
poly.overlay.update({xs, ys});
view._finish_selection(cb_obj.modifiers ?? {});
"""


def _label(text: str) -> pn.pane.HTML:
    return pn.pane.HTML(f"<span style='font-size:12px;color:var(--sv-text-muted)'>{text}</span>",
                        margin=(10, 3, 0, 8))


def shape_polygon(shape: str, x0: float, x1: float, y0: float, y1: float, sides: int = 6):
    """(xs, ys) of a rectangle, ellipse or regular polygon fitting the box."""
    cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, abs(x1 - x0) / 2, abs(y1 - y0) / 2
    if shape == RECTANGLE:
        return [x0, x1, x1, x0], [y0, y0, y1, y1]
    n = ELLIPSE_POINTS if shape == ELLIPSE else max(3, int(sides))
    t = -np.pi / 2 + 2 * np.pi * np.arange(n) / n
    return list(cx + rx * np.cos(t)), list(cy + ry * np.sin(t))


class CanvasTools:
    """The tools both views have. `ctx` provides:
    fig, state, dataset, history, regions (regions.Regions of this view), panel (its Regions
    panel: status, refresh), get_sample() -> sample shown (Spatial) or None, positions() ->
    (obs rows drawn, (n, 2) positions as drawn), recolor(), coords() -> obsm key / "spatial",
    projection() -> how an embedding is drawn (or None), on_erase() -> redraw after cells are
    erased, field_values() -> (field name, values over all obs) or None, message(text)."""

    def __init__(self, ctx):
        self.ctx = ctx
        fig = self.fig = ctx.fig
        self.state, self.dataset, self.history = ctx.state, ctx.dataset, ctx.history
        if getattr(ctx, "panel", None) is not None:  # the Regions panel's "Delete its cells"
            ctx.panel.delete_cells = self.delete_region_cells
        fig.toolbar_location = None  # the frame's tool column replaces Bokeh's toolbar
        self.pan = fig.select_one(PanTool)
        self.box_zoom = fig.select_one(BoxZoomTool)
        if self.box_zoom is None:
            self.box_zoom = BoxZoomTool(match_aspect=True)
            fig.add_tools(self.box_zoom)
        wheel = fig.select_one(WheelZoomTool)
        if wheel is not None:
            fig.toolbar.active_scroll = wheel
        self.lasso = fig.select_one(LassoSelectTool)
        if self.lasso is None:
            self.lasso = LassoSelectTool(renderers=[])
            fig.add_tools(self.lasso)
        self.poly_select = PolySelectTool(renderers=[], description="Polygon")
        self.box_select = BoxSelectTool(renderers=[], description="Shape")
        fig.add_tools(self.poly_select, self.box_select)
        # Bokeh finishes a polygon on Enter or a long press; a double-click finishes it too.
        fig.js_on_event(DoubleTap, CustomJS(args={"poly": self.poly_select}, code=_POLY_DOUBLE_JS))
        #: (shift, alt) held as the last stroke or click began (set by the frame from shortcuts.Keys)
        self.modifiers: Callable[[], tuple[bool, bool]] = lambda: (False, False)
        self._tap_mods = None  # the modifiers of the click being handled
        self.mode = None  # what an outline drawn now means: "region", "erase"
        self.highlight = None  # (field, value, mask over all obs): the field-select tool's pick
        fig.on_event(SelectionGeometry, self._on_geometry)
        fig.on_event(Tap, self._on_tap)

        # -- options shown in the options bar -------------------------------------------------
        self.region_mode = pn.widgets.RadioButtonGroup(options=[NEW, ADD, SUBTRACT], value=NEW,
                                                       button_type="primary", button_style="outline", **_SMALL)
        self.target = pn.widgets.Select(options=[], width=130, visible=False, **_SMALL)
        self.region_mode.param.watch(held(self._on_region_mode), "value")
        self.shape = pn.widgets.RadioButtonGroup(options=[FREEFORM, RECTANGLE, ELLIPSE, REGULAR], value=FREEFORM,
                                                 button_type="primary", button_style="outline", **_SMALL)
        self.sides = pn.widgets.IntInput(value=6, start=3, end=24, width=64, visible=False,
                                         description="How many corners the regular polygon has", **_SMALL)
        self.shape.param.watch(held(self._on_shape), "value")
        self.field_note = pn.pane.HTML("", margin=(10, 6, 0, 8))
        self.field_clear = pn.widgets.Button(name="Show all", button_type="light", width=80, visible=False,
                                             **_SMALL)
        self.field_clear.on_click(held(lambda e: self.clear_highlight()))
        self.erase_mode = pn.widgets.RadioButtonGroup(options=[LASSO_ERASE], value=LASSO_ERASE,
                                                      button_type="primary", button_style="outline", **_SMALL)
        self.erase_note = pn.pane.HTML("", margin=(10, 6, 0, 8))
        self.unerase = pn.widgets.Button(name="Show erased cells again", button_type="light", width=170,
                                         **_SMALL)
        self.unerase.on_click(held(lambda e: self.set_hidden(None, "show erased cells")))
        self.export_crop = pn.widgets.Checkbox(name="Save image and HTML of this area only", value=True,
                                               margin=(12, 6, 0, 8))
        self.export_clear = pn.widgets.Button(name="Remove area", button_type="light", width=100, **_SMALL)
        self._export_init()
        self.region_mode.param.watch(held(lambda e: self.refresh_targets()), "value")

    # -- the tools --------------------------------------------------------------------
    def base_tools(self) -> list[Tool]:
        return [
            Tool("pan", "Pan", ICONS["pan"], "Drag to move the view; scroll to zoom", self._use_pan),
            Tool("zoom", "Zoom", ICONS["zoom"], "Drag a box to zoom into it; scroll zooms anywhere",
                 lambda: self._drag(self.box_zoom)),
        ]

    def region_tools(self) -> list[Tool]:
        return [
            Tool("lasso", "Lasso", ICONS["lasso"],
                 "Drag around cells: a new region, or add to (Shift) / take out of (Alt) the selected one",
                 lambda: self._draw(self.lasso, "region"), options=[self.region_mode, self.target],
                 group_start=True),
            Tool("polygon", "Polygon", ICONS["polygon"],
                 "Freeform: click each corner, double-click to finish. Shapes: drag a box. "
                 "Shift adds to the selected region, Alt takes away from it",
                 self._use_polygon, options=[self.shape, self.sides, self.region_mode, self.target]),
        ]

    def field_tool(self) -> Tool:
        return Tool("field", "Field select", ICONS["field"],
                    "Click a cell: everything with another value of the field shown is grayed out",
                    self._use_pan, options=[self.field_note, self.field_clear], group_start=True)

    def eraser_tool(self) -> Tool:
        return Tool("eraser", "Eraser", ICONS["eraser"],
                    "Drag around cells to erase them: they're left out everywhere, exports included",
                    self._use_eraser, options=[self.erase_mode, self.erase_note, self.unerase],
                    group_start=True)

    def export_tool(self) -> Tool:
        return Tool("export", "Export area", ICONS["export"],
                    "Drag a box: Save image (and Export HTML) save only what's inside it",
                    self._use_export, deactivate=self._end_export,
                    options=[self.export_crop, self.export_clear])

    # -- switching the canvas between tools --------------------------------------------
    def _drag(self, tool, mode=None):
        self.mode = mode
        tb = self.fig.toolbar
        tb.active_tap = None
        tb.active_multi = None
        tb.active_drag = tool

    def _use_pan(self):
        self._drag(self.pan)

    def _draw(self, tool, mode):
        self._drag(tool, mode)
        self.refresh_targets()

    def _use_polygon(self):
        if self.shape.value == FREEFORM:
            self._drag(None, "region")
            self.fig.toolbar.active_tap = self.poly_select
        else:
            self._draw(self.box_select, "region")
        self.refresh_targets()

    def _on_shape(self, event):
        self.sides.visible = event.new == REGULAR
        if self.ctx.active_tool() == "polygon":
            self._use_polygon()

    def _on_region_mode(self, event):
        self.target.visible = event.new != NEW
        self.refresh_targets()

    def refresh_targets(self):
        """The regions the lasso / polygon can add to or subtract from: those on what's shown."""
        names = [r.name for r in self.ctx.here()]
        keep = self.target.value if self.target.value in names else (names[-1] if names else None)
        self.target.options = names
        self.target.value = keep
        self.target.disabled = not names

    # -- outlines drawn with the lasso, polygon or shape ---------------------------------
    def _on_geometry(self, event):
        geometry = event.geometry or {}
        if not event.final:
            return
        kind = geometry.get("type")
        if self.mode == "export":
            if kind == "rect":
                box = tuple(sorted((float(geometry["x0"]), float(geometry["x1"]))) +
                            sorted((float(geometry["y0"]), float(geometry["y1"]))))
                self.set_export_box(box)
            return
        if kind == "poly":
            xs, ys = list(geometry.get("x", [])), list(geometry.get("y", []))
        elif kind == "rect":
            x0, x1, y0, y1 = (float(geometry[k]) for k in ("x0", "x1", "y0", "y1"))
            xs, ys = shape_polygon(self.shape.value, x0, x1, y0, y1, self.sides.value)
        else:
            return
        if len(xs) < 3:
            return
        if self.mode == "region":
            self.add_region_outline(xs, ys)
        elif self.mode == "erase":
            self.erase_inside(xs, ys)

    def add_region_outline(self, xs, ys):
        ctx, panel = self.ctx, self.ctx.panel
        mode = self.region_mode_now()
        to = self.target_name() if mode != NEW else None
        if mode != NEW and to is None:
            ctx.message("Draw a region first: there's none here to add to or subtract from.")
            return
        region = self.ctx.regions.add_polygon(ctx.get_sample() or "", xs, ys, to=to, coords=ctx.coords(),
                                              projection=ctx.projection(), subtract=mode == SUBTRACT)
        if region is None:
            return
        verb = {NEW: "Drew", ADD: "Grew", SUBTRACT: "Cut"}[mode]
        panel.status.object = (f"{verb} <b>{html.escape(region.name)}</b>: {len(region.cells):,} cells."
                               if len(region.cells) else f"<b>{html.escape(region.name)}</b> has no cells yet.")
        panel.card.collapsed = False
        if mode == NEW:  # keep drawing into it with Add (or Shift), if wanted
            self._made(region.name)

    # -- field select -------------------------------------------------------------------
    def nearest(self, x: float, y: float) -> int | None:
        """The obs row drawn nearest to (x, y) - None if nothing is drawn near it."""
        rows, xy = self.ctx.positions()
        if rows is None or not len(rows):
            return None
        d2 = (xy[:, 0] - x) ** 2 + (xy[:, 1] - y) ** 2
        ok = np.isfinite(d2)
        if not ok.any():
            return None
        i = int(np.nanargmin(np.where(ok, d2, np.inf)))
        span = max(np.ptp(xy[ok, 0]), np.ptp(xy[ok, 1])) or 1.0
        return int(rows[i]) if d2[i] <= (0.03 * span) ** 2 else None

    def on_modifiers(self, shift: bool, alt: bool):
        """Shift / Alt pressed or let go. Bokeh's polygon tool sends every corner clicked
        with Alt held as a finished outline (it flips `continuous`): keep it from doing so."""
        if self.poly_select.continuous != alt:
            self.poly_select.continuous = alt

    def region_mode_now(self, shift: bool | None = None, alt: bool | None = None) -> str:
        """New / Add to / Subtract: Alt (Option) held takes away from the selected region,
        Shift adds to it; otherwise what's picked in the options bar."""
        if shift is None:
            shift, alt = self.modifiers()
        return SUBTRACT if alt else ADD if shift else self.region_mode.value

    def target_name(self) -> str | None:
        """The region added to or cut from: the one selected in the Regions list (the last
        picked, if several), else the one in the options bar."""
        names = [r.name for r in self.ctx.here()]
        layers = getattr(self.ctx.panel, "layers", None)
        picked = [n for n in (layers.selected if layers is not None else []) if n in names]
        if picked:
            return picked[-1]
        return self.target.value if self.target.value in names else None

    def _made(self, name: str):
        """A region was just drawn: it's the one Shift / Alt work on from now."""
        self.refresh_targets()
        if name in (self.target.options or []):
            self.target.value = name
        layers = getattr(self.ctx.panel, "layers", None)
        if layers is not None:
            layers.selected = [name]

    def _on_tap(self, event):
        mods = getattr(event, "modifiers", None) or {}
        self._tap_mods = (bool(mods.get("shift")), bool(mods.get("alt")))
        tool = self.ctx.active_tool()
        if tool == "field":
            self.pick_field(event.x, event.y)
        else:
            self.on_tap(tool, event.x, event.y)

    def on_tap(self, tool, x, y):
        """A click with another tool (subclasses)."""

    def escape(self):
        """The Esc shortcut: clears the field-select pick (subclasses clear more)."""
        self.clear_highlight()

    def pick_field(self, x: float, y: float):
        row = self.nearest(x, y)
        if row is None:
            self.clear_highlight()
            return
        got = self.ctx.field_values()
        if got is None:
            self.ctx.message("Field select works on fields: pick one in Color by (Field).")
            return
        name, values = got
        if isinstance(values, np.ndarray) and values.dtype.kind == "f":
            self.ctx.message(f"Field select picks one category: {name} is continuous. Pick a categorical "
                             "field in Color by.")
            return
        value = values[row]
        if value is None or (isinstance(value, float) and np.isnan(value)):
            self.ctx.message("That cell has no value for this field.")
            return
        mask = np.asarray(values == value) if not isinstance(values, np.ndarray) or values.dtype != object \
            else np.array([v == value for v in values])
        self.highlight = (name, value, mask)
        self.field_note.object = (f"<span style='font-size:12px' title='{html.escape(name)} = "
                                  f"{html.escape(str(value))}'><b>{html.escape(str(value))}</b> "
                                  f"({int(mask.sum()):,})</span>")
        self.field_clear.visible = True
        self.ctx.recolor()

    def clear_highlight(self):
        if self.highlight is None:
            return
        self.highlight = None
        self.field_note.object = ""
        self.field_clear.visible = False
        self.ctx.recolor()

    def mask_colors(self, colors: np.ndarray, idx: np.ndarray, binning=None) -> np.ndarray:
        """`colors` (of the obs rows `idx`, or their bins) with all but the field-select pick grayed."""
        if self.highlight is None or not len(colors):
            return colors
        inside = self.highlight[2][idx]
        if binning is not None:
            inside = binning.mean(inside.astype(float)) >= 0.5
        return np.where(inside, colors, GRAY_RGBA).astype(colors.dtype, copy=False)

    # -- the eraser ------------------------------------------------------------------------
    def _use_eraser(self):
        self._draw(self.lasso, "erase")
        self._erase_count()

    def _erase_count(self):
        hidden = self.dataset.hidden
        n = 0 if hidden is None else int(hidden.sum())
        self.erase_note.object = (f"<span style='font-size:12px'>{n:,} cells erased</span>" if n else "")
        self.unerase.disabled = not n

    def erase_inside(self, xs, ys):
        rows, xy = self.ctx.positions()
        if rows is None:
            return
        inside = cells_in_polygon(np.where(np.isfinite(xy), xy, np.inf), xs, ys)
        self.erase_rows(rows[inside])

    def erase_rows(self, rows: np.ndarray):
        if not len(rows):
            return
        n = self.dataset.adata.n_obs
        mask = np.zeros(n, dtype=bool) if self.dataset.hidden is None else self.dataset.hidden.copy()
        mask[rows] = True
        self.set_hidden(mask, f"erase {len(rows):,} cells")

    def set_hidden(self, mask, label: str, merge: object = None):
        before = None if self.dataset.hidden is None else self.dataset.hidden.copy()
        self._apply_hidden(mask)
        after = None if mask is None else mask.copy()
        self.history.record(label, lambda: self._apply_hidden(before), lambda: self._apply_hidden(after),
                            merge=merge)

    def delete_region_cells(self, names: list[str]) -> str:
        """Erases the cells of the regions `names` and deletes the regions, as one undo step;
        returns what was done, for the panel to say."""
        regions = self.ctx.regions
        chosen = [r for r in (regions.get(n) for n in names) if r is not None]
        if not chosen:
            return ""
        rows = np.unique(np.concatenate([np.asarray(r.cells, dtype=np.int64) for r in chosen]))
        step = object()  # joins the two changes into one undo step
        # The regions go first: undoing puts them back (with their cells) after the cells.
        gone = {r.name for r in chosen}
        regions.items = [r for r in regions.items if r.name not in gone]
        regions._changed("delete cells", merge=step)
        if len(rows):
            n = self.dataset.adata.n_obs
            mask = np.zeros(n, dtype=bool) if self.dataset.hidden is None else self.dataset.hidden.copy()
            mask[rows] = True
            self.set_hidden(mask, f"delete {len(rows):,} cells", merge=step)
        what = ", ".join(f"<b>{html.escape(r.name)}</b>" for r in chosen)
        return f"Deleted {len(rows):,} cells and {what}. Edit → Undo brings them back."

    def _apply_hidden(self, mask):
        self.dataset.set_hidden(mask)
        save_hidden(self.dataset)
        with pn.io.hold():
            for listener in self.state.erase_listeners:
                listener()
        self._erase_count()

    # -- the export area ------------------------------------------------------------------
    def _export_init(self):
        self.export_source = ColumnDataSource({"x": [], "y": [], "width": [], "height": []})
        self.export_rect = self.fig.rect("x", "y", "width", "height", source=self.export_source, fill_alpha=0.0,
                                         line_color=themes.color("text"), line_dash="dashed", line_width=2)
        self.export_clear.on_click(held(lambda e: self.set_export_box(None)))
        self.boxes: dict = {}
        self._quiet = False

    def export_key(self) -> str:
        return self.ctx.get_sample() or self.ctx.coords()

    def _use_export(self):
        self._drag(self.box_select, "export")

    def _end_export(self):
        pass

    def set_export_box(self, box):
        key = self.export_key()
        before = self.boxes.get(key)
        self._put_box(key, box)
        self.history.record("export area", lambda: self._put_box(key, before), lambda: self._put_box(key, box))

    def _store_box(self, key, box):
        if box is None:
            self.boxes.pop(key, None)
        else:
            self.boxes[key] = box
        save_annotation(self.dataset, "export_boxes", {k: list(v) for k, v in self.boxes.items()})

    def _put_box(self, key, box):
        self._store_box(key, box)
        if key == self.export_key():
            self.show_export_box()

    def show_export_box(self):
        box = self.boxes.get(self.export_key())
        self._quiet = True
        try:
            if box is None:
                self.export_source.data = {"x": [], "y": [], "width": [], "height": []}
            else:
                x0, x1, y0, y1 = box
                self.export_source.data = {"x": [(x0 + x1) / 2], "y": [(y0 + y1) / 2], "width": [x1 - x0],
                                           "height": [y1 - y0]}
        finally:
            self._quiet = False

    def export_box(self):
        """The export area of what's shown, if one is set and its use is on (else None)."""
        return self.boxes.get(self.export_key()) if self.export_crop.value else None


def field_values(controls, adata):
    """(field name, its value for every obs) when cells are colored by a field, else None."""
    import pandas as pd
    if controls.mode.value != "Field" or not controls.field_select.value:
        return None
    col = controls.field_select.value
    if col not in adata.obs:
        return None
    values = adata.obs[col]
    if isinstance(values.dtype, pd.CategoricalDtype) or values.dtype == object:
        return col, values.astype("string").to_numpy(dtype=object, na_value=None)
    return col, values.to_numpy()


class EmbeddingTools(CanvasTools):
    """The Single cell view's tools. More in `ctx`: is3d(), set_rotate(on) (the browser turns
    the points on drags while on), embedding_key() (the embedding shown, or None)."""

    def tools(self) -> list[Tool]:
        def only_3d():
            return None if self.ctx.is3d() else "Rotate is for 3-D: switch to 3D in the bar above."

        return [
            Tool("rotate", "Rotate", ICONS["rotate"], "Drag to turn the cells in 3-D; scroll to zoom",
                 self._use_rotate, deactivate=lambda: self.ctx.set_rotate(False), blocked=only_3d),
            *self.base_tools(),
            *self.region_tools(),
            # self.field_tool(),  (left out for now)
            self.export_tool(),
            self.eraser_tool(),
        ]

    def _use_rotate(self):
        self._drag(None)
        self.ctx.set_rotate(True)

    def export_key(self) -> str:
        # An area drawn in 3-D frames the cells as they're turned on screen; in 2-D, as laid out.
        return f"{self.ctx.embedding_key() or ''}|{'3d' if self.ctx.is3d() else '2d'}"


class SpatialTools(CanvasTools):
    """The Spatial view's tools. More in `ctx`: source (the main ColumnDataSource), poly_edit
    (the Regions panel's PolyEditTool), lattice_spacing(sample), um_per_unit(sample),
    redraw_moved(sample)."""

    def __init__(self, ctx):
        super().__init__(ctx)
        fig = self.fig
        # -- ruler
        self.ruler_source = ColumnDataSource({"x0": [], "y0": [], "x1": [], "y1": [], "label": [], "sample": []})
        self.ruler_start = ColumnDataSource({"x": [], "y": []})
        fig.segment("x0", "y0", "x1", "y1", source=self.ruler_source, line_color=themes.color("text"),
                    line_width=2)
        fig.scatter("x", "y", source=self.ruler_start, size=7, fill_color=themes.color("text"), line_color=None)
        self.ruler_labels = ColumnDataSource({"x": [], "y": [], "label": []})
        fig.text("x", "y", text="label", source=self.ruler_labels, text_color=themes.color("text"),
                 text_font_size="12px", text_font_style="bold", text_align="center", text_baseline="bottom",
                 y_offset=-4, background_fill_color=themes.color("canvas"), background_fill_alpha=0.75)
        self.rulers: list[tuple] = []  # (sample, x0, y0, x1, y1)
        self.ruler_note = pn.pane.HTML("", margin=(10, 6, 0, 8))
        self.ruler_clear = pn.widgets.Button(name="Clear measurements", button_type="light", width=150, **_SMALL)
        self.ruler_clear.on_click(held(lambda e: self._clear_rulers()))
        # -- text
        self.text_source = ColumnDataSource({"x": [], "y": [], "text": [], "size": [], "color": []})
        self.text_renderer = fig.text("x", "y", text="text", source=self.text_source, text_color="color",
                                      text_font_size="size", text_align="left", text_baseline="middle",
                                      text_font_style="bold")
        # Bokeh's tool only selects and drags labels. A click adds one from Python (on_tap): adding
        # in the browser makes a row with no font size, and Bokeh then fails to draw the canvas.
        self.text_draw = PointDrawTool(renderers=[self.text_renderer], add=False, drag=True,
                                       description="Text")
        fig.add_tools(self.text_draw)
        # All samples side by side: every sample's labels, where its cells are drawn (shown only).
        self.grid_text_source = ColumnDataSource({"x": [], "y": [], "text": [], "size": [], "color": []})
        fig.text("x", "y", text="text", source=self.grid_text_source, text_color="color", text_font_size="size",
                 text_align="left", text_baseline="middle", text_font_style="bold")
        # Typing into a label on the canvas, with a cursor: a text box laid over the label in the
        # browser (_TEXT_EDIT_JS). Set here to open it on a label ({"index": [i]}) or close it
        # ({"index": []}); set there, with a "reason", when it closes (Enter, Esc, a click away).
        self.text_edit = ColumnDataSource({"index": [], "n": [], "reason": [], "select_all": []})
        self.text_edit.js_on_change("data", CustomJS(
            args={"fig": fig, "src": self.text_source, "edit": self.text_edit, "bg": themes.color("canvas")},
            code=_TEXT_EDIT_JS))
        self.text_edit.on_change("data", self._on_text_edit)
        self._edit_n = 0
        self._edit_closed_at = 0.0  # when a click away last closed the text box (time.monotonic)
        self.texts: dict[str, list] = {}  # sample -> [(x, y, text, size px, color)]
        # The selected label, kept here: a click on empty canvas adds a label (selected from
        # Python) while Bokeh deselects in the browser, and that can arrive second.
        self._text_sel: int | None = None
        self.text_input = pn.widgets.TextInput(value="Text", width=180, placeholder="Text of the label",
                                               description="The selected label's text (or the next one's)",
                                               **_SMALL)
        self.text_size = pn.widgets.IntInput(value=16, start=6, end=96, width=64, description="Font size (px)",
                                             **_SMALL)
        self.text_color = pn.widgets.ColorPicker(value=themes.color("text") if themes.color("text").startswith("#")
                                                 else "#222222", width=40, **_SMALL)
        self.text_delete = pn.widgets.Button(name="Delete label", button_type="light", width=100, **_SMALL)
        self.text_source.on_change("data", self._on_text_change)
        self.text_source.selected.on_change("indices", self._on_text_select)
        # The label follows the text box as it's typed in.
        self.text_input.param.watch(held(self._on_text_style), "value_input")
        for w in (self.text_size, self.text_color):
            w.param.watch(held(self._on_text_style), "value")
        self.text_delete.on_click(held(lambda e: self._delete_text()))
        # -- wand
        self.reach = pn.widgets.FloatInput(value=3.0, start=0.5, end=10, step=0.5, width=70, **_SMALL)
        self.reach_tip = pn.widgets.TooltipIcon(
            value="How far the wand spreads from the clicked cell, in cell spacings. Cells with the same value "
                  "are picked together when each is within this distance of another picked one, so the "
                  "region grows across the connected patch. Higher values bridge small gaps (a cell or two of "
                  "another value); lower ones keep to tightly packed cells.",
            margin=(11, 6, 0, 0), align="start")
        # -- brush and move (dragging in the browser, sent here when the mouse is let go)
        self.erase_mode.options = [LASSO_ERASE, BRUSH]
        self.brush_size = pn.widgets.IntInput(value=24, start=4, end=120, step=2, width=64, visible=False,
                                              description="Brush size (px)", **_SMALL)
        self.erase_mode.param.watch(held(self._on_erase_mode), "value")
        self.drag_path = ColumnDataSource({"x": [], "y": []})
        # (drawn as wide as the brush: its size is set here, never from the browser)
        self.drag_line = fig.line("x", "y", source=self.drag_path, line_width=24, line_alpha=0.35,
                                  line_color="#e45756", line_cap="round", line_join="round")
        self.drag_done = ColumnDataSource({"kind": [], "x": [], "y": [], "r": []})
        self.drag_done.on_change("data", self._on_drag_done)
        self.drag_state = ColumnDataSource({"kind": [""], "size": [24]})
        def on_brush_size(event):
            self.drag_state.data = {**self.drag_state.data, "size": [event.new]}
            self.drag_line.glyph.line_width = event.new

        self.brush_size.param.watch(held(on_brush_size), "value")
        from bokeh.events import Pan, PanEnd, PanStart
        # (text_edit isn't used while dragging: named here so the browser gets it, with its callback.)
        args = {"fig": fig, "path": self.drag_path, "done": self.drag_done, "state": self.drag_state,
                "src": self.ctx.source, "text_edit": self.text_edit}
        fig.js_on_event(PanStart, CustomJS(args=args, code=_DRAG_START_JS))
        fig.js_on_event(Pan, CustomJS(args=args, code=_DRAG_MOVE_JS))
        fig.js_on_event(PanEnd, CustomJS(args=args, code=_DRAG_END_JS))
        self._init_shapes(PanStart, Pan, PanEnd)
        self.move_note = pn.pane.HTML("<span style='font-size:12px'>Drag the sample to move it</span>",
                                      margin=(10, 6, 0, 8))
        self.load_annotations()

    # -- shapes -------------------------------------------------------------------------
    def _init_shapes(self, PanStart, Pan, PanEnd):
        fig = self.fig
        self.shapes: dict[str, list[dict]] = {}  # sample -> its shapes (shapes.py), in drawing order
        self._shape_sel: int | None = None
        patches = dict(line_color="line_color", line_width="line_width", fill_color="fill_color",
                       fill_alpha="fill_alpha")
        self.shape_source = ColumnDataSource(shapes.columns([]))
        fig.patches("xs", "ys", source=self.shape_source, **patches)
        # All samples side by side: every sample's shapes, where its cells are drawn (shown only).
        self.grid_shape_source = ColumnDataSource(shapes.columns([]))
        fig.patches("xs", "ys", source=self.grid_shape_source, **patches)
        # The selected shape's transform box (drawn in the browser: shapes.REDRAW_JS)
        self.shape_box = ColumnDataSource({"xs": [], "ys": []})
        fig.multi_line("xs", "ys", source=self.shape_box, line_color="#1f77b4", line_width=1, line_dash="dashed")
        self.shape_handles = ColumnDataSource({"x": [], "y": [], "marker": []})
        fig.scatter("x", "y", source=self.shape_handles, marker="marker", size=9, fill_color="white",
                    line_color="#1f77b4", line_width=1.5)
        self.shape_state = ColumnDataSource({"shapes": ["[]"], "sel": [-1], "on": [False],
                                             "kind": [shapes.RECTANGLE], "color": ["#222222"]})
        self.shape_done = ColumnDataSource({"action": [], "json": []})
        self.shape_done.on_change("data", self._on_shape_done)
        args = {"fig": fig, "src": self.shape_source, "state": self.shape_state, "handles": self.shape_handles,
                "box": self.shape_box, "done": self.shape_done}
        redraw = CustomJS(args=args, code=shapes.REDRAW_JS)
        self.shape_state.js_on_change("data", redraw)
        for rng in (fig.x_range, fig.y_range):  # (the turn handle stays 24 px out as the view zooms)
            rng.js_on_change("start", redraw)
            rng.js_on_change("end", redraw)
        fig.js_on_event(PanStart, CustomJS(args=args, code=shapes.PAN_START_JS))
        fig.js_on_event(Pan, CustomJS(args=args, code=shapes.PAN_JS))
        fig.js_on_event(PanEnd, CustomJS(args=args, code=shapes.PAN_END_JS))
        # options: what a drag draws, and the style of the next shape (or the selected one)
        self.shape_kind = pn.widgets.RadioButtonGroup(options=shapes.KINDS, value=shapes.RECTANGLE,
                                                      button_type="primary", button_style="outline",
                                                      description="What a drag draws", **_SMALL)
        default = themes.color("text") if themes.color("text").startswith("#") else "#222222"
        self.shape_color = pn.widgets.ColorPicker(value=default, width=40, **_SMALL)
        self.shape_width = pn.widgets.IntInput(value=2, start=1, end=20, width=60, description="Line width (px)",
                                               **_SMALL)
        self.shape_fill = pn.widgets.Checkbox(name="Fill", value=False, margin=(12, 6, 0, 8))
        self.shape_delete = pn.widgets.Button(name="Delete shape", button_type="light", width=100, **_SMALL)
        self.shape_delete.on_click(held(lambda e: self._delete_shape()))
        self.shape_kind.param.watch(held(lambda e: self._push_shapes()), "value")
        for w in (self.shape_color, self.shape_width, self.shape_fill):
            w.param.watch(held(self._on_shape_style), "value")

    def shapes_tool(self) -> Tool:
        def single_only():
            return ("Show one sample to draw shapes (not all samples side by side)."
                    if self.ctx.get_sample() == ALL_SAMPLES else None)

        return Tool("shapes", "Shapes", ICONS["shapes"],
                    "Drag to draw a shape. Click one to pick it, then drag it to move it, a square to stretch it "
                    "or the round handle to turn it (Shift: keep its proportions / turn in 15° steps); "
                    "Backspace deletes it",
                    self._use_shapes, deactivate=self._end_shapes, blocked=single_only,
                    options=[self.shape_kind, self.shape_color, self.shape_width, self.shape_fill,
                             self.shape_delete])

    def _use_shapes(self):
        self._drag(None)
        self._push_shapes(on=True)

    def _end_shapes(self):
        self._shape_sel = None
        self._push_shapes(on=False)

    def grid_shapes(self) -> list[dict]:
        """With all samples side by side: each sample's shapes, moved to where its cells are drawn."""
        if self.ctx.get_sample() != ALL_SAMPLES:
            return []
        offsets = self.dataset.sample_grid().offsets
        return [shapes.moved(sh, float(offsets[sample][0]), float(offsets[sample][1]))
                for sample, mine in self.shapes.items() if sample in offsets for sh in mine]

    def _push_shapes(self, on: bool | None = None):
        """Draws the sample's shapes, and tells the browser which is selected (its transform box)."""
        sample = self.ctx.get_sample()
        mine = self.shapes.get(sample, [])
        if on is None:
            on = self.ctx.active_tool() == "shapes"
        on = on and sample != ALL_SAMPLES
        if self._shape_sel is not None and (self._shape_sel >= len(mine) or not on):
            self._shape_sel = None
        self.shape_source.data = shapes.columns(mine)
        self.grid_shape_source.data = shapes.columns(self.grid_shapes())
        self.shape_state.data = {"shapes": [json.dumps(mine)], "sel": [-1 if self._shape_sel is None else
                                                                       self._shape_sel],
                                 "on": [bool(on)], "kind": [self.shape_kind.value],
                                 "color": [str(self.shape_color.value)]}

    def _set_shapes(self, labelled: str, new: list[dict]):
        sample = self.ctx.get_sample()
        before = list(self.shapes.get(sample, []))
        if new == before:
            return
        self._store_shapes(sample, new)
        self.history.record(labelled, lambda: self._put_shapes(sample, before), lambda: self._put_shapes(sample, new))

    def _store_shapes(self, sample, new):
        if new:
            self.shapes[sample] = new
        else:
            self.shapes.pop(sample, None)
        save_annotation(self.dataset, "shapes", self.shapes)

    def _put_shapes(self, sample, new):
        self._store_shapes(sample, new)
        if sample == self.ctx.get_sample():
            self._push_shapes()

    def _select_shape(self, index: int | None):
        self._shape_sel = index
        mine = self.shapes.get(self.ctx.get_sample(), [])
        if index is not None and index < len(mine):
            sh = mine[index]
            self._quiet_shape_style = True
            try:
                if sh["color"].startswith("#"):
                    self.shape_color.value = sh["color"]
                self.shape_width.value = int(round(sh["width"]))
                self.shape_fill.value = sh["fill"]
            finally:
                self._quiet_shape_style = False
        self._push_shapes()

    def tap_shape(self, x: float, y: float):
        """A click with the Shapes tool: picks the (topmost) shape clicked on, or none."""
        mine = self.shapes.get(self.ctx.get_sample(), [])
        hit = next((i for i in range(len(mine) - 1, -1, -1) if shapes.contains(mine[i], x, y)), None)
        self._select_shape(hit)

    def _on_shape_done(self, attr, old, new):
        """A shape drawn, moved, stretched or turned - or deleted with Backspace - in the browser."""
        if not new.get("action"):
            return
        action = new["action"][0]
        try:
            got = json.loads(new["json"][0])
        except (ValueError, IndexError, TypeError):
            return
        sample = self.ctx.get_sample()
        if sample == ALL_SAMPLES:
            return
        mine = list(self.shapes.get(sample, []))
        with pn.io.hold():
            if action == "new":
                shape = shapes.clean({**got, "color": self.shape_color.value, "width": self.shape_width.value,
                                      "fill": self.shape_fill.value})
                if shape is None:
                    return
                self._set_shapes("draw shape", mine + [shape])
                self._select_shape(len(mine))
            elif action == "set" and 0 <= got.get("i", -1) < len(mine):
                i = got["i"]
                shape = shapes.clean({**mine[i], **{k: got[k] for k in ("cx", "cy", "w", "h", "angle") if k in got}})
                if shape is None:
                    return
                mine[i] = shape
                self._set_shapes("transform shape", mine)
                self._select_shape(i)
            elif action == "delete" and 0 <= got.get("i", -1) < len(mine):
                del mine[got["i"]]
                self._shape_sel = None
                self._set_shapes("delete shape", mine)
                self._push_shapes()

    def _on_shape_style(self, event):
        """Color, line width or fill changed: for the selected shape (and the next ones)."""
        if getattr(self, "_quiet_shape_style", False):
            return
        i = self._shape_sel
        mine = list(self.shapes.get(self.ctx.get_sample(), []))
        if i is not None and i < len(mine):
            mine[i] = {**mine[i], "color": str(self.shape_color.value), "width": float(self.shape_width.value or 1),
                       "fill": bool(self.shape_fill.value)}
            self._set_shapes("shape style", mine)
        self._push_shapes()

    def _delete_shape(self):
        i = self._shape_sel
        mine = list(self.shapes.get(self.ctx.get_sample(), []))
        if i is None or i >= len(mine):
            return
        del mine[i]
        self._shape_sel = None
        self._set_shapes("delete shape", mine)
        self._push_shapes()

    def tools(self) -> list[Tool]:
        def single_only():  # (Move sample's, left out for now)
            return ("Show one sample to move it (not all samples side by side)."
                    if self.ctx.get_sample() == ALL_SAMPLES else None)

        return [
            *self.base_tools(),
            *self.region_tools(),
            Tool("edit", "Edit outlines", ICONS["edit"],
                 "Press and hold on a region to show its corners, then drag them; Backspace deletes a corner",
                 self._use_edit, deactivate=self._end_edit),
            # self.field_tool(),  (left out for now)
            Tool("wand", "Wand", ICONS["wand"],
                 "Click a cell: the nearby cells with its value of the field shown become a region, or are "
                 "added to (Shift) or taken out of (Alt) the selected one",
                 self._use_wand, options=[self.region_mode, self.target, _label("Reach"), self.reach, self.reach_tip]),
            Tool("ruler", "Ruler", ICONS["ruler"], "Click two points to measure the distance between them",
                 self._use_pan, options=[self.ruler_note, self.ruler_clear], deactivate=self._end_ruler),
            Tool("text", "Text", ICONS["text"],
                 "Click to place a label; drag one to move it; click one to change it; Backspace deletes it",
                 self._use_text, deactivate=self._end_text,
                 options=[self.text_input, self.text_size, self.text_color, self.text_delete]),
            self.shapes_tool(),
            self.export_tool(),
            Tool("eraser", "Eraser", ICONS["eraser"],
                 "Lasso: drag around cells to erase them. Brush: paint over them. Erased cells are left out "
                 "everywhere, exports included",
                 self._use_eraser, deactivate=self._end_drag,
                 options=[self.erase_mode, self.brush_size, self.erase_note, self.unerase], group_start=True),
            # Move sample, left out for now:
            # Tool("move", "Move sample", ICONS["move"], "Drag the sample to move its cells (saved with the "
            #      "file, and in the .h5ad export)", self._use_move, deactivate=self._end_drag,
            #      options=[self.move_note], blocked=single_only),
        ]

    # -- edit outlines -------------------------------------------------------------------
    def _use_edit(self):
        self._drag(None)
        self.ctx.panel.show_outlines.value = True
        self.fig.toolbar.active_multi = self.ctx.poly_edit
        self.ctx.panel.editing = True

    def _end_edit(self):
        self.fig.toolbar.active_multi = None
        self.ctx.panel.editing = False
        self.ctx.panel.clear_vertices()

    # -- clicks ----------------------------------------------------------------------------
    def on_tap(self, tool, x, y):
        if tool == "wand":
            self.wand(x, y)
        elif tool == "ruler":
            self.measure(x, y)
        elif tool == "text":
            self.tap_text(x, y)
        elif tool == "shapes":
            self.tap_shape(x, y)

    def wand(self, x: float, y: float):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree
        ctx = self.ctx
        sample = ctx.get_sample()
        if sample == ALL_SAMPLES:
            ctx.message("Show one sample to use the wand.")
            return
        row = self.nearest(x, y)
        got = ctx.field_values()
        if row is None:
            return
        if got is None:
            ctx.message("The wand picks by field: choose one in Color by (Field).")
            return
        name, values = got
        value = values[row]
        rows, xy = ctx.positions()
        same = np.array([v == value for v in values[rows]]) if values.dtype == object else values[rows] == value
        cand = np.flatnonzero(same)
        if not len(cand):
            return
        r = float(self.reach.value) * ctx.lattice_spacing(sample)
        pts = xy[cand]
        pairs = cKDTree(pts).query_pairs(r, output_type="ndarray")
        n = len(cand)
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) if len(pairs) \
            else coo_matrix((n, n))
        _, labels = connected_components(graph, directed=False)
        seed = int(np.flatnonzero(rows[cand] == row)[0]) if (rows[cand] == row).any() else 0
        picked_local = cand[labels == labels[seed]]
        outlines = embeddings.cell_outlines(xy, picked_local)
        if not outlines:
            ctx.message("Too few cells there to make a region.")
            return
        polygons = [(o[:, 0], o[:, 1]) for o in outlines]
        mode = self.region_mode_now(*(self._tap_mods or (None, None)))
        what = f"{html.escape(name)} = {html.escape(str(value))}"
        if mode == NEW:
            region = ctx.regions.add_cells_region(sample, polygons, rows[picked_local])
            ctx.panel.status.object = (f"Picked <b>{html.escape(region.name)}</b>: {len(region.cells):,} cells "
                                       f"with {what}.")
            self._made(region.name)
        else:
            to = self.target_name()
            if to is None:
                ctx.message("Draw a region first: there's none here to add to or subtract from.")
                return
            region = ctx.regions.add_cells(to, polygons, rows[picked_local], subtract=mode == SUBTRACT)
            verb = "Took" if mode == SUBTRACT else "Added"
            ctx.panel.status.object = (f"{verb} {len(picked_local):,} cells with {what} "
                                       f"{'out of' if mode == SUBTRACT else 'to'} <b>{html.escape(to)}</b>: "
                                       f"{len(region.cells):,} cells now.")
        ctx.panel.card.collapsed = False

    def _use_wand(self):
        self._use_pan()
        self.refresh_targets()

    def measure(self, x: float, y: float):
        start = self.ruler_start.data
        if not len(start["x"]):
            self.ruler_start.data = {"x": [x], "y": [y]}
            self.ruler_note.object = "<span style='font-size:12px'>Now click the end point</span>"
            return
        x0, y0 = start["x"][0], start["y"][0]
        self.ruler_start.data = {"x": [], "y": []}
        self.rulers.append((self.ctx.get_sample(), x0, y0, x, y))
        length = self.ruler_label(x0, y0, x, y)
        self.ruler_note.object = f"<span style='font-size:12px'>Measured <b>{length}</b></span>"
        self.show_rulers()

    def ruler_label(self, x0, y0, x1, y1) -> str:
        d = float(np.hypot(x1 - x0, y1 - y0))
        um = self.ctx.um_per_unit(self.ctx.get_sample())
        if um:
            d *= um
            return f"{d / 1000:.2f} mm" if d >= 1000 else f"{d:.0f} µm" if d >= 10 else f"{d:.1f} µm"
        return f"{d:.4g} pts"

    def show_rulers(self):
        sample = self.ctx.get_sample()
        mine = [r for r in self.rulers if r[0] == sample]
        cols = {"x0": [r[1] for r in mine], "y0": [r[2] for r in mine], "x1": [r[3] for r in mine],
                "y1": [r[4] for r in mine], "label": [self.ruler_label(*r[1:]) for r in mine],
                "sample": [sample] * len(mine)}
        self.ruler_source.data = cols
        self.ruler_labels.data = {"x": [(a + b) / 2 for a, b in zip(cols["x0"], cols["x1"])],
                                  "y": [(a + b) / 2 for a, b in zip(cols["y0"], cols["y1"])],
                                  "label": cols["label"]}

    def _clear_rulers(self):
        self.rulers = [r for r in self.rulers if r[0] != self.ctx.get_sample()]
        self.ruler_note.object = ""
        self.show_rulers()

    def _end_ruler(self):
        self.ruler_start.data = {"x": [], "y": []}

    # -- text ---------------------------------------------------------------------------
    def _use_text(self):
        self._drag(None)
        tb = self.fig.toolbar
        tb.active_multi = self.text_draw

    def _end_text(self):
        self.fig.toolbar.active_multi = None
        self._close_text_box()
        self._select_text(None)

    def _edit_text(self, index: int, select_all: bool = False):
        """Opens the text box on label `index` of the sample shown, to type into it."""
        self._edit_n += 1
        self.text_edit.data = {"index": [index], "n": [self._edit_n], "reason": [""], "select_all": [select_all]}

    def _close_text_box(self):
        """Closes the text box, keeping what was typed."""
        self.text_edit.data = {"index": [], "n": [], "reason": [], "select_all": []}

    def _on_text_edit(self, attr, old, new):
        reason = (new.get("reason") or [""])[0]
        if reason == "blur":
            self._edit_closed_at = time.monotonic()

    def _select_text(self, index: int | None):
        self._text_sel = index
        self.text_source.selected.indices = [] if index is None else [index]

    @staticmethod
    def _text_columns(labels) -> dict:
        return {"x": [t[0] for t in labels], "y": [t[1] for t in labels], "text": [t[2] for t in labels],
                "size": [f"{t[3]}px" for t in labels], "color": [t[4] for t in labels]}

    def grid_texts(self) -> list[tuple]:
        """With all samples side by side: each sample's labels, moved to where its cells are drawn."""
        if self.ctx.get_sample() != ALL_SAMPLES:
            return []
        offsets = self.dataset.sample_grid().offsets
        out = []
        for sample, labels in self.texts.items():
            if sample in offsets:
                dx, dy = (float(v) for v in offsets[sample][:2])
                out += [(x + dx, y + dy, *rest) for x, y, *rest in labels]
        return out

    def show_texts(self):
        mine = self.texts.get(self.ctx.get_sample(), [])
        self._quiet = True
        try:
            self.text_source.data = self._text_columns(mine)
            self.grid_text_source.data = self._text_columns(self.grid_texts())
        finally:
            self._quiet = False

    def _label_at(self, x: float, y: float):
        """Index of the label drawn under (x, y), if any (labels are left-aligned, centred on y)."""
        fig = self.fig
        width = fig.inner_width or fig.width or 800
        height = fig.inner_height or fig.height or 600
        try:
            ux = abs(fig.x_range.end - fig.x_range.start) / width   # data units per screen px
            uy = abs(fig.y_range.end - fig.y_range.start) / height
        except TypeError:
            return None
        for i, (lx, ly, text, size, _) in reversed(list(enumerate(self.texts.get(self.ctx.get_sample(), [])))):
            if (lx - 4 * ux <= x <= lx + (len(text) * 0.62 * size + 4) * ux
                    and abs(y - ly) <= 0.7 * size * uy):
                return i
        return None

    def escape(self):
        super().escape()
        self._select_text(None)
        if self._shape_sel is not None:
            self._select_shape(None)
        self.ruler_start.data = {"x": [], "y": []}

    def tap_text(self, x: float, y: float):
        """A click with the Text tool: select the label clicked on (type into it, if it was
        selected already), or add one there and type into it."""
        hit = self._label_at(x, y)
        if hit is not None:
            if hit == self._text_sel:
                self._edit_text(hit)
                return
            self._select_text(hit)
            self._on_text_select(None, None, [hit])
            return
        if time.monotonic() - self._edit_closed_at < 0.8:
            return  # (the click that ended typing into a label, not one for a new label)
        labels = list(self.texts.get(self.ctx.get_sample(), []))
        labels.append((float(x), float(y), self.text_input.value_input or self.text_input.value or "Text",
                       int(self.text_size.value or 16),
                       str(self.text_color.value)))
        self._set_texts(labels, "text")
        self.show_texts()
        # Selected, so the text box (and size, color) change it from here; typed into at once.
        self._select_text(len(labels) - 1)
        self._edit_text(len(labels) - 1, select_all=True)

    def _on_text_change(self, attr, old, new):
        """A label dragged, or deleted with Backspace, in the browser."""
        if self._quiet:
            return
        d = self.text_source.data
        n = min(len(d["x"]), len(d["text"]), len(d.get("size", [])), len(d.get("color", [])))
        labels = []
        for i in range(n):
            size = str(d["size"][i]).rstrip("px")
            labels.append((float(d["x"][i]), float(d["y"][i]), str(d["text"][i]),
                           int(size) if size.isdigit() else 16, str(d["color"][i])))
        self._set_texts(labels, "text")
        i = self._text_sel
        if i is not None and i >= len(labels):  # (deleted: its text was typed away)
            self._select_text(None)
        elif i is not None and labels[i][2] != self.text_input.value:  # typed on the canvas
            self._quiet_style = True
            try:
                self.text_input.param.update(value=labels[i][2], value_input=labels[i][2])
            finally:
                self._quiet_style = False

    def _set_texts(self, labels, label: str, merge=None):
        sample = self.ctx.get_sample()
        before = list(self.texts.get(sample, []))
        if labels == before:
            return
        self._store_texts(sample, labels)
        self.history.record(label, lambda: self._put_texts(sample, before), lambda: self._put_texts(sample, labels),
                            merge=merge)

    def _store_texts(self, sample, labels):
        if labels:
            self.texts[sample] = labels
        else:
            self.texts.pop(sample, None)
        save_annotation(self.dataset, "texts", self.texts)

    def _put_texts(self, sample, labels):
        self._store_texts(sample, labels)
        if sample == self.ctx.get_sample():
            self.show_texts()

    def _on_text_select(self, attr, old, new):
        if not new:
            # Bokeh deselects on a click on empty canvas, which adds (and selects) a label: keep it.
            if self._text_sel is not None and self.ctx.active_tool() == "text":
                self.text_source.selected.indices = [self._text_sel]
            return
        self._text_sel = new[0] if len(new) == 1 else None
        if len(new) == 1:
            t = self.texts.get(self.ctx.get_sample(), [])
            if new[0] < len(t):
                x, y, text, size, color = t[new[0]]
                self._quiet_style = True
                try:
                    self.text_input.param.update(value=text, value_input=text)
                    self.text_size.value = size
                    if color.startswith("#"):
                        self.text_color.value = color
                finally:
                    self._quiet_style = False

    def _on_text_style(self, event):
        if getattr(self, "_quiet_style", False):
            return
        i = self._text_sel
        labels = list(self.texts.get(self.ctx.get_sample(), []))
        if i is None or i >= len(labels):
            return
        x, y, _, _, _ = labels[i]
        text = (self.text_input.value_input if event.name == "value_input" else self.text_input.value) or "Text"
        labels[i] = (x, y, text, int(self.text_size.value), self.text_color.value)
        typing = (self.ctx.get_sample(), i) if event.name == "value_input" else None
        self._set_texts(labels, "edit label", merge=typing)
        self.show_texts()
        self._select_text(i)

    def _delete_text(self):
        sel = {self._text_sel} | set(self.text_source.selected.indices)
        labels = [t for i, t in enumerate(self.texts.get(self.ctx.get_sample(), [])) if i not in sel]
        self._set_texts(labels, "delete label")
        self._select_text(None)
        self.show_texts()

    # -- brush and move ---------------------------------------------------------------
    def _on_erase_mode(self, event):
        self.brush_size.visible = event.new == BRUSH
        if self.ctx.active_tool() == "eraser":
            self._use_eraser()

    def _use_eraser(self):
        if self.erase_mode.value == BRUSH:
            self._drag(None)
            self._drag_kind("brush")
        else:
            self._drag_kind("")
            self._draw(self.lasso, "erase")
        self._erase_count()

    def _use_move(self):
        self._drag(None)
        self._drag_kind("move")

    def _drag_kind(self, kind: str):
        self.drag_state.data = {"kind": [kind], "size": [int(self.brush_size.value)]}

    def _end_drag(self):
        self._drag_kind("")
        self.drag_path.data = {"x": [], "y": []}

    def _on_drag_done(self, attr, old, new):
        d = self.drag_done.data
        if not len(d["kind"]):
            return
        kind = d["kind"][0]
        if kind == "brush":
            xs, ys, r = np.asarray(d["x"], float), np.asarray(d["y"], float), float(d["r"][0])
            self.brush_erase(xs, ys, r)
        elif kind == "move":
            self.move_sample(float(d["x"][0]), float(d["y"][0]))

    def brush_erase(self, xs, ys, r):
        from scipy.spatial import cKDTree
        rows, xy = self.ctx.positions()
        if rows is None or not len(xs):
            return
        # Points along the stroke no more than a radius apart, so a fast stroke leaves no gaps.
        pts = [np.c_[xs[:1], ys[:1]]]
        for i in range(1, len(xs)):
            seg = np.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1])
            k = max(1, int(np.ceil(seg / (r / 2 or 1))))
            t = np.arange(1, k + 1) / k
            pts.append(np.c_[xs[i - 1] + (xs[i] - xs[i - 1]) * t, ys[i - 1] + (ys[i] - ys[i - 1]) * t])
        pts = np.vstack(pts)
        ok = np.isfinite(xy).all(axis=1)
        tree = cKDTree(xy[ok])
        hit = np.unique(np.concatenate([np.asarray(h, dtype=int) for h in tree.query_ball_point(pts, r)] or
                                       [np.zeros(0, dtype=int)]))
        self.erase_rows(rows[np.flatnonzero(ok)[hit]] if len(hit) else np.zeros(0, dtype=int))

    def move_sample(self, dx: float, dy: float):
        sample = self.ctx.get_sample()
        if sample == ALL_SAMPLES or (dx == 0 and dy == 0):
            return
        self._apply_move(sample, dx, dy)
        self.history.record("move sample", lambda: self._apply_move(sample, -dx, -dy),
                            lambda: self._apply_move(sample, dx, dy))

    def _apply_move(self, sample: str, dx: float, dy: float):
        ds = self.dataset
        rec = alignment.records(ds).get(sample)
        M = np.array([[1.0, 0, 0], [0, 1.0, 0]]) if rec is None else rec[1].copy()
        M[:, 2] += (dx, dy)
        image = rec[0] if rec is not None else "(moved)"
        if np.allclose(M, [[1, 0, 0], [0, 1, 0]]) and image == "(moved)":
            alignment.undo(ds, sample)
        else:
            alignment.apply(ds, sample, M, image)
        self.ctx.regions.shift_sample(sample, dx, dy)
        self.texts[sample] = [(x + dx, y + dy, *rest) for x, y, *rest in self.texts.get(sample, [])]
        if not self.texts[sample]:
            del self.texts[sample]
        save_annotation(self.dataset, "texts", self.texts)
        if sample in self.boxes:
            x0, x1, y0, y1 = self.boxes[sample]
            self._store_box(sample, (x0 + dx, x1 + dx, y0 + dy, y1 + dy))
        self.rulers = [(s, a + dx, b + dy, c + dx, e + dy) if s == sample else (s, a, b, c, e)
                       for s, a, b, c, e in self.rulers]
        self.ctx.redraw_moved(sample)
        if sample == self.ctx.get_sample():
            self.show_texts()
            self.show_export_box()
            self.show_rulers()

    # -- what's drawn per sample ----------------------------------------------------------
    def on_sample_change(self):
        """The sample shown changed: its texts, measurements and export area are drawn."""
        with pn.io.hold():
            self._close_text_box()
            self._select_text(None)
            self.show_texts()
            self._shape_sel = None
            self._push_shapes()
            self.show_rulers()
            self.show_export_box()
            self.refresh_targets()
            self.ruler_start.data = {"x": [], "y": []}

    def load_annotations(self):
        saved = load_annotations(self.dataset)
        self.texts = {s: [tuple(t) for t in v] for s, v in saved.get("texts", {}).items()
                      if s in self.dataset.sample_ids}
        self.boxes = {s: tuple(v) for s, v in saved.get("export_boxes", {}).items()}
        self.shapes = {s: [c for c in (shapes.clean(sh) for sh in v) if c is not None]
                       for s, v in saved.get("shapes", {}).items() if s in self.dataset.sample_ids}
        self.on_sample_change()

    def figure_extras(self, spec):
        """Adds the texts, measurements and export area of the sample shown to a FigureSpec."""
        sample = self.ctx.get_sample()
        spec.texts = list(self.texts.get(sample, [])) + self.grid_texts()
        spec.shapes = [(*shapes.outline(sh), sh["color"], sh["width"], sh["fill"])
                       for sh in self.shapes.get(sample, []) + self.grid_shapes()]
        spec.rulers = [(a, b, c, e, self.ruler_label(a, b, c, e)) for s, a, b, c, e in self.rulers if s == sample]
        box = self.export_box()
        if box is not None:
            spec.box, spec.exact = box, True


#: The text box laid over a label to type into it (SpatialTools.text_edit): opened on the label
#: at data.index, over it in the page and following it as the view moves. Typing shows in it;
#: Enter or a click away keeps what was typed (into the label's row of `src`, which Python gets),
#: Esc drops it. A label whose text is typed away is deleted.
_TEXT_EDIT_JS = """
const S = window._svTextEd || (window._svTextEd = {el: null});
const d = edit.data;
const reason = d.reason && d.reason.length ? d.reason[0] : '';
if (reason) return;  // (set below, as the box closed)

function close(why, keep) {
    const el = S.el;
    if (!el) return;
    S.el = null;
    cancelAnimationFrame(S.raf);
    el.remove();
    const v = el.value, i = S.i;
    if (keep && v !== S.orig && i < src.data.text.length) {
        const data = {};
        for (const k of Object.keys(src.data)) data[k] = Array.from(src.data[k]);
        if (v.trim() === '') {
            for (const k of Object.keys(data)) data[k].splice(i, 1);
        } else {
            data.text[i] = v;
        }
        src.data = data;
    }
    if (why) edit.data = {index: [], n: [], reason: [why], select_all: []};
}

if (!d.index.length) { close('', true); return; }
close('', true);  // (another label's)
const i = d.index[0];
const pv = fig.document && fig.document.views_manager && fig.document.views_manager.find_one(fig);
if (!pv || i >= src.data.text.length) return;
const text = String(src.data.text[i]);
const size = parseFloat(src.data.size[i]) || 16;
const color = String(src.data.color[i]);
const font = `bold ${size}px helvetica, arial, sans-serif`;
const ctx = document.createElement('canvas').getContext('2d');
ctx.font = font;
const minWidth = ctx.measureText(text).width;  // covers the label it's over, as typed text shrinks
const h = Math.round(size * 1.3);
const el = document.createElement('input');
el.type = 'text';
el.value = text;
el.spellcheck = false;
Object.assign(el.style, {
    position: 'fixed', zIndex: '10000', font, color, caretColor: color, background: bg,
    border: 'none', outline: `1px dashed ${color}`, padding: '0 2px', margin: '0',
    height: h + 'px', lineHeight: h + 'px', boxSizing: 'content-box',
});
const fit = () => { el.style.width = Math.ceil(Math.max(minWidth, ctx.measureText(el.value).width) + 4) + 'px'; };
const place = () => {
    if (S.el !== el) return;
    const r = pv.canvas_view.el.getBoundingClientRect();
    const sx = pv.frame.x_scale.compute(src.data.x[i]), sy = pv.frame.y_scale.compute(src.data.y[i]);
    el.style.left = (r.left + sx - 2) + 'px';
    el.style.top = (r.top + sy - h / 2) + 'px';
    S.raf = requestAnimationFrame(place);  // follows the label as the view is panned or zoomed
};
const stop = (e) => e.stopPropagation();  // (Bokeh's keys and drags stay out of it)
el.addEventListener('keydown', (e) => {
    e.stopPropagation();
    if (e.key === 'Enter') { e.preventDefault(); close('enter', true); }
    else if (e.key === 'Escape') { e.preventDefault(); close('escape', false); }
});
for (const t of ['keyup', 'keypress', 'pointerdown', 'mousedown', 'wheel']) el.addEventListener(t, stop);
el.addEventListener('input', fit);
el.addEventListener('blur', () => { if (S.el === el) close('blur', true); });
S.el = el; S.i = i; S.orig = text;
fit();
document.body.appendChild(el);
place();
el.focus();
if (d.select_all && d.select_all[0]) el.select(); else el.setSelectionRange(text.length, text.length);
"""

#: Brush and move are drawn in the browser while dragging (no round trip per mouse move);
#: what was done is sent once the mouse is let go.
_DRAG_START_JS = """
const kind = state.data.kind[0];
if (!kind) return;
// The view stays where it is: the plot's ranges would otherwise fit themselves to the moved
// (or erased) cells, as they do until the view is first panned or zoomed.
fig.x_range.have_updated_interactively = true;
fig.y_range.have_updated_interactively = true;
path.data = {x: [cb_obj.x], y: [cb_obj.y]};
window._svDrag = {kind, x0: cb_obj.x, y0: cb_obj.y, x: cb_obj.x, y: cb_obj.y};
if (kind === 'move') {
    window._svDrag.xs = Float64Array.from(src.data.x);
    window._svDrag.ys = Float64Array.from(src.data.y);
}
"""
_DRAG_MOVE_JS = """
const d = window._svDrag;
if (!d || !d.kind) return;
if (d.kind === 'brush') {
    path.data = {x: [...path.data.x, cb_obj.x], y: [...path.data.y, cb_obj.y]};
} else if (d.kind === 'move') {
    const dx = cb_obj.x - d.x0, dy = cb_obj.y - d.y0;
    const n = d.xs.length, x = new Float64Array(n), y = new Float64Array(n);
    for (let i = 0; i < n; i++) { x[i] = d.xs[i] + dx; y[i] = d.ys[i] + dy; }
    src.data.x = x; src.data.y = y;
    src.change.emit();
}
d.x = cb_obj.x; d.y = cb_obj.y;
"""
_DRAG_END_JS = """
const d = window._svDrag;
window._svDrag = null;
if (!d || !d.kind) return;
if (d.kind === 'brush') {
    const px = Math.abs(fig.x_range.end - fig.x_range.start) / fig.inner_width;
    done.data = {kind: ['brush'], x: path.data.x, y: path.data.y, r: [state.data.size[0] / 2 * px]};
    path.data = {x: [], y: []};
} else if (d.kind === 'move') {
    done.data = {kind: ['move'], x: [d.x - d.x0], y: [d.y - d.y0], r: [0]};
}
"""


def load_annotations(dataset) -> dict:
    cache = dataset.color_cache
    saved = cache.get_annotations() if cache is not None else {}
    if saved.get("sample_column", dataset.sample_col) != dataset.sample_col:
        return {}
    return saved


def save_annotation(dataset, kind: str, value):
    cache = dataset.color_cache
    if cache is None:
        return
    saved = dict(cache.get_annotations())
    saved["sample_column"] = dataset.sample_col
    saved[kind] = value
    cache.set_annotations(saved)


def save_hidden(dataset):
    """Erased cells are saved by name, so they stay erased next time the file is opened."""
    hidden = dataset.hidden
    names = [] if hidden is None else [str(n) for n in dataset.adata.obs_names[hidden]]
    save_annotation(dataset, "erased", names)


def restore_hidden(dataset):
    names = load_annotations(dataset).get("erased") or []
    if not names:
        return
    mask = dataset.adata.obs_names.isin(names)
    if mask.any():
        dataset.set_hidden(np.asarray(mask))
