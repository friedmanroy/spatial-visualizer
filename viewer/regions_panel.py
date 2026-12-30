"""The Spatial tab's "Regions & differential expression" panel: draw regions on the
plot with the lasso, list / rename / recolor / delete them, gray out everything else,
save them as an obs field, and compare them with differential expression (results in
the DE pop-up, de_dialog.DEDialog).
"""
from __future__ import annotations

import asyncio
import html

import numpy as np
import panel as pn
from bokeh.events import SelectionGeometry
from bokeh.models import ColumnDataSource, CustomJS, LassoSelectTool, PanTool, PolyEditTool

from .layer_list import LayerList
from .tooltips import with_tooltip
from .collapsible import Collapsible
from . import de
from . import regions as regions_mod
from .color_controls import HINT_STYLE, _SWATCH_CSS, _SWATCH_SIZE
from .colors import GRAY_RGBA
from .state import top_k_per_row
from .version import print_exception


def set_outline_data(*updates: tuple[ColumnDataSource, dict]) -> None:
    """Sets each (source, data) in a browser message of its own, after the one the current
    callback sends. Outlines and labels are drawn from a varying number of items: when that
    number shrinks in the same message as a change to the sidebar's layout, the browser
    redraws the plot before it has re-read the data and throws, dropping the rest of that
    message (e.g. "Clear all" left the buttons enabled and the old names in the dropdowns)."""
    def apply():
        for source, data in updates:
            source.data = data

    doc = pn.state.curdoc
    if doc is None or doc.session_context is None:
        apply()
    else:
        doc.add_next_tick_callback(apply)

#: Bokeh's PolyEditTool keeps redrawing the corners of the outline it last showed whenever
#: the outlines change - also after its editing is turned off, and failing once that
#: outline is gone (a region deleted). Patched once, when editing is first turned on.
#: Bokeh also shows the first outline under the pointer; this shows the smallest.
_SAFE_POLY_EDIT_JS = """
const proto = tool.default_view.prototype;
if (proto._svSafe) return;
proto._svSafe = true;
const update = proto._update_vertices;
proto._update_vertices = function (renderer) {
    const xs = renderer.data_source.data.xs;
    if (!this.model.active || this._cur_index == null || xs == null || this._cur_index >= xs.length) {
        this._cur_index = null;
        this._selected_renderer = null;
        this._drawing = false;
        this._set_vertices([], []);
        return;
    }
    return update.call(this, renderer);
};
// Where outlines overlap, the press picks the smallest one under it (the inner region),
// not the first drawn.
const show = proto._show_vertices;
proto._show_vertices = function (ev) {
    show.call(this, ev);
    const renderer = this.model.renderers[0];
    const picked = renderer.data_source.selected.indices;
    if (picked.length < 2) return;
    const {xs, ys} = renderer.data_source.data;
    const area = (i) => {
        let a = 0;
        for (let k = 0, n = xs[i].length; k < n; k++) {
            const j = (k + 1) % n;
            a += xs[i][k] * ys[i][j] - xs[i][j] * ys[i][k];
        }
        return Math.abs(a);
    };
    const best = picked.reduce((b, i) => area(i) < area(b) ? i : b);
    renderer.data_source.selected.indices = [best];
    this._cur_index = best;
    this._update_vertices(renderer);
};
"""
_NEW_REGION = "A new region"
#: a click of "Clear all" must be followed by another within this long (ms) to clear
_CONFIRM_MS = 4000
#: how many of a region's most expressed genes its "Top 3" button colors by (one per channel)
_TOP_GENES = 3
#: a region's most expressed genes are averaged over at most this many random cells
_TOP_GENES_MAX_CELLS = 50_000


class RegionsPanel:
    """`get_sample`: () -> the sample shown; `on_change`: () -> None, recolors the plot
    after regions change; `add_field`: (column) -> None, offers a new obs column for
    coloring and colors by it; `color_by_genes`: (genes) -> None; `get_hex_width`:
    () -> the width (in cell spacings) of the hexagons the plot bins cells into, or None
    if it doesn't - call update_hex_width() when that changes."""

    def __init__(self, state, fig, get_sample, on_change, add_field, color_by_genes, get_hex_width):
        self.state = state
        self.dataset = state.spatial
        self.get_sample = get_sample
        self.get_hex_width = get_hex_width
        self.on_change = on_change
        self.add_field = add_field
        self.regions = regions_mod.Regions(self.dataset)
        # Chosen once, before any save: the column the regions are saved to never
        # overwrites one that came with the file.
        self.field_name = regions_mod.field_name(self.dataset.adata)
        self.regions.listeners.append(self._on_regions_change)
        self.color_by_genes = color_by_genes
        state.de_dialog.on_color_genes = color_by_genes

        # -- drawing on the plot ---------------------------------------------------
        # The lasso selects nothing itself (no renderers): its polygon is sent here and
        # tested against every cell of the sample, whatever the plot is drawing.
        self.lasso = LassoSelectTool(renderers=[], description="Lasso: draw a region")
        fig.add_tools(self.lasso)
        self._pan = fig.select_one(PanTool)
        self._fig = fig
        # Drawing is done with the tool column's tools (canvas_tools), which add the outlines.
        self.editing = False  # the Edit outlines tool is active
        self._outline_source = ColumnDataSource({"xs": [], "ys": [], "color": [], "row": []})
        self._label_source = ColumnDataSource({"x": [], "y": [], "name": [], "color": []})
        # A white halo under each colored outline, so it shows on cells of its own color too.
        self._halos = fig.patches("xs", "ys", source=self._outline_source, fill_alpha=0,
                                  line_color="white", line_width=5)
        self._outlines = fig.patches("xs", "ys", source=self._outline_source, fill_color="color",
                                     fill_alpha=0.08, line_color="color", line_width=2.5)
        # Regions with parts cut out: the edges of what's left (holes too), as lines; not editable.
        self._cut_source = ColumnDataSource({"xs": [], "ys": [], "color": []})
        self._cut_halos = fig.multi_line("xs", "ys", source=self._cut_source, line_color="white", line_width=5)
        self._cut_lines = fig.multi_line("xs", "ys", source=self._cut_source, line_color="color", line_width=2.5)
        self._labels = fig.text("x", "y", text="name", source=self._label_source, text_color="color",
                                text_font_size="13px", text_font_style="bold", text_align="center",
                                text_baseline="middle", text_outline_color="white")
        # Editing the outlines: their corners, as handles to drag (see _on_edit_toggle).
        self._vertex_source = ColumnDataSource({"x": [], "y": []})
        vertices = fig.scatter("x", "y", source=self._vertex_source, size=10, fill_color="white",
                               line_color="#222", line_width=1.5)
        self.poly_edit = PolyEditTool(renderers=[self._outlines], vertex_renderer=vertices,
                                      description="Edit region outlines")
        fig.add_tools(self.poly_edit)
        fig.toolbar.js_on_change("active_multi", CustomJS(args={"tool": self.poly_edit}, code=_SAFE_POLY_EDIT_JS))
        # Which region and which of its outlines each row of _outline_source is.
        self._rows: list[tuple[str, int]] = []
        self._edit_timer = None
        self._outline_source.on_change("data", self._on_outline_edit)

        # -- the sidebar card ------------------------------------------------------
        self.draw_toggle = pn.widgets.Toggle(
            name="✎ Draw regions (lasso)", button_type="primary", button_style="outline",
            sizing_mode="stretch_width", margin=(8, 5, 2, 5),
        )
        draw_row, _ = with_tooltip(
            self.draw_toggle, "Regions are saved with this file and come back next time it's opened.",
            sizing_mode="stretch_width")
        self.draw_toggle.param.watch(self._on_draw_toggle, "value")
        self.edit_toggle = pn.widgets.Toggle(
            name="✥ Edit outlines", button_type="primary", button_style="outline",
            sizing_mode="stretch_width", margin=(2, 5, 2, 5), disabled=True,
        )
        edit_row, _ = with_tooltip(
            self.edit_toggle,
            "Press and hold on a region to show its corners, then drag them. Click a corner and "
            "press Backspace to delete it. Press and hold on a corner to add corners after it: "
            "click to place each, Esc to stop. Clicking a region (without its corners shown) and "
            "pressing Backspace deletes that outline. The region's cells are found again after "
            "each change.",
            sizing_mode="stretch_width")
        self.edit_toggle.param.watch(self._on_edit_toggle, "value")
        self.lasso_target = pn.widgets.Select(
            name="Each lasso draws", options=[_NEW_REGION], value=_NEW_REGION, sizing_mode="stretch_width",
            description="Pick a region to grow it with the next lassos, e.g. to cover a ring or "
                        "separate patches of the same tissue type.",
        )
        self.list_box = pn.Column(sizing_mode="stretch_width", margin=(4, 0))
        self.layers = LayerList(
            on_action=self._on_layer, actions=["Color by its top genes", "?Merge", "Delete", "Delete its cells"],
            multi_actions=["Delete", "Delete its cells"], margin=(4, 4),
            empty_text="No regions yet: draw one with the Lasso, Polygon or Wand tool (left).")
        self.only_regions = pn.widgets.Checkbox(name="Gray out cells outside the regions", value=False,
                                                margin=(6, 5, 2, 5))
        self.show_outlines = pn.widgets.Checkbox(name="Show region outlines", value=True, margin=(2, 5))
        self.only_regions.param.watch(lambda e: self.on_change(), "value")
        self.show_outlines.param.watch(self._on_show_outlines, "value")
        self.save_btn = pn.widgets.Button(
            name=f"Save as field '{self.field_name}'", sizing_mode="stretch_width", margin=(5, 5),
            description="Adds the regions as a field to color by",
        )
        self.clear_btn = pn.widgets.Button(name="Clear all", button_type="light", width=110, margin=(5, 5))
        self.save_btn.on_click(self._on_save)
        self.clear_btn.on_click(self._on_clear)
        self._clear_armed = None  # timeout callback while waiting for a confirming click
        self.status = pn.pane.HTML("", sizing_mode="stretch_width", margin=(0, 5), styles=HINT_STYLE)

        # differential expression
        self.comparison = pn.widgets.Select(name="Compare", options=list(de.COMPARISONS), value=de.VS_REST,
                                            sizing_mode="stretch_width")
        self.region_a = pn.widgets.Select(name="Region A", options=[], sizing_mode="stretch_width")
        self.region_b = pn.widgets.Select(name="Region B", options=[], sizing_mode="stretch_width")
        self.method = pn.widgets.Select(name="Test", options=list(de.METHODS), sizing_mode="stretch_width")
        # Only offered while the plot bins cells into hexagons: those are the bins pooled.
        self.de_unit = pn.widgets.Select(name="Compare as", options=list(de.UNITS), value=de.HEXAGONS,
                                         sizing_mode="stretch_width")
        self.comparison.param.watch(self._update_de_widgets, "value")
        self.de_btn = pn.widgets.Button(name="Run differential expression", button_type="primary",
                                        sizing_mode="stretch_width", margin=(8, 5, 4, 5))
        self.de_btn.on_click(self._on_run_de)
        self.last_btn = pn.widgets.Button(name="Show last results", button_type="light",
                                          sizing_mode="stretch_width", margin=(0, 5, 4, 5), visible=False)
        self.last_btn.on_click(lambda e: state.de_dialog.open())
        self.de_status = pn.pane.HTML("", sizing_mode="stretch_width", margin=(0, 5), styles=HINT_STYLE)
        de_heading = pn.Row(
            pn.pane.HTML("<b>Between regions</b>", margin=(10, 5, 0, 5), styles={"font-size": "13px"}),
            pn.widgets.TooltipIcon(value=(
                f"Ranks the genes that differ between the compared regions - cell by cell, or, while the "
                f"plot bins cells into hexagons, hexagon by hexagon (scanpy's rank_genes_groups on the "
                f"normalized data, log1p'd first if it isn't already; background genes left out; at most "
                f"{de.DEFAULT_MAX_CELLS:,} randomly chosen cells or hexagons per side)."), margin=(12, 0, 0, -8)),
            margin=0,
        )
        self.empty_hint = pn.pane.HTML(
            "No regions yet: turn on <b>Draw regions</b> and drag around an area of the tissue.",
            styles=HINT_STYLE, sizing_mode="stretch_width", margin=(4, 5),
        )
        # Set to region A vs region B once, when the second region appears (a later choice stays).
        self._compared_first_two = False
        self.card = Collapsible(
            self.layers,
            self.only_regions, self.show_outlines,
            pn.Row(self.save_btn, self.clear_btn, sizing_mode="stretch_width", margin=0),
            self.status,
            title="Regions", collapsed=not self.regions.items,
        )
        # Comparing regions: shown by the Analysis menu's Differential expression dialog.
        self.de_layout = pn.Column(
            de_heading,
            self.comparison, self.region_a, self.region_b, self.method, self.de_unit, self.de_btn, self.last_btn,
            self.de_status, sizing_mode="stretch_width", margin=0,
        )
        self.update_hex_width()
        self.refresh()

    # -- used by the Spatial tab -----------------------------------------------------
    def update_hex_width(self):
        """Offers comparing hexagons only while the plot bins cells into them."""
        width = self.get_hex_width()
        self.de_unit.visible = width is not None

    def _de_hex_width(self) -> float | None:
        """The hexagon width DE pools spots into, or None to compare individual spots."""
        width = self.get_hex_width()
        return width if width is not None and self.de_unit.value == de.HEXAGONS else None

    def mask_colors(self, colors: np.ndarray, idx: np.ndarray, binning=None) -> np.ndarray:
        """`colors` (of the sample's cells `idx`, or of its bins) with everything outside
        the regions grayed out, if that's on and the sample has any regions."""
        sample = self.get_sample()
        if not self.only_regions.value or not self.regions.in_sample(sample) or len(colors) == 0:
            return colors
        inside = self.regions.mask(sample)[idx]
        if binning is not None:  # a bin is in if most of its cells are
            inside = binning.mean(inside.astype(float)) >= 0.5
        return np.where(inside, colors, GRAY_RGBA)

    def refresh(self):
        """Redraws the outlines and the list for the sample shown."""
        sample = self.get_sample()
        here = [r for r in self.regions.in_sample(sample) if r.visible]
        xs, ys, colors = [], [], []
        lx, ly, names, label_colors = [], [], [], []
        rows = []
        cut = {"xs": [], "ys": [], "color": []}
        for r in here:
            if r.holes:
                for rxs, rys in regions_mod.shape_rings(r):
                    cut["xs"].append(list(rxs) + [rxs[0]]), cut["ys"].append(list(rys) + [rys[0]])
                    cut["color"].append(r.color)
            else:
                for i, (pxs, pys) in enumerate(r.polygons):
                    xs.append(np.asarray(pxs)), ys.append(np.asarray(pys)), colors.append(r.color)
                    rows.append((r.name, i))
            # Name at the middle of the region's largest polygon.
            pxs, pys = max(r.polygons, key=lambda p: np.ptp(p[0]) * np.ptp(p[1]))
            lx.append(float(np.mean([min(pxs), max(pxs)]))), ly.append(float(np.mean([min(pys), max(pys)])))
            names.append(r.name), label_colors.append(r.color)
        self._rows = rows
        set_outline_data((self._outline_source, {"xs": xs, "ys": ys, "color": colors,
                                                  "row": list(range(len(xs)))}),
                         (self._cut_source, cut),
                         (self._label_source, {"x": lx, "y": ly, "name": names, "color": label_colors}))

        self.layers.items = [
            {"id": r.name, "name": r.name, "color": r.color, "visible": r.visible, "current": r.sample == sample,
             "note": f"{len(r.cells):,} cells" + ("" if r.sample == sample else f" · {r.sample}")}
            for r in self.regions.items]
        self.layers.selected = [n for n in self.layers.selected if self.regions.get(n) is not None]
        has = bool(self.regions.items)
        for w in (self.only_regions, self.show_outlines, self.save_btn, self.clear_btn):
            w.disabled = not has
        names_all = self.regions.names()
        for w, default in ((self.region_a, 0), (self.region_b, 1)):
            current = w.value
            w.options = names_all
            if current not in names_all:
                w.value = names_all[min(default, len(names_all) - 1)] if names_all else None
        if self.region_a.value == self.region_b.value and len(names_all) > 1:
            self.region_b.value = next(n for n in names_all if n != self.region_a.value)
        if len(names_all) > 1 and not self._compared_first_two:
            self._compared_first_two = True
            self.region_a.value, self.region_b.value = names_all[0], names_all[1]
            self.comparison.value = de.A_VS_B
        self._update_de_widgets()

    # -- callbacks -----------------------------------------------------------------
    def _region_row(self, r: regions_mod.Region) -> pn.viewable.Viewable:
        picker = pn.widgets.ColorPicker(value=r.color, name="", width=_SWATCH_SIZE, height=_SWATCH_SIZE,
                                        margin=(14, 6, 0, 8), stylesheets=[_SWATCH_CSS])
        picker.param.watch(lambda e, n=r.name: self.regions.set_color(n, e.new), "value")
        name = pn.widgets.TextInput(value=r.name, width=130, margin=(5, 4))

        def on_rename(event, old=r.name):
            if not self.regions.rename(old, event.new):
                event.obj.value = old

        name.param.watch(on_rename, "value")
        where = "" if len(self.dataset.sample_ids) == 1 else f" · {html.escape(r.sample)}"
        count = pn.pane.HTML(f"{len(r.cells):,} cells{where}", margin=(12, 4, 0, 4),
                             styles={"font-size": "12px", "color": "var(--sv-text-muted)"}, sizing_mode="stretch_width")
        top = pn.widgets.Button(name=f"Top {_TOP_GENES}", width=58, button_type="light", margin=(5, 2),
                                description=f"Color by {r.name}'s {_TOP_GENES} most expressed genes "
                                            "(background genes left out)")
        top.on_click(lambda e, n=r.name: self._color_by_top_genes(n))
        delete = pn.widgets.Button(name="✕", width=32, button_type="light", margin=(5, 5),
                                   description=f"Delete {r.name}")
        delete.on_click(lambda e, n=r.name: self.regions.remove(n))
        return pn.Row(picker, name, count, top, delete, sizing_mode="stretch_width", margin=0)

    def region_top_genes(self, name: str, k: int = _TOP_GENES) -> list[str]:
        """The region's k most expressed genes: highest mean log-normalized expression over
        its cells (at most _TOP_GENES_MAX_CELLS random ones), background genes left out."""
        region = self.regions.get(name)
        ds = self.dataset
        cells = region.cells if region is not None else np.zeros(0, dtype=int)
        if not len(cells):
            return []
        if len(cells) > _TOP_GENES_MAX_CELLS:
            cells = np.sort(np.random.default_rng(0).choice(cells, _TOP_GENES_MAX_CELLS, replace=False))
        X = ds.adata.X[cells]
        if ds.raw_spots:  # .X kept as raw counts: normalize just these cells
            X = ds.log_counts(X).X
        mean = np.asarray(X.mean(axis=0), dtype=float).reshape(1, -1)
        top = top_k_per_row(mean, k, exclude=ds.background_mask())[0]
        return [str(ds.adata.var_names[g]) for g in top if g >= 0]

    def _color_by_top_genes(self, name: str):
        genes = self.region_top_genes(name)
        if not genes:
            self.status.object = f"<b>{html.escape(name)}</b> has no cells (or no expressed genes) to pick from."
            return
        self.color_by_genes(genes)
        region = self.regions.get(name)
        elsewhere = (f" (it's on sample {html.escape(region.sample)})"
                     if region is not None and region.sample != self.get_sample() else "")
        self.status.object = (f"Colored by <b>{html.escape(name)}</b>'s most expressed genes: "
                              + ", ".join(f"<b>{html.escape(g)}</b>" for g in genes) + elsewhere + ".")

    def _on_regions_change(self):
        with pn.io.hold():
            self.refresh()
            self.on_change()

    def _on_layer(self, action: str, ids: list, value):
        regions = self.regions
        if action == "rename" and ids:
            if not regions.rename(ids[0], value):
                self.status.object = f"<b>{html.escape(str(value))}</b> is taken (or empty): name not changed."
                self.refresh()
        elif action == "color" and ids:
            regions.set_color(ids[0], value)
        elif action == "visible" and ids:
            regions.set_visible(ids[0], bool(value))
        elif action == "reorder":
            regions.reorder(ids)
        elif action == "Delete":
            gone = set(ids)
            regions.items = [r for r in regions.items if r.name not in gone]
            regions._changed("delete regions")
            self.status.object = f"Deleted {len(gone)} region{'s' if len(gone) != 1 else ''}."
        elif action == "Delete its cells":
            delete = getattr(self, "delete_cells", None)  # set by the view's canvas_tools
            if delete is not None and ids:
                self.status.object = delete(ids)
        elif action == "Merge":
            try:
                merged = regions.merge(ids)
            except ValueError as exc:
                self.status.object = html.escape(str(exc))
                return
            if merged is not None:
                self.status.object = f"Merged into <b>{html.escape(merged.name)}</b>: {len(merged.cells):,} cells."
        elif action == "Color by its top genes" and ids:
            self._color_by_top_genes(ids[0])

    def clear_vertices(self):
        self._vertex_source.data = {"x": [], "y": []}

    def _on_draw_toggle(self, event):
        if event.new and self.edit_toggle.value:
            self.edit_toggle.value = False
        self._fig.toolbar.active_drag = self.lasso if event.new else self._pan
        if event.new:
            self.card.collapsed = False

    def _on_edit_toggle(self, event):
        toolbar = self._fig.toolbar
        if event.new:
            if self.draw_toggle.value:
                self.draw_toggle.value = False
            self.show_outlines.value = True
            toolbar.active_drag = None
            toolbar.active_tap = None
            toolbar.active_multi = self.poly_edit
            self.status.object = "Press and hold on a region to show its corners."
        else:
            toolbar.active_multi = None
            toolbar.active_drag = self._pan
            self._vertex_source.data = {"x": [], "y": []}

    def _on_outline_edit(self, attr, old, new):
        """The browser changed the outlines (PolyEditTool): applied once the edits pause."""
        if not self.editing:
            return
        doc = pn.state.curdoc
        if doc is None:
            return self._apply_outline_edits()
        if self._edit_timer is not None:
            try:
                doc.remove_timeout_callback(self._edit_timer)
            except ValueError:
                pass
        self._edit_timer = doc.add_timeout_callback(self._apply_outline_edits, 300)

    def _apply_outline_edits(self):
        self._edit_timer = None
        data = self._outline_source.data
        rows = [int(r) for r in data.get("row", [])]
        if any(r >= len(self._rows) for r in rows):
            return  # not an edit of the outlines drawn now
        # Each region's outlines as the browser has them now (a deleted one is missing).
        now: dict[str, dict[int, tuple]] = {}
        for row, xs, ys in zip(rows, data.get("xs", []), data.get("ys", [])):
            name, i = self._rows[row]
            now.setdefault(name, {})[i] = (np.asarray(xs, dtype=float), np.asarray(ys, dtype=float))
        edited: dict[str, list] = {}
        for name in dict.fromkeys(n for n, _ in self._rows):
            region = self.regions.get(name)
            if region is None:
                continue
            outlines = now.get(name, {})
            same = len(outlines) == len(region.polygons) and all(
                len(xs) == len(region.polygons[i][0]) and np.allclose(xs, region.polygons[i][0])
                and np.allclose(ys, region.polygons[i][1]) for i, (xs, ys) in outlines.items())
            if not same:
                edited[name] = [(list(xs), list(ys)) for _, (xs, ys) in sorted(outlines.items())]
        for name, polys in edited.items():
            self.regions.set_polygons(name, polys)
            region = self.regions.get(name)
            self.status.object = (
                f"Edited <b>{html.escape(name)}</b>: {len(region.cells):,} cells. Run differential expression "
                f"or save as a field again to use the new outline." if region is not None
                else f"Removed <b>{html.escape(name)}</b>: no outline with 3 or more corners was left.")

    def _on_lasso(self, event):
        geometry = event.geometry or {}
        if not event.final or geometry.get("type") != "poly":
            return
        xs, ys = list(geometry.get("x", [])), list(geometry.get("y", []))
        if len(xs) < 3:
            return
        target = self.lasso_target.value
        to = target.removeprefix("Add to ") if target != _NEW_REGION else None
        region = self.regions.add_polygon(self.get_sample(), xs, ys, to=to)
        # One lasso, one region: back to panning (also when the lasso came from the toolbar).
        self.draw_toggle.value = False
        self._fig.toolbar.active_drag = self._pan
        self.card.collapsed = False
        self.status.object = (f"{'Grew' if to else 'Drew'} <b>{html.escape(region.name)}</b>: "
                              f"{len(region.cells):,} cells." if len(region.cells)
                              else f"<b>{html.escape(region.name)}</b> has no cells yet - draw around some cells.")

    def _on_show_outlines(self, event):
        for renderer in (self._outlines, self._halos, self._labels, self._cut_halos, self._cut_lines):
            renderer.visible = event.new

    def _on_save(self, event):
        col = self.field_name
        adata = self.dataset.adata
        adata.obs[col] = self.regions.as_field()
        adata.uns[f"{col}_colors"] = [r.color for r in self.regions.items]
        self.add_field(col)
        self.status.object = (f"Saved as the field <b>{col}</b> (where regions overlap, a cell gets the "
                              f"later one). Save again after changing the regions.")

    def _on_clear(self, event):
        doc = pn.state.curdoc
        if self._clear_armed is None:
            self.clear_btn.name = "Click to confirm"
            self.clear_btn.button_type = "danger"
            self._clear_armed = doc.add_timeout_callback(self._disarm_clear, _CONFIRM_MS)
            return
        doc.remove_timeout_callback(self._clear_armed)
        self._disarm_clear()
        self.regions.clear()
        self.status.object = "Cleared all regions."

    def _disarm_clear(self):
        self._clear_armed = None
        self.clear_btn.name = "Clear all"
        self.clear_btn.button_type = "light"

    def _update_de_widgets(self, *events):
        mode = self.comparison.value
        self.region_a.visible = self.region_b.visible = mode == de.A_VS_B
        n = len(self.regions.items)
        needed = {de.VS_REST: 1, de.VS_OTHERS: 2, de.A_VS_B: 2}[mode]
        self.de_btn.disabled = n < needed
        self.de_status.object = ("" if n >= needed else
                                 f"Draw {'a region' if needed == 1 else 'at least two regions'} first.")

    async def _on_run_de(self, event):
        mode = self.comparison.value
        try:
            comparisons = de.comparisons(self.regions, mode, self.region_a.value, self.region_b.value)
        except ValueError as exc:
            self.de_status.object = html.escape(str(exc))
            return
        method = de.METHODS[self.method.value]
        hex_width = self._de_hex_width()
        results, errors = [], []
        n = len(comparisons)
        busy = self.state.busy
        try:
            async with busy.show("Comparing regions (differential expression)...",
                                 f"{n} comparison{'s' if n != 1 else ''}, {self.method.value}"
                                 + ("" if hex_width is None else f", hexagons {hex_width:g} wide")):
                for group, g_cells, ref, r_cells in comparisons:
                    busy.step(f"{group} vs {ref}")
                    try:
                        results.append(await asyncio.to_thread(de.run, self.dataset, group, g_cells, ref, r_cells,
                                                               method, hex_width=hex_width))
                    except ValueError as exc:
                        errors.append(str(exc))
                await busy.step_now("Showing the results")
                if results:
                    self.state.de_dialog.on_color_genes = self.color_by_genes  # (the Single cell tab sets its own)
                    self.state.de_dialog.show(results, errors)
        except Exception as exc:
            print_exception()
            self.de_status.object = f"<b>Differential expression failed:</b> {html.escape(str(exc))}"
            return
        self.last_btn.visible = bool(results)
        self.de_status.object = "<br>".join(html.escape(e) for e in errors)
