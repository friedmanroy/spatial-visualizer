"""The 'Single cell' tab: the cells on a low-dimensional embedding (UMAP, PCA, t-SNE or any
other obsm entry), in 2-D or 3-D, colored like the Spatial tab, with lasso selections
compared by differential expression.

The main view for single-cell data (no spatial coordinates); for spatial data, an extra
tab showing the same cells on their embeddings.

3-D: the browser turns the points itself while dragging (each point's position in a unit
cube is sent once; _PROJECT_JS projects them), and only sends the final angles back, which
Python projects the same way (embeddings.rotation) to find the cells inside a lasso.
"""
from __future__ import annotations

import asyncio
import html
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import panel as pn
from bokeh.events import Pan, PanEnd, PanStart, SelectionGeometry
from bokeh.models import ColumnDataSource, CustomJS, LassoSelectTool, PanTool, WheelZoomTool
from bokeh.plotting import figure

from . import clustering, de, embeddings, hover
from . import regions as regions_mod
from .celltype_controls import results_html
from .collapsible import Collapsible
from .color_controls import HINT_STYLE, _SWATCH_CSS, _SWATCH_SIZE, ColorControls, keep_filled
from .colors import GRAY_RGBA, default_categorical_palette
from .group_de import GroupDEPanel
from .h5ad_export import h5ad_save_controls
from .version import print_exception

_ROTATE, _PAN, _LASSO = "Rotate", "Pan", "Lasso"
_NEW = "A new selection"
#: obs column "Save as field" writes the selections to (or _2, _3... if the file has one)
_FIELD_BASE = "selections"
#: what each DE comparison choice means, in de's terms (selections stand in for regions)
_COMPARISONS = {
    "Each selection vs all other cells": de.VS_REST,
    "Each selection vs all other selections": de.VS_OTHERS,
    "Selection A vs selection B": de.A_VS_B,
}
#: the 3-D view's starting angles (radians): turned a little, so it reads as 3-D at once
_START_YAW, _START_PITCH = 0.6, 0.35
#: radians the 3-D view turns per screen pixel dragged
_TURN_PER_PX = 0.01
_MIN_COLORING_HEIGHT = 340


@dataclass
class Selection:
    name: str
    color: str
    cells: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    # (view, xs, ys) of each lasso drawn in 2-D, `view` being (embedding, x component, y component)
    outlines: list = field(default_factory=list)


class Selections:
    """Cells lassoed on the embedding. Looks like regions.Regions where de.comparisons and
    h5ad_export use it (items, get, as_field)."""

    def __init__(self, dataset):
        self.dataset = dataset
        self.items: list[Selection] = []
        self._next = 1

    def get(self, name: str) -> Selection | None:
        return next((s for s in self.items if s.name == name), None)

    def names(self) -> list[str]:
        return [s.name for s in self.items]

    def mask(self) -> np.ndarray:
        out = np.zeros(self.dataset.adata.n_obs, dtype=bool)
        for s in self.items:
            out[s.cells] = True
        return out

    def as_field(self) -> pd.Categorical:
        labels = np.full(self.dataset.adata.n_obs, None, dtype=object)
        for s in self.items:
            labels[s.cells] = s.name
        return pd.Categorical(labels, categories=self.names())

    def add(self, cells: np.ndarray, outline, to: str | None) -> Selection:
        sel = self.get(to) if to else None
        if sel is None:
            while self.get(f"Selection {self._next}") is not None:
                self._next += 1
            used = {s.color for s in self.items}
            palette = default_categorical_palette(20)
            color = next((c for c in palette[::2] + palette[1::2] if c not in used), palette[0])
            sel = Selection(f"Selection {self._next}", color)
            self._next += 1
            self.items.append(sel)
        sel.cells = np.union1d(sel.cells, cells)
        if outline is not None:
            sel.outlines.append(outline)
        return sel

    def remove(self, name: str):
        self.items = [s for s in self.items if s.name != name]

    def rename(self, old: str, new: str) -> bool:
        new = new.strip()
        sel = self.get(old)
        if sel is None or not new or (new != old and self.get(new) is not None):
            return False
        sel.name = new
        return True


def _field_name(adata) -> str:
    name, i = _FIELD_BASE, 1
    while name in adata.obs.columns:
        i += 1
        name = f"{_FIELD_BASE}_{i}"
    return name


def _default_point_size(n: int) -> float:
    return 6.0 if n < 5_000 else 4.0 if n < 50_000 else 2.5 if n < 300_000 else 1.5


def build_embedding_page(state) -> pn.viewable.Viewable:
    ds = state.spatial
    adata = ds.adata
    n = adata.n_obs
    busy = state.busy
    own_clustering = not ds.is_spatial  # with no Spatial tab, clustering and cell typing live here

    # -- widgets -------------------------------------------------------------------------
    embed_select = pn.widgets.Select(name="Embedding (adata.obsm)", options={}, sizing_mode="stretch_width")
    dims = pn.widgets.RadioButtonGroup(options=["2D", "3D"], value="2D", button_type="primary",
                                       button_style="outline", sizing_mode="stretch_width")
    comp_x = pn.widgets.Select(name="X", options=[], width=80)
    comp_y = pn.widgets.Select(name="Y", options=[], width=80)
    comp_z = pn.widgets.Select(name="Z", options=[], width=80, visible=False)
    drag_mode = pn.widgets.RadioButtonGroup(options=[_PAN, _LASSO], value=_PAN, button_type="primary",
                                            button_style="outline", sizing_mode="stretch_width")
    drag_hint = pn.pane.HTML("", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 5, 4, 5))
    reset_btn = pn.widgets.Button(name="Reset the view", button_type="light", sizing_mode="stretch_width")
    point_size = pn.widgets.FloatSlider(name="Point size (px)", start=0.5, end=15, step=0.5,
                                        value=_default_point_size(n), sizing_mode="stretch_width")
    opacity = pn.widgets.FloatSlider(name="Opacity", start=0.05, end=1.0, step=0.05, value=0.8,
                                     sizing_mode="stretch_width")
    pca_btn = pn.widgets.Button(name="PCA", sizing_mode="stretch_width", margin=(5, 2))
    umap_btn = pn.widgets.Button(name="UMAP", sizing_mode="stretch_width", margin=(5, 2))
    umap3_btn = pn.widgets.Button(name="UMAP 3D", sizing_mode="stretch_width", margin=(5, 2))
    tsne_btn = pn.widgets.Button(name="t-SNE", sizing_mode="stretch_width", margin=(5, 2))
    compute_hint = pn.pane.HTML(
        "Computed on the normalized expression (highly variable genes, background genes left out); "
        f"UMAP and t-SNE from the first {embeddings.N_PCS_USED} principal components (the file's own "
        "<code>X_pca</code> if it has one). t-SNE is slow on more than ~100,000 cells.",
        styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 5, 4, 5))
    compute_status = pn.pane.HTML("", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 5))
    header = pn.pane.HTML("", sizing_mode="stretch_width", margin=(6, 10, 0, 10),
                          styles={"font-size": "14px", "line-height": "1.5"})

    # -- the plot ------------------------------------------------------------------------
    fig = figure(tools="pan,wheel_zoom,box_zoom,reset,save", match_aspect=True, output_backend="webgl",
                 sizing_mode="stretch_both", toolbar_location="above")
    fig.toolbar.active_scroll = fig.select_one(WheelZoomTool)
    fig.grid.visible = False
    pan_tool = fig.select_one(PanTool)
    zeros = np.zeros(n, dtype=np.float32)
    source = ColumnDataSource(data={"x": zeros, "y": zeros, "e0": zeros, "e1": zeros, "e2": zeros,
                                    "fill_color": np.full(n, GRAY_RGBA, dtype=np.uint32), **hover.empty_columns(n)})
    points = fig.scatter("x", "y", source=source, size=point_size.value, fill_color="fill_color",
                         line_color=None, fill_alpha=opacity.value)
    # The view frames these two corners (the embedding's extent, or the 3-D unit cube), so
    # turning the points in 3-D never moves it.
    bounds = ColumnDataSource(data={"x": [0.0, 1.0], "y": [0.0, 1.0]})
    bounds_renderer = fig.scatter("x", "y", source=bounds, visible=False)
    fig.x_range.renderers = [bounds_renderer]
    fig.y_range.renderers = [bounds_renderer]
    outline_source = ColumnDataSource(data={"xs": [], "ys": [], "color": []})
    fig.patches("xs", "ys", source=outline_source, fill_alpha=0, line_color="white", line_width=5)
    fig.patches("xs", "ys", source=outline_source, fill_color="color", fill_alpha=0.06, line_color="color",
                line_width=2.5)
    formatter = hover.add_hover(fig, [points], source)
    lasso = LassoSelectTool(renderers=[], description="Lasso: select cells")
    fig.add_tools(lasso)

    params = ColumnDataSource(data={"yaw": [_START_YAW], "pitch": [_START_PITCH], "mode": ["pan"], "is3d": [0]})
    js_args = {"params": params, "src": source}
    params.js_on_change("data", CustomJS(args=js_args, code=_PROJECT_JS + "const p = params.data; "
                                                                          "project(p.yaw[0], p.pitch[0]);"))
    for event, phase in ((PanStart, "start"), (Pan, "move"), (PanEnd, "end")):
        fig.js_on_event(event, CustomJS(args=js_args, code=_PROJECT_JS + f'const PHASE = "{phase}";' + _DRAG_JS))

    view = {"key": None, "points3": None}  # the embedding shown; its 3-D points in the unit cube

    def keys_options() -> dict[str, str]:
        out = {}
        for key in embeddings.embedding_keys(adata):
            out[f"{key} ({np.asarray(adata.obsm[key]).shape[1]} dims)"] = key
        return out

    def comps(key: str) -> int:
        return int(np.asarray(adata.obsm[key]).shape[1])

    def is3d() -> bool:
        return dims.value == "3D"

    def projected() -> np.ndarray:
        """(n, 2): each cell where it's drawn now."""
        if view["key"] is None:
            return np.zeros((n, 2))
        if is3d():
            p = params.data
            return view["points3"] @ embeddings.rotation(p["yaw"][0], p["pitch"][0]).T
        E = np.asarray(adata.obsm[view["key"]])
        return E[:, [int(comp_x.value) - 1, int(comp_y.value) - 1]].astype(np.float64)

    def view_id():
        """What a 2-D lasso outline is drawn on (3-D views have no lasting outlines)."""
        return None if is3d() else (view["key"], comp_x.value, comp_y.value)

    def draw_positions():
        key = view["key"]
        if key is None:
            return
        E = np.asarray(adata.obsm[key])
        if is3d():
            cols = [int(c.value) - 1 for c in (comp_x, comp_y, comp_z)]
            pts = embeddings.unit_cube(E[:, cols])
            view["points3"] = pts
            xy = projected()
            e = (pts[:, 0], pts[:, 1], pts[:, 2])
            lo, hi = np.array([-1.05, -1.05]), np.array([1.05, 1.05])
        else:
            view["points3"] = None
            xy = projected()
            e = (zeros, zeros, zeros)
            finite = np.isfinite(xy).all(axis=1)
            if finite.any():
                lo, hi = xy[finite].min(axis=0), xy[finite].max(axis=0)
                pad = (hi - lo) * 0.03 + 1e-9
                lo, hi = lo - pad, hi + pad
            else:
                lo, hi = np.zeros(2), np.ones(2)
        colors, hover_cols, meta, _ = controls.render()
        source.data = {"x": xy[:, 0].astype(np.float32), "y": xy[:, 1].astype(np.float32),
                       "e0": e[0], "e1": e[1], "e2": e[2], "fill_color": selections_panel.mask_colors(colors),
                       **hover.empty_columns(n), **hover_cols}
        hover.set_meta(formatter, meta)
        bounds.data = {"x": [float(lo[0]), float(hi[0])], "y": [float(lo[1]), float(hi[1])]}
        params.data = {**params.data, "is3d": [int(is3d())]}
        fig.xaxis.visible = fig.yaxis.visible = not is3d()
        fig.xaxis.axis_label = f"{key} {comp_x.value}"
        fig.yaxis.axis_label = f"{key} {comp_y.value}"
        selections_panel.refresh_outlines()
        refresh_header()

    def recolor():
        colors, hover_cols, meta, _ = controls.render()
        source.data["fill_color"] = selections_panel.mask_colors(colors)
        for col, values in hover_cols.items():
            source.data[col] = values
        hover.set_meta(formatter, meta)
        refresh_header()

    def refresh_header():
        key = view["key"]
        if key is None:
            header.object = ("<i>No embedding to show yet: compute one (PCA, UMAP or t-SNE) in the sidebar.</i>")
            return
        what = f"<b>{html.escape(key)}</b>" + (" in 3-D" if is3d() else "")
        line = f"{what} · {n:,} cells · {controls.coloring_summary_html()}"
        if selections_panel.store.items:
            line += "<br>" + selections_panel.header_html()
        header.object = line

    def get_dataset():
        return ds

    controls = ColorControls(get_dataset, lambda: state.pathways, on_change=recolor)

    def color_by_genes(genes: list[str]):
        with pn.io.hold():
            controls.mode.value = "Gene & Pathway"
            controls.expr_mode.value = "Gene"
            controls.set_genes(genes)

    selections_panel = _SelectionsPanel(state, ds, fig, lasso, pan_tool, projected, view_id, outline_source,
                                        on_change=recolor, add_field=lambda col: add_and_announce_field(col, True),
                                        color_by_genes=color_by_genes)
    group_de = GroupDEPanel(state, get_dataset, color_by_genes)

    # -- choosing what's shown -------------------------------------------------------------
    def set_components(key: str):
        k = comps(key)
        options = [str(i + 1) for i in range(k)]
        with pn.io.hold():
            for w, default in ((comp_x, 0), (comp_y, 1), (comp_z, 2)):
                w.options = options
                w.value = options[min(default, k - 1)]
            dims.disabled = k < 3
            if k < 3 and dims.value == "3D":
                dims.value = "2D"

    def refresh_embedding_options(select: str | None = None):
        options = keys_options()
        current = select or embed_select.value
        with pn.io.hold():
            embed_select.options = options
            values = list(options.values())
            if current in values:
                if embed_select.value != current:
                    embed_select.value = current
                else:
                    show_embedding(current)
            elif values:
                embed_select.value = embeddings.default_key(values)
            else:
                view["key"] = None
                refresh_header()

    def show_embedding(key: str):
        view["key"] = key
        with pn.io.hold():
            syncing["on"] = True
            try:
                set_components(key)
                if key == embeddings.UMAP_3D_KEY and comps(key) >= 3:
                    dims.value = "3D"
            finally:
                syncing["on"] = False
            use_drag_mode()
            draw_positions()

    syncing = {"on": False}

    def on_view_change(*events):
        if syncing["on"] or view["key"] is None:
            return
        with pn.io.hold():
            use_drag_mode()
            draw_positions()

    embed_select.param.watch(lambda e: e.new and show_embedding(e.new), "value")
    for w in (comp_x, comp_y, comp_z):
        w.param.watch(on_view_change, "value")

    def on_dims(event):
        comp_z.visible = event.new == "3D"
        drag_mode.options = [_ROTATE, _PAN, _LASSO] if event.new == "3D" else [_PAN, _LASSO]
        if event.new == "3D":
            drag_mode.value = _ROTATE
        elif drag_mode.value == _ROTATE:
            drag_mode.value = _PAN
        on_view_change()

    dims.param.watch(on_dims, "value")

    def use_drag_mode(*events):
        mode = drag_mode.value
        fig.toolbar.active_drag = {_ROTATE: None, _PAN: pan_tool, _LASSO: lasso}[mode]
        selections_panel.draw_toggle_state(mode == _LASSO)
        drag_hint.object = {
            _ROTATE: "Drag to turn the cells in 3-D; the mouse wheel zooms.",
            _PAN: "Dragging pans the view; the mouse wheel zooms.",
            _LASSO: "Drag around cells to select them (see <b>Selections</b> below).",
        }[mode]
        with hold_params():
            params.data = {**params.data, "mode": ["rotate" if mode == _ROTATE else "other"]}

    drag_mode.param.watch(use_drag_mode, "value")
    selections_panel.on_draw_toggle = lambda on: setattr(drag_mode, "value", _LASSO if on else (
        _ROTATE if is3d() else _PAN))

    params_sync = {"on": False}

    class hold_params:
        def __enter__(self):
            params_sync["on"] = True

        def __exit__(self, *exc):
            params_sync["on"] = False

    def on_params(attr, old, new):
        if not params_sync["on"] and is3d():  # the end of a turn in the browser
            selections_panel.refresh_outlines()

    params.on_change("data", on_params)

    def on_reset(event):
        with pn.io.hold():
            with hold_params():
                params.data = {**params.data, "yaw": [_START_YAW], "pitch": [_START_PITCH]}
            draw_positions()

    reset_btn.on_click(on_reset)
    point_size.param.watch(lambda e: setattr(points.glyph, "size", e.new), "value")
    opacity.param.watch(lambda e: setattr(points.glyph, "fill_alpha", e.new), "value")

    # -- computing embeddings ---------------------------------------------------------------
    async def compute(what: str, func, *args):
        gene_filter = state.gene_filter.value
        try:
            async with busy.show(f"Computing {what}...", f"{n:,} cells, {gene_filter.describe()}"):
                key = await asyncio.to_thread(func, ds, *args, report=busy.step, gene_filter=gene_filter)
                await busy.step_now("Drawing it")
                refresh_embedding_options(select=key)
        except Exception as exc:
            print_exception()
            compute_status.object = f"<b>{html.escape(what)} failed:</b> {html.escape(str(exc))}"
            return
        compute_status.object = f"Added <code>obsm['{key}']</code>."

    def compute_on_click(what: str, func, *args):
        # A real coroutine function: Panel only awaits callbacks that are one (not a lambda returning one).
        async def handler(event):
            await compute(what, func, *args)
        return handler

    pca_btn.on_click(compute_on_click("PCA", embeddings.compute_pca))
    umap_btn.on_click(compute_on_click("UMAP", embeddings.compute_umap, 2))
    umap3_btn.on_click(compute_on_click("a 3-D UMAP", embeddings.compute_umap, 3))
    tsne_btn.on_click(compute_on_click("t-SNE", embeddings.compute_tsne))

    # -- fields, genes and pathways changing elsewhere --------------------------------------
    def add_and_announce_field(col: str, select: bool):
        ds.add_field(col)
        controls.refresh_field_options(col, select=select)
        for listener in state.field_listeners:
            listener(ds, col)
        if own_clustering:
            refresh_rerun_options()

    def on_field_elsewhere(dataset, col: str):
        if dataset is ds and col not in controls.field_select.options:
            controls.refresh_field_options(col)

    state.field_listeners.append(on_field_elsewhere)
    state.pathway_listeners.append(controls.refresh_pathway_options)

    def on_gene_filter(gene_filter):
        if own_clustering:  # (otherwise the Spatial tab sets it)
            ds.gene_filter = gene_filter
        with pn.io.hold():
            controls.refresh_gene_suggestions()
            recolor()

    state.gene_filter.listeners.append(on_gene_filter)

    # -- clustering and cell typing, when there's no Spatial tab ----------------------------
    sidebar_cards = []
    if own_clustering:
        ds.gene_filter = state.gene_filter.value
        typing = state.celltyping
        leiden_resolution = pn.widgets.FloatInput(
            name="Resolution (higher = more clusters)", value=clustering.DEFAULT_LEIDEN_RESOLUTION,
            start=0.05, end=10, step=0.1, sizing_mode="stretch_width")
        keep_filled(leiden_resolution)
        leiden_btn = pn.widgets.Button(name="Run Leiden", button_type="primary", width=110, margin=(23, 5, 5, 5))
        leiden_status = pn.pane.Markdown("", margin=(0, 5))
        typing_results = pn.pane.HTML("", sizing_mode="stretch_width", margin=(4, 5))
        rerun_select = pn.widgets.Select(name="Clustering", options=[], sizing_mode="stretch_width")
        rerun_btn = pn.widgets.Button(name="Re-run cell typing", width=150, margin=(23, 5, 5, 5))
        rerun_row = pn.Column(
            pn.pane.HTML("Re-run cell typing on an existing clustering, e.g. after editing marker sets on "
                         "the <b>Cell types</b> tab - no need to re-run Leiden.",
                         styles=HINT_STYLE, sizing_mode="stretch_width", margin=(8, 5, 0, 5)),
            pn.Row(rerun_select, rerun_btn, sizing_mode="stretch_width"), sizing_mode="stretch_width", margin=0)

        def refresh_rerun_options():
            options = clustering.clustering_columns(adata)
            rerun_select.options = options
            if options and rerun_select.value not in options:
                rerun_select.value = options[-1]
            rerun_row.visible = bool(options)

        async def run_cell_typing(cluster_col: str):
            try:
                result = await typing.annotate(ds, cluster_col, state.gene_filter.value)
                async with busy.show("Coloring by the suggested cell types..."):
                    await busy.step_now("Adding the cell-type and confidence fields")
                    add_and_announce_field(result.confidence_column, select=False)
                    add_and_announce_field(result.column, select=True)
            except Exception as exc:
                print_exception()
                typing_results.object = f"<b>Cell typing failed:</b> {html.escape(str(exc))}"
                return
            typing_results.object = results_html(result)
            rerun_select.value = cluster_col
            for listener in state.celltype_listeners:
                listener(result)

        async def on_run_leiden(event):
            leiden_status.object = ""
            gene_filter = state.gene_filter.value
            try:
                async with busy.show("Running Leiden clustering...",
                                     f"on all {n:,} cells, resolution {leiden_resolution.value:g}, "
                                     f"{gene_filter.describe()}"):
                    col = await asyncio.to_thread(clustering.run_leiden, ds, leiden_resolution.value,
                                                  report=busy.step, gene_filter=gene_filter)
                    await busy.step_now("Coloring by the new clusters")
                    add_and_announce_field(col, select=True)
            except Exception as exc:
                print_exception()
                leiden_status.object = f"**Leiden clustering failed:** {exc}"
                return
            leiden_status.object = (f"Added **{col}** ({adata.obs[col].nunique()} clusters, "
                                    f"{gene_filter.describe()}).")
            if typing.enabled.value:
                await run_cell_typing(col)

        async def on_rerun(event):
            if rerun_select.value:
                await run_cell_typing(rerun_select.value)

        async def on_card_toggle(event):
            if not event.new and typing.enabled.value:  # just expanded: fetch the markers (first time only)
                try:
                    await typing.ensure_markers()
                except Exception as exc:
                    typing_results.object = f"<b>Cell typing unavailable:</b> {html.escape(str(exc))}"

        leiden_btn.on_click(on_run_leiden)
        rerun_btn.on_click(on_rerun)
        refresh_rerun_options()
        state.run_celltyping = run_cell_typing  # for the Cell types tab's own re-run button
        if ds.celltype_results:  # e.g. from the load page: show it
            typing_results.object = results_html(list(ds.celltype_results.values())[-1])
        leiden_card = Collapsible(
            pn.pane.HTML("Clusters and cell-types the individual cells. The result is added as a new "
                         "field to color by.", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 5)),
            state.gene_filter.layout, typing.layout,
            pn.Row(leiden_resolution, leiden_btn, sizing_mode="stretch_width"),
            leiden_status, rerun_row, typing_results,
            title="Leiden clustering & cell types", collapsed=True,
        )
        leiden_card.param.watch(on_card_toggle, "collapsed")
        sidebar_cards.append(leiden_card)
    else:
        def refresh_rerun_options():
            pass

    # -- layout ------------------------------------------------------------------------------
    controls.refresh_for_dataset()
    if ds.celltype_results:
        controls.refresh_field_options(list(ds.celltype_results.values())[-1].column, select=True)
    embedding_card = Collapsible(
        embed_select, dims, pn.Row(comp_x, comp_y, comp_z, margin=0),
        pn.pane.HTML("<b>Dragging on the plot</b>", margin=(6, 5, 0, 5), styles={"font-size": "13px"}),
        drag_mode, drag_hint, reset_btn,
        pn.pane.HTML("<b>Compute</b>", margin=(6, 5, 0, 5), styles={"font-size": "13px"}),
        pn.Row(pca_btn, umap_btn, umap3_btn, tsne_btn, sizing_mode="stretch_width", margin=0),
        compute_hint, compute_status, point_size, opacity,
        title="Embedding", collapsed=False,
    )
    controls.layout.min_height = _MIN_COLORING_HEIGHT
    sidebar = pn.Column(embedding_card, controls.layout, selections_panel.card, group_de.card, *sidebar_cards,
                        width=380, sizing_mode="stretch_height", scroll=True)
    use_drag_mode()
    refresh_embedding_options()

    header_items = [header]
    if own_clustering:  # (the Spatial tab has its own button for spatial data)
        save_btn, save_status = h5ad_save_controls(lambda: ds, lambda: state.pathways,
                                                   lambda: (selections_panel.store, selections_panel.field_name),
                                                   busy)
        header_items = [pn.Row(header, save_btn, sizing_mode="stretch_width", margin=0), save_status]
    plot_area = pn.Column(*header_items, pn.pane.Bokeh(fig, sizing_mode="stretch_both"),
                          sizing_mode="stretch_both", margin=0)
    return pn.Row(sidebar, plot_area, sizing_mode="stretch_both")


class _SelectionsPanel:
    """The sidebar card listing the lasso selections, with their differential expression."""

    def __init__(self, state, dataset, fig, lasso, pan_tool, projected, view_id, outline_source, on_change,
                 add_field, color_by_genes):
        self.state = state
        self.dataset = dataset
        self.store = Selections(dataset)
        self.projected = projected
        self.view_id = view_id
        self.outline_source = outline_source
        self.on_change = on_change
        self.add_field = add_field
        self.color_by_genes = color_by_genes
        self.field_name = _field_name(dataset.adata)
        self.on_draw_toggle = None  # (on) -> None: set by the page, switches the drag mode
        fig.on_event(SelectionGeometry, self._on_lasso)

        self.draw_toggle = pn.widgets.Toggle(name="✎ Select cells (lasso)", button_type="primary",
                                             button_style="outline", sizing_mode="stretch_width", margin=(8, 5, 2, 5))
        self.draw_toggle.param.watch(self._on_toggle, "value")
        self._syncing = False
        self.target = pn.widgets.Select(name="Each lasso", options=[_NEW], value=_NEW, sizing_mode="stretch_width")
        self.list_box = pn.Column(sizing_mode="stretch_width", margin=(4, 0))
        self.only_selected = pn.widgets.Checkbox(name="Gray out cells outside the selections", value=False,
                                                 margin=(6, 5, 2, 5))
        self.only_selected.param.watch(lambda e: self.on_change(), "value")
        self.save_btn = pn.widgets.Button(name=f"Save as field '{self.field_name}'", sizing_mode="stretch_width",
                                          margin=(5, 5), description="Adds the selections as a field to color by")
        self.save_btn.on_click(self._on_save)
        self.status = pn.pane.HTML("", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 5))
        self.comparison = pn.widgets.Select(name="Compare", options=list(_COMPARISONS), sizing_mode="stretch_width")
        self.sel_a = pn.widgets.Select(name="Selection A", options=[], sizing_mode="stretch_width", visible=False)
        self.sel_b = pn.widgets.Select(name="Selection B", options=[], sizing_mode="stretch_width", visible=False)
        self.method = pn.widgets.Select(name="Test", options=list(de.METHODS), sizing_mode="stretch_width")
        self.de_btn = pn.widgets.Button(name="Run differential expression", button_type="primary",
                                        sizing_mode="stretch_width", margin=(8, 5, 4, 5))
        self.last_btn = pn.widgets.Button(name="Show last results", button_type="light", visible=False,
                                          sizing_mode="stretch_width", margin=(0, 5, 4, 5))
        self.de_status = pn.pane.HTML("", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 5))
        self.comparison.param.watch(self._update_de_widgets, "value")
        self.de_btn.on_click(self._on_run_de)
        self.last_btn.on_click(lambda e: state.de_dialog.open())
        self.empty_hint = pn.pane.HTML(
            "No selections yet: turn on <b>Select cells</b> and drag around cells on the plot - in 2-D or 3-D.",
            styles=HINT_STYLE, sizing_mode="stretch_width", margin=(4, 5))
        self.card = Collapsible(
            self.draw_toggle, self.target, self.empty_hint, self.list_box, self.only_selected, self.save_btn,
            self.status, pn.pane.HTML("<b>Differential expression</b>", margin=(10, 5, 0, 5)),
            self.comparison, self.sel_a, self.sel_b, self.method, self.de_btn, self.last_btn, self.de_status,
            title="Selections & differential expression", collapsed=True,
        )
        self.refresh()

    # -- used by the page ------------------------------------------------------------------
    def draw_toggle_state(self, on: bool):
        self._syncing = True
        try:
            self.draw_toggle.value = on
        finally:
            self._syncing = False

    def mask_colors(self, colors: np.ndarray) -> np.ndarray:
        if not self.only_selected.value or not self.store.items:
            return colors
        return np.where(self.store.mask(), colors, GRAY_RGBA).astype(np.uint32)

    def header_html(self) -> str:
        parts = [f"<span style='color:{s.color}'>■</span> <b>{html.escape(s.name)}</b> ({len(s.cells):,})"
                 for s in self.store.items]
        return f"<span style='color:#555;font-size:13px'>Selections: {', '.join(parts)}</span>"

    def refresh_outlines(self):
        here = self.view_id()
        xs, ys, colors = [], [], []
        for s in self.store.items:
            for view, pxs, pys in s.outlines:
                if here is not None and view == here:
                    xs.append(np.asarray(pxs)), ys.append(np.asarray(pys)), colors.append(s.color)
        self.outline_source.data = {"xs": xs, "ys": ys, "color": colors}

    def refresh(self):
        items = self.store.items
        self.list_box[:] = [self._row(s) for s in items]
        self.empty_hint.visible = not items
        self.save_btn.disabled = self.only_selected.disabled = not items
        options = [_NEW] + [f"Add to {s.name}" for s in items]
        keep = self.target.value if self.target.value in options else _NEW
        self.target.options = options
        self.target.value = keep
        names = self.store.names()
        for w, default in ((self.sel_a, 0), (self.sel_b, 1)):
            w.options = names
            if w.value not in names and names:
                w.value = names[min(default, len(names) - 1)]
        if self.sel_a.value == self.sel_b.value and len(names) > 1:
            self.sel_b.value = next(x for x in names if x != self.sel_a.value)
        self.refresh_outlines()
        self._update_de_widgets()

    # -- callbacks ---------------------------------------------------------------------------
    def _changed(self):
        with pn.io.hold():
            self.refresh()
            self.on_change()

    def _row(self, s: Selection) -> pn.viewable.Viewable:
        picker = pn.widgets.ColorPicker(value=s.color, name="", width=_SWATCH_SIZE, height=_SWATCH_SIZE,
                                        margin=(14, 6, 0, 8), stylesheets=[_SWATCH_CSS])

        def on_color(event, sel=s):
            sel.color = event.new
            self._changed()

        picker.param.watch(on_color, "value")
        name = pn.widgets.TextInput(value=s.name, width=140, margin=(5, 4))

        def on_rename(event, old=s.name):
            if self.store.rename(old, event.new):
                self._changed()
            else:
                event.obj.value = old

        name.param.watch(on_rename, "value")
        count = pn.pane.HTML(f"{len(s.cells):,} cells", margin=(12, 4, 0, 4), sizing_mode="stretch_width",
                             styles={"font-size": "12px", "color": "#555"})
        delete = pn.widgets.Button(name="✕", width=32, button_type="light", margin=(5, 5),
                                   description=f"Delete {s.name}")

        def on_delete(event, nm=s.name):
            self.store.remove(nm)
            self._changed()

        delete.on_click(on_delete)
        return pn.Row(picker, name, count, delete, sizing_mode="stretch_width", margin=0)

    def _on_toggle(self, event):
        if self._syncing:
            return
        if event.new:
            self.card.collapsed = False
        if self.on_draw_toggle is not None:
            self.on_draw_toggle(event.new)

    def _on_lasso(self, event):
        geometry = event.geometry or {}
        if not event.final or geometry.get("type") != "poly":
            return
        xs, ys = list(geometry.get("x", [])), list(geometry.get("y", []))
        if len(xs) < 3:
            return
        inside = regions_mod.cells_in_polygon(self.projected(), xs, ys)
        target = self.target.value
        to = target.removeprefix("Add to ") if target != _NEW else None
        here = self.view_id()
        sel = self.store.add(np.flatnonzero(inside), None if here is None else (here, xs, ys), to)
        self.card.collapsed = False
        self._changed()
        self.status.object = (f"{'Grew' if to else 'Made'} <b>{html.escape(sel.name)}</b>: {len(sel.cells):,} cells."
                              if len(sel.cells) else f"<b>{html.escape(sel.name)}</b> has no cells yet.")

    def _on_save(self, event):
        col = self.field_name
        adata = self.dataset.adata
        adata.obs[col] = self.store.as_field()
        adata.uns[f"{col}_colors"] = [s.color for s in self.store.items]
        self.add_field(col)
        self.status.object = f"Saved as the field <b>{col}</b>. Save again after changing the selections."

    def _update_de_widgets(self, *events):
        mode = _COMPARISONS[self.comparison.value]
        self.sel_a.visible = self.sel_b.visible = mode == de.A_VS_B
        needed = 1 if mode == de.VS_REST else 2
        k = len(self.store.items)
        self.de_btn.disabled = k < needed
        self.de_status.object = "" if k >= needed else (
            f"Select {'cells' if needed == 1 else 'at least two groups of cells'} first.")

    def _comparisons(self) -> list[tuple]:
        mode = _COMPARISONS[self.comparison.value]
        if mode != de.VS_REST:
            return de.comparisons(self.store, mode, self.sel_a.value, self.sel_b.value)
        everyone = np.arange(self.dataset.adata.n_obs)
        return [(s.name, s.cells, "all other cells", np.setdiff1d(everyone, s.cells)) for s in self.store.items]

    async def _on_run_de(self, event):
        try:
            comparisons = self._comparisons()
        except ValueError as exc:
            self.de_status.object = html.escape(str(exc).replace("region", "selection"))
            return
        method = de.METHODS[self.method.value]
        results, errors = [], []
        busy = self.state.busy
        k = len(comparisons)
        try:
            async with busy.show("Comparing selections (differential expression)...",
                                 f"{k} comparison{'s' if k != 1 else ''}, {self.method.value}"):
                for group, g_cells, ref, r_cells in comparisons:
                    busy.step(f"{group} vs {ref}")
                    try:
                        results.append(await asyncio.to_thread(de.run, self.dataset, group, g_cells, ref, r_cells,
                                                               method))
                    except ValueError as exc:
                        errors.append(str(exc))
                await busy.step_now("Showing the results")
                if results:
                    self.state.de_dialog.on_color_genes = self.color_by_genes
                    self.state.de_dialog.show(results, errors)
        except Exception as exc:
            print_exception()
            self.de_status.object = f"<b>Differential expression failed:</b> {html.escape(str(exc))}"
            return
        self.last_btn.visible = bool(results)
        self.de_status.object = "<br>".join(html.escape(e) for e in errors)


#: Defines project(yaw, pitch): each point's x / y from its place in the unit cube (e0, e1,
#: e2), turned - in place, so the browser redraws without sending anything back. The same
#: projection as embeddings.rotation.
_PROJECT_JS = """
function project(a, b) {
    if (!params.data.is3d[0]) return;
    const d = src.data, X = d.e0, Y = d.e1, Z = d.e2, x = d.x, y = d.y;
    const ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
    for (let i = 0; i < X.length; i++) {
        x[i] = ca * X[i] + sa * Z[i];
        y[i] = sb * sa * X[i] + cb * Y[i] - sb * ca * Z[i];
    }
    src.change.emit();
}
"""

#: A drag in the Rotate mode (PHASE: start / move / end): turns the points live, and only
#: sends the new angles to Python when the drag ends.
_DRAG_JS = """
const p = params.data;
if (p.mode[0] !== "rotate" || !p.is3d[0]) return;
const drags = window._svEmbedDrag || (window._svEmbedDrag = {});
if (PHASE === "start") {
    drags[params.id] = {sx: cb_obj.sx, sy: cb_obj.sy, yaw: p.yaw[0], pitch: p.pitch[0], now: null};
    return;
}
const d = drags[params.id];
if (d == null) return;
if (PHASE === "end") {
    delete drags[params.id];
    if (d.now != null) params.data = {...p, yaw: [d.now[0]], pitch: [d.now[1]]};
    return;
}
const yaw = d.yaw + (cb_obj.sx - d.sx) * __TURN__;
const pitch = Math.max(-1.57, Math.min(1.57, d.pitch + (cb_obj.sy - d.sy) * __TURN__));
d.now = [yaw, pitch];
project(yaw, pitch);
""".replace("__TURN__", str(_TURN_PER_PX))
