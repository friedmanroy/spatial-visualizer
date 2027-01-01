"""The 'Single cell' tab: the cells on a low-dimensional embedding (UMAP, PCA, t-SNE or any
other obsm entry), in 2-D or 3-D, colored like the Spatial tab, with lasso selections
compared by differential expression.

The main view for single-cell data (no spatial coordinates). For spatial data it's the
editor frame's Single cell view (shell.py): given the frame's `shared` pieces, it colors with
the frame's Color by panel and returns its parts for the frame to place.

3-D: the browser turns the points itself while dragging (each point's position in a unit
cube is sent once; _PROJECT_JS projects them), and only sends the final angles back, which
Python projects the same way (embeddings.rotation) to find the cells inside a lasso.
"""
from __future__ import annotations

import asyncio
import html
import os
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import panel as pn
from bokeh.events import Pan, PanEnd, PanStart, Tap
from bokeh.models import (Arrow, BooleanFilter, CDSView, ColumnDataSource, CustomJS, LabelSet, LassoSelectTool,
                          NormalHead, PanTool, WheelZoomTool)
from bokeh.plotting import figure

from . import clustering, de, embeddings, figure_export, hover, spatial_plot, themes
from . import regions as regions_mod
from .regions_panel import set_outline_data
from .celltype_controls import results_html
from .collapsible import Collapsible
from .canvas_tools import EmbeddingTools, field_values
from .color_controls import EXPRESSION_MODE, HINT_STYLE, ColorControls, keep_filled
from .colors import GRAY_RGBA, default_categorical_palette
from .figure_saving import add_coloring, figure_save_controls
from .file_picker import ask_save_path
from .group_de import GroupDEPanel
from .h5ad_export import h5ad_save_controls
from .layer_list import LayerList
from .tooltips import with_tooltip
from .version import print_exception

#: obs column "Save as field" writes the selections to (or _2, _3... if the file has one)
#: what each DE comparison choice means, in de's terms (selections stand in for regions)
_COMPARISONS = {
    "Each region vs all other cells": de.VS_REST,
    "Each region vs all other regions": de.VS_OTHERS,
    "Region A vs region B": de.A_VS_B,
}
#: the 3-D view's starting angles (radians): turned a little, so it reads as 3-D at once
_START_YAW, _START_PITCH = 0.6, 0.35
#: radians the 3-D view turns per screen pixel dragged
_TURN_PER_PX = 0.01
#: the 3-D view's orientation graphic (the X / Y / Z axes as turned now): its center's
#: distance from the plot's bottom-left corner, its axes' length, and how near (all px) a
#: click must be to turn the view back to face the X-Y plane
_GIZMO_AT, _GIZMO_LEN, _GIZMO_HIT = 58, 28, 40
_GIZMO_COLORS = ["#d62728", "#2ca02c", "#1f77b4"]  # X, Y, Z
_MIN_COLORING_HEIGHT = 340
_ALL_CELLS = "All cells"


def _default_point_size(n: int) -> float:
    return 6.0 if n < 5_000 else 4.0 if n < 50_000 else 2.5 if n < 300_000 else 1.5


def build_embedding_page(state, shared=None):
    """The page (single-cell data), or - given the editor frame's `shared` pieces (controls: its
    ColorControls; color_listeners: called on each recolor; sample_cells: () -> the cells of the
    sample shown, or None for all) - the Single cell view's parts, for the frame to place."""
    ds = state.spatial
    adata = ds.adata
    n = adata.n_obs

    def shared_cells():
        """The obs rows to draw: the frame's sample (or all), without erased cells. None: all."""
        cells = shared.sample_cells() if shared is not None else None
        if cells is None:
            return None if ds.left_out is None else ds.visible_cells()
        return cells

    def shared_message(text: str):
        if shared is not None and getattr(shared, "message", None) is not None:
            shared.message(text)
    busy = state.busy
    own_clustering = not ds.is_spatial  # with no Spatial tab, clustering and cell typing live here
    # Its own Color by controls: on its own page, or in a frame without a spatial view.
    own_controls = shared is None or shared.controls is None

    # -- widgets -------------------------------------------------------------------------
    embed_select = pn.widgets.Select(name="Embedding (adata.obsm)", options={}, sizing_mode="stretch_width")
    dims = pn.widgets.RadioButtonGroup(options=["2D", "3D"], value="2D", button_type="primary",
                                       button_style="outline", sizing_mode="stretch_width")
    comp_x = pn.widgets.Select(name="X", options=[], width=80)
    comp_y = pn.widgets.Select(name="Y", options=[], width=80)
    comp_z = pn.widgets.Select(name="Z", options=[], width=80, visible=False)
    reset_btn = pn.widgets.Button(name="Reset the view", button_type="light", sizing_mode="stretch_width")
    point_size = pn.widgets.FloatSlider(name="Point size (px)", start=0.5, end=15, step=0.5,
                                        value=_default_point_size(n), sizing_mode="stretch_width")
    opacity = pn.widgets.FloatSlider(name="Opacity", start=0.05, end=1.0, step=0.05, value=0.8,
                                     sizing_mode="stretch_width")
    pca_btn = pn.widgets.Button(name="PCA", sizing_mode="stretch_width", margin=(5, 2))
    umap_btn = pn.widgets.Button(name="UMAP", sizing_mode="stretch_width", margin=(5, 2))
    tsne_btn = pn.widgets.Button(name="t-SNE", sizing_mode="stretch_width", margin=(5, 2))
    compute_on = pn.widgets.Select(name="Compute on", options=[_ALL_CELLS], value=_ALL_CELLS,
                                   sizing_mode="stretch_width",
                                   description="All cells, or only the cells of one lasso selection")
    kept_only = pn.widgets.Checkbox(name="Fit on the kept cells only", value=True, margin=(4, 5))
    kept_only_row, _ = with_tooltip(kept_only, (
        "On: cells the Cell filter or the eraser leaves out don't shape the embedding; they're placed in it "
        "afterwards (projected onto the PCA's axes; in UMAP and t-SNE, among their nearest kept cells), "
        "hidden while left out, and shown where they belong if you bring them back. "
        "Off: fit on every cell, left-out ones included."), icon_top=4)
    compute_heading = pn.Row(
        pn.pane.HTML("<b>Compute</b>", margin=(6, 5, 0, 5), styles={"font-size": "13px"}),
        pn.widgets.TooltipIcon(value=(
            f"Computed on the normalized expression (highly variable genes, background genes left out); PCA "
            f"makes {embeddings.N_PCS} components, UMAP and t-SNE as many as set under parameters below "
            f"({embeddings.N_COMPONENTS} by default: shown in 2-D, or 3-D with the 3D button), from the first "
            "principal components (the file's own X_pca if it has one). On a selection: a new PCA of only its "
            "cells, on the genes most variable among them; the other cells are left out of that embedding. "
            "t-SNE is slow on more than ~100,000 cells."), margin=(8, 0, 0, -8)),
        margin=0)
    n_components = pn.widgets.IntInput(
        name="Components (UMAP, t-SNE)", value=embeddings.N_COMPONENTS, start=2, end=10, step=1,
        sizing_mode="stretch_width",
        description=f"How many dimensions UMAP and t-SNE make (t-SNE at most {embeddings.MAX_TSNE_COMPONENTS}); "
                    "3 or more can be shown in 3-D")
    n_pcs = pn.widgets.IntInput(name="Principal components used", value=embeddings.N_PCS_USED, start=2,
                                end=embeddings.N_PCS, step=1, sizing_mode="stretch_width",
                                description="How many of the first PCs UMAP and t-SNE start from")
    n_neighbors = pn.widgets.IntInput(name="UMAP: neighbors", value=embeddings.N_NEIGHBORS, start=2, end=200,
                                      step=1, sizing_mode="stretch_width",
                                      description="Fewer: finer local structure; more: broader, global structure")
    min_dist = pn.widgets.FloatInput(name="UMAP: min_dist", value=embeddings.MIN_DIST, start=0.0, end=1.0,
                                     step=0.05, sizing_mode="stretch_width",
                                     description="Smaller: tighter, more separated clumps; larger: more evenly spread")
    perplexity = pn.widgets.FloatInput(name="t-SNE: perplexity", value=embeddings.PERPLEXITY, start=2, end=200,
                                       step=5, sizing_mode="stretch_width",
                                       description="Roughly how many neighbors each cell keeps close")
    for w in (n_components, n_pcs, n_neighbors, min_dist, perplexity):
        keep_filled(w)
    params_reset = pn.widgets.Button(
        name="Back to the defaults", button_type="light", sizing_mode="stretch_width", margin=(4, 5),
        description=(f"Defaults: {embeddings.N_COMPONENTS} components, {embeddings.N_PCS_USED} PCs; UMAP "
                     f"{embeddings.N_NEIGHBORS} neighbors, min_dist {embeddings.MIN_DIST:g}; t-SNE perplexity "
                     f"{embeddings.PERPLEXITY:g} (scanpy's)."))
    params_card = Collapsible(
        pn.Row(n_components, n_pcs, sizing_mode="stretch_width", margin=0), pn.Row(n_neighbors, min_dist, sizing_mode="stretch_width", margin=0), perplexity, params_reset,
        title="UMAP / t-SNE parameters", collapsed=True, margin=(4, 5),
    )
    compute_status = pn.pane.HTML("", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 5))
    tt_direction = pn.widgets.Select(name="Direction of the turn", options=list(figure_export.TURN_DIRECTIONS),
                                     sizing_mode="stretch_width")
    tt_seconds = pn.widgets.IntSlider(name="Speed: seconds per full turn", start=3, end=60, step=1, value=12,
                                      sizing_mode="stretch_width")
    tt_format = pn.widgets.Select(name="Format", options=list(figure_export.VIDEO_FORMATS), value="MP4", width=80)
    tt_button = pn.widgets.Button(
        name="Save turntable video…", button_type="light", sizing_mode="stretch_width", margin=(22, 5, 5, 5),
        description="One full 360° turn of the cells, starting from the view shown now (colors and legend as "
                    "Save figure…; selection outlines aren't drawn).")
    tt_status = pn.pane.HTML("", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 5))
    turntable_card = Collapsible(
        tt_direction, tt_seconds, pn.Row(tt_format, tt_button, sizing_mode="stretch_width", margin=0), tt_status,
        title="Turntable video", collapsed=True, margin=(4, 5),
    )
    turntable_box = pn.Column(turntable_card, visible=False, sizing_mode="stretch_width", margin=0)  # in 3-D only
    header = pn.pane.HTML("", sizing_mode="stretch_width", margin=(6, 10, 0, 10),
                          styles={"font-size": "14px", "line-height": "1.5"})

    # -- the plot ------------------------------------------------------------------------
    fig = figure(tools="pan,wheel_zoom,box_zoom,reset,save", match_aspect=True, output_backend="webgl",
                 sizing_mode="stretch_both", toolbar_location=None)
    fig.toolbar.active_scroll = fig.select_one(WheelZoomTool)
    spatial_plot.keep_scale_on_resize(fig)
    fig.grid.visible = False
    fig.xaxis.visible = fig.yaxis.visible = False  # an embedding's axes and their values mean little
    pan_tool = fig.select_one(PanTool)
    zeros = np.zeros(n, dtype=np.float32)
    source = ColumnDataSource(data={"x": zeros, "y": zeros, "e0": zeros, "e1": zeros, "e2": zeros,
                                    "fill_color": np.full(n, GRAY_RGBA, dtype=np.uint32), **hover.empty_columns(n)})
    # Which cells are drawn: all, or (in the frame) the sample picked in its options bar.
    shown_cells = BooleanFilter(booleans=None)
    points = fig.scatter("x", "y", source=source, size=point_size.value, fill_color="fill_color",
                         line_color=None, fill_alpha=opacity.value, view=CDSView(filter=shown_cells))
    # The view frames these two corners (the embedding's extent, or the 3-D unit cube), so
    # turning the points in 3-D never moves it.
    bounds = ColumnDataSource(data={"x": [0.0, 1.0], "y": [0.0, 1.0]})
    bounds_renderer = fig.scatter("x", "y", source=bounds, visible=False)
    fig.x_range.renderers = [bounds_renderer]
    fig.y_range.renderers = [bounds_renderer]
    outline_source = ColumnDataSource(data={"xs": [], "ys": [], "color": [], "fill": []})
    label_source = ColumnDataSource(data={"x": [], "y": [], "text": [], "color": []})
    outline_renderers = [
        fig.patches("xs", "ys", source=outline_source, fill_alpha=0, line_color="white", line_width=5),
        fig.patches("xs", "ys", source=outline_source, fill_color="color", fill_alpha="fill", line_color="color",
                    line_width=2.5),
        fig.text("x", "y", text="text", source=label_source, text_color="color", text_align="center",
                 text_baseline="bottom", y_offset=-4, text_font_size="13px", text_font_style="bold",
                 background_fill_color=themes.color("canvas"), background_fill_alpha=0.75),
    ]
    formatter = hover.add_hover(fig, [points], source)
    lasso = LassoSelectTool(renderers=[], description="Lasso: select cells")
    fig.add_tools(lasso)

    # The 3-D view's angles; its tags say the drag mode and whether the view is 3-D (see sync_flags).
    params = ColumnDataSource(data={"yaw": [_START_YAW], "pitch": [_START_PITCH]},
                              tags=[{"mode": "pan", "is3d": 0}])

    # The orientation graphic, in the bottom-left corner in 3-D (screen px; _PROJECT_JS turns it).
    gizmo = ColumnDataSource(data={"x0": [float(_GIZMO_AT)] * 3, "y0": [float(_GIZMO_AT)] * 3,
                                   "x1": [float(_GIZMO_AT)] * 3, "y1": [float(_GIZMO_AT)] * 3,
                                   "lx": [float(_GIZMO_AT)] * 3, "ly": [float(_GIZMO_AT)] * 3,
                                   "text": ["X", "Y", "Z"], "color": _GIZMO_COLORS})
    gizmo_arrows = Arrow(x_start="x0", y_start="y0", x_end="x1", y_end="y1", source=gizmo,
                         start_units="screen", end_units="screen", line_color="color", line_width=2.5,
                         end=NormalHead(size=7, fill_color="color", line_color="color"), visible=False)
    gizmo_labels = LabelSet(x="lx", y="ly", text="text", source=gizmo, x_units="screen", y_units="screen",
                            text_color="color", text_font_size="12px", text_font_style="bold",
                            text_align="center", text_baseline="middle", visible=False)
    gizmo_hint = LabelSet(x="x", y="y", text="text", x_units="screen", y_units="screen", text_align="center",
                          text_baseline="bottom", text_font_size="10px", text_color=themes.color("text-muted"), visible=False,
                          source=ColumnDataSource(data={"x": [float(_GIZMO_AT)], "y": [_GIZMO_AT - _GIZMO_HIT - 9.0],
                                                        "text": ["click: face X-Y"]}))
    gizmo_parts = [gizmo_arrows, gizmo_labels, gizmo_hint]
    for part in gizmo_parts:
        fig.add_layout(part)
    js_args = {"params": params, "src": source, "gizmo": gizmo}
    params.js_on_change("data", CustomJS(args=js_args, code=_PROJECT_JS + "const p = params.data; "
                                                                          "project(p.yaw[0], p.pitch[0]);"))
    drag_args = {**js_args, "outlines": outline_renderers}
    for event, phase in ((PanStart, "start"), (Pan, "move"), (PanEnd, "end")):
        fig.js_on_event(event, CustomJS(args=drag_args, code=_PROJECT_JS + f'const PHASE = "{phase}";' + _DRAG_JS))
    fig.js_on_event(Tap, CustomJS(args={"params": params, "fig": fig}, code=_GIZMO_TAP_JS))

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

    #: in the frame: the cells drawn now (the sample picked), or None for every cell
    framed_cells = {"get": lambda: None}

    def frame_2d(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The 2-D view's corners: around the cells drawn (one sample, or all), leaving out
        the outermost 0.5% on each side, so a few far-out cells don't shrink the rest."""
        cells = framed_cells["get"]()
        pts = xy if cells is None else xy[cells]
        pts = pts[np.isfinite(pts).all(axis=1)]
        if not len(pts):
            return np.zeros(2), np.ones(2)
        lo, hi = np.percentile(pts, 0.5, axis=0), np.percentile(pts, 99.5, axis=0)
        pad = (hi - lo) * 0.05 + 1e-9
        return lo - pad, hi + pad

    def refit_2d():
        """Frames the 2-D view on the cells drawn now (after the sample changed)."""
        if view["key"] is None or is3d():
            return
        lo, hi = frame_2d(projected())
        bounds.data = {"x": [float(lo[0]), float(hi[0])], "y": [float(lo[1]), float(hi[1])]}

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
            lo, hi = frame_2d(xy)
        colors, hover_cols, meta, _ = controls.render()
        source.data = {"x": xy[:, 0].astype(np.float32), "y": xy[:, 1].astype(np.float32),
                       "e0": e[0], "e1": e[1], "e2": e[2], "fill_color": tool_colors(colors),
                       **hover.empty_columns(n), **hover_cols}
        hover.set_meta(formatter, meta)
        bounds.data = {"x": [float(lo[0]), float(hi[0])], "y": [float(lo[1]), float(hi[1])]}
        queue_flags()
        if is3d():
            gizmo.data = _gizmo_data(params.data["yaw"][0], params.data["pitch"][0])
        for part in gizmo_parts:
            part.visible = is3d()
        selections_panel.refresh_outlines()
        refresh_header()

    # In the frame, only the view shown recolors; the other catches up when it's switched to.
    activity = {"active": shared is None, "stale": False}

    def tool_colors(colors):
        """The colors with the Regions panel's and the field-select tool's graying."""
        colors = selections_panel.mask_colors(colors)
        return canvas_tools.mask_colors(colors, np.arange(n))

    def recolor():
        if not activity["active"]:
            activity["stale"] = True
            return
        colors, hover_cols, meta, _ = controls.render()
        source.data["fill_color"] = tool_colors(colors)
        for col, values in hover_cols.items():
            source.data[col] = values
        hover.set_meta(formatter, meta)
        refresh_header()

    def refresh_header():
        key = view["key"]
        if key is None:
            where = "in the sidebar" if shared is None else "with Tools → Compute embedding"
            header.object = f"<i>No embedding to show yet: compute one (PCA, UMAP or t-SNE) {where}.</i>"
            return
        header.object = ""

    def get_dataset():
        return ds

    if own_controls:
        controls = ColorControls(get_dataset, lambda: state.pathways, on_change=recolor, busy=state.busy)
    else:
        controls = shared.controls
        shared.color_listeners.append(recolor)

    def color_by_genes(genes: list[str]):
        with pn.io.hold():
            controls.mode.value = EXPRESSION_MODE
            controls.expr_mode.value = "Gene"
            controls.set_genes(genes)

    def on_selections_change():
        with pn.io.hold():
            recolor()
            refresh_compute_on()

    def projection() -> dict:
        """How the embedding is drawn now (regions.project)."""
        if is3d():
            return {"comps": [int(w.value) - 1 for w in (comp_x, comp_y, comp_z)],
                    "yaw": float(params.data["yaw"][0]), "pitch": float(params.data["pitch"][0])}
        return {"comps": [int(comp_x.value) - 1, int(comp_y.value) - 1]}

    if getattr(state, "embedding_regions", None) is None or state.embedding_regions.dataset is not ds:
        state.embedding_regions = regions_mod.Regions(ds, regions_mod.EMBEDDING_KIND)
    selections_panel = _SelectionsPanel(state, ds, fig, lasso, pan_tool, projected, outline_source, label_source,
                                        on_change=on_selections_change,
                                        add_field=lambda col: add_and_announce_field(col, True),
                                        color_by_genes=color_by_genes, get_key=lambda: view["key"],
                                        get_projection=projection,
                                        get_shown=lambda: shared_cells(),
                                        store=state.embedding_regions)
    state.embedding_regions.history = state.history

    # -- the tool column's tools (canvas_tools; the frame shows them) -----------------------
    tool_state = {"active": "pan"}
    tool_hooks = {"select": None, "refresh": None}  # set by the frame: pick a tool, recheck blocked ones
    rotating = {"on": False}

    def positions():
        """(obs rows drawn, where they're drawn now)."""
        if view["key"] is None:
            return None, None
        rows = shared_cells()
        rows = np.arange(n) if rows is None else np.asarray(rows)
        return rows, projected()[rows]

    canvas_tools = EmbeddingTools(SimpleNamespace(
        fig=fig, state=state, dataset=ds, history=state.history, regions=state.embedding_regions,
        panel=selections_panel, get_sample=lambda: None, positions=positions, recolor=lambda: recolor(),
        coords=lambda: view["key"], projection=projection, field_values=lambda: field_values(controls, adata),
        message=lambda text: shared_message(text), active_tool=lambda: tool_state["active"],
        here=lambda: selections_panel.here().items, is3d=is3d, set_rotate=lambda on: set_rotate(on),
        embedding_key=lambda: view["key"]))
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
        selections_panel.store.load_saved()  # (regions drawn on an embedding computed only now)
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
                if key.startswith(embeddings.UMAP_3D_KEY) and comps(key) >= 3:
                    dims.value = "3D"
            finally:
                syncing["on"] = False
            queue_flags()
            draw_positions()
            selections_panel.refresh()
            on_selections_change()

    syncing = {"on": False}

    def on_view_change(*events):
        if syncing["on"] or view["key"] is None:
            return
        with pn.io.hold():
            queue_flags()
            draw_positions()

    embed_select.param.watch(lambda e: e.new and show_embedding(e.new), "value")
    for w in (comp_x, comp_y, comp_z):
        w.param.watch(on_view_change, "value")

    def on_dims(event):
        comp_z.visible = turntable_box.visible = event.new == "3D"
        on_view_change()
        # The tool column: Rotate only in 3-D (and picked on switching to 3-D).
        if tool_hooks["select"] is not None:
            if event.new == "3D":
                tool_hooks["select"]("rotate")
            tool_hooks["refresh"]()
        canvas_tools.show_export_box()

    dims.param.watch(on_dims, "value")

    def set_rotate(on: bool):
        rotating["on"] = on
        queue_flags()

    flags_queued = {"on": False}

    def sync_flags():
        flags_queued["on"] = False
        flags = [{"mode": "rotate" if rotating["on"] else "other", "is3d": int(is3d())}]
        if params.tags != flags:
            params.tags = flags

    def queue_flags():
        """Sends the drag mode and whether the view is 3-D to the browser once, on the next
        tick, after every handler of a click has run. Writing them from each handler (several
        per click, e.g. 3D -> 2D) let the browser get the writes out of order and keep a stale
        one: 2-D drawn as 3-D, or 3-D that wouldn't turn."""
        doc = pn.state.curdoc
        if doc is None or doc.session_context is None:  # (no server session: e.g. in tests)
            sync_flags()
        elif not flags_queued["on"]:
            flags_queued["on"] = True
            doc.add_next_tick_callback(sync_flags)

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
    def refresh_compute_on():
        options = {_ALL_CELLS: _ALL_CELLS}
        for s in selections_panel.store.items:
            options[f"{s.name} ({len(s.cells):,} cells)"] = s.name
        keep = compute_on.value if compute_on.value in options.values() else _ALL_CELLS
        compute_on.options = options
        compute_on.value = keep

    def compute_kwargs(kind: str) -> tuple[dict, str]:
        """The chosen parameters for `kind` ("pca" / "umap" / "tsne"), and how to say them."""
        if kind == "pca":
            return {}, ""
        k = int(n_components.value)
        if kind == "tsne":
            k = min(k, embeddings.MAX_TSNE_COMPONENTS)
        kw = {"n_components": k, "n_pcs": int(n_pcs.value)}
        said = [f"{k} components", f"{kw['n_pcs']} PCs"]
        if kind == "umap":
            kw.update(n_neighbors=int(n_neighbors.value), min_dist=float(min_dist.value))
            said += [f"{kw['n_neighbors']} neighbors", f"min_dist {kw['min_dist']:g}"]
        else:
            kw["perplexity"] = float(perplexity.value)
            said.append(f"perplexity {kw['perplexity']:g}")
        return kw, ", ".join(said)

    async def compute(what: str, kind: str, func, *args):
        gene_filter = state.gene_filter.value
        kw, said = compute_kwargs(kind)
        name = compute_on.value if compute_on.value != _ALL_CELLS else None
        sel = selections_panel.store.get(name) if name else None
        if name and sel is None:
            compute_status.object = "That region no longer exists."
            return
        if sel is not None:
            kw.update(cells=np.sort(sel.cells), name=sel.name)
        kw["kept_only"] = kept_only.value
        scope = np.asarray(sel.cells) if sel is not None else None
        total = n if scope is None else len(scope)
        left = 0 if ds.left_out is None else int(ds.left_out.sum() if scope is None else ds.left_out[scope].sum())
        where = f" of {html.escape(sel.name)}" if sel is not None else ""
        if left and kept_only.value:
            whose = f"fit on the {total - left:,} kept cells{where}, the {left:,} left out placed in it"
        else:
            whose = f"the {total:,} cells{where}"
        try:
            async with busy.show(f"Computing {what}...", f"{whose}, {gene_filter.describe()}"
                                 + (f", {said}" if said else "")):
                key = await asyncio.to_thread(func, ds, *args, report=busy.step, gene_filter=gene_filter, **kw)
                await busy.step_now("Drawing it")
                refresh_embedding_options(select=key)
        except Exception as exc:
            print_exception()
            compute_status.object = f"<b>{html.escape(what)} failed:</b> {html.escape(str(exc))}"
            return
        compute_status.object = (f"Added <code>obsm['{html.escape(key)}']</code> ({whose}"
                                 + (f"; {said}" if said else "") + ")."
                                 + (" The other cells aren't part of it, so they aren't shown." if sel else ""))

    def compute_on_click(what: str, kind: str, func, *args):
        # A real coroutine function: Panel only awaits callbacks that are one (not a lambda returning one).
        async def handler(event):
            await compute(what, kind, func, *args)
        return handler

    pca_btn.on_click(compute_on_click("PCA", "pca", embeddings.compute_pca))
    umap_btn.on_click(compute_on_click("UMAP", "umap", embeddings.compute_umap))
    tsne_btn.on_click(compute_on_click("t-SNE", "tsne", embeddings.compute_tsne))

    def on_params_reset(event):
        with pn.io.hold():
            n_components.value = embeddings.N_COMPONENTS
            n_pcs.value, n_neighbors.value = embeddings.N_PCS_USED, embeddings.N_NEIGHBORS
            min_dist.value, perplexity.value = embeddings.MIN_DIST, embeddings.PERPLEXITY

    params_reset.on_click(on_params_reset)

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
    if own_controls:  # (otherwise the spatial view keeps the shared controls up to date)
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
        rerun_btn = pn.widgets.Button(
            name="Re-run cell typing", width=150, margin=(23, 5, 5, 5),
            description="Re-runs cell typing on an existing clustering, e.g. after editing marker sets on "
                        "the Cell types tab - no need to re-run Leiden.")
        rerun_row = pn.Column(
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
                                     f"on {len(ds.visible_cells()):,} cells, resolution {leiden_resolution.value:g}, "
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
        leiden_items = [pn.Row(leiden_resolution, leiden_btn, sizing_mode="stretch_width"), leiden_status]
        typing_items = [typing.layout, rerun_row, typing_results]

        async def prepare_typing():
            """Opening the frame's cell typing dialog: fetches the markers (first time only)."""
            if typing.enabled.value:
                try:
                    await typing.ensure_markers()
                except Exception as exc:
                    typing_results.object = f"<b>Cell typing unavailable:</b> {html.escape(str(exc))}"

        leiden_card = None if shared is not None else Collapsible(
            state.gene_filter.layout, typing.layout,
            pn.Row(leiden_resolution, leiden_btn, sizing_mode="stretch_width"),
            leiden_status, rerun_row, typing_results,
            title="Leiden clustering & cell types", collapsed=True,
        )
        if leiden_card is not None:
            leiden_card.param.watch(on_card_toggle, "collapsed")
            sidebar_cards.append(leiden_card)
    else:
        leiden_items, typing_items = [], []

        async def prepare_typing():
            pass

        def refresh_rerun_options():
            pass

    # -- layout ------------------------------------------------------------------------------
    if own_controls:
        controls.refresh_for_dataset()
        if ds.celltype_results:
            controls.refresh_field_options(list(ds.celltype_results.values())[-1].column, select=True)
    embedding_card = Collapsible(
        embed_select, dims, pn.Row(comp_x, comp_y, comp_z, margin=0),
        pn.pane.HTML("<b>Dragging on the plot</b>", margin=(6, 5, 0, 5), styles={"font-size": "13px"}),
        reset_btn, turntable_box,
        compute_heading,
        compute_on, kept_only_row,
        pn.Row(pca_btn, umap_btn, tsne_btn, sizing_mode="stretch_width", margin=0),
        compute_status, params_card, point_size, opacity,
        title="Embedding", collapsed=False,
    )
    if shared is None:
        controls.layout.min_height = _MIN_COLORING_HEIGHT
        sidebar = pn.Column(embedding_card, controls.layout, selections_panel.card, selections_panel.de_layout,
                            group_de.card, *sidebar_cards,
                            width=380, sizing_mode="stretch_height", scroll=True)
    queue_flags()
    refresh_compute_on()
    refresh_embedding_options()

    # -- saving the view as a figure (figure_export) -----------------------------------
    def known(obj, name):  # set by the browser once the plot is drawn; unset until then
        try:
            value = getattr(obj, name)
            return float(value) if value else None
        except Exception:
            return None

    def figure_spec() -> figure_export.FigureSpec | str:
        """What the canvas shows right now: the cells in view, as drawn (colors, point size),
        the legend for their colors and the selection outlines."""
        if view["key"] is None:
            return "No embedding to save yet."
        xr, yr = fig.x_range, fig.y_range
        ends = [known(r, a) for r in (xr, yr) for a in ("start", "end")]
        width, height = known(fig, "inner_width"), known(fig, "inner_height")
        if None in ends or not width or not height:
            return "The plot hasn't been drawn yet."
        x0, x1, y0, y1 = min(ends[:2]), max(ends[:2]), min(ends[2:]), max(ends[2:])
        data = source.data
        # Where the cells are drawn now: in 3-D, turned to the browser's last angles (the
        # browser turns source's x / y itself, without sending them back).
        xy = projected()
        x, y = xy[:, 0], xy[:, 1]
        keep = np.isfinite(x) & np.isfinite(y) & (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        px_per_unit = min(width / (x1 - x0), height / (y1 - y0))
        layer = figure_export.Layer(x[keep], y[keep], np.asarray(data["fill_color"])[keep], "Points",
                                    {"size": float(point_size.value), "px_per_unit": px_per_unit})
        spec = figure_export.FigureSpec((x0, x1, y0, y1), [layer], alpha=opacity.value, y_down=False,
                                        dark_expression=False)  # on white, as the tab shows the cells
        add_coloring(spec, controls, ds, [np.asarray(data["hv_code"])[keep]])
        spec.regions = selections_panel.figure_regions()
        return spec

    def turntable_job():
        """(spec, the cells' 3-D points, yaw, pitch) for a turntable video of the view shown
        now - every cell, not only those in view, as turning brings others in - or a message."""
        if view["key"] is None or not is3d() or view["points3"] is None:
            return "Switch to 3D to save a turntable video."
        spec = figure_spec()
        if isinstance(spec, str):
            return spec
        pts = view["points3"]
        finite = np.isfinite(pts).all(axis=1)
        data = source.data
        spec.layers = [figure_export.Layer(pts[finite, 0], pts[finite, 1], np.asarray(data["fill_color"])[finite],
                                           "Points", spec.layers[0].props)]
        spec.regions = []  # (outlines of a lasso drawn at one angle don't hold at others)
        add_coloring(spec, controls, ds, [np.asarray(data["hv_code"])[finite]])
        return spec, pts[finite].astype(np.float64), params.data["yaw"][0], params.data["pitch"][0]

    async def on_turntable(event):
        job = turntable_job()
        if isinstance(job, str):
            tt_status.object = html.escape(job)
            return
        spec, pts, yaw, pitch = job
        fmt, direction = tt_format.value, tt_direction.value
        extension, fps = figure_export.VIDEO_FORMATS[fmt], figure_export.VIDEO_FPS[fmt]
        n_frames = max(2, round(tt_seconds.value * fps))
        path = await ask_save_path(re.sub(r"[^\w.-]+", "_", figure_name() + "_turntable") + extension, busy)
        if not path:
            return
        if not path.lower().endswith(extension):
            path += extension

        def work():
            frames = figure_export.turntable_frames(spec, pts, yaw, pitch, direction, n_frames)
            figure_export.save_turntable(frames, path, fmt, fps, report=busy.step, n_frames=n_frames)

        try:
            async with busy.show("Saving the turntable video...", f"{n_frames} frames, {path}"):
                await asyncio.to_thread(work)
        except Exception as exc:
            print_exception()
            tt_status.object = f"<b>Couldn't save the video:</b> {html.escape(str(exc))}"
        else:
            tt_status.object = f"Saved <code>{html.escape(path)}</code>"

    tt_button.on_click(on_turntable)

    def figure_name() -> str:
        if controls.mode.value == "Field":
            what = controls.field_select.value or "cells"
        else:
            what = "_".join(nm for nm in controls.channel_names() if nm) or "expression"
        return "_".join([os.path.splitext(ds.name)[0], view["key"] or "embedding", what])

    def prepare_figure():
        spec = figure_spec()
        if isinstance(spec, str):
            return spec
        return (lambda path, fmt: figure_export.render(spec, path, fmt)), figure_name()

    save_fig_controls, save_fig_status = figure_save_controls(
        prepare_figure, busy,
        "Saves exactly what the plot shows now - same view, colors, selection outlines - as a figure with a legend",
    )
    header_row = [header, save_fig_controls]
    header_items = [save_fig_status]
    save_btn = save_status = None
    if own_clustering:  # (the Spatial tab has its own button for spatial data)
        save_btn, save_status = h5ad_save_controls(lambda: ds, lambda: state.pathways,
                                                   selections_panel.export_columns,
                                                   busy)
        header_row.append(save_btn)
        header_items.append(save_status)
    header_items.insert(0, pn.Row(*header_row, sizing_mode="stretch_width", margin=0))
    if shared is not None:
        framed_cells["get"] = shared_cells

        def show_sample():
            """Draws only the sample picked in the frame (all of them: every cell), less erased cells."""
            cells = shared_cells()
            if cells is None:
                shown_cells.booleans = None
            else:
                mask = np.zeros(n, dtype=bool)
                mask[cells] = True
                shown_cells.booleans = mask.tolist()
            refit_2d()
            canvas_tools.show_export_box()

        def on_erase():
            with pn.io.hold():
                state.embedding_regions.refresh_cells()
                show_sample()
                selections_panel.refresh_outlines()

        state.erase_listeners.append(on_erase)

        async def ensure_pca():
            """The view opens on a PCA: computed (all cells) the first time it's shown if the
            file has none."""
            if embeddings.pca_key(adata) is not None:
                return
            gene_filter = state.gene_filter.value
            try:
                async with busy.show("Computing a PCA...", f"{n:,} cells, {gene_filter.describe()}"):
                    key = await asyncio.to_thread(embeddings.compute_pca, ds, report=busy.step,
                                                  gene_filter=gene_filter)
                    await busy.step_now("Drawing it")
                    refresh_embedding_options(select=key)
            except Exception as exc:
                print_exception()
                compute_status.object = f"<b>PCA failed:</b> {html.escape(str(exc))}"

        first_shown = {"done": False}

        def set_active(active: bool):
            """The frame switched to (True) or away from this view."""
            activity["active"] = active
            if active and not first_shown["done"]:
                first_shown["done"] = True
                if embeddings.pca_key(adata) is None:
                    pn.state.execute(ensure_pca)
                with pn.io.hold():
                    show_sample()
                    if activity["stale"]:
                        activity["stale"] = False
                        recolor()

        show_sample()
        compute_row = pn.Row(pca_btn, umap_btn, tsne_btn, sizing_mode="stretch_width", margin=0)
        return SimpleNamespace(
            bokeh_pane=pn.pane.Bokeh(fig, sizing_mode="stretch_both"), header=header,
            embed_select=embed_select, dims=dims, comps=[comp_x, comp_y, comp_z],
            canvas_tools=canvas_tools, tool_state=tool_state, tool_hooks=tool_hooks,
            reset_btn=reset_btn, compute_items=[compute_heading, compute_on, kept_only_row, compute_row, compute_status, params_card],
            turntable_items=[tt_direction, tt_seconds, pn.Row(tt_format, tt_button, sizing_mode="stretch_width",
                                                              margin=0), tt_status],
            display_items=[point_size, opacity], selections_card=selections_panel.card,
            region_de=selections_panel.de_layout, export_regions=selections_panel.export_columns,
            controls=controls, group_de_card=group_de.card, leiden_items=leiden_items,
            typing_items=typing_items, prepare_typing=prepare_typing, save_h5ad_button=save_btn,
            save_h5ad_status=save_status,
            save_controls=save_fig_controls, save_status=save_fig_status, set_active=set_active,
            show_sample=show_sample, is3d=is3d, select_embedding=refresh_embedding_options,
        )
    plot_area = pn.Column(*header_items, pn.pane.Bokeh(fig, sizing_mode="stretch_both"),
                          sizing_mode="stretch_both", margin=0)
    return pn.Row(sidebar, plot_area, sizing_mode="stretch_both")


class _SelectionsPanel:
    """The Single cell view's Regions panel: regions lassoed on the embedding shown (regions.py,
    `coords` = its obsm key), and comparing them by differential expression (`de_layout`).
    `get_key`: () -> the embedding shown (None: none); `get_projection`: () -> how it's drawn
    now (regions.project); `get_shown`: () -> the cells drawn (None: all)."""

    def __init__(self, state, dataset, fig, lasso, pan_tool, projected, outline_source, label_source, on_change,
                 add_field, color_by_genes, get_key, get_projection, get_shown=lambda: None, store=None):
        self.state = state
        self.dataset = dataset
        self.store = store if store is not None else regions_mod.Regions(dataset, regions_mod.EMBEDDING_KIND)
        self.projected = projected
        self.get_key, self.get_projection, self.get_shown = get_key, get_projection, get_shown
        self.outline_source = outline_source
        self.label_source = label_source
        self._outlines: list[tuple[str, str, list]] = []  # (name, color, [(xs, ys), ...]) as drawn
        self.on_change = on_change
        self.add_field = add_field
        self.color_by_genes = color_by_genes
        self.store.listeners.append(self._changed)
        # (Regions are drawn with the tool column's Lasso / Polygon: canvas_tools.)
        self.layers = LayerList(
            on_action=self._on_layer, actions=["?Merge", "Delete", "Delete its cells"],
            multi_actions=["Delete", "Delete its cells"], margin=(4, 4),
            empty_text="No regions on this embedding yet: draw one with the Lasso or Polygon tool (left), "
                       "in 2-D or 3-D.")
        self.only_selected = pn.widgets.Checkbox(name="Gray out cells outside the regions", value=False,
                                                 margin=(6, 5, 2, 5))
        self.only_selected.param.watch(lambda e: self.on_change(), "value")
        self.show_outlines = pn.widgets.Checkbox(name="Show region outlines", value=True, margin=(2, 5, 2, 5))
        self.show_outlines.param.watch(lambda e: self.refresh_outlines(), "value")
        self.save_btn = pn.widgets.Button(name="Save as field", sizing_mode="stretch_width", margin=(5, 5),
                                          description="Adds this embedding's regions as a field to color by")
        self.save_btn.on_click(self._on_save)
        self.status = pn.pane.HTML("", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 5))
        self.comparison = pn.widgets.Select(name="Compare", options=list(_COMPARISONS), sizing_mode="stretch_width")
        self.sel_a = pn.widgets.Select(name="Region A", options=[], sizing_mode="stretch_width", visible=False)
        self.sel_b = pn.widgets.Select(name="Region B", options=[], sizing_mode="stretch_width", visible=False)
        self.method = pn.widgets.Select(name="Test", options=list(de.METHODS), sizing_mode="stretch_width")
        self.de_btn = pn.widgets.Button(name="Run differential expression", button_type="primary",
                                        sizing_mode="stretch_width", margin=(8, 5, 4, 5))
        self.last_btn = pn.widgets.Button(name="Show last results", button_type="light", visible=False,
                                          sizing_mode="stretch_width", margin=(0, 5, 4, 5))
        self.de_status = pn.pane.HTML("", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 5))
        self.comparison.param.watch(self._update_de_widgets, "value")
        self.de_btn.on_click(self._on_run_de)
        self.last_btn.on_click(lambda e: state.de_dialog.open())
        self._compared_first_two = False
        self.card = Collapsible(
            self.layers, self.only_selected, self.show_outlines, self.save_btn, self.status,
            title="Regions", collapsed=True,
        )
        # Comparing the regions: under the card on the single-cell page, in the Differential
        # expression dialog in the editor frame.
        self.de_layout = pn.Column(
            pn.pane.HTML("<b>Between regions on this embedding</b>", margin=(10, 5, 0, 5)),
            self.comparison, self.sel_a, self.sel_b, self.method, self.de_btn, self.last_btn, self.de_status,
            sizing_mode="stretch_width", margin=0)
        self.refresh()

    # -- used by the page ------------------------------------------------------------------
    def here(self) -> regions_mod.RegionView:
        """The regions on the embedding shown."""
        key = self.get_key()
        return self.store.in_coords(key) if key else regions_mod.RegionView(self.dataset, [])

    def mask_colors(self, colors: np.ndarray) -> np.ndarray:
        here = self.here()
        if not self.only_selected.value or not any(r.visible for r in here.items):
            return colors
        return np.where(here.mask(), colors, GRAY_RGBA).astype(np.uint32)

    def refresh_outlines(self):
        """Outlines each region's cells (those drawn: the sample shown) where they're drawn now
        (any components, 2-D or the 3-D view's current angle), named above its largest part."""
        self._outlines = []
        cut = set()
        here = self.here()
        if self.show_outlines.value and here.items:
            xy = self.projected()
            shown = self.get_shown()
            for r in here.items:
                if not r.visible:
                    continue
                cells = r.cells if shown is None else np.intersect1d(r.cells, shown, assume_unique=True)
                lines = embeddings.cell_outlines(xy, cells, fill_holes=not r.holes)
                if lines:
                    self._outlines.append((r.name, r.color, [(line[:, 0], line[:, 1]) for line in lines]))
                    if r.holes:
                        cut.add(r.name)
        xs, ys, colors, fills, labels = [], [], [], [], {"x": [], "y": [], "text": [], "color": []}
        for name, color, polygons in self._outlines:
            for pxs, pys in polygons:
                # A region with holes isn't tinted: a tinted hole would look filled.
                xs.append(pxs), ys.append(pys), colors.append(color), fills.append(0.0 if name in cut else 0.06)
            pxs, pys = max(polygons, key=lambda p: np.ptp(p[0]) * np.ptp(p[1]))
            labels["x"].append(float((pxs.min() + pxs.max()) / 2))
            labels["y"].append(float(pys.max()))
            labels["text"].append(name)
            labels["color"].append(color)
        set_outline_data((self.outline_source, {"xs": xs, "ys": ys, "color": colors, "fill": fills}),
                         (self.label_source, labels))

    def figure_regions(self) -> list[tuple[str, str, list]]:
        """The outlines as drawn, for figure_export."""
        return list(self._outlines)

    def export_columns(self) -> list[tuple]:
        """(regions, obs column) for each embedding with regions: what .h5ad export saves."""
        return self.store.export_sets()

    def refresh(self):
        here = self.here()
        items = here.items
        self.layers.items = [{"id": r.name, "name": r.name, "color": r.color, "visible": r.visible, "current": True,
                              "note": f"{len(r.cells):,} cells"} for r in items]
        self.layers.selected = [nm for nm in self.layers.selected if self.store.get(nm) is not None]
        self.save_btn.disabled = self.only_selected.disabled = not items
        key = self.get_key()
        if key:
            self.save_btn.name = f"Save as field '{self.store.field_name(key)}'"
        names = here.names()
        for w, default in ((self.sel_a, 0), (self.sel_b, 1)):
            w.options = names
            if w.value not in names:
                w.value = names[min(default, len(names) - 1)] if names else None
        if self.sel_a.value == self.sel_b.value and len(names) > 1:
            self.sel_b.value = next(x for x in names if x != self.sel_a.value)
        if len(names) > 1 and not self._compared_first_two:  # once, when the second one appears
            self._compared_first_two = True
            self.sel_a.value, self.sel_b.value = names[0], names[1]
            self.comparison.value = next(k for k, v in _COMPARISONS.items() if v == de.A_VS_B)
        self.refresh_outlines()
        self._update_de_widgets()

    # -- callbacks ---------------------------------------------------------------------------
    def _changed(self):
        with pn.io.hold():
            self.refresh()
            self.on_change()

    def _on_layer(self, action: str, ids: list, value):
        store = self.store
        if action == "rename" and ids:
            if not store.rename(ids[0], value):
                self.status.object = f"<b>{html.escape(str(value))}</b> is taken (or empty): name not changed."
                self.refresh()
        elif action == "color" and ids:
            store.set_color(ids[0], value)
        elif action == "visible" and ids:
            store.set_visible(ids[0], bool(value))
        elif action == "reorder":
            store.reorder(ids)
        elif action == "Delete":
            gone = set(ids)
            store.items = [r for r in store.items if r.name not in gone]
            store._changed("delete regions")
            self.status.object = f"Deleted {len(gone)} region{'s' if len(gone) != 1 else ''}."
        elif action == "Delete its cells":
            delete = getattr(self, "delete_cells", None)  # set by the view's canvas_tools
            if delete is not None and ids:
                self.status.object = delete(ids)
        elif action == "Merge":
            try:
                merged = store.merge(ids)
            except ValueError as exc:
                self.status.object = html.escape(str(exc))
                return
            if merged is not None:
                self.status.object = f"Merged into <b>{html.escape(merged.name)}</b>: {len(merged.cells):,} cells."

    def _on_save(self, event):
        key = self.get_key()
        if key is None:
            return
        here = self.here()
        col = self.store.field_name(key)
        adata = self.dataset.adata
        adata.obs[col] = here.as_field()
        adata.uns[f"{col}_colors"] = [r.color for r in here.items]
        self.add_field(col)
        self.status.object = f"Saved as the field <b>{col}</b>. Save again after changing the regions."

    def _update_de_widgets(self, *events):
        mode = _COMPARISONS[self.comparison.value]
        self.sel_a.visible = self.sel_b.visible = mode == de.A_VS_B
        needed = 1 if mode == de.VS_REST else 2
        k = len(self.here().items)
        self.de_btn.disabled = k < needed
        self.de_status.object = "" if k >= needed else (
            f"Draw {'a region' if needed == 1 else 'at least two regions'} on this embedding first.")

    def _comparisons(self) -> list[tuple]:
        mode = _COMPARISONS[self.comparison.value]
        here = self.here()
        if mode != de.VS_REST:
            return de.comparisons(here, mode, self.sel_a.value, self.sel_b.value)
        everyone = np.arange(self.dataset.adata.n_obs)
        return [(r.name, r.cells, "all other cells", np.setdiff1d(everyone, r.cells)) for r in here.items]

    async def _on_run_de(self, event):
        try:
            comparisons = self._comparisons()
        except ValueError as exc:
            self.de_status.object = html.escape(str(exc))
            return
        method = de.METHODS[self.method.value]
        results, errors = [], []
        busy = self.state.busy
        k = len(comparisons)
        try:
            async with busy.show("Comparing regions (differential expression)...",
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
    if (!params.tags[0].is3d) return;
    const d = src.data, X = d.e0, Y = d.e1, Z = d.e2, x = d.x, y = d.y;
    const ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
    for (let i = 0; i < X.length; i++) {
        x[i] = ca * X[i] + sa * Z[i];
        y[i] = sb * sa * X[i] + cb * Y[i] - sb * ca * Z[i];
    }
    src.change.emit();
    // The orientation graphic: where each of the X, Y, Z axes points now (as _gizmo_data).
    const dirs = [[ca, sb * sa], [0, cb], [sa, -sb * ca]];
    const g = {x0: [], y0: [], x1: [], y1: [], lx: [], ly: [], text: gizmo.data.text, color: gizmo.data.color};
    for (const [u, v] of dirs) {
        const len = Math.hypot(u, v);
        g.x0.push(__AT__); g.y0.push(__AT__);
        // An axis pointing (almost) at the viewer gets no arrow, only its label by the center.
        const shown = len > 0.15, k = (__LEN__ + 9) / len;
        g.x1.push(__AT__ + (shown ? u * __LEN__ : 0)); g.y1.push(__AT__ + (shown ? v * __LEN__ : 0));
        g.lx.push(shown ? __AT__ + u * k : __AT__ - 9); g.ly.push(shown ? __AT__ + v * k : __AT__ - 9);
    }
    gizmo.data = g;
}
""".replace("__AT__", str(_GIZMO_AT)).replace("__LEN__", str(_GIZMO_LEN))

def _gizmo_data(yaw: float, pitch: float) -> dict:
    """The orientation graphic's data for these angles: what _PROJECT_JS makes in the browser."""
    ca, sa, cb, sb = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    out = {k: [] for k in ("x0", "y0", "x1", "y1", "lx", "ly")}
    for u, v in ((ca, sb * sa), (0.0, cb), (sa, -sb * ca)):
        length = float(np.hypot(u, v))
        shown = length > 0.15  # an axis pointing (almost) at the viewer: only its label, at the center
        out["x0"].append(float(_GIZMO_AT))
        out["y0"].append(float(_GIZMO_AT))
        out["x1"].append(float(_GIZMO_AT + (u * _GIZMO_LEN if shown else 0.0)))
        out["y1"].append(float(_GIZMO_AT + (v * _GIZMO_LEN if shown else 0.0)))
        k = (_GIZMO_LEN + 9) / length if shown else 0.0
        out["lx"].append(float(_GIZMO_AT + u * k) if shown else _GIZMO_AT - 9.0)
        out["ly"].append(float(_GIZMO_AT + v * k) if shown else _GIZMO_AT - 9.0)
    return {**out, "text": ["X", "Y", "Z"], "color": _GIZMO_COLORS}


#: A click on the orientation graphic turns the 3-D view back to face the X-Y plane.
_GIZMO_TAP_JS = """
const p = params.data;
if (!params.tags[0].is3d) return;
const xr = fig.x_range, yr = fig.y_range;
const px = (cb_obj.x - xr.start) / (xr.end - xr.start) * fig.inner_width;
const py = (cb_obj.y - yr.start) / (yr.end - yr.start) * fig.inner_height;
if (Math.hypot(px - __AT__, py - __AT__) > __HIT__) return;
params.data = {...p, yaw: [0], pitch: [0]};
""".replace("__AT__", str(_GIZMO_AT)).replace("__HIT__", str(_GIZMO_HIT))

#: A drag in the Rotate mode (PHASE: start / move / end): turns the points live (hiding the
#: selection outlines meanwhile), and only sends the new angles to Python when the drag ends.
_DRAG_JS = """
const p = params.data, flags = params.tags[0];
if (flags.mode !== "rotate" || !flags.is3d) return;
const drags = window._svEmbedDrag || (window._svEmbedDrag = {});
if (PHASE === "start") {
    drags[params.id] = {sx: cb_obj.sx, sy: cb_obj.sy, yaw: p.yaw[0], pitch: p.pitch[0], now: null};
    return;
}
const d = drags[params.id];
if (d == null) return;
// The selection outlines are hidden while turning; Python redraws them for the new angle.
for (const r of outlines) r.visible = PHASE === "end";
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
