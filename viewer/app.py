"""Assembles the landing page and the tabbed main viewer, and wires the transition
between them."""
from __future__ import annotations

import weakref

import panel as pn

from . import session_log, shortcuts
from . import alignment, cache, canvas_tools, cell_keys, dialog, layer_list, themes
from .alignment_page import build_alignment_page
from .busy_overlay import BusyOverlay
from .de_dialog import DEDialog
from .html_export_dialog import HtmlExportDialog
from .hvg_controls import HVGControls
from .embedding_page import build_embedding_page
from .celltype_controls import CellTypingControls
from .error_dialog import build_error_dialog
from .cell_filter_controls import CellFilterControls
from .gene_filter_controls import GeneFilterControls
from .hex_filter_controls import HexFilterControls
from .landing import build_landing
from .settings_dialog import SettingsDialog
from .shell import build_shell
from .markers_page import build_markers_page
from .pathways_page import build_pathways_page
from .spatial_page import build_spatial_page
from .state import AppState
from .version import print_exception

# Each browser tab (Bokeh document) shows uncaught errors in its own error dialog.
# pn.config.exception_handler is global, so it dispatches on the document whose callback raised.
_error_handlers: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _dispatch_error(exc: BaseException):
    handler = _error_handlers.get(pn.state.curdoc) if pn.state.curdoc is not None else None
    if handler is not None:
        handler(exc)
    else:
        print_exception(exc)




def build() -> pn.viewable.Viewable:
    # tabulator: the Cell types tab's editable table needs its JS loaded up front;
    # codeeditor: the Interactive code console's editor (Ace);
    # notifications: tells the user when a file dialog can't be opened (viewer.file_picker)
    pn.extension("tabulator", "codeeditor", notifications=True)
    # Tooltips near the right edge open leftwards (served by cli.main's static_dirs)
    pn.config.js_files = {**pn.config.js_files, "sv_tooltip_flip": "/sv-static/tooltip_flip.js"}
    # Before anything is made: components take the theme's design when they're created.
    themes.apply(cache.get_setting("theme"))
    state = AppState()
    state.busy = BusyOverlay()
    state.de_dialog = DEDialog(state.busy)
    state.html_export = HtmlExportDialog(state.busy)
    state.celltyping = CellTypingControls(state.busy)
    state.gene_filter = GeneFilterControls()
    state.hex_filter = HexFilterControls()
    state.cell_filter = CellFilterControls(state)
    state.hvg = HVGControls(state)  # (listens to the gene filter from here on)
    state.settings_dialog = SettingsDialog()
    root = pn.Column(sizing_mode="stretch_both")
    # What's listening before the viewer's tabs are built: a rebuild drops what the old tabs added.
    listener_lists = [state.pathway_listeners, state.field_listeners, state.celltype_listeners,
                      state.alignment_listeners, state.image_listeners, state.gene_filter.listeners,
                      state.hex_filter.listeners]
    baseline = {}

    def show_viewer():
        session_log.action("open viewer")
        if baseline:  # rebuilt (e.g. samples were added): the old tabs are let go
            for lst in listener_lists:
                del lst[baseline[id(lst)]:]
        else:
            baseline.update({id(lst): len(lst) for lst in listener_lists})
        ds = state.spatial
        state.history.clear()  # (undo steps of an earlier build point at its widgets)
        canvas_tools.restore_hidden(ds)  # cells erased with the Eraser before
        if ds.is_spatial:
            # Before anything is drawn or any saved region is placed: they're in the aligned coordinates.
            alignment.restore_from_cache(ds)
            # Dialogs now; built up front, as the tabs were: they listen for changes made on the canvas.
            tools = {"Pathways": build_pathways_page(state), "Cell types": build_markers_page(state),
                     "Align image": build_alignment_page(state)}
            # The cells on their embeddings too (or the hexagons, when the load page pooled the
            # spots into hexagons: they're the obs then). Not when hexagons are only built for
            # the analysis: those stand in for the spots everywhere. Built the first time it's opened.
            single_cell = None
            if ds.analysis_width is None:
                single_cell = lambda shared: build_embedding_page(state, shared)  # noqa: E731
            root.sizing_mode = "stretch_both"
            root.styles = {"position": "relative"}
            root[:] = [build_shell(build_spatial_page(state), state, single_cell, tools)]
            return
        # Single-cell data: no positions, so only the Single cell view, and no Align image.
        tools = {"Pathways": build_pathways_page(state), "Cell types": build_markers_page(state)}
        root.sizing_mode = "stretch_both"
        root.styles = {"position": "relative"}
        root[:] = [build_shell(None, state, lambda shared: build_embedding_page(state, shared), tools)]

    state.rebuild_viewer = show_viewer
    landing = build_landing(state, on_ready=show_viewer)
    root.sizing_mode = "stretch_width"
    root[:] = [landing]

    # Any uncaught exception in a widget/button callback - anywhere in the app -
    # shows this instead of leaving the page silently frozen; closing it exits the
    # process, since a callback failing partway through is treated as unrecoverable.
    error_overlay, show_error = build_error_dialog()
    if pn.state.curdoc is not None:
        _error_handlers[pn.state.curdoc] = show_error
    pn.config.exception_handler = _dispatch_error

    return pn.Column(root, dialog.preload(), layer_list.preload(), cell_keys.preload(), shortcuts.preload(), state.de_dialog.layout, state.html_export.layout, state.settings_dialog.layout,
                     state.busy.layout, error_overlay, sizing_mode="stretch_both")
