"""Analysis -> Interactive code: a notebook-like Python console on the data the viewer shows
(plans/interactive-code.md, phase 1). The running is done by console_engine; this is the panel.

Each cell runs in a worker thread. Meanwhile the dialog is modal (its backdrop keeps the canvas
from being used while the code may be changing `adata`) and Stop is offered. Afterwards the obs
columns the cell added, changed or deleted are handed to `on_fields`, which offers them for
coloring.
"""
from __future__ import annotations

import asyncio
import html

import panel as pn

from . import console_engine as engine_mod
from . import session_log, themes
from .color_controls import HINT_STYLE

#: figures are shown this wide (px)
_FIGURE_WIDTH = 460
#: cells kept in the panel (the oldest go first; their variables stay)
_MAX_CELLS = 50
_CODE_STYLE = ("margin:0;padding:6px 8px;border-radius:4px;background:var(--sv-surface);font-size:12px;"
               "white-space:pre-wrap;word-break:break-word;font-family:ui-monospace,Menlo,Consolas,monospace")
_TEXT_STYLE = ("margin:2px 0 0 0;padding:2px 8px;font-size:12px;white-space:pre-wrap;word-break:break-word;"
               "font-family:ui-monospace,Menlo,Consolas,monospace;max-height:420px;overflow:auto")


class CodeConsole:
    """`layout`: the panel; `shown()`: call when its dialog opens. `state`: the AppState;
    `on_fields(added_or_changed, removed)`: offers obs columns a cell changed for coloring;
    `set_modal(bool)`: makes the dialog modal while a cell runs."""

    def __init__(self, state, on_fields, set_modal):
        self.state, self.on_fields, self.set_modal = state, on_fields, set_modal
        self.engine = engine_mod.Engine()
        self.running = False
        self.editor = pn.widgets.CodeEditor(value="", language="python", sizing_mode="stretch_width", height=150,
                                            theme="tomorrow_night" if themes.current().dark else "chrome",
                                            soft_tabs=True, print_margin=False, margin=(4, 5))
        self.run_btn = pn.widgets.Button(name="Run", button_type="primary", width=80,
                                         description="Runs the code above on adata")
        self.stop_btn = pn.widgets.Button(name="Stop", width=70, disabled=True,
                                          description="Stops the running code (when it next runs Python, "
                                                      "not in the middle of a long numpy / scanpy step)")
        self.clear_btn = pn.widgets.Button(name="Clear output", button_type="light", width=110,
                                           description="Removes the cells shown below; variables are kept")
        self.status = pn.pane.HTML("", margin=(10, 6, 0, 6), styles=HINT_STYLE)
        self.info = pn.widgets.TooltipIcon(value=" ", margin=(8, 0, 0, 0))
        self.names = pn.pane.HTML("", sizing_mode="stretch_width", margin=(2, 6), styles=HINT_STYLE)
        self.cells = pn.Column(sizing_mode="stretch_both", scroll=True, margin=(4, 5), min_height=120,
                               auto_scroll_limit=100000)
        self.run_btn.on_click(self._on_run)
        self.stop_btn.on_click(self._on_stop)
        self.clear_btn.on_click(lambda e: self.cells.clear())
        self.layout = pn.Column(
            pn.Row(self.run_btn, self.stop_btn, self.clear_btn, self.status, pn.Spacer(sizing_mode="stretch_width"),
                   self.info, margin=0),
            self.names, self.editor, self.cells, sizing_mode="stretch_both", margin=0)
        self._listening = None

    # ---------------------------------------------------------------- what's provided
    def _dataset(self):
        return self.state.spatial

    def _region_sets(self, ds) -> list[list]:
        sets = []
        for store in (self.state.regions, self.state.embedding_regions):
            if store is not None and store.dataset is ds and store.items:
                sets.append(list(store.items))
        return sets

    def _raw_counts(self, ds):
        """The raw counts when the app normalized .X itself (so they aren't in adata), else None."""
        return ds.counts if ds.counts is not None and ds.normalized_spots else None

    def shown(self):
        """Brings the names list and the (?) text up to date (the dialog just opened)."""
        ds = self._dataset()
        if ds is None:
            return
        store = self.state.regions
        if store is not None and self._listening is not store:
            store.listeners.append(self._refresh_names)
            self._listening = store
        self._refresh_names()
        self.info.value = self._info_text(ds)

    def _refresh_names(self, *_):
        ds = self._dataset()
        if ds is None:
            return
        regions = engine_mod.region_columns(ds.adata, self._region_sets(ds))
        parts = ["<b>adata</b>"]
        if regions:
            parts.append("regions: " + ", ".join(f"<code>{html.escape(col)}</code>" for _, col in regions))
        else:
            parts.append("regions: none drawn")
        parts.append(f"<code>obs['{engine_mod.VIS_CELLS}']</code>, <code>var['{engine_mod.VIS_GENES}']</code>")
        if self._raw_counts(ds) is not None:
            parts.append("<code>raw_counts</code>")
        self.names.object = " · ".join(parts)

    def _info_text(self, ds) -> str:
        lines = ["Python run on the data the viewer shows, bound as adata. Variables stay from cell to "
                 "cell. New or changed adata.obs columns can be colored by as soon as the cell ends."]
        if ds.counts is not None and ds.normalized_spots:
            lines.append("adata.X holds the values the app log-normalized (normalize_total + log1p). "
                         "The raw counts are in raw_counts (cells x genes, same order as adata).")
        elif ds.counts is not None:
            lines.append("adata.X holds raw counts: this sample is too large to normalize cell by cell, so "
                         "the app normalizes only the hexagons it pools.")
        else:
            lines.append("adata.X holds the values as the file gave them (the app didn't normalize them).")
        if ds.pooled_from is not None:
            lines.append(f"The spots were pooled into hexagons on loading: each row of adata is a hexagon "
                         f"(from {ds.pooled_from:,} spots in all), not a spot.")
        lines.append(f"Drawn regions are obs columns reg_<name> (True inside). obs['{engine_mod.VIS_CELLS}']: "
                     f"the cells the viewer shows (not erased or removed by the Cell filter). "
                     f"var['{engine_mod.VIS_GENES}']: the genes not left out by the Gene filter or as "
                     "background genes. Filtering never removes rows from adata. These columns are made "
                     "afresh before each cell; to keep an edited one, copy it to a new name.")
        lines.append("Changing the number of cells or genes, or the shape of .X or a layer, isn't kept: "
                     "adata goes back to how it was before the cell.")
        return "\n\n".join(lines)

    # ---------------------------------------------------------------- running
    async def _on_run(self, event=None):
        code = self.editor.value or ""
        ds = self._dataset()
        if self.running or not code.strip() or ds is None:
            return
        session_log.action("interactive code: run cell\n" + code)
        self.running = True
        self.run_btn.disabled, self.stop_btn.disabled = True, False
        self.status.object = "Running…"
        self.set_modal(True)
        ns = self.engine.namespace
        raw = self._raw_counts(ds)
        if raw is not None:
            ns["raw_counts"] = raw
        else:
            ns.pop("raw_counts", None)
        visible = ds.visible_cells() if ds.left_out is not None else None
        try:
            hidden_genes = ds.background_mask()
        except Exception:
            hidden_genes = None
        try:
            result, changes = await asyncio.to_thread(self.engine.run_on, ds.adata, code, self._region_sets(ds),
                                                      visible, hidden_genes, (ds.sample_col,) if ds.sample_col else ())
        finally:
            self.running = False
            self.set_modal(False)
            self.run_btn.disabled, self.stop_btn.disabled = False, True
        with pn.io.hold():
            self._show_cell(code, result)
            self.status.object = "" if result.ok else ("Stopped." if result.interrupted else "Finished with an error.")
            if changes.any:
                self.on_fields(changes.obs_added + changes.obs_changed, changes.obs_removed)
                self.status.object += " " + self._describe(changes)
            self._refresh_names()

    def _on_stop(self, event=None):
        if self.running and self.engine.interrupt():
            self.status.object = "Stopping…"

    @staticmethod
    def _describe(changes) -> str:
        parts = []
        for label, cols in (("added", changes.obs_added), ("changed", changes.obs_changed),
                            ("removed", changes.obs_removed)):
            if cols:
                shown = ", ".join(cols[:4]) + (f" (+{len(cols) - 4})" if len(cols) > 4 else "")
                parts.append(f"{label} {shown}")
        return html.escape("obs: " + "; ".join(parts) + ".")

    def _show_cell(self, code: str, result):
        items = [pn.pane.HTML(f"<pre style='{_CODE_STYLE}'>{html.escape(code.rstrip())}</pre>",
                              sizing_mode="stretch_width", margin=(6, 0, 0, 0))]
        for out in result.outputs:
            if out.kind == "png":
                items.append(pn.pane.PNG(out.data, width=_FIGURE_WIDTH, margin=(2, 8)))
            elif out.kind == "html":
                items.append(pn.pane.HTML(f"<div style='font-size:12px;max-height:420px;overflow:auto'>{out.data}</div>",
                                          sizing_mode="stretch_width", margin=(2, 8)))
            else:
                color = "color:var(--sv-danger, #c0392b);" if out.kind == "error" else ""
                items.append(pn.pane.HTML(f"<pre style='{_TEXT_STYLE}{color}'>{html.escape(str(out.data))}</pre>",
                                          sizing_mode="stretch_width", margin=0))
        self.cells.append(pn.Column(*items, sizing_mode="stretch_width", margin=0))
        while len(self.cells) > _MAX_CELLS:
            self.cells.pop(0)
