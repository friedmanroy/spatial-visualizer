"""Analysis -> Interactive code: a notebook-like Python console on the data the viewer shows
(plans/interactive-code.md, phase 1). The running is done by console_engine; this is the panel.

Each cell runs in a worker thread. Meanwhile the dialog is modal (its backdrop keeps the canvas
from being used while the code may be changing `adata`) and Stop is offered. Afterwards the obs
columns the cell added, changed or deleted are handed to `on_fields`, which offers them for
coloring, and the rest of what it changed (.X, obsm...) to `on_changes`.
"""
from __future__ import annotations

import asyncio
import html

import panel as pn

from . import console_engine as engine_mod
from . import session_log, themes
from .version import print_exception
from .color_controls import HINT_STYLE
from .state import SPATIAL_KEYS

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
    `on_changes(changes)`: brings the viewer up to date with what a cell changed
    (console_engine.Changes); `set_modal(bool)`: makes the dialog modal while a cell runs."""

    def __init__(self, state, on_changes, set_modal):
        self.state, self.on_changes, self.set_modal = state, on_changes, set_modal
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
        self.package = pn.widgets.TextInput(placeholder="Package(s) to install, e.g. squidpy", width=230,
                                            margin=(5, 2, 5, 12))
        self.install_btn = pn.widgets.Button(name="Install", width=70,
                                             description="Installs the package(s) for use in this console "
                                                         "(as %pip install ... in a cell)")
        self.package_info = pn.widgets.TooltipIcon(
            value="Packages are installed with uv into the app's cache folder (cache/user-packages), so app "
                  "updates keep them. They're limited to the versions of the packages the app runs on: one "
                  "needing other versions isn't installed. In a cell: %pip install <package>, "
                  "%pip uninstall <package>, %pip list.", margin=(8, 0, 0, 0))
        self.status = pn.pane.HTML("", margin=(10, 6, 0, 6), styles=HINT_STYLE)
        self.info = pn.widgets.TooltipIcon(value=" ", margin=(8, 0, 0, 0))
        self.names = pn.pane.HTML("", sizing_mode="stretch_width", margin=(2, 6), styles=HINT_STYLE)
        self.cells = pn.Column(sizing_mode="stretch_both", scroll=True, margin=(4, 5), min_height=120,
                               auto_scroll_limit=100000)
        self.run_btn.on_click(self._on_run)
        self.install_btn.on_click(self._on_install)
        self.stop_btn.on_click(self._on_stop)
        self.clear_btn.on_click(lambda e: self.cells.clear())
        self.layout = pn.Column(
            pn.Row(self.run_btn, self.stop_btn, self.clear_btn, self.package, self.install_btn, self.package_info,
                   self.status, pn.Spacer(sizing_mode="stretch_width"), self.info, margin=0),
            self.names, self.editor, self.cells, sizing_mode="stretch_both", margin=0)
        self._listening = None
        self.layers_note = ""  # what reading the file's layers gave (for the (?) text)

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
        if not ds.layers_read:
            ds.layers_read = True
            pn.state.execute(self._read_layers)

    async def _read_layers(self):
        """Reads the files' layers into adata.layers (once per dataset): the viewer itself
        reads only .X. Pooled into the same hexagons as .X when the spots were pooled."""
        from . import layers as layers_mod
        ds = self._dataset()
        sources = ds.layer_sources
        if sources is None:
            self.layers_note = ("The file's layers aren't read: the samples changed since the file was "
                                "opened (samples added or deleted).")
            self.info.value = self._info_text(ds)
            return
        names = [n for n in await asyncio.to_thread(layers_mod.available, sources) if n not in ds.adata.layers]
        if not names:
            self.info.value = self._info_text(ds)
            return
        try:
            async with self.state.busy.show("Reading the file's layers for the code console"):
                read = await asyncio.to_thread(layers_mod.read_layers, sources, ds.adata.var_names, ds.adata.n_obs,
                                               self.state.busy.step)
        except Exception as exc:
            print_exception()
            self.layers_note = f"The file's layers couldn't be read: {exc}"
        else:
            for name, X in read.items():
                ds.adata.layers[name] = X
            size = sum(layers_mod.nbytes(X) for X in read.values())
            pooled = " (pooled into the hexagons, as .X)" if ds.pooled_from is not None else ""
            self.layers_note = (f"Layers read from the file{pooled}: {', '.join(read)}. They take "
                                f"{size / 1e6:,.0f} MB of memory.")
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
        layer_names = [str(k) for k in ds.adata.layers.keys() if k is not None]
        if layer_names:
            parts.append("layers: " + ", ".join(f"<code>{html.escape(k)}</code>" for k in layer_names))
        if self._raw_counts(ds) is not None:
            parts.append("<code>raw_counts</code>")
        self.names.object = " · ".join(parts)

    def _info_text(self, ds) -> str:
        lines = ["Python run on the data the viewer shows, bound as adata. Variables stay from cell to "
                 "cell. What a cell changes shows as soon as it ends: new or changed adata.obs columns can "
                 "be colored by, new embeddings in adata.obsm can be shown in the Single cell view, and "
                 "genes are redrawn from a changed adata.X."]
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
        if self.layers_note:
            lines.append(self.layers_note)
        lines.append(f"Drawn regions are obs columns reg_<name> (True inside). obs['{engine_mod.VIS_CELLS}']: "
                     f"the cells the viewer shows (not erased or removed by the Cell filter). "
                     f"var['{engine_mod.VIS_GENES}']: the genes not left out by the Gene filter or as "
                     "background genes. Filtering never removes rows from adata. These columns are made "
                     "afresh before each cell; to keep an edited one, copy it to a new name.")
        lines.append("Changing the number of cells or genes, or the shape of .X or a layer, isn't kept: "
                     "adata goes back to how it was before the cell. Nor are changes to the column "
                     "splitting the samples or to obsm['spatial'] (copy them to a new name to change them).")
        return "\n\n".join(lines)

    # ---------------------------------------------------------------- running
    async def _on_run(self, event=None):
        await self._run_code(self.editor.value or "")

    async def _on_install(self, event=None):
        names = (self.package.value or "").strip()
        if names and not self.running:
            self.package.value = ""
            await self._run_code(f"%pip install {names}")

    async def _run_code(self, code: str):
        ds = self._dataset()
        if self.running or not code.strip() or ds is None:
            return
        session_log.action("interactive code: run cell\n" + code)
        self.running = True
        self.run_btn.disabled = self.install_btn.disabled = True
        self.stop_btn.disabled = False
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
                                                      visible, hidden_genes, (ds.sample_col,) if ds.sample_col else (),
                                                      SPATIAL_KEYS)
        finally:
            self.running = False
            self.set_modal(False)
            self.run_btn.disabled = self.install_btn.disabled = False
            self.stop_btn.disabled = True
        with pn.io.hold():
            self._show_cell(code, result)
            self.status.object = "" if result.ok else ("Stopped." if result.interrupted else "Finished with an error.")
            if changes.any:
                self.on_changes(changes)
                self.status.object += " " + html.escape(changes.describe())
            self._refresh_names()

    def _on_stop(self, event=None):
        if self.running and self.engine.interrupt():
            self.status.object = "Stopping…"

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
