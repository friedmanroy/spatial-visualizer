"""Analysis -> Interactive code: a notebook-like Python console on the data the viewer shows
(plans/interactive-code.md). The running is done by console_engine; this is the panel.

A notebook of cells, as in Jupyter: each has its own editor and output and can be run again;
Shift+Enter runs a cell and moves to the next (cell_keys), Ctrl/Cmd+Enter runs it and stays. Runs
asked for while one is going wait their turn. Each cell runs in a worker thread. Meanwhile the dialog is modal (its backdrop keeps the canvas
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
from .cell_keys import CELL_CLASS, CellKeys
from .state import SPATIAL_KEYS

#: figures are shown this wide (px)
_FIGURE_WIDTH = 460
LIVE_PERIOD_MS = 250  # how often a running cell's output is shown
#: a cell's editor grows with its code, from this many lines to at most this many (then scrolls)
_MIN_LINES, _MAX_LINES = 3, 30
#: px per line of the editor, and for its padding
_LINE_PX, _PAD_PX = 17, 10
_LABEL_STYLE = {"font-size": "12px", "color": "var(--sv-text-muted)",
                "font-family": "ui-monospace,Menlo,Consolas,monospace", "text-align": "right"}
_TEXT_STYLE = ("margin:2px 0 0 0;padding:2px 8px;font-size:12px;white-space:pre-wrap;word-break:break-word;"
               "font-family:ui-monospace,Menlo,Consolas,monospace;max-height:420px;overflow:auto")


def region_sets(state, ds) -> list[list]:
    """The drawn regions (spatial, embedding) of `ds`, for the reg_ columns."""
    sets = []
    for store in (state.regions, state.embedding_regions):
        if store is not None and store.dataset is ds and store.items:
            sets.append(list(store.items))
    return sets


def raw_counts(ds):
    """The raw counts when the app normalized .X itself (so they aren't in adata), else None."""
    return ds.counts if ds.counts is not None and ds.normalized_spots else None


def run_kwargs(state, ds, namespace: dict) -> dict:
    """Engine.run_on's arguments for running code on `ds` (the console's cells, plugins): the
    regions, visible cells and genes, and what the viewer can't do without. Puts raw_counts in
    `namespace` (or takes it out)."""
    raw = raw_counts(ds)
    if raw is not None:
        namespace["raw_counts"] = raw
    else:
        namespace.pop("raw_counts", None)
    visible = ds.visible_cells() if ds.left_out is not None else None
    try:
        hidden_genes = ds.background_mask()
    except Exception:
        hidden_genes = None
    return dict(region_sets=region_sets(state, ds), visible_cells=visible, hidden_genes=hidden_genes,
                protected=(ds.sample_col,) if ds.sample_col else (), protected_obsm=SPATIAL_KEYS)


class CodeConsole:
    """`layout`: the panel; `shown()`: call when its dialog opens. `state`: the AppState;
    `on_changes(changes)`: brings the viewer up to date with what a cell changed
    (console_engine.Changes); `set_modal(bool)`: makes the dialog modal while a cell runs."""

    def __init__(self, state, on_changes, set_modal):
        self.state, self.on_changes, self.set_modal = state, on_changes, set_modal
        self.engine = engine_mod.Engine()
        self.run_all_btn = pn.widgets.Button(name="Run all", button_type="primary", width=80,
                                             description="Runs every cell, top to bottom (stops at an error)")
        self.stop_btn = pn.widgets.Button(name="Stop", width=70, disabled=True,
                                          description="Stops the running code (when it next runs Python, "
                                                      "not in the middle of a long numpy / scanpy step) and the "
                                                      "cells waiting to run")
        self.add_btn = pn.widgets.Button(name="+ Cell", button_type="light", width=70,
                                         description="Adds an empty cell at the end")
        self.clear_btn = pn.widgets.Button(name="Clear outputs", button_type="light", width=110,
                                           description="Clears every cell's output; variables are kept")
        self.package = pn.widgets.TextInput(placeholder="Package(s) to install, e.g. squidpy", width=220,
                                            margin=(5, 2, 5, 12))
        self.install_btn = pn.widgets.Button(name="Install", width=70,
                                             description="Installs the package(s) for use in this console "
                                                         "(as %pip install ... in a new cell)")
        self.reset_btn = pn.widgets.Button(name="Reset packages…", button_type="light", width=125,
                                           description="Removes every package installed from this console "
                                                       "(click again to confirm)")
        self._reset_armed = False
        self.package_info = pn.widgets.TooltipIcon(
            value="Packages are installed with uv into the app's cache folder (cache/user-packages), so app "
                  "updates keep them. They're limited to the versions of the packages the app runs on: one "
                  "needing other versions isn't installed. In a cell: %pip install <package> (or !pip "
                  "install <package>), %pip uninstall <package>, %pip list. If installed packages stop "
                  "working together, Reset packages (or %pip reset -y) removes them all.", margin=(8, 0, 0, 0))
        self.status = pn.pane.HTML("", margin=(10, 6, 0, 6), styles=HINT_STYLE)
        self.info = pn.widgets.TooltipIcon(value=" ", margin=(8, 0, 0, 0))
        self.names = pn.pane.HTML("", sizing_mode="stretch_width", margin=(10, 6, 0, 6), styles=HINT_STYLE)
        self.cell_column = pn.Column(sizing_mode="stretch_both", scroll=True, margin=(4, 5), min_height=120)
        self.cells: list[_Cell] = []
        self._next_id = 1
        self.count = 0  # cells run so far (the [n] labels)
        self._queue: list[tuple] = []  # (cell, code, advance) waiting to run
        self.keys = CellKeys(on_run=self._on_key)
        self.run_all_btn.on_click(self._on_run_all)
        self.install_btn.on_click(self._on_install)
        self.reset_btn.on_click(self._on_reset)
        self.stop_btn.on_click(self._on_stop)
        self.add_btn.on_click(lambda e: self.keys.focus(self.add_cell().id))
        self.clear_btn.on_click(self._on_clear)
        self.layout = pn.Column(
            pn.Row(self.run_all_btn, self.stop_btn, self.add_btn, self.clear_btn, self.status,
                   pn.Spacer(sizing_mode="stretch_width"), self.info, margin=0),
            pn.Row(self.names, self.package, self.install_btn, self.reset_btn, self.package_info, margin=0,
                   sizing_mode="stretch_width"),
            self.cell_column, self.keys, sizing_mode="stretch_both", margin=0)
        self.add_cell()
        self._listening = None
        self.layers_note = ""  # what reading the file's layers gave (for the (?) text)

    # ---------------------------------------------------------------- what's provided
    def _dataset(self):
        return self.state.spatial

    def _region_sets(self, ds) -> list[list]:
        return region_sets(self.state, ds)

    def _raw_counts(self, ds):
        return raw_counts(ds)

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

    # ---------------------------------------------------------------- cells
    def add_cell(self, code: str = "", after: "_Cell | None" = None) -> "_Cell":
        """A new cell, at the end or right after `after`."""
        cell = _Cell(self, self._next_id, code)
        self._next_id += 1
        at = self.cells.index(after) + 1 if after in self.cells else len(self.cells)
        self.cells.insert(at, cell)
        self.cell_column.insert(at, cell.layout)
        return cell

    def delete_cell(self, cell: "_Cell"):
        if cell not in self.cells or any(q[0] is cell for q in self._queue):
            return
        i = self.cells.index(cell)
        self.cells.pop(i)
        self.cell_column.pop(i)
        if not self.cells:
            self.add_cell()

    def _on_clear(self, event=None):
        with pn.io.hold():
            for cell in self.cells:
                cell.clear()
                if cell is not self._running_cell:
                    cell.label.object = "[ ]"

    # ---------------------------------------------------------------- running
    _running_cell = None

    def _on_key(self, cell_id: str, code: str, advance: bool):
        cell = next((c for c in self.cells if str(c.id) == cell_id), None)
        if cell is not None:
            cell.set_code(code)  # (the editor's text as typed, not yet sent over)
            self.request(cell, advance=advance)

    async def _on_run_all(self, event=None):
        for cell in list(self.cells):
            self.request(cell, stop_on_error=True)

    async def _on_install(self, event=None):
        names = (self.package.value or "").strip()
        if names:
            self.package.value = ""
            last = self.cells[-1]
            cell = last if not last.code().strip() else self.add_cell()
            cell.set_code(f"%pip install {names}")
            self.request(cell)

    async def _on_reset(self, event=None):
        """First click: asks to click again (for a few seconds); second: runs %pip reset -y in a cell."""
        if not self._reset_armed:
            self._reset_armed = True
            self.reset_btn.param.update(name="Click to confirm", button_type="danger")

            async def disarm():
                await asyncio.sleep(5)
                if self._reset_armed:
                    self._reset_armed = False
                    self.reset_btn.param.update(name="Reset packages…", button_type="light")

            pn.state.execute(disarm)
            return
        self._reset_armed = False
        self.reset_btn.param.update(name="Reset packages…", button_type="light")
        last = self.cells[-1]
        cell = last if not last.code().strip() else self.add_cell()
        cell.set_code("%pip reset -y")
        self.request(cell)

    def request(self, cell: "_Cell", advance: bool = False, stop_on_error: bool = False):
        """Runs the cell (after those already waiting). `advance`: then the cursor moves to the next
        cell, a new one after the last."""
        if advance:
            i = self.cells.index(cell)
            nxt = self.cells[i + 1] if i + 1 < len(self.cells) else self.add_cell()
            self.keys.focus(nxt.id)
        if not cell.code().strip():
            return
        self._queue.append((cell, stop_on_error))
        cell.label.object = "[*]"
        if self._running_cell is None:
            pn.state.execute(self._work)

    async def _work(self):
        """Runs the waiting cells one after another."""
        try:
            while self._queue and self._running_cell is None:
                cell, stop_on_error = self._queue.pop(0)
                if cell not in self.cells:
                    continue
                ok = await self._run_cell(cell)
                if not ok and stop_on_error:
                    for waiting, _ in self._queue:
                        waiting.label.object = "[ ]"
                    self._queue.clear()
        finally:
            if self._running_cell is None:
                self.set_modal(False)
                self.stop_btn.disabled = True

    async def _run_cell(self, cell: "_Cell") -> bool:
        ds = self._dataset()
        code = cell.code()
        if ds is None:
            return False
        session_log.action("interactive code: run cell\n" + code)
        self._running_cell = cell
        self.stop_btn.disabled = False
        self.status.object = "Running…"
        self.set_modal(True)
        kwargs = run_kwargs(self.state, ds, self.engine.namespace)
        cell.clear()

        def pump():  # the output so far, while the cell runs
            outputs = self.engine.live()
            if outputs is not None:
                cell.show(outputs)

        poll = pn.state.add_periodic_callback(pump, period=LIVE_PERIOD_MS)
        try:
            result, changes = await asyncio.to_thread(self.engine.run_on, ds.adata, code, **kwargs)
        finally:
            poll.stop()
            self._running_cell = None
        self.count += 1
        with pn.io.hold():
            cell.label.object = f"[{self.count}]"
            cell.show(result.outputs)
            self.status.object = "" if result.ok else ("Stopped." if result.interrupted else "Finished with an error.")
            if changes.any:
                self.on_changes(changes)
                self.status.object += " " + html.escape(changes.describe())
            self._refresh_names()
        return result.ok

    def _on_stop(self, event=None):
        for waiting, _ in self._queue:
            waiting.label.object = "[ ]"
        self._queue.clear()
        if self._running_cell is not None and self.engine.interrupt():
            self.status.object = "Stopping…"


class OutputArea:
    """Where a run's output goes (a console cell's, a plugin's): text, errors, tables and figures,
    shown while the code runs. `column`: the panel."""

    def __init__(self, **kwargs):
        self.column = pn.Column(sizing_mode="stretch_width", **kwargs)
        self._shown = []

    @staticmethod
    def _pane(out):
        if out.kind == "png":
            return pn.pane.PNG(out.data, width=_FIGURE_WIDTH, margin=(2, 8))
        if out.kind == "html":
            return pn.pane.HTML(f"<div style='font-size:12px;max-height:420px;overflow:auto'>{out.data}</div>",
                                sizing_mode="stretch_width", margin=(2, 8))
        return pn.pane.HTML(OutputArea._text_html(out), sizing_mode="stretch_width", margin=0)

    @staticmethod
    def _text_html(out) -> str:
        color = "color:var(--sv-danger, #c0392b);" if out.kind == "error" else ""
        return f"<pre style='{_TEXT_STYLE}{color}'>{html.escape(str(out.data))}</pre>"

    def clear(self):
        self._shown = []
        self.column[:] = []

    def show(self, outputs):
        """Shows a run's output so far (called repeatedly while it runs): panes already shown
        are kept, the text still being printed is updated in place, new pieces are added."""
        shown = getattr(self, "_shown", [])
        keep = 0
        while keep < len(shown) and keep < len(outputs):
            old, new = shown[keep], outputs[keep]
            if old is new:
                keep += 1
                continue
            if old.kind == new.kind and old.kind in ("text", "error") and keep == len(shown) - 1:
                if old.data != new.data:  # the text still being printed: update it in place
                    self.column[keep].object = self._text_html(new)
                shown[keep] = new
                keep += 1
                continue
            break
        panes = list(self.column.objects[:keep]) + [self._pane(o) for o in outputs[keep:]]
        if keep != len(self.column.objects) or len(outputs) > keep:
            self.column[:] = panes
        self._shown = list(outputs)


class _Cell:
    """One cell of the notebook: its editor, [n] label, run / delete buttons and output."""

    def __init__(self, console: CodeConsole, cell_id: int, code: str = ""):
        self.console, self.id = console, cell_id
        self.editor = pn.widgets.CodeEditor(value=code, language="python", sizing_mode="stretch_width",
                                            height=self._height(code),
                                            theme="tomorrow_night" if themes.current().dark else "chrome",
                                            soft_tabs=True, print_margin=False, margin=(2, 2))
        self._typed = code  # the text as last typed or set (the editor sends value_input as it's typed)
        self.label = pn.pane.HTML("[ ]", width=34, margin=(8, 0, 0, 0), styles=_LABEL_STYLE)
        self.run_btn = pn.widgets.Button(name="▶", width=32, margin=(2, 2), button_type="light",
                                         description="Runs this cell (Shift+Enter: and moves to the next; "
                                                     "Ctrl/Cmd+Enter: and stays)")
        self.del_btn = pn.widgets.Button(name="✕", width=32, margin=(2, 2), button_type="light",
                                         description="Deletes this cell (the variables it made stay)")
        self.output = OutputArea(margin=(0, 0, 0, 38))
        self.run_btn.on_click(lambda e: console.request(self))
        self.del_btn.on_click(lambda e: console.delete_cell(self))
        self.editor.param.watch(self._on_typed, "value_input")
        self.editor.param.watch(self._on_typed, "value")
        self.layout = pn.Column(
            pn.Row(self.label, self.editor, pn.Column(self.run_btn, self.del_btn, margin=0), margin=0),
            self.output.column, sizing_mode="stretch_width", margin=(4, 0), css_classes=[f"{CELL_CLASS}{cell_id}"])

    @staticmethod
    def _height(code: str) -> int:
        lines = min(max((code or "").count("\n") + 1, _MIN_LINES), _MAX_LINES)
        return lines * _LINE_PX + _PAD_PX

    def _on_typed(self, event):
        if event.new is None:
            return
        self._typed = event.new
        height = self._height(event.new)
        if height != self.editor.height:
            self.editor.height = height

    def code(self) -> str:
        return self._typed or ""

    def set_code(self, code: str):
        self._typed = code
        if self.editor.value != code:
            self.editor.value = code

    def clear(self):
        self.output.clear()

    def show(self, outputs):
        self.output.show(outputs)
