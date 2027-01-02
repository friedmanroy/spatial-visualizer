"""Analysis -> Plugins: the plugin manager and each plugin's run dialog (plans/plugins.md). The
store is `plugins`; the running is the Interactive code console's engine (console_engine), one
engine (namespace) per plugin, kept for the session.

A run: the preamble first if it hasn't run on this computer (or was edited, or the packages were
reset), then the code, both with `adata`, `plugin_dir`, the helpers and one variable per input.
The output shows while it runs, as in the console; the dialog is modal meanwhile, with Stop.
What the code changed is handed to `on_changes`, as a console cell's is.
"""
from __future__ import annotations

import asyncio
import html
import os
import re

import numpy as np
import panel as pn

from . import console_engine as engine_mod
from . import plugins as store
from . import session_log
from .code_console import LIVE_PERIOD_MS, OutputArea, run_kwargs
from .color_controls import HINT_STYLE
from .version import print_exception

_LAYER_X = ".X"
_HEADER = ("<div style='font-size:12px;font-weight:600;color:var(--sv-text-muted);"
           "margin:6px 0 0 0'>{}</div>")


def _options_for(inp: store.Input, ds) -> list[str] | None:
    """The choices of a picker input on this dataset (None: not a picker)."""
    adata = ds.adata
    if inp.type in ("obs_field", "obs_fields"):
        kind = inp.options.get("kind", "any")
        fields = ds.field_options()
        if kind == "categorical":
            return [c for c in fields if ds.classify(c).kind == "categorical"]
        if kind == "numeric":
            return [c for c in fields if ds.classify(c).kind == "continuous"]
        return fields
    if inp.type in ("gene", "genes"):
        return [str(g) for g in adata.var_names]
    if inp.type == "obsm_key":
        return sorted(str(k) for k in adata.obsm.keys())
    if inp.type == "layer":
        return [_LAYER_X, *sorted(str(k) for k in adata.layers.keys() if k is not None)]
    if inp.type == "choice":
        return list(inp.options.get("choices", []))
    return None


def _initial(inp: store.Input, last: dict, options, ds):
    """The value a control opens with: the one last used if it still fits, else the plugin's
    default, else a sensible one (for a categorical field: the sample column)."""
    for value in (last.get(inp.name), inp.default):
        if value is None:
            continue
        try:
            value = store._coerce(inp.type, value, inp.options)
        except (TypeError, ValueError):
            continue
        if options is None:
            return value
        if isinstance(value, list):
            value = [v for v in value if v in options]
            if value:
                return value
        elif value in options:
            return value
    if inp.type == "obs_field" and options:
        return ds.sample_col if ds.sample_col in options else options[0]
    if inp.type in ("obsm_key", "choice") and options:
        return options[0]
    if inp.type == "layer":
        return _LAYER_X
    return {"int": 0, "float": 0.0, "bool": False, "text": "", "obs_fields": [], "genes": []}.get(inp.type)


class _Control:
    """One input's control and how its value is read."""

    def __init__(self, inp: store.Input, ds, last: dict):
        self.inp = inp
        options = _options_for(inp, ds)
        value = _initial(inp, last, options, ds)
        common = dict(name=inp.label, sizing_mode="stretch_width", margin=(4, 5))
        if inp.help:
            common["description"] = inp.help
        t, o = inp.type, inp.options
        if t in ("obs_field", "obsm_key", "layer", "choice"):
            self.widget = pn.widgets.Select(options=options, value=value if value in options else None, **common)
        elif t == "obs_fields":
            self.widget = pn.widgets.MultiChoice(options=options, value=value or [], **common)
        elif t == "gene":
            self.widget = pn.widgets.AutocompleteInput(options=options, value=value or "", restrict=True,
                                                       case_sensitive=False, min_characters=1,
                                                       search_strategy="includes", placeholder="Type a gene",
                                                       **common)
        elif t == "genes":
            self.widget = pn.widgets.MultiChoice(options=options, value=value or [], option_limit=50,
                                                 search_option_limit=50, placeholder="Type genes", **common)
        elif t == "int":
            self.widget = pn.widgets.IntInput(value=value, start=o.get("min"), end=o.get("max"),
                                              step=o.get("step", 1), **common)
        elif t == "float":
            self.widget = pn.widgets.FloatInput(value=value, start=o.get("min"), end=o.get("max"),
                                                step=o.get("step", 0.1), **common)
        elif t == "bool":
            self.widget = pn.widgets.Checkbox(value=bool(value), **{**common, "sizing_mode": None})
        else:
            self.widget = pn.widgets.TextInput(value=value or "", **common)

    def value(self):
        """The control's value for the code; raises ValueError saying what's missing or wrong."""
        t, o, v, label = self.inp.type, self.inp.options, self.widget.value, self.inp.label
        if t in ("obs_field", "obsm_key", "choice", "gene") and not v:
            raise ValueError(f"{label}: choose one")
        if t in ("int", "float"):
            if v is None:
                raise ValueError(f"{label}: enter a number")
            if o.get("min") is not None and v < o["min"]:
                raise ValueError(f"{label}: at least {o['min']}")
            if o.get("max") is not None and v > o["max"]:
                raise ValueError(f"{label}: at most {o['max']}")
            return int(v) if t == "int" else float(v)
        if t == "layer":
            return None if v in (None, _LAYER_X) else v
        if t in ("obs_fields", "genes"):
            return list(v)
        return v

    def remembered(self):
        """What's saved as the value last used (the layer as shown, so .X round-trips)."""
        v = self.widget.value
        return list(v) if isinstance(v, (list, tuple)) else (None if isinstance(v, float) and np.isnan(v) else v)


class PluginRunner:
    """A plugin's run dialog (one dialog, filled with the plugin opened). `layout`: the panel;
    `open(plugin)`: fills it; `state`: the AppState; `on_changes(changes)`: brings the viewer
    up to date (as for a console cell); `set_modal(bool)`; `set_title(text)`."""

    def __init__(self, state, on_changes, set_modal, set_title):
        self.state, self.on_changes, self.set_modal, self.set_title = state, on_changes, set_modal, set_title
        self.plugin: store.Plugin | None = None
        self.engines: dict[str, engine_mod.Engine] = {}
        self.controls: list[_Control] = []
        self._engine = None  # the engine running now (for Stop)
        self.run_btn = pn.widgets.Button(name="Run", button_type="primary", width=80)
        self.stop_btn = pn.widgets.Button(name="Stop", width=70, disabled=True,
                                          description="Stops the running code (when it next runs Python, not in "
                                                      "the middle of a long numpy / scanpy step)")
        self.preamble_btn = pn.widgets.Button(name="Run preamble again", button_type="light", width=150,
                                              description="Runs the plugin's preamble (installs, clones...) again "
                                                          "before the code, e.g. after something it set up broke")
        self.status = pn.pane.HTML("", margin=(10, 6, 0, 6), styles=HINT_STYLE, sizing_mode="stretch_width")
        self.info = pn.widgets.TooltipIcon(value=" ", margin=(8, 0, 0, 0))
        self.inputs = pn.Column(sizing_mode="stretch_width", margin=0)
        self.output = OutputArea(margin=0)
        self.run_btn.on_click(lambda e: pn.state.execute(self._on_run))
        self.preamble_btn.on_click(lambda e: pn.state.execute(lambda: self._on_run(force_preamble=True)))
        self.stop_btn.on_click(self._on_stop)
        self.layout = pn.Column(
            pn.Row(self.run_btn, self.stop_btn, self.preamble_btn, self.status, self.info, margin=0,
                   sizing_mode="stretch_width"),
            self.inputs,
            pn.Column(self.output.column, sizing_mode="stretch_both", scroll=True, margin=(4, 5), min_height=120),
            sizing_mode="stretch_both", margin=0)

    # ---------------------------------------------------------------- opening
    def open(self, plugin: store.Plugin):
        """Fills the dialog with `plugin`'s inputs (on the data shown now)."""
        ds = self.state.spatial
        self.plugin = plugin
        self.set_title(plugin.name)
        last = store.last_inputs(plugin)
        self.controls = [_Control(inp, ds, last) for inp in plugin.inputs] if ds is not None else []
        self.inputs[:] = [c.widget for c in self.controls]
        self.preamble_btn.visible = bool(plugin.preamble.strip())
        self.info.value = self._info_text(plugin)
        if self.plugin is not getattr(self, "_shown_plugin", None):
            self.output.clear()
            self.status.object = ""
        self._shown_plugin = plugin

    @staticmethod
    def _info_text(plugin: store.Plugin) -> str:
        lines = [plugin.description.strip()] if plugin.description.strip() else []
        lines.append("The code runs on the data the viewer shows, bound as adata, with one variable per input. "
                     "What it adds shows in the viewer, as with the Interactive code console.")
        if plugin.preamble.strip():
            lines.append("Its preamble (installs, clones...) runs before the first run on this computer, and "
                         "again after it's edited or the console's packages are reset.")
        lines.append(f"Its working folder: {plugin.folder}")
        return "\n\n".join(lines)

    # ---------------------------------------------------------------- running
    def _values(self) -> dict:
        values, problems = {}, []
        for c in self.controls:
            try:
                values[c.inp.name] = c.value()
            except ValueError as exc:
                problems.append(str(exc))
        if problems:
            raise ValueError("; ".join(problems))
        return values

    async def _on_run(self, force_preamble: bool = False):
        plugin, ds = self.plugin, self.state.spatial
        if plugin is None or ds is None or self._engine is not None:
            return
        try:
            values = self._values()
        except ValueError as exc:
            self.status.object = f"<b>Can't run:</b> {html.escape(str(exc))}"
            return
        store.remember_inputs(plugin, {c.inp.name: c.remembered() for c in self.controls})
        session_log.action(f"plugin: run {plugin.name} with {values!r}")
        engine = self.engines.get(plugin.id)
        if engine is None:
            engine = self.engines[plugin.id] = engine_mod.Engine()
            engine.namespace["__name__"] = f"__plugin_{plugin.id}__"
        os.makedirs(plugin.folder, exist_ok=True)
        engine.cwd = plugin.folder
        engine.namespace.update(plugin_dir=plugin.folder, **store.helpers(ds.adata), **values)
        self._engine = engine
        self.run_btn.disabled = self.preamble_btn.disabled = True
        self.stop_btn.disabled = False
        self.set_modal(True)
        self.output.clear()
        shown: list = []
        try:
            if force_preamble or store.needs_preamble(plugin):
                shown.append(engine_mod.Output("html", _HEADER.format("Preamble")))
                self.status.object = "Running the preamble…"
                result = await self._run_code(engine, ds, plugin.preamble, shown)
                if not result.ok:
                    self.status.object = ("Stopped in the preamble." if result.interrupted
                                          else "The preamble failed: the code didn't run.")
                    return
                store.mark_preamble_done(plugin)
                shown.append(engine_mod.Output("html", _HEADER.format("Run")))
            self.status.object = "Running…"
            result = await self._run_code(engine, ds, plugin.code, shown)
            if result.ok:
                self.status.object = "Done." + self._changes_note
            else:
                self.status.object = ("Stopped." if result.interrupted else "Finished with an error.") + \
                    self._changes_note
        except Exception as exc:  # (the engine reports the code's errors itself: this is the app's)
            print_exception()
            self.status.object = f"<b>Couldn't run the plugin:</b> {html.escape(str(exc))}"
        finally:
            self._engine = None
            self.run_btn.disabled = self.preamble_btn.disabled = False
            self.stop_btn.disabled = True
            self.set_modal(False)

    async def _run_code(self, engine, ds, code: str, shown: list):
        """Runs `code` in the plugin's engine, its output shown after `shown` as it comes; adds
        its outputs to `shown`. Returns the engine's Result."""
        kwargs = run_kwargs(self.state, ds, engine.namespace)
        before = list(shown)

        def pump():
            outputs = engine.live()
            if outputs is not None:
                self.output.show(before + outputs)

        poll = pn.state.add_periodic_callback(pump, period=LIVE_PERIOD_MS)
        try:
            result, changes = await asyncio.to_thread(engine.run_on, ds.adata, code, **kwargs)
        finally:
            poll.stop()
        shown.extend(result.outputs)
        self._changes_note = ""
        with pn.io.hold():
            self.output.show(list(shown))
            if changes.any:
                self.on_changes(changes)
                self._changes_note = " " + html.escape(changes.describe())
        return result

    _changes_note = ""

    def _on_stop(self, event):
        engine = self._engine
        if engine is not None and engine.interrupt():
            self.status.object = "Stopping…"


class PluginManager:
    """Analysis -> Plugins…: the saved plugins, each with Run, Edit, Export and Delete, and Create
    plugin… and Import…. `on_run(plugin)` opens its run dialog; `on_edit(plugin or None)` opens the
    editor (None: a new plugin); `on_import(plugin, path)` opens the import preview for a plugin
    read from a file; `on_change()` is called after one is deleted (the menu lists them); `busy`:
    the page's BusyOverlay, shown while a file dialog is open."""

    def __init__(self, on_run, on_edit, on_import, on_change, busy=None):
        self.on_run, self.on_edit, self.on_import, self.on_change, self.busy = on_run, on_edit, on_import, on_change, busy
        self.create_btn = pn.widgets.Button(name="Create plugin…", button_type="primary", width=130,
                                            margin=(8, 5, 4, 5))
        self.create_btn.on_click(lambda e: self.on_edit(None))
        self.import_btn = pn.widgets.Button(name="Import…", width=90, margin=(8, 5, 4, 5),
                                            description="Adds a plugin from a file someone exported "
                                                        "(its code is shown before it's saved)")
        self.import_btn.on_click(lambda e: pn.state.execute(self._on_import))
        self.list = pn.Column(sizing_mode="stretch_width", margin=0)
        self.note = pn.pane.HTML("", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(4, 5))
        self.info = pn.widgets.TooltipIcon(
            value=f"Plugins are saved in the app's cache folder ({store.PLUGINS_DIR}), so app updates keep "
                  "them. Each also appears in the Analysis menu. A plugin runs Python with your user's full "
                  "rights, like any script you run yourself.", margin=(6, 0, 0, 0))
        self._armed: str | None = None  # the plugin whose Delete was clicked once
        self.layout = pn.Column(
            pn.Row(pn.pane.HTML("<b>Saved plugins</b>", margin=(8, 5, 0, 5)), self.info, margin=0),
            self.list, self.note, pn.Row(self.create_btn, self.import_btn, margin=0),
            sizing_mode="stretch_width", margin=0)

    def refresh(self):
        plugins, broken = store.list_plugins()
        rows = []
        for plugin in plugins:
            run = pn.widgets.Button(name="Run…", width=70, button_type="primary", margin=(2, 4))
            edit = pn.widgets.Button(name="Edit…", width=70, margin=(2, 4))
            edit.on_click(lambda e, p=plugin: self.on_edit(p))
            export = pn.widgets.Button(name="Export…", width=78, margin=(2, 4),
                                       description="Saves the plugin to a file to share (its code and form, not "
                                                   "its working folder)")
            export.on_click(lambda e, p=plugin: pn.state.execute(lambda: self._on_export(p)))
            delete = pn.widgets.Button(name="Delete", width=70, button_type="light", margin=(2, 4),
                                       description="Deletes the plugin and its working folder (clones, "
                                                   "downloads): click again to confirm")
            run.on_click(lambda e, p=plugin: self.on_run(p))
            delete.on_click(lambda e, p=plugin, b=delete: self._on_delete(p, b))
            desc = (f"<div style='font-size:12px;color:var(--sv-text-muted)'>{html.escape(plugin.description)}</div>"
                    if plugin.description else "")
            rows.append(pn.Row(pn.pane.HTML(f"<div>{html.escape(plugin.name)}</div>{desc}",
                                            sizing_mode="stretch_width", margin=(4, 5)),
                               run, edit, export, delete, sizing_mode="stretch_width", margin=0))
        if not plugins:
            rows.append(pn.pane.HTML("No plugins saved yet.", styles=HINT_STYLE, margin=(4, 5)))
        self.list[:] = rows
        self.note.object = "<br>".join(f"Can't read <code>{html.escape(name)}</code>: {html.escape(why)}"
                                       for name, why in broken)
        self._armed = None

    def _on_delete(self, plugin, button):
        if self._armed != plugin.id:
            self._armed = plugin.id
            button.name, button.button_type = "Confirm", "danger"
            return
        store.delete(plugin)
        session_log.action(f"plugin: deleted {plugin.name}")
        self.refresh()
        self.on_change()

    async def _on_export(self, plugin):
        from .file_picker import ask_save_path
        stem = re.sub(r"[^\w.-]+", "_", plugin.name).strip("_") or "plugin"
        path = await ask_save_path(stem + store.EXPORT_SUFFIX, self.busy)
        if not path:
            return
        try:
            store.export(store.load(plugin.id), path)
        except (OSError, store.PluginError) as exc:
            self.note.object = f"<b>Couldn't export {html.escape(plugin.name)}:</b> {html.escape(str(exc))}"
            return
        session_log.action(f"plugin: exported {plugin.name} to {path}")
        self.note.object = f"Exported {html.escape(plugin.name)} to <code>{html.escape(path)}</code>."

    async def _on_import(self):
        from .file_picker import ask_open_paths
        paths = await ask_open_paths("*.json", busy=self.busy)
        if not paths:
            return
        path = paths[0]
        try:
            plugin = store.read_file(path)
        except (OSError, store.PluginError) as exc:
            self.note.object = f"<b>Can't import {html.escape(os.path.basename(path))}:</b> {html.escape(str(exc))}"
            return
        self.note.object = ""
        self.on_import(plugin, path)


class ImportPreview:
    """The import preview: a plugin read from a file, shown whole (preamble and code read-only)
    before it's saved. `open(plugin, path)`: fills it; `on_saved(plugin)`: after Import; `close()`."""

    def __init__(self, on_saved, close):
        from .plugin_editor import _code_editor
        self.on_saved, self.close = on_saved, close
        self.plugin: store.Plugin | None = None
        self.summary = pn.pane.HTML("", sizing_mode="stretch_width", margin=(4, 5))
        self.warning = pn.pane.HTML(
            "<b>Check the code before importing.</b> A plugin runs Python with your user's full rights: "
            "import only plugins from people you trust.", sizing_mode="stretch_width", margin=(4, 5),
            styles={"font-size": "12px", "color": "var(--sv-danger, #c0392b)"})
        self.preamble = _code_editor("", 5)
        self.code = _code_editor("", 14)
        for editor in (self.preamble, self.code):
            editor.readonly = True
        self.clash = pn.widgets.RadioButtonGroup(options=["Replace it", "Keep both"], value="Keep both",
                                                 button_type="primary", button_style="outline", margin=(2, 5))
        self.clash_note = pn.pane.HTML("", styles=HINT_STYLE, margin=(8, 5, 0, 5))
        self.import_btn = pn.widgets.Button(name="Import", button_type="primary", width=80)
        self.cancel_btn = pn.widgets.Button(name="Cancel", button_type="light", width=80)
        self.status = pn.pane.HTML("", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(10, 6, 0, 6))
        self.import_btn.on_click(self._on_import)
        self.cancel_btn.on_click(lambda e: self.close())
        self.clash_row = pn.Row(self.clash_note, self.clash, margin=0)
        self.layout = pn.Column(
            pn.Row(self.import_btn, self.cancel_btn, self.status, margin=(0, 0, 4, 0), sizing_mode="stretch_width"),
            pn.Column(self.warning, self.summary, self.clash_row,
                      pn.pane.HTML("<b>Preamble</b>", margin=(8, 5, 0, 5)), self.preamble,
                      pn.pane.HTML("<b>Code</b>", margin=(8, 5, 0, 5)), self.code,
                      sizing_mode="stretch_both", scroll=True, margin=0),
            sizing_mode="stretch_both", margin=0)

    def open(self, plugin: store.Plugin, path: str):
        self.plugin = plugin
        inputs = "".join(f"<li>{html.escape(i.label)} (<code>{html.escape(i.name)}</code>: "
                         f"{html.escape(store.INPUT_TYPES[i.type])})</li>" for i in plugin.inputs)
        self.summary.object = (
            f"<div><b>{html.escape(plugin.name)}</b> from <code>{html.escape(path)}</code></div>"
            + (f"<div style='font-size:12px'>{html.escape(plugin.description)}</div>" if plugin.description else "")
            + (f"<div style='font-size:12px;margin-top:4px'>Inputs:<ul style='margin:2px 0'>{inputs}</ul></div>"
               if inputs else "<div style='font-size:12px'>No inputs.</div>"))
        self.preamble.value = plugin.preamble or "# (no preamble)"
        self.code.value = plugin.code or "# (no code)"
        existing = store.find_by_name(plugin.name)
        self.clash_row.visible = existing is not None
        if existing is not None:
            self.clash_note.object = f"A plugin named {html.escape(existing.name)} is already saved:"
            self.clash.value = "Keep both"
        self.status.object = ""

    def _on_import(self, event):
        plugin = self.plugin
        if plugin is None:
            return
        existing = store.find_by_name(plugin.name)
        replace = existing if existing is not None and self.clash.value == "Replace it" else None
        if existing is not None and replace is None:
            plugin.name = store.free_name(plugin.name)
        try:
            store.save_import(plugin, replace)
        except (OSError, store.PluginError) as exc:
            self.status.object = f"<b>Not imported:</b> {html.escape(str(exc))}"
            return
        session_log.action(f"plugin: imported {plugin.name}")
        self.plugin = None
        self.close()
        self.on_saved(plugin)
