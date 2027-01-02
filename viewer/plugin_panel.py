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


def _region_map(state, ds) -> dict:
    """The drawn regions of `ds` by the name shown in pickers (an embedding's region whose name
    a spatial one has too: with its embedding's key)."""
    out = {}
    for store_ in (state.regions, state.embedding_regions):
        if store_ is None or store_.dataset is not ds:
            continue
        for region in store_.items:
            label = str(region.name)
            if label in out:
                label = f"{label} (on {region.coords})"
            out[label] = region
    return out


class _GroupPicker:
    """One cell group: drawn regions (a union) and / or values of a categorical field (a union);
    both: the cells in both. `named`: with a name box (cell_groups)."""

    def __init__(self, ds, regions: dict, spec: dict | None = None, named: bool = False, on_remove=None):
        from .group_de import categorical_fields
        self.ds, self.regions = ds, regions
        spec = spec or {}
        self.region_pick = pn.widgets.MultiChoice(name="Regions", options=list(regions),
                                                  value=[r for r in spec.get("regions", []) if r in regions],
                                                  placeholder="any", width=180, margin=(2, 4))
        fields = categorical_fields(ds)
        self.field = pn.widgets.Select(name="Field", options=["", *fields],
                                       value=spec.get("field") if spec.get("field") in fields else "",
                                       width=150, margin=(2, 4))
        self.values = pn.widgets.MultiChoice(name="Values", options=[], placeholder="any",
                                             sizing_mode="stretch_width", margin=(2, 4))
        self._sync_values(spec.get("values", []))
        self.field.param.watch(lambda e: self._sync_values([]), "value")
        self.name = pn.widgets.TextInput(name="Name", value=spec.get("name", ""), placeholder="(from what's picked)",
                                         width=140, margin=(2, 4)) if named else None
        items = ([self.name] if named else []) + [self.region_pick, self.field, self.values]
        if on_remove is not None:
            remove = pn.widgets.Button(name="✕", width=30, button_type="light", margin=(20, 1, 2, 1),
                                       description="Removes this group")
            remove.on_click(lambda e: on_remove(self))
            items.append(remove)
        self.layout = pn.Row(*items, sizing_mode="stretch_width", margin=0)

    def _categories(self) -> list[str]:
        field = self.field.value
        return [str(c) for c in self.ds.classify(field).categories] if field else []

    def _sync_values(self, keep: list):
        options = self._categories()
        self.values.options = options
        self.values.value = [v for v in keep if v in options]
        self.values.disabled = not options

    def spec(self) -> dict:
        d = {"regions": list(self.region_pick.value), "field": self.field.value or None,
             "values": list(self.values.value)}
        if self.name is not None:
            d["name"] = self.name.value.strip()
        return d

    def label(self) -> str:
        """The group's name: the one typed, else made from what's picked ("Tumor ∧ T cell")."""
        if self.name is not None and self.name.value.strip():
            return self.name.value.strip()
        parts = []
        if self.region_pick.value:
            parts.append(" + ".join(self.region_pick.value))
        if self.values.value:
            parts.append(" + ".join(self.values.value))
        return " ∧ ".join(parts)

    def mask(self, what: str) -> np.ndarray:
        """The group's cells, as a True/False mask over adata's cells; raises ValueError when
        nothing is picked or no cell is in it."""
        n = self.ds.adata.n_obs
        chosen_regions = [self.regions[r] for r in self.region_pick.value if r in self.regions]
        if not chosen_regions and not (self.field.value and self.values.value):
            raise ValueError(f"{what}: pick regions and / or values of a field")
        mask = np.ones(n, dtype=bool)
        if chosen_regions:
            in_regions = np.zeros(n, dtype=bool)
            for region in chosen_regions:
                in_regions[np.asarray(region.cells, dtype=np.int64)] = True
            mask &= in_regions
        if self.field.value and self.values.value:
            spec = self.ds.classify(self.field.value)
            wanted = np.array([str(c) in set(self.values.value) for c in spec.categories] + [False])
            mask &= wanted[np.asarray(spec.codes)]  # code -1 (missing) hits the trailing False
        if not mask.any():
            raise ValueError(f"{what}: no cell is in it")
        return mask


class _GroupsControl:
    """A cell_group input (one picker) or a cell_groups input (named pickers, + Group)."""

    def __init__(self, inp: store.Input, ds, regions: dict, last: dict):
        self.inp, self.ds, self.regions = inp, ds, regions
        self.many = inp.type == "cell_groups"
        saved = last.get(inp.name)
        self.pickers: list[_GroupPicker] = []
        title = pn.pane.HTML(f"<div style='font-size:12px'>{html.escape(inp.label)}</div>", margin=(4, 5, 0, 5))
        head = [title]
        if inp.help:
            head.append(pn.widgets.TooltipIcon(value=inp.help, margin=(2, 0, 0, 0)))
        self.rows = pn.Column(sizing_mode="stretch_width", margin=(0, 5))
        items = [pn.Row(*head, margin=0), self.rows]
        if self.many:
            specs = [x for x in saved if isinstance(x, dict)] if isinstance(saved, list) else []
            for spec in specs or [None] * max(int(inp.options.get("min") or 1), 1):
                self._add(spec)
            add = pn.widgets.Button(name="+ Group", button_type="light", width=80, margin=(2, 5))
            add.on_click(lambda e: self._add(None))
            items.append(add)
        else:
            self._add(saved if isinstance(saved, dict) else None)
        self.layout = pn.Column(*items, sizing_mode="stretch_width", margin=(4, 0))

    def _add(self, spec):
        self.pickers.append(_GroupPicker(self.ds, self.regions, spec, named=self.many,
                                         on_remove=self._remove if self.many else None))
        self.rows[:] = [p.layout for p in self.pickers]

    def _remove(self, picker):
        self.pickers.remove(picker)
        self.rows[:] = [p.layout for p in self.pickers]

    def value(self):
        label = self.inp.label
        if not self.many:
            return self.pickers[0].mask(label)
        o = self.inp.options
        n = len(self.pickers)
        if o.get("min") is not None and n < o["min"]:
            raise ValueError(f"{label}: at least {o['min']} groups")
        if o.get("max") is not None and n > o["max"]:
            raise ValueError(f"{label}: at most {o['max']} groups")
        groups = {}
        for i, picker in enumerate(self.pickers, 1):
            name = picker.label()
            what = f"{label}, group {name or i}"
            mask = picker.mask(what)
            if name in groups:
                raise ValueError(f"{label}: two groups are named '{name}'")
            groups[name] = mask
        return groups

    def remembered(self):
        return [p.spec() for p in self.pickers] if self.many else self.pickers[0].spec()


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
        self.layout = self.widget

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
        self.inputs = pn.Column(sizing_mode="stretch_width", margin=0, scroll=True, max_height=320)
        self.output = OutputArea(margin=0)
        # (async callbacks as they are: Panel awaits only what it sees is async, so a lambda
        # returning a coroutine would make one that never runs)
        self.run_btn.on_click(self._on_run_click)
        self.preamble_btn.on_click(self._on_preamble_click)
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
        regions = _region_map(self.state, ds) if ds is not None else {}
        self.controls = [(_GroupsControl(inp, ds, regions, last) if inp.type in store.GROUP_TYPES
                          else _Control(inp, ds, last)) for inp in plugin.inputs] if ds is not None else []
        self.inputs[:] = [c.layout for c in self.controls]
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

    async def _on_run_click(self, event):
        await self._on_run()

    async def _on_preamble_click(self, event):
        await self._on_run(force_preamble=True)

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
        self.import_btn.on_click(self._on_import)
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
            export.plugin = plugin
            export.on_click(self._on_export_click)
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

    async def _on_export_click(self, event):
        await self._on_export(event.obj.plugin)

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

    async def _on_import(self, event=None):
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
