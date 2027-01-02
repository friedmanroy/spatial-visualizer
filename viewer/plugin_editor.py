"""Analysis -> Plugins -> Create plugin… / Edit: the plugin editor (plans/plugins.md). It edits a
plugin's name, description, preamble, inputs and code; Test run opens the run dialog with what's
typed (unsaved) and Save writes it to the store (`plugins`).

A new plugin's test runs use a draft folder (cache/plugins/_draft): what its preamble set up
(clones, the preamble's done-mark) moves to the plugin's own folder when it's saved.
"""
from __future__ import annotations

import html
import os
import re
import shutil

import panel as pn

from . import plugins as store
from . import session_log, themes
from .color_controls import HINT_STYLE

DRAFT_ID = "_draft"
_TYPE_LABELS = {f"{label} ({key})": key for key, label in store.INPUT_TYPES.items()}
_TYPE_OF_LABEL = {v: k for k, v in _TYPE_LABELS.items()}
_LINE_PX, _PAD_PX = 17, 10
_SECTION = "<div style='font-weight:600;margin:10px 0 0 0'>{}</div>"

#: a default's placeholder, per type (the default is typed as text and read per type)
_DEFAULT_HINTS = {
    "obs_field": "field name (blank: the sample field, or the first)",
    "obs_fields": "field names, comma-separated",
    "gene": "gene name", "genes": "gene names, comma-separated",
    "obsm_key": "e.g. X_umap", "layer": "layer name (blank: .X)",
    "int": "e.g. 100", "float": "e.g. 1e-3", "text": "text", "bool": "true or false",
    "choice": "one of the choices",
}


def _code_editor(code: str, lines: int) -> pn.widgets.CodeEditor:
    return pn.widgets.CodeEditor(value=code, language="python", sizing_mode="stretch_width",
                                 height=lines * _LINE_PX + _PAD_PX,
                                 theme="tomorrow_night" if themes.current().dark else "chrome",
                                 soft_tabs=True, print_margin=False, margin=(2, 5))


def _variable(label: str) -> str:
    """A Python variable name made from a label: "Learning rate" -> "learning_rate"."""
    name = re.sub(r"[^0-9a-z_]", "", re.sub(r"\s+", "_", label.strip().lower()))
    if name and name[0].isdigit():
        name = "_" + name
    return name.lstrip("_") or ""


def _parse_default(kind: str, text: str):
    """The default typed as text, as the type's value (None: blank). Raises ValueError."""
    text = text.strip()
    if not text:
        return None
    if kind == "int":
        return int(text)
    if kind == "float":
        return float(text)
    if kind == "bool":
        if text.lower() not in ("true", "false", "yes", "no"):
            raise ValueError("true or false")
        return text.lower() in ("true", "yes")
    if kind in ("obs_fields", "genes"):
        return [t.strip() for t in text.split(",") if t.strip()]
    return text


def _show_default(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return ", ".join(value)
    return str(value)


def _number(text: str, kind: str, what: str):
    text = text.strip()
    if not text:
        return None
    try:
        return int(text) if kind == "int" else float(text)
    except ValueError:
        raise ValueError(f"{what} must be a number") from None


class _InputRow:
    """One input in the editor: label, variable, type, the type's options, default and help."""

    def __init__(self, editor: "PluginEditor", inp: store.Input | None = None):
        self.editor = editor
        inp = inp or store.Input(name="", label="", type="int")
        o = inp.options
        self.label = pn.widgets.TextInput(name="Label", value=inp.label, width=170, margin=(2, 4))
        self.name = pn.widgets.TextInput(name="Variable", value=inp.name, width=140, margin=(2, 4),
                                         description="The Python variable the code gets the value in")
        self.type = pn.widgets.Select(name="Type", options=list(_TYPE_LABELS), value=_TYPE_OF_LABEL[inp.type],
                                      width=230, margin=(2, 4))
        self.up = pn.widgets.Button(name="↑", width=30, button_type="light", margin=(20, 1, 2, 1),
                                    description="Moves this input up")
        self.down = pn.widgets.Button(name="↓", width=30, button_type="light", margin=(20, 1, 2, 1),
                                      description="Moves this input down")
        self.remove = pn.widgets.Button(name="✕", width=30, button_type="light", margin=(20, 1, 2, 1),
                                        description="Removes this input")
        self.kind = pn.widgets.Select(name="Fields offered", options=list(store.FIELD_KINDS),
                                      value=o.get("kind", "any"), width=140, margin=(2, 4))
        self.min = pn.widgets.TextInput(name="Min", value=_show_default(o.get("min")), width=80, margin=(2, 4))
        self.max = pn.widgets.TextInput(name="Max", value=_show_default(o.get("max")), width=80, margin=(2, 4))
        self.choices = pn.widgets.TextInput(name="Choices (comma-separated)", value=", ".join(o.get("choices", [])),
                                            width=230, margin=(2, 4))
        self.default = pn.widgets.TextInput(name="Default", value=_show_default(inp.default), width=170,
                                            margin=(2, 4))
        self.help = pn.widgets.TextInput(name="Help (the (?) text)", value=inp.help, sizing_mode="stretch_width",
                                         margin=(2, 4))
        self.options_row = pn.Row(margin=0)
        self._auto_name = not inp.name or inp.name == _variable(inp.label)
        self.label.param.watch(self._on_label, "value_input")
        self.name.param.watch(self._on_name, "value_input")
        self.type.param.watch(lambda e: self._sync_type(), "value")
        self.up.on_click(lambda e: editor.move(self, -1))
        self.down.on_click(lambda e: editor.move(self, 1))
        self.remove.on_click(lambda e: editor.remove_input(self))
        self.layout = pn.Column(
            pn.Row(self.label, self.name, self.type, self.up, self.down, self.remove, margin=0),
            pn.Row(self.options_row, self.default, self.help, margin=0, sizing_mode="stretch_width"),
            sizing_mode="stretch_width", margin=(2, 5, 6, 5),
            styles={"border-bottom": "1px solid var(--sv-border)", "padding-bottom": "4px"})
        self._sync_type()

    @property
    def kind_key(self) -> str:
        return _TYPE_LABELS[self.type.value]

    def _on_label(self, event):
        if self._auto_name:
            self._naming = True
            try:
                self.name.value = _variable(event.new or "")
            finally:
                self._naming = False

    def _on_name(self, event):
        if not self._naming:  # (typed by the user: the label no longer names it)
            self._auto_name = not event.new

    _naming = False

    def _sync_type(self):
        t = self.kind_key
        row = []
        if t == "obs_field":
            row = [self.kind]
        elif t in ("int", "float", "cell_groups"):
            row = [self.min, self.max]
        elif t == "choice":
            row = [self.choices]
        self.options_row[:] = row
        self.default.placeholder = _DEFAULT_HINTS.get(t, "")
        self.default.visible = t not in store.GROUP_TYPES
        self.min.name, self.max.name = ("Min groups", "Max groups") if t == "cell_groups" else ("Min", "Max")

    def to_dict(self) -> dict:
        """The input as in a plugin file; raises ValueError for what can't be read."""
        t = self.kind_key
        label = self.label.value.strip()
        what = f"input '{label or self.name.value or '(unnamed)'}'"
        options = {}
        if t == "obs_field" and self.kind.value != "any":
            options["kind"] = self.kind.value
        if t in ("int", "float", "cell_groups"):
            for key, w in (("min", self.min), ("max", self.max)):
                value = _number(w.value, "float" if t == "float" else "int", f"{what}: {key}")
                if value is not None:
                    options[key] = value
        if t == "choice":
            options["choices"] = [c.strip() for c in self.choices.value.split(",") if c.strip()]
        try:
            default = None if t in store.GROUP_TYPES else _parse_default(t, self.default.value)
        except ValueError as exc:
            raise ValueError(f"{what}: the default must be {exc if str(exc) else 'of its type'}") from None
        d = {"name": self.name.value.strip(), "label": label, "type": t}
        if default is not None:
            d["default"] = default
        if options:
            d["options"] = options
        if self.help.value.strip():
            d["help"] = self.help.value.strip()
        return d


class PluginEditor:
    """The editor. `layout`: the panel; `edit(plugin or None)`: fills it (None: a new plugin).
    `on_test(plugin)`: opens the run dialog with an unsaved plugin; `on_saved(plugin)`: after
    Save (the menu and manager list it); `close()`: closes the editor's dialog."""

    def __init__(self, on_test, on_saved, close):
        self.on_test, self.on_saved, self.close = on_test, on_saved, close
        self.plugin_id: str | None = None  # the plugin being edited (None: a new one)
        self.name = pn.widgets.TextInput(name="Name", placeholder="e.g. Palantir", width=260, margin=(2, 5))
        self.description = pn.widgets.TextInput(name="Description (the (?) text in its dialog)",
                                                sizing_mode="stretch_width", margin=(2, 5))
        self.preamble = _code_editor("", 5)
        self.code = _code_editor("", 16)
        self.inputs_col = pn.Column(sizing_mode="stretch_width", margin=0)
        self.rows: list[_InputRow] = []
        self.add_btn = pn.widgets.Button(name="+ Input", button_type="light", width=80, margin=(2, 5))
        self.test_btn = pn.widgets.Button(name="Test run…", width=90,
                                          description="Opens the plugin's run dialog with what's typed here, "
                                                      "without saving it")
        self.save_btn = pn.widgets.Button(name="Save", button_type="primary", width=80)
        self.cancel_btn = pn.widgets.Button(name="Cancel", button_type="light", width=80)
        self.status = pn.pane.HTML("", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(10, 6, 0, 6))
        self.add_btn.on_click(lambda e: self.add_input())
        self.test_btn.on_click(self._on_test)
        self.save_btn.on_click(self._on_save)
        self.cancel_btn.on_click(lambda e: self.close())
        preamble_help = pn.widgets.TooltipIcon(
            value="Runs once on this computer before the plugin's first run, e.g. %pip install <package> or "
                  "!git clone <url> (!commands run in the plugin's folder). It runs again when it's edited, "
                  "after the console's packages are reset, or with Run preamble again. Imports go at the top of "
                  "the code, not here: the preamble doesn't run every session.", margin=(8, 0, 0, 0))
        code_help = pn.widgets.TooltipIcon(
            value="Runs on each Run. It gets adata (the data the viewer shows), one variable per input, "
                  "plugin_dir (the plugin's folder) and put_obs(name, series) / put_obsm(key, array, cells), "
                  "which write results from a copy or subset back to adata by cell name, and column_name(text). "
                  "What it adds to adata shows in the viewer, as with the Interactive code console.",
            margin=(8, 0, 0, 0))
        inputs_help = pn.widgets.TooltipIcon(
            value="The plugin's form: each input is a control in its run dialog, and its value reaches the code "
                  "in the variable named here.", margin=(8, 0, 0, 0))
        body = pn.Column(
            pn.Row(self.name, self.description, margin=0, sizing_mode="stretch_width"),
            pn.Row(pn.pane.HTML(_SECTION.format("Preamble"), margin=(0, 5)), preamble_help, margin=0),
            self.preamble,
            pn.Row(pn.pane.HTML(_SECTION.format("Inputs"), margin=(0, 5)), inputs_help, margin=0),
            self.inputs_col, self.add_btn,
            pn.Row(pn.pane.HTML(_SECTION.format("Code"), margin=(0, 5)), code_help, margin=0),
            self.code,
            sizing_mode="stretch_both", scroll=True, margin=0)
        self.layout = pn.Column(
            pn.Row(self.save_btn, self.test_btn, self.cancel_btn, self.status, margin=(0, 0, 4, 0),
                   sizing_mode="stretch_width"),
            body, sizing_mode="stretch_both", margin=0)

    # ---------------------------------------------------------------- filling
    def edit(self, plugin: store.Plugin | None):
        self.plugin_id = plugin.id if plugin is not None else None
        plugin = plugin or store.Plugin(name="")
        self.name.value = plugin.name
        self.description.value = plugin.description
        self.preamble.value = plugin.preamble
        self.code.value = plugin.code
        self.rows = [_InputRow(self, inp) for inp in plugin.inputs]
        self._show_rows()
        self.status.object = ""

    def add_input(self):
        self.rows.append(_InputRow(self))
        self._show_rows()

    def remove_input(self, row: _InputRow):
        self.rows.remove(row)
        self._show_rows()

    def move(self, row: _InputRow, step: int):
        i = self.rows.index(row)
        j = i + step
        if 0 <= j < len(self.rows):
            self.rows[i], self.rows[j] = self.rows[j], self.rows[i]
            self._show_rows()

    def _show_rows(self):
        for i, row in enumerate(self.rows):
            row.up.disabled = i == 0
            row.down.disabled = i == len(self.rows) - 1
        self.inputs_col[:] = [r.layout for r in self.rows]

    # ---------------------------------------------------------------- reading
    def _plugin(self) -> store.Plugin:
        """What's typed, as a checked plugin; raises PluginError / ValueError saying what's wrong."""
        inputs = [row.to_dict() for row in self.rows]
        for d in inputs:
            if not d["name"]:
                raise store.PluginError(f"input '{d['label'] or '(unnamed)'}' needs a variable name")
        plugin = store.from_dict({"format": store.FORMAT, "name": self.name.value,
                                  "description": self.description.value, "preamble": self.preamble.value,
                                  "inputs": inputs, "code": self.code.value})
        plugin.id = self.plugin_id
        return plugin

    def _on_test(self, event):
        try:
            plugin = self._plugin()
        except (store.PluginError, ValueError) as exc:
            self.status.object = f"<b>Can't run it yet:</b> {html.escape(str(exc))}"
            return
        if plugin.id is None:
            plugin.id = DRAFT_ID
        self.status.object = "Test run: the plugin's run dialog is open (nothing is saved)."
        self.on_test(plugin)

    def _on_save(self, event):
        try:
            plugin = self._plugin()
        except (store.PluginError, ValueError) as exc:
            self.status.object = f"<b>Not saved:</b> {html.escape(str(exc))}"
            return
        new = plugin.id is None
        store.save(plugin)
        if new:
            draft = os.path.join(store.PLUGINS_DIR, DRAFT_ID)
            if os.path.isdir(draft):  # what the test runs' preamble set up
                shutil.rmtree(plugin.folder, ignore_errors=True)
                shutil.move(draft, plugin.folder)
        self.plugin_id = plugin.id
        session_log.action(f"plugin: saved {plugin.name}")
        self.status.object = f"Saved: {html.escape(plugin.name)} is in the Analysis menu."
        self.on_saved(plugin)
