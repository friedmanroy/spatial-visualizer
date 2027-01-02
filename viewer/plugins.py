"""Plugins: Python code saved for reuse across sessions, with a small form in front of it
(plans/plugins.md). This module is the store: plugin files in cache/plugins, their checks, the
preamble's state and the values last used. The run dialog is plugin_panel.

A plugin file (cache/plugins/<id>.json) holds a name, a description, a preamble (run once per
computer: installs, clones), the inputs (the form) and the code, which runs on `adata` in the
Interactive code console's engine with one variable per input. Each plugin has a working folder,
cache/plugins/<id>/, where its `!commands` run and which its code sees as `plugin_dir`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import cache

PLUGINS_DIR = os.path.join(cache.CACHE_DIR, "plugins")
FORMAT = 1  # the plugin file format this version writes (and the newest it reads)
PREAMBLE_DONE = ".preamble-done"  # in the plugin's folder: the hash of the preamble that last ran
LAST_INPUTS = ".last-inputs.json"  # in the plugin's folder: the values last used

#: input types -> what the run dialog shows (plugin_panel builds the controls)
INPUT_TYPES = {
    "obs_field": "an .obs field",
    "obs_fields": "several .obs fields",
    "gene": "a gene",
    "genes": "several genes",
    "obsm_key": "an .obsm key (an embedding)",
    "layer": "a layer (or .X)",
    "int": "a whole number",
    "float": "a number",
    "text": "text",
    "bool": "yes / no",
    "choice": "one of a list",
    "cell_group": "a cell group (regions and / or field values)",
    "cell_groups": "named cell groups (e.g. conditions)",
}
#: the types whose values are cells picked in the run dialog (no default)
GROUP_TYPES = ("cell_group", "cell_groups")
#: obs_field's `kind` option
FIELD_KINDS = ("any", "categorical", "numeric")
#: names the runner provides in every plugin's namespace: not usable as input names
RESERVED = frozenset({"adata", "plugin_dir", "put_obs", "put_obsm", "column_name", "raw_counts"})


class PluginError(ValueError):
    """A plugin file that can't be used (the message says why)."""


@dataclass
class Input:
    name: str  # the variable the code gets
    label: str
    type: str
    default: object = None
    options: dict = field(default_factory=dict)
    help: str = ""  # the control's (?) text

    def to_dict(self) -> dict:
        d = {"name": self.name, "label": self.label, "type": self.type}
        if self.default is not None:
            d["default"] = self.default
        if self.options:
            d["options"] = self.options
        if self.help:
            d["help"] = self.help
        return d


@dataclass
class Plugin:
    name: str
    description: str = ""
    preamble: str = ""
    inputs: list[Input] = field(default_factory=list)
    code: str = ""
    id: str | None = None  # the file's name (without .json); None until saved

    def to_dict(self) -> dict:
        return {"format": FORMAT, "name": self.name, "description": self.description,
                "preamble": self.preamble, "inputs": [i.to_dict() for i in self.inputs], "code": self.code}

    @property
    def folder(self) -> str:
        if self.id is None:
            raise PluginError("the plugin isn't saved yet")
        return os.path.join(PLUGINS_DIR, self.id)


def _text(d: dict, key: str, required: bool = False) -> str:
    value = d.get(key, "")
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise PluginError(f"'{key}' must be text")
    if required and not value.strip():
        raise PluginError(f"'{key}' is missing")
    return value


def _check_input(d, taken: set[str]) -> Input:
    if not isinstance(d, dict):
        raise PluginError("each input must be an object")
    name = _text(d, "name", required=True).strip()
    if not name.isidentifier() or name.startswith("_"):
        raise PluginError(f"input name '{name}' isn't a usable Python variable name")
    if name in RESERVED:
        raise PluginError(f"input name '{name}' is taken by what the plugin is given ({', '.join(sorted(RESERVED))})")
    if name in taken:
        raise PluginError(f"two inputs are named '{name}'")
    kind = _text(d, "type", required=True)
    if kind not in INPUT_TYPES:
        raise PluginError(f"input '{name}' has an unknown type '{kind}' (known: {', '.join(INPUT_TYPES)})")
    options = d.get("options") or {}
    if not isinstance(options, dict):
        raise PluginError(f"input '{name}': 'options' must be an object")
    if kind == "choice":
        choices = options.get("choices")
        if not isinstance(choices, list) or not choices or not all(isinstance(c, str) for c in choices):
            raise PluginError(f"input '{name}': a choice needs a list of choices (text)")
    if kind == "obs_field" and options.get("kind", "any") not in FIELD_KINDS:
        raise PluginError(f"input '{name}': 'kind' must be one of {', '.join(FIELD_KINDS)}")
    if kind == "cell_groups":
        for key in ("min", "max"):
            v = options.get(key)
            if v is not None and (not isinstance(v, int) or isinstance(v, bool) or v < 0):
                raise PluginError(f"input '{name}': '{key}' must be a whole number of groups")
        if options.get("min") is not None and options.get("max") is not None and options["min"] > options["max"]:
            raise PluginError(f"input '{name}': 'min' is more than 'max'")
    default = d.get("default")
    if default is not None and kind in GROUP_TYPES:
        raise PluginError(f"input '{name}': cell groups have no default (they're picked when it runs)")
    if default is not None:
        try:
            default = _coerce(kind, default, options)
        except (TypeError, ValueError) as exc:
            raise PluginError(f"input '{name}': the default doesn't fit its type ({exc})") from None
    return Input(name=name, label=_text(d, "label").strip() or name, type=kind, default=default,
                 options=options, help=_text(d, "help"))


def _coerce(kind: str, value, options: dict):
    """`value` as the type's value (raises ValueError / TypeError if it can't be)."""
    if kind == "int":
        if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
            raise ValueError(f"{value!r} isn't a whole number")
        return int(value)
    if kind == "float":
        if isinstance(value, bool):
            raise ValueError(f"{value!r} isn't a number")
        return float(value)
    if kind == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{value!r} isn't true or false")
        return value
    if kind in ("obs_fields", "genes"):
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError("must be a list of names")
        return value
    if kind == "choice" and value not in options.get("choices", []):
        raise ValueError(f"{value!r} isn't one of the choices")
    if not isinstance(value, str):
        raise ValueError(f"{value!r} isn't text")
    return value


def from_dict(d) -> Plugin:
    """A plugin from a plugin file's contents; raises PluginError saying what's wrong."""
    if not isinstance(d, dict):
        raise PluginError("not a plugin file")
    fmt = d.get("format")
    if not isinstance(fmt, int) or isinstance(fmt, bool):
        raise PluginError("not a plugin file (no 'format')")
    if fmt > FORMAT:
        raise PluginError(f"made by a newer version of the app (format {fmt}; this one reads up to {FORMAT})")
    inputs, taken = [], set()
    raw = d.get("inputs") or []
    if not isinstance(raw, list):
        raise PluginError("'inputs' must be a list")
    for item in raw:
        inp = _check_input(item, taken)
        taken.add(inp.name)
        inputs.append(inp)
    return Plugin(name=_text(d, "name", required=True).strip(), description=_text(d, "description"),
                  preamble=_text(d, "preamble"), inputs=inputs, code=_text(d, "code"))


# ---------------------------------------------------------------- the store
def _path(plugin_id: str) -> str:
    return os.path.join(PLUGINS_DIR, plugin_id + ".json")


def _new_id(name: str) -> str:
    base = re.sub(r"[^0-9A-Za-z_]", "", re.sub(r"\s+", "_", name.strip())) or "plugin"
    if base.startswith("_"):  # (ids starting with _ are the editor's: its draft folder)
        base = "plugin" + base
    out, i = base, 1
    while os.path.exists(_path(out)) or os.path.exists(os.path.join(PLUGINS_DIR, out)):
        i += 1
        out = f"{base}_{i}"
    return out


def load(plugin_id: str) -> Plugin:
    with open(_path(plugin_id), encoding="utf-8") as f:
        try:
            d = json.load(f)
        except json.JSONDecodeError as exc:
            raise PluginError(f"not valid JSON ({exc})") from None
    plugin = from_dict(d)
    plugin.id = plugin_id
    return plugin


def list_plugins() -> tuple[list[Plugin], list[tuple[str, str]]]:
    """(the saved plugins, by name; [(file name, why it can't be used), ...])."""
    plugins, broken = [], []
    if not os.path.isdir(PLUGINS_DIR):
        return plugins, broken
    for entry in sorted(os.listdir(PLUGINS_DIR)):
        if not entry.endswith(".json"):
            continue
        try:
            plugins.append(load(entry[:-5]))
        except (OSError, PluginError) as exc:
            broken.append((entry, str(exc)))
    plugins.sort(key=lambda p: p.name.lower())
    return plugins, broken


def save(plugin: Plugin) -> Plugin:
    """Writes the plugin's file (a new plugin gets an id from its name); returns it."""
    from_dict(plugin.to_dict())  # (raises if it isn't valid)
    os.makedirs(PLUGINS_DIR, exist_ok=True)
    if plugin.id is None:
        plugin.id = _new_id(plugin.name)
    tmp = _path(plugin.id) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(plugin.to_dict(), f, indent=2, ensure_ascii=False)
    os.replace(tmp, _path(plugin.id))
    os.makedirs(plugin.folder, exist_ok=True)
    return plugin


def delete(plugin: Plugin):
    """Removes the plugin's file and its working folder (clones, downloads, remembered values)."""
    try:
        os.remove(_path(plugin.id))
    except FileNotFoundError:
        pass
    shutil.rmtree(plugin.folder, ignore_errors=True)


# ---------------------------------------------------------------- preamble and remembered values
def preamble_hash(plugin: Plugin) -> str:
    return hashlib.sha256(plugin.preamble.strip().encode("utf-8")).hexdigest()


def needs_preamble(plugin: Plugin) -> bool:
    """Whether the preamble has to run before the code: it has one, and that exact preamble
    hasn't run successfully on this computer (since the last package reset)."""
    if not plugin.preamble.strip():
        return False
    try:
        with open(os.path.join(plugin.folder, PREAMBLE_DONE), encoding="utf-8") as f:
            return f.read().strip() != preamble_hash(plugin)
    except OSError:
        return True


def mark_preamble_done(plugin: Plugin):
    os.makedirs(plugin.folder, exist_ok=True)
    with open(os.path.join(plugin.folder, PREAMBLE_DONE), "w", encoding="utf-8") as f:
        f.write(preamble_hash(plugin))


def forget_preambles():
    """Every plugin's preamble runs again at its next run (the packages were reset)."""
    if not os.path.isdir(PLUGINS_DIR):
        return
    for entry in os.listdir(PLUGINS_DIR):
        try:
            os.remove(os.path.join(PLUGINS_DIR, entry, PREAMBLE_DONE))
        except OSError:
            pass


def last_inputs(plugin: Plugin) -> dict:
    try:
        with open(os.path.join(plugin.folder, LAST_INPUTS), encoding="utf-8") as f:
            values = json.load(f)
        return values if isinstance(values, dict) else {}
    except (OSError, ValueError, PluginError):
        return {}


def remember_inputs(plugin: Plugin, values: dict):
    try:
        os.makedirs(plugin.folder, exist_ok=True)
        with open(os.path.join(plugin.folder, LAST_INPUTS), "w", encoding="utf-8") as f:
            json.dump(values, f)
    except (OSError, TypeError):
        pass


# ---------------------------------------------------------------- what the code is given
def column_name(text: str) -> str:
    """Text as an obs column name, cleaned as the region columns are: whitespace -> `_`, other
    special characters removed ("Tumor core!" -> "Tumor_core")."""
    cleaned = re.sub(r"\s+", "_", str(text).strip())
    return re.sub(r"[^0-9A-Za-z_]", "", cleaned)


def helpers(adata) -> dict:
    """put_obs, put_obsm and column_name, bound to `adata` (the viewer's object)."""

    def put_obs(name: str, values):
        """Writes `values` (a pandas Series indexed by cell names, e.g. from a subset or copy of
        adata; or one value per cell of adata, in order) to adata.obs[name], lined up by cell
        name. Cells it doesn't have get NaN (False for a True/False column)."""
        if isinstance(values, pd.Series):
            s = values.reindex(adata.obs_names)
            if values.dtype == bool:
                s = s.fillna(False).astype(bool)
        else:
            arr = np.asarray(values)
            if arr.shape[0] != adata.n_obs:
                raise ValueError(f"put_obs: {arr.shape[0]} values for {adata.n_obs} cells; give a pandas "
                                 f"Series indexed by cell names to write part of the cells")
            s = pd.Series(arr, index=adata.obs_names)
        adata.obs[str(name)] = s.values

    def put_obsm(key: str, array, cells=None):
        """Writes an embedding (cells x dimensions) to adata.obsm[key]. `cells`: the cell names of
        its rows (e.g. a subset's obs_names); other cells get NaN rows. None: every cell, in order."""
        arr = np.asarray(array, dtype=float)
        if arr.ndim != 2:
            raise ValueError("put_obsm: the array must be 2-D (cells x dimensions)")
        if cells is None:
            if arr.shape[0] != adata.n_obs:
                raise ValueError(f"put_obsm: {arr.shape[0]} rows for {adata.n_obs} cells; pass `cells` to "
                                 f"write part of the cells")
            adata.obsm[str(key)] = arr
            return
        pos = adata.obs_names.get_indexer(pd.Index(cells))
        if len(pos) != arr.shape[0]:
            raise ValueError(f"put_obsm: {arr.shape[0]} rows but {len(pos)} cell names")
        if (pos < 0).any():
            raise ValueError(f"put_obsm: {(pos < 0).sum()} cell name(s) aren't in adata")
        full = np.full((adata.n_obs, arr.shape[1]), np.nan)
        full[pos] = arr
        adata.obsm[str(key)] = full

    return {"put_obs": put_obs, "put_obsm": put_obsm, "column_name": column_name}


# ---------------------------------------------------------------- export and import
EXPORT_SUFFIX = ".svplugin.json"
MAX_IMPORT_BYTES = 5_000_000  # (a plugin file is code and a form: anything bigger isn't one)


def export(plugin: Plugin, path: str):
    """Writes the plugin to `path` to share: its name, description, preamble, inputs and code
    (not its working folder or the values last used)."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(plugin.to_dict(), f, indent=2, ensure_ascii=False)


def read_file(path: str) -> Plugin:
    """A plugin file to import, checked (not saved); raises PluginError / OSError."""
    if os.path.getsize(path) > MAX_IMPORT_BYTES:
        raise PluginError("the file is too large to be a plugin")
    with open(path, encoding="utf-8") as f:
        try:
            d = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise PluginError(f"not a plugin file (not valid JSON: {exc})") from None
    return from_dict(d)


def find_by_name(name: str) -> Plugin | None:
    for plugin in list_plugins()[0]:
        if plugin.name.strip().lower() == name.strip().lower():
            return plugin
    return None


def free_name(name: str) -> str:
    """`name`, or `name 2`, `name 3`... whichever no saved plugin has."""
    taken = {p.name.strip().lower() for p in list_plugins()[0]}
    out, i = name, 1
    while out.strip().lower() in taken:
        i += 1
        out = f"{name} {i}"
    return out


def save_import(plugin: Plugin, replace: Plugin | None = None) -> Plugin:
    """Saves an imported plugin: in place of `replace` (same file and folder: its clones stay;
    its preamble runs again if it differs), or as a new plugin."""
    plugin.id = replace.id if replace is not None else None
    return save(plugin)
