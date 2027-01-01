"""The interactive code console's engine (plans/interactive-code.md), without any widgets.

Runs Python typed by the user on the viewer's own AnnData, bound as `adata`, in a namespace that
persists from cell to cell. Before each cell the engine adds columns describing what the viewer
shows (`provide`): one boolean `reg_<name>` obs column per drawn region, `obs['vis_cells']` and
`var['vis_genes']`. After the cell it takes them out again and compares `adata` with a snapshot
from before (`Snapshot`), so the caller can offer new obs columns for coloring, drop deleted
ones and refuse a cell that changed the shape of the data.

Cells are Python with IPython's additions: magics (`%timeit`, `%%time`...) and rich display
(`display()`, objects with an HTML or PNG form). IPython's shell only transforms the cell and
formats values; the engine runs the code itself, so it can capture output per cell and show the
last line's value.

Output of a cell: what it printed, the value of its last line (as a notebook shows it), what it
passed to `display()`, the matplotlib figures it left open, and the error it raised, if any.
"""
from __future__ import annotations

import ast
import base64
import ctypes
import io
import os
import re
import sys
import threading
import traceback
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

#: prefix of the obs columns holding the drawn regions
REGION_PREFIX = "reg_"
#: obs / var columns marking what the viewer shows
VIS_CELLS, VIS_GENES = "vis_cells", "vis_genes"
#: a cell's printed text is cut to this many characters (the rest is counted, not shown)
MAX_TEXT = 100_000
#: the file name the console's cells have in tracebacks
CELL_FILENAME = "<cell>"
#: one cell at a time in the whole app (IPython's display() finds "the" shell through a global)
_RUN_LOCK = threading.Lock()


def region_column(name: str) -> str:
    """`reg_` + the region's name, whitespace replaced by `_` and other special characters
    removed: "Region 1" -> "reg_Region_1", "Tumor core!" -> "reg_Tumor_core"."""
    cleaned = re.sub(r"\s+", "_", str(name).strip())
    cleaned = re.sub(r"[^0-9A-Za-z_]", "", cleaned)
    return REGION_PREFIX + cleaned


def _unique(name: str, taken: set[str]) -> str:
    out, i = name, 1
    while out in taken:
        i += 1
        out = f"{name}_{i}"
    return out


# ------------------------------------------------------------------ provided columns
@dataclass
class Provided:
    """The columns `provide` added to obs and var (to take out again after the cell)."""
    obs: list[str] = field(default_factory=list)
    var: list[str] = field(default_factory=list)
    #: region name -> its obs column, in drawing order (spatial regions, then embedding ones)
    regions: dict[str, str] = field(default_factory=dict)


def region_columns(adata, region_sets) -> list[tuple[str, str]]:
    """[(region name, the obs column `provide` puts it in), ...], in drawing order."""
    taken = set(map(str, adata.obs.columns))
    out = []
    for regions in region_sets:
        for region in regions:
            col = _unique(region_column(region.name), taken)
            taken.add(col)
            out.append((str(region.name), col))
    return out


def provide(adata, region_sets, visible_cells: np.ndarray | None, hidden_genes: np.ndarray | None) -> Provided:
    """Adds the provided columns to `adata`. `region_sets`: lists of regions (regions.Region, or
    anything with `name` and `cells`, the obs indices inside it); `visible_cells`: obs indices the
    viewer shows (None: all); `hidden_genes`: boolean mask over var of the genes it leaves out
    (None: none). A column the file itself has is never overwritten: the provided one gets _2..."""
    out = Provided()
    n = adata.n_obs
    region_list = [r for regions in region_sets for r in regions]
    for region, (name, col) in zip(region_list, region_columns(adata, region_sets)):
        mask = np.zeros(n, dtype=bool)
        cells = np.asarray(region.cells, dtype=np.int64)
        mask[cells[(cells >= 0) & (cells < n)]] = True
        adata.obs[col] = mask
        out.obs.append(col)
        out.regions[name if name not in out.regions else f"{name} ({col})"] = col
    col = _unique(VIS_CELLS, set(map(str, adata.obs.columns)))
    mask = np.ones(n, dtype=bool)
    if visible_cells is not None:
        mask[:] = False
        mask[np.asarray(visible_cells, dtype=np.int64)] = True
    adata.obs[col] = mask
    out.obs.append(col)
    var_col = _unique(VIS_GENES, set(map(str, adata.var.columns)))
    adata.var[var_col] = (np.ones(adata.n_vars, dtype=bool) if hidden_genes is None
                          else ~np.asarray(hidden_genes, dtype=bool))
    out.var.append(var_col)
    return out


def withdraw(adata, provided: Provided):
    """Takes the provided columns out of `adata` again (those the cell didn't delete)."""
    for col in provided.obs:
        if col in adata.obs.columns:
            del adata.obs[col]
    for col in provided.var:
        if col in adata.var.columns:
            del adata.var[col]


# ------------------------------------------------------------------ snapshot and changes
@dataclass
class Changes:
    """What a cell changed in `adata`, compared with the snapshot from before it."""
    obs_added: list[str] = field(default_factory=list)
    obs_changed: list[str] = field(default_factory=list)
    obs_removed: list[str] = field(default_factory=list)
    #: why the cell's changes are refused ("" if they aren't)
    refused: str = ""

    @property
    def any(self) -> bool:
        return bool(self.obs_added or self.obs_changed or self.obs_removed)


def _shape(x) -> tuple | None:
    return None if x is None else tuple(getattr(x, "shape", ()))


def _layer_shapes(adata) -> dict:
    return {k: _shape(adata.layers[k]) for k in adata.layers.keys() if k is not None}


def _same_values(a: pd.Series, b: pd.Series) -> bool:
    """Whether two obs columns hold the same values (cheaply when they share their memory)."""
    if a.dtype != b.dtype or len(a) != len(b):
        return False
    va, vb = a.array, b.array
    if va is vb:
        return True
    try:
        if isinstance(a.dtype, pd.CategoricalDtype):
            if np.shares_memory(va.codes, vb.codes) and list(va.categories) == list(vb.categories):
                return True
        else:
            na, nb = a.to_numpy(copy=False), b.to_numpy(copy=False)
            if na.dtype != object and na.shape == nb.shape and na.ctypes.data == nb.ctypes.data:
                return True
    except (TypeError, ValueError, AttributeError):
        pass
    try:
        return bool(a.equals(b))
    except Exception:
        return False


class Snapshot:
    """What `adata` looked like before a cell: references to its parts and obs columns (no
    copies; with pandas' copy-on-write, a column changed later is copied then, not now)."""

    def __init__(self, adata, ignore=()):
        self.adata = adata
        self.ignore = set(ignore)  # obs columns left out of the comparison (the provided ones)
        self.state = dict(adata.__dict__)  # its parts, to put back (restore)
        self.n_obs, self.n_vars = adata.n_obs, adata.n_vars
        self.X_shape = _shape(adata.X)
        self.obs, self.var = adata.obs, adata.var
        self.layer_shapes = _layer_shapes(adata)
        self.obs_columns = {str(c): adata.obs[c] for c in adata.obs.columns if str(c) not in self.ignore}

    def shape_problem(self, adata) -> str:
        """Why `adata` (after the cell) can't be kept: a different number of cells or genes, or
        a different shape of .X or a layer. "" if nothing of the kind changed."""
        if adata is None or not all(hasattr(adata, a) for a in ("obs", "var", "X", "layers")):
            return f"`adata` was replaced by {type(adata).__name__}, not an AnnData"
        if adata.n_obs != self.n_obs:
            return f"the number of cells changed ({self.n_obs:,} -> {adata.n_obs:,})"
        if adata.n_vars != self.n_vars:
            return f"the number of genes changed ({self.n_vars:,} -> {adata.n_vars:,})"
        if _shape(adata.X) != self.X_shape:
            return f"the shape of .X changed ({self.X_shape} -> {_shape(adata.X)})"
        for key, shape in _layer_shapes(adata).items():
            if key in self.layer_shapes and shape != self.layer_shapes[key]:
                return f"the shape of layer '{key}' changed ({self.layer_shapes[key]} -> {shape})"
            if key not in self.layer_shapes and shape != self.X_shape:
                return f"the new layer '{key}' has shape {shape}, not the shape of .X {self.X_shape}"
        if not self.obs.index.equals(adata.obs.index) or not self.var.index.equals(adata.var.index):
            return "the cell or gene names changed"
        return ""

    def restore(self):
        """Puts `adata` back as it was: its parts as they were before the cell (undoes replacing
        them or subsetting it in place, not changes made inside a part, e.g. to an .X value)."""
        a = self.adata
        a.__dict__.clear()
        a.__dict__.update(self.state)

    def adopt(self, other):
        """Makes the viewer's AnnData take the parts of `other`, an AnnData of the same shape
        the cell bound to `adata` instead (the viewer keeps its own object)."""
        if other is not self.adata:
            self.adata._init_as_actual(other)

    def changes(self, adata) -> Changes:
        """Which obs columns the cell added, changed or removed."""
        out = Changes()
        after = {str(c): c for c in adata.obs.columns if str(c) not in self.ignore}
        for name, col in after.items():
            if name not in self.obs_columns:
                out.obs_added.append(name)
            elif not _same_values(self.obs_columns[name], adata.obs[col]):
                out.obs_changed.append(name)
        out.obs_removed = [name for name in self.obs_columns if name not in after]
        return out


# ------------------------------------------------------------------ running a cell
@dataclass
class Output:
    """One piece of a cell's output. kind: "text" (printed), "error", "html", "repr" (the
    last line's value, as text) or "png" (a figure: `data` holds the PNG bytes)."""
    kind: str
    data: object


@dataclass
class Result:
    outputs: list[Output] = field(default_factory=list)
    ok: bool = True
    interrupted: bool = False


class _Capture(io.TextIOBase):
    """Stands in for sys.stdout / sys.stderr while cells run: what the cell's thread writes goes
    to the cell's output, what any other thread writes goes on to the real stream."""

    def __init__(self, real, owner: "Engine"):
        self.real, self.owner = real, owner

    def write(self, s):
        sink = self.owner._sink
        if sink is not None and threading.get_ident() == self.owner._thread:
            sink.append(s)
            return len(s)
        return self.real.write(s)

    def flush(self):
        try:
            self.real.flush()
        except Exception:
            pass

    def isatty(self):
        return False

    def __getattr__(self, name):
        return getattr(self.real, name)


def _is_artist(value) -> bool:
    """Whether a value is matplotlib objects (their figure is shown instead of their repr)."""
    try:
        import matplotlib.artist
    except ImportError:
        return False
    items = value if isinstance(value, (list, tuple)) and value else [value]
    return all(isinstance(v, matplotlib.artist.Artist) for v in items)


def _from_mime(data: dict) -> Output | None:
    """The Output for one value formatted by IPython (mime type -> data): a PNG, else HTML,
    else its plain text."""
    if data.get("image/png"):
        png = data["image/png"]
        return Output("png", base64.b64decode(png) if isinstance(png, str) else png)
    if data.get("text/html"):
        return Output("html", data["text/html"])
    if "text/plain" in data:
        return Output("repr", data["text/plain"])
    return None


def _split_last(code: str):
    """(the cell's statements but the last, its last line as an expression or None), compiled,
    so the last line's value can be shown. Raises SyntaxError."""
    tree = ast.parse(code, filename=CELL_FILENAME, mode="exec")
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = ast.Expression(tree.body.pop().value)
        return (compile(tree, CELL_FILENAME, "exec"), compile(last, CELL_FILENAME, "eval"))
    return compile(tree, CELL_FILENAME, "exec"), None


def _make_shell(engine: "Engine"):
    """An IPython shell on the engine's namespace, publishing display() output to the engine.
    No history file; IPython's settings folder is kept in the app's cache folder."""
    from . import cache
    os.environ.setdefault("IPYTHONDIR", os.path.join(cache.CACHE_DIR, "ipython"))
    try:
        os.makedirs(os.environ["IPYTHONDIR"], exist_ok=True)
    except OSError:
        pass  # (IPython then uses a temporary folder)
    from IPython.core.displaypub import DisplayPublisher
    from IPython.core.interactiveshell import InteractiveShell
    from traitlets.config import Config

    class Publisher(DisplayPublisher):
        def publish(self, data, metadata=None, source=None, *, transient=None, update=False, **kwargs):
            engine._publish(data)

        def clear_output(self, wait=False):
            pass

    config = Config()
    config.HistoryManager.enabled = False
    shell = InteractiveShell(config=config, user_ns=engine.namespace)
    shell.display_pub = Publisher(shell=shell)
    return shell


class Engine:
    """A persistent namespace to run cells in, with an IPython shell for magics and display."""

    def __init__(self):
        self.namespace: dict = {"__name__": "__console__"}
        self._sink: list[str] | None = None
        self._thread: int | None = None
        self._outputs: list[Output] | None = None
        self._shell = None
        self._installed = False
        self.provided = Provided()  # the columns provided to the last cell (their names)
        self._lines: dict[int, list[str]] = {}

    def _install(self):
        if not self._installed:
            sys.stdout = _Capture(sys.stdout, self)
            sys.stderr = _Capture(sys.stderr, self)
            self._installed = True

    def _publish(self, data: dict):
        """display(...) inside a cell: shows the value in the cell's output now."""
        if self._outputs is None:
            return
        self._flush_text()
        out = _from_mime(data)
        if out is not None:
            self._outputs.append(out)

    def _show(self, value):
        """Shows the value of a cell's last line (as a notebook does)."""
        if value is None or _is_artist(value):
            return
        try:
            data, _ = self._shell.display_formatter.format(value)
        except Exception as exc:
            self._outputs.append(Output("error", f"(couldn't show the value: {exc})"))
            return
        self._publish(data)

    def _flush_text(self):
        if self._sink:
            text = "".join(self._sink)
            self._sink.clear()
            if len(text) > MAX_TEXT:
                text = text[:MAX_TEXT] + f"\n… ({len(text) - MAX_TEXT:,} more characters not shown)"
            self._outputs.append(Output("text", text))

    def interrupt(self) -> bool:
        """Raises KeyboardInterrupt in the running cell (when it next runs Python code)."""
        thread = self._thread
        if thread is None:
            return False
        return ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(thread),
                                                          ctypes.py_object(KeyboardInterrupt)) == 1

    def run_on(self, adata, code: str, region_sets=(), visible_cells=None, hidden_genes=None, protected=()):
        """Runs `code` with `adata` bound as `adata` and the provided columns in it (see
        `provide`); returns (Result, Changes). A cell that changed the shape of the data is
        refused: `adata` is put back as it was and the refusal is in Changes.refused. A cell
        that bound `adata` to another AnnData of the same shape: the viewer's object takes its
        parts. Either way `adata` is the viewer's object again afterwards. `protected`: obs
        columns the viewer can't do without (the one splitting the samples): put back as they
        were if the cell deleted or changed them."""
        provided = provide(adata, region_sets, visible_cells, hidden_genes)
        self.provided = provided
        snap = Snapshot(adata, ignore=provided.obs)
        self.namespace["adata"] = adata
        try:
            result = self.run(code)
        finally:
            current = self.namespace.get("adata")
            problem = snap.shape_problem(current)
            if problem:
                snap.restore()
            elif current is not adata:
                snap.adopt(current)
            self.namespace["adata"] = adata
            withdraw(adata, provided)
        changes = snap.changes(adata)
        changes.refused = problem
        kept = [c for c in protected if c in snap.obs_columns and (c in changes.obs_removed or c in changes.obs_changed)]
        for col in kept:
            adata.obs[col] = snap.obs_columns[col]
            changes.obs_removed = [c for c in changes.obs_removed if c != col]
            changes.obs_changed = [c for c in changes.obs_changed if c != col]
        if kept:
            result.outputs.append(Output("error", f"Put back obs column(s) {', '.join(kept)}: the viewer splits "
                                                  "the samples by it. Copy it to a new column to change it."))
        if problem:
            result.ok = False
            result.outputs.append(Output("error", f"Not kept: {problem}. The viewer shows the same cells and "
                                                  "genes throughout, so `adata` was put back as it was "
                                                  "before this cell."))
        return result, changes

    def run(self, code: str) -> Result:
        """Runs `code` in the namespace, on the calling thread; returns its output."""
        with _RUN_LOCK:
            return self._run(code)

    def _run(self, code: str) -> Result:
        self._install()
        if self._shell is None:
            self._shell = _make_shell(self)
        from IPython.core.interactiveshell import InteractiveShell
        InteractiveShell._instance = self._shell  # what IPython's display() publishes to
        result = Result()
        self._outputs, self._sink = result.outputs, []
        self._thread = threading.get_ident()
        import matplotlib
        matplotlib.use("Agg")  # (as the rest of the app: no windows)
        import matplotlib.pyplot as plt
        figures_before = set(plt.get_fignums())
        try:
            code = self._shell.transform_cell(code)  # magics -> calls to the shell
            body, last = _split_last(code)
            with self._shell.builtin_trap:  # get_ipython() etc.
                exec(body, self.namespace)
                if last is not None:
                    value = eval(last, self.namespace)
                    if value is not None:
                        self.namespace["_"] = value
                    self._show(value)
        except KeyboardInterrupt:
            result.ok, result.interrupted = False, True
            self._flush_text()
            result.outputs.append(Output("error", "Stopped."))
        except BaseException as exc:  # noqa: BLE001 - the cell's error is its output
            result.ok = False
            self._flush_text()
            result.outputs.append(Output("error", self._format_error(exc, code)))
        finally:
            self._thread = None
            try:
                self._flush_text()
            finally:
                self._sink = None
            result.outputs.extend(self._figures(plt, figures_before))
            self._outputs = None
        return result

    @staticmethod
    def _figures(plt, before: set) -> list[Output]:
        out = []
        for num in plt.get_fignums():
            if num in before:
                continue
            fig = plt.figure(num)
            buf = io.BytesIO()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
                out.append(Output("png", buf.getvalue()))
            except Exception as exc:
                out.append(Output("error", f"(couldn't draw a figure: {exc})"))
            finally:
                plt.close(fig)
        return out

    @staticmethod
    def _format_error(exc: BaseException, code: str) -> str:
        """The traceback from the cell's own frames on (the engine's frames left out)."""
        if isinstance(exc, SyntaxError) and exc.filename == CELL_FILENAME:
            return "".join(traceback.format_exception_only(type(exc), exc)).rstrip()
        tb = exc.__traceback__
        while tb is not None and tb.tb_frame.f_code.co_filename != CELL_FILENAME:
            tb = tb.tb_next
        lines = code.splitlines()
        parts = []
        for frame in traceback.extract_tb(tb):
            if frame.filename == CELL_FILENAME:
                text = lines[frame.lineno - 1].strip() if frame.lineno and frame.lineno <= len(lines) else ""
                parts.append(f'  Cell, line {frame.lineno}\n    {text}\n')
            else:
                parts.append("".join(traceback.format_list([frame])))
        head = "Traceback (most recent call last):\n" if parts else ""
        return (head + "".join(parts) + "".join(traceback.format_exception_only(type(exc), exc))).rstrip()
