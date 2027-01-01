"""Shared application state: loaded AnnData(s), FOV/sample column, and per-dataset caches.

Mirrors the TNBC viewer's use of module-level state for widget callbacks, but generic:
no column name is ever assumed to exist - everything is looked up through `fields.py`.
"""
from __future__ import annotations

import threading

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from anndata.io import read_elem

from . import clustering
from . import fields as fields_mod
from . import hexbin
from . import sample_grid
from . import seurat
from . import spatial_plot
from . import xenium

#: how many recent top-genes results Dataset.top_genes keeps
_TOP_GENES_CACHE_SIZE = 8
#: hexagonal binnings of at most this many bin widths are kept (each holds per-cell
#: arrays for every sample it was made for); the least recently used width goes first
_BINNING_WIDTHS_KEPT = 3
#: top_k_per_row works on chunks of at most about this many values (rows x padded width)
_TOP_K_BUDGET = 16_000_000
#: the most variable genes of spots kept as raw counts are ranked on this many random spots
_HVG_SAMPLE = 100_000
#: gene sets' per-bin scores kept (each a float per bin of one sample)
_GENE_SET_CACHE_SIZE = 64
#: the sample name of every sample laid out side by side (sample_grid), in the Spatial tab's
#: sample picker; it isn't one of Dataset.sample_ids, so nothing run per sample includes it
ALL_SAMPLES = "All samples (side by side)"
#: obsm entries with more columns than this (e.g. a cell x gene matrix kept there) aren't
#: read: the viewer only uses coordinates and low-dimensional embeddings
_OBSM_MAX_COLS = 100
#: obsm keys holding the viewer's own coordinates (never offered as embeddings)
SPATIAL_KEYS = ("spatial", "spatial_original")
#: the load page's "Gene expression from" value meaning adata.X itself (not a layer)
X_LAYER = "adata.X"


def read_viewer_file(path: str, layer: str | None = None):
    """The AnnData the viewer works on, from an .h5ad file, a Seurat object saved as .rds or a
    Xenium output folder (xenium.read_xenium); with `layer`, .X is that layer of the .h5ad instead."""
    if xenium.is_xenium(path):
        return xenium.read_xenium(path)
    return seurat.read_seurat_rds(path) if seurat.is_rds(path) else read_viewer_h5ad(path, layer)


def _small_obsm(group) -> dict:
    """The obsm entries of an .h5ad's obsm group the viewer may use: 2-D arrays of at most
    _OBSM_MAX_COLS columns (coordinates, embeddings). Data frames and wider ones are skipped."""
    out = {}
    for key in group:
        elem = group[key]
        shape = elem.shape if isinstance(elem, h5py.Dataset) else None
        if shape is None or len(shape) != 2 or shape[1] > _OBSM_MAX_COLS:
            continue
        out[key] = read_elem(elem)
    return out


def read_viewer_h5ad(path: str, layer: str | None = None):
    """An AnnData of the parts of an .h5ad the viewer uses: X (or `layer` in its place), obs,
    var, uns and the coordinate / embedding-sized obsm entries (_small_obsm). Nothing here
    reads other layers, raw, obsp, varp or varm, and on huge files those can outweigh X
    itself. Files in the old layout, not readable piece by piece, are read whole."""
    with h5py.File(path, "r") as f:
        if not all(isinstance(f.get(k), h5py.Group) and f[k].attrs.get("encoding-type") == "dataframe"
                   for k in ("obs", "var")) or not isinstance(f.get("obsm", f), h5py.Group):
            adata = sc.read_h5ad(path)
            if layer is not None:
                adata.X = adata.layers[layer]
            return adata
        # X last: reading spot names briefly takes far more memory than holding them does.
        obs, var = read_elem(f["obs"]), read_elem(f["var"])
        obsm = _small_obsm(f["obsm"]) if "obsm" in f else {}
        uns = read_elem(f["uns"]) if "uns" in f else {}
        source = f["layers"][layer] if layer is not None else f.get("X")
        X = read_elem(source) if source is not None else None
    return ad.AnnData(X=X, obs=obs, var=var, obsm=obsm, uns=uns)


def h5ad_layers(path: str) -> list[str]:
    """The names of an .h5ad's layers (none for an .rds or a Xenium folder, or if they can't be listed)."""
    if seurat.is_rds(path) or xenium.is_xenium(path):
        return []
    try:
        with h5py.File(path, "r") as f:
            return [str(k) for k in f["layers"]] if isinstance(f.get("layers"), h5py.Group) else []
    except Exception:
        return []


def read_h5ad_matrix(path: str, layer: str | None):
    """An .h5ad's .X, or the layer `layer`, alone."""
    with h5py.File(path, "r") as f:
        if isinstance(f.get("obs"), h5py.Group):
            return read_elem(f["layers"][layer] if layer is not None else f["X"])
    adata = sc.read_h5ad(path)
    return adata.layers[layer] if layer is not None else adata.X


def coordinate_keys(adata) -> list[str]:
    """obsm keys that could hold 2-D positions: numeric arrays with at least 2 columns, one
    row per cell (the viewer's own 'spatial_original' left out)."""
    out = []
    for key in adata.obsm.keys():
        if key == "spatial_original":
            continue
        try:
            arr = np.asarray(adata.obsm[key])
        except Exception:
            continue
        if arr.ndim == 2 and arr.shape[0] == adata.n_obs and arr.shape[1] >= 2 and np.issubdtype(arr.dtype, np.number):
            out.append(str(key))
    return out


def guess_spatial_key(keys: list[str]) -> str | None:
    """The obsm key most likely to hold spatial coordinates: 'spatial', else one whose name
    says so; None (not spatial data) if none does - embeddings like X_umap aren't guessed."""
    if "spatial" in keys:
        return "spatial"
    hints = ("spatial", "coord", "centroid", "location", "xy", "pos")
    return next((k for k in keys if any(h in k.lower() for h in hints)), None)


def _evict_oldest(cache: dict):
    """Drops `cache`'s oldest entry - tolerating another thread (background.run_later)
    changing it at the same moment."""
    try:
        cache.pop(next(iter(cache)), None)
    except (StopIteration, RuntimeError):
        pass


def top_k_per_row(X, k: int, exclude: np.ndarray | None = None) -> np.ndarray:
    """(n_rows, k) column indices of each row's k largest values, largest first; -1
    where a row has fewer than k positive values. Columns where the boolean `exclude`
    is True are never picked. Sparse rows are padded to the longest row's nonzero count
    rather than densified over all columns, and rows are taken in chunks sized so that
    padding stays within _TOP_K_BUDGET values (summed hexagons are nearly dense)."""
    n = X.shape[0]
    out = np.full((n, k), -1, dtype=np.int32)
    if sp.issparse(X):
        X = sp.csr_matrix(X)
        width = max(int(np.diff(X.indptr).max(initial=0)), k)
    else:
        width = max(X.shape[1], k)
    chunk = max(1, _TOP_K_BUDGET // width)
    for start in range(0, n, chunk):
        block = X[start:start + chunk]
        m = block.shape[0]
        if sp.issparse(block):
            lens = np.diff(block.indptr)
            width = max(int(lens.max(initial=0)), k)
            vals = np.full((m, width), -np.inf, dtype=np.float32)
            cols = np.full((m, width), -1, dtype=np.int32)
            rows = np.repeat(np.arange(m), lens)
            pos = np.arange(block.nnz) - np.repeat(block.indptr[:-1], lens)
            vals[rows, pos] = block.data
            cols[rows, pos] = block.indices
            if exclude is not None:
                vals[(cols >= 0) & exclude[np.maximum(cols, 0)]] = -np.inf
        else:
            vals = np.array(block, dtype=np.float32)  # a copy: excluded columns get overwritten
            if exclude is not None:
                vals[:, exclude] = -np.inf
            cols = np.broadcast_to(np.arange(vals.shape[1], dtype=np.int32), vals.shape)
            if vals.shape[1] < k:
                pad = k - vals.shape[1]
                vals = np.pad(vals, ((0, 0), (0, pad)), constant_values=-np.inf)
                cols = np.pad(cols, ((0, 0), (0, pad)), constant_values=-1)
        top = np.argpartition(-vals, k - 1, axis=1)[:, :k] if vals.shape[1] > k else np.argsort(-vals, axis=1)
        top_vals = np.take_along_axis(vals, top, axis=1)
        order = np.argsort(-top_vals, axis=1, kind="stable")
        top = np.take_along_axis(top, order, axis=1)
        top_vals = np.take_along_axis(top_vals, order, axis=1)
        top_cols = np.take_along_axis(cols, top, axis=1)
        top_cols[~(top_vals > 0)] = -1
        out[start:start + m] = top_cols
    return out


class Dataset:
    """Wraps one AnnData plus the caches used by the coloring/plotting machinery.

    """

    def __init__(self, adata, name: str = "dataset"):
        self.adata = adata
        self.name = name
        # .X from before the app normalized it (normalize_total + log1p), or None if it
        # didn't: hexagonal bins sum these counts and then normalize (clustering.hex_profiles).
        # For huge samples only the bins are normalized: .X stays raw and this is .X itself.
        self.counts = None
        # Whether the app normalized each cell / spot's .X (not just the hexagons').
        self.normalized_spots = False
        # Log-normalized copy of .X while .X stays raw counts (see expression()).
        self._lognorm = None
        self.sample_col: str | None = None
        self.sample_ids: list[str] = []
        self._sample_indices: dict[str, np.ndarray] = {}
        self.split_lock = threading.RLock()  # hold to change the split, or to read it across several calls
        self._lattice_cache: dict[str, spatial_plot.Lattice] = {}
        self._binning_cache: dict[tuple[str, float], hexbin.HexBinning] = {}
        self._binning_lock = threading.RLock()  # binnings are slow and big: never two at once
        # (sample, width) -> the display levels made over that binning (hexbin.hex_levels)
        self._level_cache: dict[tuple[str, float], list[hexbin.HexBinning]] = {}
        self._grid: sample_grid.SampleGrid | None = None  # the samples side by side (sample_grid)
        self._grid_cols: int | None = None  # its number of columns (fits the plot's shape)
        self._grid_indices: np.ndarray | None = None  # their cells, in the grid's order
        self._field_cache: dict[str, fields_mod.FieldSpec] = {}
        self._gene_cache: dict[str, np.ndarray] = {}
        self._count_cache: dict[str, np.ndarray] = {}  # genes' columns of self.counts
        self._cell_totals: np.ndarray | None = None  # each cell's total of self.counts
        self._x_totals: np.ndarray | None = None  # each cell's total of .X (spot_totals)
        # Which hexagons are analysed and whether they're normalized (hexbin.HexFilter);
        # its `normalize` is the load page's choice for cells as well as hexagons.
        self.hex_filter = hexbin.HexFilter()
        # Hexagon width (cell spacings) Leiden and cell typing run on, chosen on the load
        # page for samples too large to analyse spot by spot; None = on the cells themselves.
        self.analysis_width: float | None = None
        # How many spots the load page pooled the hexagons standing in for them from
        # (prepool), or None if the file's own spots are shown.
        self.pooled_from: int | None = None
        # Where each row came from (layers.LayerSource per file, in row order), for reading the
        # files' layers when the interactive code console opens; None: not known (e.g. after
        # samples were added or deleted). layers_read: whether that was done.
        self.layer_sources: list | None = None
        self.layers_read = False
        # Cells erased on the canvas (the Eraser): left out of every sample, view and export
        # until shown again. None: none erased.
        self.hidden: np.ndarray | None = None
        # Cells the Cell filter leaves out (Preprocessing -> Cell filter): like erased cells,
        # but kept apart from them, so moving the filter's sliders back brings them back.
        self.filtered: np.ndarray | None = None
        self._split_indices: dict[str, np.ndarray] = {}  # each sample's cells, erased ones included
        # Samples left out of the side-by-side view (ALL_SAMPLES): the Samples panel's eyes.
        self.hidden_samples: set[str] = set()
        self._var_upper_lookup: dict[str, str] | None = None
        self._variable_ranking: np.ndarray | None = None  # var indices, most variable first
        self._top_genes_cache: dict[tuple, np.ndarray] = {}
        # Background genes (clustering.GeneFilter) left out of the "most expressed" genes.
        self.gene_filter = None
        self._background_masks: dict = {}
        self.pathway_score_cache: dict[str, np.ndarray | None] = {}
        # How many µm one unit of the file's own coordinates is (scale.py; the load page's
        # choice), or None if unknown. A sample aligned to an image has its own: sample_um_per_unit.
        self.um_per_unit: float | None = None
        # Cell-cell communication scores and what they're made from (cellcomm.py).
        self.cellcomm_cache: dict[str, dict] = {}
        # Gene sets' per-bin scores (bin_gene_set_scores), and the one sample's pooled bin
        # profiles they were last scored on.
        self._gene_set_cache: dict[tuple, tuple] = {}
        self._pooled_cache: tuple | None = None
        self._pooled_lock = threading.Lock()
        # obs column -> celltyping.CellTypingResult, for showing per-cluster suggestions.
        self.celltype_results: dict = {}
        # obs column -> bin width (cell spacings) of clusterings made on hexagonal bins,
        # so cell typing can score those same bins rather than single cells / spots.
        self.hex_clusterings: dict[str, float] = {}
        # obs column -> the hexbin.HexFilter its hexagons were clustered with.
        self.hex_cluster_filters: dict[str, hexbin.HexFilter] = {}
        # None means "no restriction, offer every eligible field"; otherwise only
        # these column names are offered as "color by" options (set on the landing
        # page so irrelevant obs columns don't clutter the field picker).
        self.allowed_fields: set[str] | None = None
        # Fields centered on 0 (principal components): colored symmetrically around it in
        # a gene channel, like pathway scores.
        self.signed_fields: set[str] = set()
        # Set right after construction (landing page) once the source file path is
        # known; carries any custom category colors saved from a previous session.
        self.color_cache = None  # viewer.cache.ColorCache | None

    @property
    def is_spatial(self) -> bool:
        """Whether the cells have spatial coordinates (obsm['spatial']); otherwise the data is
        shown as single-cell data, on its embeddings only."""
        return "spatial" in self.adata.obsm

    # -- fields / categories -------------------------------------------------
    def classify(self, colname: str) -> fields_mod.FieldSpec:
        if colname not in self._field_cache:
            spec = fields_mod.classify_field(self.adata, colname)
            if self.color_cache is not None:
                spec.colors.update(self.color_cache.get_field_colors(colname))
            self._field_cache[colname] = spec
        return self._field_cache[colname]

    def add_field(self, colname: str):
        """Registers an obs column computed after loading (e.g. Leiden clusters):
        drops any stale classification of it and makes sure it's offered for coloring."""
        self._field_cache.pop(colname, None)
        self.classify(colname)
        if self.allowed_fields is not None:
            self.allowed_fields.add(colname)

    def expression_changed(self):
        """Forgets everything worked out from .X (genes' values, totals, rankings, gene set and
        communication scores), after code changed its values (the interactive code console).
        Where the raw counts the hexagons pool are .X itself, they follow .X."""
        if self.counts is not None and not self.normalized_spots:
            self.counts = self.adata.X
        self._lognorm = None
        self._gene_cache.clear()
        self._count_cache.clear()
        self._cell_totals = self._x_totals = None
        self._variable_ranking = None
        self._top_genes_cache.clear()
        self._background_masks.clear()
        self.pathway_score_cache.clear()
        self.cellcomm_cache.clear()
        self._gene_set_cache.clear()
        self._pooled_cache = None

    def remove_field(self, colname: str):
        """Drops an obs column made inside the viewer (e.g. cell types of a clustering
        that was just recomputed), along with everything derived from it."""
        if colname in self.adata.obs.columns:
            del self.adata.obs[colname]
        self._field_cache.pop(colname, None)
        self.celltype_results.pop(colname, None)
        if self.allowed_fields is not None:
            self.allowed_fields.discard(colname)

    def field_options(self, exclude: tuple[str, ...] = ()) -> list[str]:
        """obs columns offered for 'color by', alphabetically: those (among
        allowed_fields, if set) that aren't unusable. Uses the cached classification."""
        return sorted(
            c for c in self.adata.obs.columns
            if c not in exclude and (self.allowed_fields is None or c in self.allowed_fields)
            and self.classify(c).kind != "unusable"
        )

    # -- sample / FOV splitting -----------------------------------------------
    def set_sample_column(self, colname: str | None):
        with self.split_lock:
            if self.sample_ids and colname == self.sample_col:
                return  # already split this way: keep the measured lattices and binnings
            # Built aside and swapped in together: other threads may be reading the split.
            if colname is None:
                sample_ids = ["all cells"]
                indices = {"all cells": np.arange(self.adata.n_obs)}
            else:
                col = self.adata.obs[colname]
                values = col.cat.categories if hasattr(col, "cat") else sorted(col.dropna().unique())
                sample_ids = [str(v) for v in values]
                # Grouping codes rather than comparing every spot's label with every sample's.
                codes = col.cat.codes.to_numpy() if hasattr(col, "cat") else pd.Categorical(col, categories=values).codes
                by_sample = np.argsort(codes, kind="stable")  # stable: each sample's spots stay in order
                ends = np.cumsum(np.bincount(codes[codes >= 0], minlength=len(values)))
                groups = np.split(by_sample[len(codes) - ends[-1]:] if len(ends) else by_sample[:0], ends[:-1])
                indices = dict(zip(sample_ids, groups))
            self._lattice_cache = {}
            self._binning_cache = {}
            self._grid = self._grid_indices = None
            self._split_indices = indices
            out = self.left_out
            if out is not None:
                indices = {s: idx[~out[idx]] for s, idx in indices.items()}
            self.sample_col, self.sample_ids, self._sample_indices = colname, sample_ids, indices

    def rename_samples(self, names: dict[str, str]) -> str | None:
        """Renames samples ({current name: new name}, all at once, so names can be swapped):
        in the sample column's values and everything kept per sample. Unsplit data gets a
        sample column for its one sample. Returns what's wrong with the names (nothing
        changed then), or None."""
        names = {old: str(new).strip() for old, new in names.items() if old in self.sample_ids}
        final = [names.get(s, s) for s in self.sample_ids]
        if any(not n for n in final):
            return "Every sample needs a name."
        if len(set(final)) < len(final):
            dup = next(n for n in final if final.count(n) > 1)
            return f"Two samples can't both be called “{dup}”."
        if ALL_SAMPLES in final:
            return f"“{ALL_SAMPLES}” is taken by the side-by-side view."
        mapping = {old: new for old, new in zip(self.sample_ids, final) if old != new}
        if not mapping:
            return None
        with self.split_lock:
            obs = self.adata.obs
            col = self.sample_col
            if col is None:  # one sample, all cells: a column to hold its name
                col, i = "sample", 2
                while col in obs.columns:
                    col, i = f"sample {i}", i + 1
                obs[col] = pd.Categorical(np.full(self.adata.n_obs, final[0], dtype=object), categories=final)
                if self.allowed_fields is not None:
                    self.allowed_fields.add(col)
            else:
                values = obs[col]
                if isinstance(values.dtype, pd.CategoricalDtype):
                    values = values.cat.rename_categories([str(c) for c in values.cat.categories])
                else:  # ordered as sample_ids are (sorted values)
                    strings = values.astype("string").to_numpy(dtype=object, na_value=None)
                    values = pd.Categorical(strings, categories=self.sample_ids)
                    values = pd.Series(values, index=obs.index)
                obs[col] = values.cat.rename_categories([mapping.get(c, c) for c in values.cat.categories])
            rename = lambda s: mapping.get(s, s)
            self._sample_indices = {rename(k): v for k, v in self._sample_indices.items()}
            self._split_indices = {rename(k): v for k, v in self._split_indices.items()}
            self.hidden_samples = {rename(k) for k in self.hidden_samples}
            self._lattice_cache = {rename(k): v for k, v in self._lattice_cache.items()}
            with self._binning_lock:
                self._binning_cache = {(rename(k[0]), *k[1:]): v for k, v in self._binning_cache.items()}
                self._level_cache = {(rename(k[0]), *k[1:]): v for k, v in self._level_cache.items()}
            self._grid = None  # names each sample above it
            self.sample_col, self.sample_ids = col, final
            self._field_cache.pop(col, None)
            if self.color_cache is not None:
                colors = self.color_cache.data.get("fields", {}).get(col)
                if colors:
                    moved = {mapping.get(k, k): v for k, v in colors.items()}
                    self.color_cache.data["fields"][col] = moved
                self.color_cache.set_sample_column(col)
        return None

    def sample_indices(self, sample_id: str) -> np.ndarray:
        if sample_id == ALL_SAMPLES:
            with self.split_lock:
                if self._grid_indices is None:
                    self._grid_indices = np.concatenate([self._sample_indices[s] for s in self.grid_samples()])
                return self._grid_indices
        return self._sample_indices[sample_id]

    def sample_um_per_unit(self, sample_id: str) -> float | None:
        """µm per unit of the sample's coordinates as drawn: the file's scale, over the
        uniform scale of the sample's alignment to an image, if aligned. For ALL_SAMPLES,
        the samples' common one (None if they differ, or it's unknown)."""
        if self.um_per_unit is None:
            return None
        if sample_id == ALL_SAMPLES:
            scales = {round(self.sample_um_per_unit(s), 9) for s in self.sample_ids}
            return scales.pop() if len(scales) == 1 else None
        from . import alignment  # (it imports nothing from here, but keeps state light)
        rec = alignment.records(self).get(sample_id)
        if rec is None:
            return self.um_per_unit
        stretch = float(np.sqrt(abs(np.linalg.det(rec[1][:, :2]))))
        return self.um_per_unit / stretch if stretch > 0 else None

    def sample_coords(self, sample_id: str) -> np.ndarray:
        if sample_id == ALL_SAMPLES:
            return self.sample_grid().coords
        return self.adata.obsm["spatial"][self.sample_indices(sample_id)]

    def sample_grid(self) -> sample_grid.SampleGrid:
        """Every sample's cells laid out side by side (ALL_SAMPLES), moved by whole steps of
        the analysis hexagons' lattice so the hexagons over them match each sample's own."""
        with self.split_lock:
            if self._grid is None:
                largest = self.largest_sample()
                factor = self.analysis_width or self.default_hex_factor()
                self._grid = sample_grid.layout([(s, self.sample_coords(s)) for s in self.grid_samples()],
                                                factor * self.sample_lattice(largest).spacing,
                                                n_cols=self._grid_cols)
            return self._grid

    def fit_grid_to(self, aspect: float | None) -> bool:
        """Picks the side-by-side layout's number of columns for a plot of this width /
        height; whether that changed the layout (dropping what was measured on it)."""
        with self.split_lock:
            _, sizes = sample_grid.extents([(s, self.sample_coords(s)) for s in self.grid_samples()])
            cols = sample_grid.best_columns(sizes, aspect)
            if cols == self._grid_cols:
                return False
            self._grid_cols = cols
            if self._grid is None or self._grid.n_cols == cols:
                return False
        self.forget_sample_geometry(ALL_SAMPLES)
        return True

    @property
    def left_out(self) -> np.ndarray | None:
        """Mask over all obs of the cells left out of every sample, view, analysis and export:
        those erased or left out by the Cell filter. None: none are."""
        if self.hidden is None:
            return self.filtered
        return self.hidden if self.filtered is None else self.hidden | self.filtered

    def set_hidden(self, mask: np.ndarray | None):
        """Erases the cells where `mask` (over all obs) is True, showing every other cell
        again: they're left out of every sample from then on."""
        with self.split_lock:
            self.hidden = None if mask is None or not mask.any() else np.asarray(mask, dtype=bool)
            self._resplit()

    def set_filtered(self, mask: np.ndarray | None):
        """Leaves out the cells where `mask` (over all obs) is True (the Cell filter's), in
        place of those it left out before."""
        with self.split_lock:
            self.filtered = None if mask is None or not mask.any() else np.asarray(mask, dtype=bool)
            self._resplit()

    def _resplit(self):
        """Each sample's cells, less those left out (hold split_lock)."""
        out = self.left_out
        self.pathway_score_cache.clear()  # per-cell scores of the cells analysed before
        self._sample_indices = {s: (idx if out is None else idx[~out[idx]]) for s, idx in self._split_indices.items()}
        with self._binning_lock:
            self._lattice_cache = {}
            self._binning_cache = {}
            self._level_cache = {}
        self._grid = self._grid_indices = None

    def grid_samples(self) -> list[str]:
        """The samples shown side by side: all but those hidden (all of them if every one is)."""
        shown = [s for s in self.sample_ids if s not in self.hidden_samples]
        return shown or list(self.sample_ids)

    def set_sample_hidden(self, sample: str, hidden: bool):
        """Leaves the sample out of (or puts it back in) the side-by-side view."""
        with self.split_lock:
            if hidden:
                self.hidden_samples.add(sample)
            else:
                self.hidden_samples.discard(sample)
            self._grid = self._grid_indices = None
        self.forget_sample_geometry(ALL_SAMPLES)

    def analysis_cells(self) -> np.ndarray | None:
        """The obs rows per-cell analyses (PCA, UMAP, Leiden, cell typing, scores) run on:
        those not left out. None: every cell."""
        return None if self.left_out is None else self.visible_cells()

    def analysis_expression(self):
        """(Dataset.expression() of only analysis_cells(), those rows or None for all)."""
        rows = self.analysis_cells()
        units = self.expression()
        return (units, None) if rows is None else (units[rows], rows)

    def visible_cells(self) -> np.ndarray:
        """The obs rows not left out (erased, or by the Cell filter)."""
        n = self.adata.n_obs
        out = self.left_out
        return np.arange(n) if out is None else np.flatnonzero(~out)

    def reorder_samples(self, order: list[str]):
        """Puts the samples in this order: in the sample picker and side by side."""
        if sorted(order) != sorted(self.sample_ids) or order == self.sample_ids:
            return
        with self.split_lock:
            col = self.sample_col
            if col is not None and isinstance(self.adata.obs[col].dtype, pd.CategoricalDtype):
                self.adata.obs[col] = self.adata.obs[col].cat.reorder_categories(order)
            self.sample_ids = list(order)
            self._grid = self._grid_indices = None
        self.forget_sample_geometry(ALL_SAMPLES)

    def forget_sample_geometry(self, sample_id: str):
        """Drops whatever was measured on a sample's positions (they just changed), and
        the side-by-side layout, which they're part of."""
        with self.split_lock:
            with self._binning_lock:
                for sid in (sample_id, ALL_SAMPLES):
                    self._lattice_cache.pop(sid, None)
                    for key in [k for k in self._binning_cache if k[0] == sid]:
                        del self._binning_cache[key]
                self._grid = None

    def largest_sample_size(self) -> int:
        return max(len(idx) for idx in self._sample_indices.values())

    def largest_sample(self) -> str:
        """The sample with the most cells."""
        return max(self._sample_indices, key=lambda sid: len(self._sample_indices[sid]))

    def sample_extent(self, sample_id: str) -> tuple[float, float]:
        """(width, height) the sample's cells span, in coordinate units."""
        coords = self.sample_coords(sample_id)
        if len(coords) == 0:
            return 0.0, 0.0
        return float(np.ptp(coords[:, 0])), float(np.ptp(coords[:, 1]))

    def default_hex_factor(self) -> float:
        """The automatic hexagon width, in cell spacings, from the largest sample."""
        largest = self.largest_sample()
        return hexbin.default_width_factor(self.sample_extent(largest), self.sample_lattice(largest).spacing)

    def sample_lattice(self, sample_id: str) -> spatial_plot.Lattice:
        if sample_id == ALL_SAMPLES:  # the samples' cells, only moved: the largest one's spacing
            return self.sample_lattice(self.largest_sample())
        if sample_id not in self._lattice_cache:
            self._lattice_cache[sample_id] = spatial_plot.estimate_lattice(self.sample_coords(sample_id))
        return self._lattice_cache[sample_id]

    def hex_binning(self, sample_id: str, width_factor: float) -> hexbin.HexBinning:
        """Hexagonal bins `width_factor` cell spacings wide over one sample's cells
        (shared by the Spatial view and hexagon-level Leiden clustering)."""
        key = (sample_id, width_factor)
        with self._binning_lock:
            if key in self._binning_cache:
                self._binning_cache[key] = self._binning_cache.pop(key)  # most recently used last
            else:
                widths = list(dict.fromkeys(w for _, w in self._binning_cache))  # least recent first
                if width_factor not in widths and len(widths) >= _BINNING_WIDTHS_KEPT:
                    for old in [k for k in self._binning_cache if k[1] == widths[0]]:
                        del self._binning_cache[old]
                width = width_factor * self.sample_lattice(sample_id).spacing
                self._binning_cache[key] = hexbin.make_hex_binning(self.sample_coords(sample_id), width)
            return self._binning_cache[key]

    def hex_levels(self, sample_id: str, width_factor: float, max_bins: int) -> list[hexbin.HexBinning]:
        """The sample's hexagons `width_factor` cell spacings wide (hex_binning: the ones
        analysed) and coarser display levels above them, each twice as wide, the last with
        at most `max_bins` bins - finest first."""
        base = self.hex_binning(sample_id, width_factor)
        key = (sample_id, width_factor)
        with self._binning_lock:
            # Levels over binnings evicted (or remade after an alignment) are let go.
            for old in [k for k in self._level_cache if k not in self._binning_cache]:
                del self._level_cache[old]
            levels = hexbin.hex_levels(base, max_bins, self._level_cache.get(key))
            self._level_cache[key] = levels
            return levels

    def has_hex_binning(self, sample_id: str, width_factor: float) -> bool:
        """Whether hex_binning would answer right away."""
        return (sample_id, width_factor) in self._binning_cache

    def cell_totals(self, counts=None) -> np.ndarray | None:
        """Each cell's total of self.counts - or, while the app hasn't kept any yet, of
        `counts`, the matrix they will be kept from (None if neither)."""
        counts = self.counts if self.counts is not None else counts
        if counts is None:
            return None
        if self._cell_totals is None:
            self._cell_totals = np.asarray(counts.sum(axis=1)).ravel()
        return self._cell_totals

    def spot_totals(self) -> np.ndarray:
        """Each cell's total counts (cell_totals), or - with no raw counts kept - its total
        of .X: either way 0 exactly for cells / spots with no counts."""
        totals = self.cell_totals()
        if totals is not None:
            return totals
        if self._x_totals is None:
            self._x_totals = np.asarray(self.adata.X.sum(axis=1)).ravel()
        return self._x_totals

    def kept_bins(self, idx: np.ndarray, binning, hex_filter: hexbin.HexFilter | None = None) -> np.ndarray:
        """Boolean mask over `binning`'s bins (of the sample's cells `idx`): those `hex_filter`
        (by default self.hex_filter) analyses - for a coarser display level, those holding
        any analysed hexagon."""
        if getattr(binning, "base", None) is not None:
            base = binning.base
            kept_cells = self.kept_bins(idx, base, hex_filter)[base.cell_bin]
            return binning.sum(kept_cells.astype(float)) > 0
        totals = self.cell_totals()
        return (hex_filter or self.hex_filter).keep(binning, None if totals is None else binning.sum(totals[idx]))

    def kept_binning(self, sample_id: str, width_factor: float, hex_filter: hexbin.HexFilter | None = None):
        """(the sample's cells in analysed bins, a binning of only those bins and cells)."""
        idx = self.sample_indices(sample_id)
        binning = self.hex_binning(sample_id, width_factor)
        cells, kept = binning.subset(self.kept_bins(idx, binning, hex_filter))
        return idx[cells], kept

    # -- gene expression -------------------------------------------------------
    @property
    def raw_spots(self) -> bool:
        """.X still holds raw counts because the app normalized only the hexagons
        (samples too large to normalize spot by spot)."""
        return self.counts is not None and not self.normalized_spots

    def expression(self):
        """An AnnData with this dataset's genes whose .X is log-normalized expression:
        the dataset's own AnnData, or - while .X stays raw counts (raw_spots) - a
        normalize_total (if hex_filter.normalize) + log1p copy of it, made the first time it's needed and kept
        (it doubles the memory .X takes). For per-spot analyses: Leiden on cells,
        pathway scores, differential expression of spots."""
        if not self.raw_spots:
            return self.adata
        if self._lognorm is None:
            self._lognorm = self.log_counts(self.adata.X.copy())
        return self._lognorm

    def log_counts(self, X):
        """An AnnData of raw counts `X` (rows of this dataset's cells; modified in place)
        made the way the cells were: normalize_total if chosen, then log1p."""
        return clustering.log_normalized(X, self.adata, self.hex_filter.normalize)

    def match_gene(self, gene: str) -> str | None:
        """Resolves a gene symbol to this dataset's actual var_names spelling,
        matching case-insensitively so mouse (Col1a1) and human (COL1A1) gene
        symbol conventions both work regardless of which one a gene list (e.g.
        pathways.json) happens to be written in."""
        if gene in self.adata.var_names:
            return gene
        if self._var_upper_lookup is None:
            self._var_upper_lookup = {v.upper(): v for v in self.adata.var_names}
        return self._var_upper_lookup.get(gene.upper())

    def top_variable_genes(self, n: int) -> list[str]:
        """The `n` most highly variable genes, most variable (normalized dispersion) first,
        leaving out background genes. Computed with inplace=False so it never touches
        var['highly_variable'], which PCA/clustering use with their own (larger) gene count."""
        if self._variable_ranking is None:
            adata = self.adata
            if self.raw_spots:  # dispersions need log-normalized data; a sample of the spots is plenty
                if self._lognorm is not None:
                    adata = self._lognorm
                else:
                    n_obs = adata.n_obs  # (not `n`: that's how many genes to return)
                    rows = np.sort(np.random.default_rng(0).choice(n_obs, min(n_obs, _HVG_SAMPLE), replace=False))
                    adata = self.log_counts(adata.X[rows])
            hvg = clustering.seurat_hvg(adata)
            dispersion = hvg["dispersions_norm"].to_numpy(dtype=float)
            ranked = np.argsort(-np.nan_to_num(dispersion, nan=-np.inf), kind="stable")
            self._variable_ranking = ranked[np.isfinite(dispersion[ranked])]
        ranked = self._variable_ranking[~self.background_mask()[self._variable_ranking]]
        return [str(self.adata.var_names[i]) for i in ranked[:n]]

    def gene_values(self, gene: str) -> np.ndarray | None:
        # Index the raw matrix directly (bypassing AnnData's __getitem__, which
        # rebuilds a whole view/obs/var subset just to read one column) - this is
        # what makes repeated single-gene lookups fast on large datasets.
        matched = self.match_gene(gene)
        if matched is None:
            return None
        if matched not in self._gene_cache:
            gene_idx = self.adata.var_names.get_loc(matched)
            col = self.adata.X[:, gene_idx]
            arr = np.asarray(col.todense()).ravel() if sp.issparse(col) else np.asarray(col).ravel()
            self._gene_cache[matched] = arr
        return self._gene_cache[matched]

    def bin_gene_values(self, gene: str, idx: np.ndarray, binning, mask: np.ndarray | None = None):
        """`gene`'s value in each bin of `binning` (over the sample's cells `idx`), made
        the way clustering.hex_profiles makes hexagons: with the pre-normalization counts
        kept, the bin's summed counts of the gene, over its summed total counts and scaled
        to the median total of the sample's analysed bins if hex_filter.normalize, log1p'd
        (bins the filter leaves out are NaN); otherwise its cells' mean. With a boolean
        `mask` (per cell of `idx`), only those cells count, and bins without any are NaN."""
        values = self.gene_values(gene)
        if values is None:
            return None
        if self.counts is None:
            return binning.mean(values[idx], mask)
        matched = self.match_gene(gene)
        if matched not in self._count_cache:
            col = self.counts[:, self.adata.var_names.get_loc(matched)]
            self._count_cache[matched] = (np.asarray(col.todense()).ravel() if sp.issparse(col)
                                          else np.asarray(col).ravel())
        keep = self.kept_bins(idx, binning)
        gene_sums = binning.sum(self._count_cache[matched][idx], mask)
        if self.hex_filter.normalize:
            totals = self.cell_totals()[idx]
            bin_totals = binning.sum(totals, mask)
            kept_totals = (binning.sum(totals) if mask is not None else bin_totals)[keep]
            target = float(np.median(kept_totals[kept_totals > 0])) if (kept_totals > 0).any() else 1.0
            with np.errstate(invalid="ignore", divide="ignore"):
                out = np.where(bin_totals > 0, np.log1p(gene_sums / bin_totals * target), 0.0)
        else:
            out = np.log1p(gene_sums)
        out[~keep] = np.nan
        if mask is not None:
            out[binning.sum(np.ones(len(idx)), mask) == 0] = np.nan
        return out


    @property
    def pools_hexagons(self) -> bool:
        """Whether hexagons are scored from their spots' pooled counts: the load page pooled
        the spots into hexagons, and kept the raw counts."""
        return self.analysis_width is not None and self.counts is not None

    def _pooled_profiles(self, idx: np.ndarray, binning, mask: np.ndarray | None, mask_key):
        """(AnnData of the bins' pooled profiles - made like clustering.hex_profiles: summed
        counts, normalize_total if hex_filter.normalize, log1p - of the bins the hexagon filter
        keeps and with any cell in `mask`; those bins' indices). The last one is kept."""
        # One at a time (the histograms make other samples' in the background): two of
        # these at once would take twice the memory, and each replaces the kept one.
        with self._pooled_lock:
            return self._pooled_profiles_locked(idx, binning, mask, mask_key)

    def _pooled_profiles_locked(self, idx: np.ndarray, binning, mask: np.ndarray | None, mask_key):
        key = (id(binning), mask_key, self.hex_filter)
        if self._pooled_cache is not None and self._pooled_cache[0] == key and self._pooled_cache[1] is binning:
            return self._pooled_cache[2]
        self._pooled_cache = None  # free the old one first: they're big
        weights = binning.sum_matrix
        if mask is not None:
            weights = sp.csr_matrix(weights @ sp.diags(mask.astype(np.float32)))
        keep = self.kept_bins(idx, binning) & (np.asarray(weights.sum(axis=1)).ravel() > 0)
        rows = np.flatnonzero(keep)
        X = self.counts if not sp.issparse(self.counts) or self.counts.format == "csr" else sp.csr_matrix(self.counts)
        parts = clustering.pool_chunks(X, idx, weights[rows])
        pooled = ad.AnnData(clustering._stack_csr(parts, X.shape[1]) if sp.issparse(X) else np.vstack(parts),
                            var=pd.DataFrame(index=self.adata.var_names))
        if self.hex_filter.normalize:
            # The same target as bin_gene_values: the median total of the analysed bins.
            totals = binning.sum(self.cell_totals()[idx])[self.kept_bins(idx, binning)]
            target = float(np.median(totals[totals > 0])) if (totals > 0).any() else 1.0
            sc.pp.normalize_total(pooled, target_sum=target)
        sc.pp.log1p(pooled)
        self._pooled_cache = (key, binning, (pooled, rows))
        return pooled, rows

    def bin_gene_set_scores(self, genes: tuple[str, ...], idx: np.ndarray, binning,
                            mask: np.ndarray | None = None) -> np.ndarray:
        """scanpy score_genes of `genes` on each bin of `binning` (over the sample's cells
        `idx`): on the bin's pooled profile - its cells' summed counts (only those in `mask`,
        if given), normalized as chosen and log1p'd, as hexagons are clustered - with control
        genes picked among the sample's bins. NaN for bins the hexagon filter leaves out or
        without any cell in `mask`. Recent results are cached."""
        mask_key = None if mask is None else hash(mask.tobytes())
        key = (genes, id(binning), mask_key, self.hex_filter)
        cached = self._gene_set_cache.get(key)
        if cached is not None and cached[0] is binning:
            return cached[1]
        pooled, rows = self._pooled_profiles(idx, binning, mask, mask_key)
        scores = np.full(binning.n_bins, np.nan)
        if len(rows):
            sc.tl.score_genes(pooled, gene_list=list(genes), score_name="_score", random_state=0, use_raw=False)
            scores[rows] = pooled.obs.pop("_score").to_numpy(dtype=float)
        if len(self._gene_set_cache) >= _GENE_SET_CACHE_SIZE:
            _evict_oldest(self._gene_set_cache)
        self._gene_set_cache[key] = (binning, scores)
        return scores

    def background_mask(self) -> np.ndarray:
        """Boolean mask over var_names of the background genes self.gene_filter leaves
        out (detection rates measured over all cells)."""
        if self.gene_filter not in self._background_masks:
            self._background_masks[self.gene_filter] = clustering.background_genes(self.adata, self.gene_filter)
        return self._background_masks[self.gene_filter]

    def top_genes_key(self, rows: np.ndarray | None = None, binning=None, k: int = 5) -> tuple:
        """What top_genes' result for these arguments depends on (its cache key)."""
        return (k, None if rows is None else hash(rows.tobytes()), None if binning is None else id(binning),
                self.gene_filter)

    def top_genes(self, rows: np.ndarray | None = None, binning=None, k: int = 5,
                  cached_only: bool = False) -> np.ndarray | None:
        """(n, k) var indices of the k most expressed genes of each cell in `rows` (all
        cells if None) - or, given the binning of those cells, of each bin (its cells'
        summed counts if kept, else their mean) - leaving out background genes. -1 where fewer than k genes are expressed.
        Recent results are cached, so recoloring doesn't recompute them; with `cached_only`,
        None unless the result is already cached."""
        key = self.top_genes_key(rows, binning, k)
        # The binning is kept with the result: binnings can be evicted (hex_binning), and
        # a new one may then reuse the old one's id.
        cached = self._top_genes_cache.get(key)
        if cached_only:
            return cached[1] if cached is not None and cached[0] is binning else None
        if cached is None or cached[0] is not binning:
            # Normalizing a bin's summed counts doesn't change their order, so ranking
            # the sums ranks the genes as the normalized bin would.
            source = self.counts if binning is not None and self.counts is not None else self.adata.X
            X = source if rows is None else source[rows]
            if binning is not None:
                X = (binning.sum_matrix if self.counts is not None else binning.mean_matrix) @ X
            self._top_genes_cache.pop(key, None)
            if len(self._top_genes_cache) >= _TOP_GENES_CACHE_SIZE:
                _evict_oldest(self._top_genes_cache)
            cached = self._top_genes_cache[key] = (binning, top_k_per_row(X, k, exclude=self.background_mask()))
        return cached[1]


class AppState:
    def __init__(self):
        self.spatial: Dataset | None = None
        self.pathways: dict = {}
        self.pathways_path: str = ""
        # Called with a pathway name whenever the Pathways tab adds/changes/removes one.
        self.pathway_listeners: list = []
        # Called with (dataset, field name) whenever an obs column is added to a
        # dataset from inside the viewer (e.g. re-running Leiden clustering).
        self.field_listeners: list = []
        # Full-page "working..." overlay for long steps (viewer.busy_overlay.BusyOverlay).
        self.busy = None
        # Pop-up with differential-expression results between regions (de_dialog.DEDialog).
        self.de_dialog = None
        # Pop-up choosing what goes into a standalone HTML page (html_export_dialog.HtmlExportDialog).
        self.html_export = None
        # Cell-typing settings (celltype_controls.CellTypingControls), shared by the
        # landing page and the Spatial tab so choices carry over.
        self.celltyping = None
        # Background genes left out of PCA / Leiden and cell typing
        # (gene_filter_controls.GeneFilterControls), shared like the cell-typing settings.
        self.gene_filter = None
        # Which hexagons are analysed and whether they're normalized
        # (hex_filter_controls.HexFilterControls), shared like the background genes.
        self.hex_filter = None
        # Preprocessing -> Cell filter (cell_filter_controls.CellFilterControls) and ->
        # Highly variable genes (hvg_controls.HVGControls).
        self.cell_filter = None
        self.hvg = None
        # Called with each new celltyping.CellTypingResult (e.g. to refresh the Cell types tab).
        self.celltype_listeners: list = []
        # async (cluster_col) -> None: cell-types a clustering of the spatial data and
        # shows the result (set by the Spatial tab, used by the Cell types tab).
        self.run_celltyping = None
        # The Spatial tab's drawn regions (regions.Regions), for the Align image tab.
        self.regions = None
        self.embedding_regions = None  # (regions.Regions) drawn on the embeddings
        # Called with a sample's id after the Align image tab moved its cells (or put them back).
        self.alignment_listeners: list = []
        # Called with no arguments after a tissue image was loaded into uns['spatial'].
        self.image_listeners: list = []
        # () -> None: builds the viewer's tabs anew, on state.spatial (set by the app).
        self.rebuild_viewer = None
        from .history import History  # (light; kept here so state has no other new imports)
        self.history = History()  # undo / redo of the canvas's editing tools
        # Called with no arguments after cells are erased or shown again (dataset.hidden).
        self.erase_listeners: list = []
        # The sample the Spatial tab opens on, if not the first (e.g. one just added).
        self.start_sample: str | None = None
