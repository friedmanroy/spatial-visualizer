"""Low-dimensional embeddings of the cells, for the Single cell tab: which obsm entries can
be shown, and PCA / UMAP / t-SNE computed on demand.

PCA is made like the clustering's (clustering._analysis_genes: highly variable genes,
background genes left out, scaled); UMAP and t-SNE are made from the PCA, so a file's own
X_pca is used as it is. An embedding of only some cells (a lasso selection) gets its own
PCA, on the genes most variable within those cells, and NaN for the other cells.
"""
from __future__ import annotations

import re

import anndata as ad
import contourpy
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy import ndimage

from . import clustering
from .state import SPATIAL_KEYS

PCA_KEY = "X_pca"
UMAP_KEY = "X_umap"
#: an older viewer's 3-D UMAP (now X_umap holds as many components as chosen); opened in 3-D
UMAP_3D_KEY = "X_umap_3d"
TSNE_KEY = "X_tsne"
#: principal components computed
N_PCS = 50
#: ...of which UMAP / t-SNE use the first this many
N_PCS_USED = 30
N_NEIGHBORS = 15
#: components UMAP and t-SNE make (3: the Single cell tab can show them in 2-D or 3-D)
N_COMPONENTS = 3
#: most components t-SNE makes (scikit-learn's Barnes-Hut t-SNE allows no more)
MAX_TSNE_COMPONENTS = 3
#: UMAP's min_dist (scanpy's default): how tightly it packs neighboring cells
MIN_DIST = 0.5
#: t-SNE's perplexity (scanpy's default): roughly the number of neighbors it keeps close
PERPLEXITY = 30.0
#: fewest cells an embedding of a selection is computed for
MIN_SUBSET_CELLS = 10
#: bins along the longer side of the view when outlining a selection's cells (cell_outlines)
OUTLINE_GRID = 150


def _no_report(text: str):
    pass


def embedding_keys(adata) -> list[str]:
    """obsm entries that can be shown: numeric, one row per cell, at least 2 columns -
    the viewer's own coordinates left out."""
    out = []
    for key in adata.obsm.keys():
        if key in SPATIAL_KEYS:
            continue
        try:
            arr = np.asarray(adata.obsm[key])
        except Exception:
            continue
        if arr.ndim == 2 and arr.shape[0] == adata.n_obs and arr.shape[1] >= 2 and np.issubdtype(arr.dtype, np.number):
            out.append(str(key))
    return out


def pca_key(adata) -> str | None:
    """The file's PCA of all cells (the shortest obsm key with "pca" in it whose first cell
    rows are all numbers), or None."""
    for key in sorted((k for k in embedding_keys(adata) if "pca" in k.lower()), key=len):
        if np.isfinite(np.asarray(adata.obsm[key])[:, 0]).all():
            return key
    return None


def default_key(keys: list[str]) -> str | None:
    """The embedding to open on: a PCA, else a UMAP, else t-SNE, else the first."""
    for wanted in ("pca", "umap", "tsne"):
        found = [k for k in keys if wanted in k.lower()]
        if found:
            return min(found, key=len)
    return keys[0] if keys else None


def subset_key(base: str, name: str | None) -> str:
    """obsm key of an embedding of only the cells of selection `name` (e.g. X_umap_Selection_1),
    or `base` for all cells."""
    if not name:
        return base
    return f"{base}_{re.sub(r'[^0-9A-Za-z]+', '_', name).strip('_') or 'selection'}"


def _store(dataset, key: str, values: np.ndarray, cells: np.ndarray | None):
    """obsm[key] = values; for a subset, the other cells get NaN (they aren't drawn)."""
    values = np.asarray(values, dtype=np.float32)
    if cells is not None:
        full = np.full((dataset.adata.n_obs, values.shape[1]), np.nan, dtype=np.float32)
        full[cells] = values
        values = full
    dataset.adata.obsm[key] = values


def _check_cells(cells: np.ndarray | None, at_least: int = MIN_SUBSET_CELLS):
    if cells is not None and len(cells) < at_least:
        raise ValueError(f"The selection has {len(cells):,} cells - at least {at_least} are needed.")


def _subset_pcs(dataset, cells, report, gene_filter, n_comps: int = N_PCS) -> np.ndarray:
    """(len(cells), k) PCs of only `cells`, with their own most variable genes (the file's
    highly_variable choice was made on all cells, so it's not used)."""
    units = dataset.expression()[cells]
    genes = clustering._analysis_genes(units, report, gene_filter, use_file_hvg=False)
    report(f"Scaling {int(genes.sum()):,} genes in {len(cells):,} cells")
    tmp = units[:, genes].copy()
    sc.pp.scale(tmp, zero_center=not sp.issparse(tmp.X), max_value=10)
    n = max(2, min(n_comps, tmp.n_vars - 1, tmp.n_obs - 1))
    report(f"Computing PCA ({n} components)")
    sc.pp.pca(tmp, n_comps=n, svd_solver="arpack")
    return tmp.obsm["X_pca"].astype(np.float32)


def compute_pca(dataset, report=_no_report, gene_filter=None, n_comps: int = N_PCS, cells=None,
                name: str | None = None) -> str:
    """obsm['X_pca'] of the cells' log-normalized expression (Dataset.expression) - or, with
    `cells` (selection `name`), obsm['X_pca_<name>'] of only those cells."""
    if cells is not None:
        _check_cells(cells)
        key = subset_key(PCA_KEY, name)
        _store(dataset, key, _subset_pcs(dataset, cells, report, gene_filter, n_comps), cells)
        return key
    units = dataset.expression()
    genes = clustering._analysis_genes(units, report, gene_filter)
    report(f"Scaling {int(genes.sum()):,} genes in {units.n_obs:,} cells")
    tmp = units[:, genes].copy()
    sc.pp.scale(tmp, zero_center=not sp.issparse(tmp.X), max_value=10)
    n = max(2, min(n_comps, tmp.n_vars - 1, tmp.n_obs - 1))
    report(f"Computing PCA ({n} components)")
    sc.pp.pca(tmp, n_comps=n, svd_solver="arpack")
    dataset.adata.obsm[PCA_KEY] = tmp.obsm["X_pca"].astype(np.float32)
    return PCA_KEY


def _pcs(dataset, report, gene_filter, n_pcs: int, cells=None) -> np.ndarray:
    """The PCs UMAP / t-SNE start from: the first `n_pcs` of obsm['X_pca'] (computed if
    missing) - or, for a subset, of a PCA of only those cells (computed every time, as the
    selection may have changed)."""
    if cells is not None:
        _check_cells(cells)
        return _subset_pcs(dataset, cells, report, gene_filter, max(N_PCS, n_pcs))[:, :n_pcs]
    if PCA_KEY not in dataset.adata.obsm:
        compute_pca(dataset, report, gene_filter, n_comps=max(N_PCS, n_pcs))
    pcs = np.asarray(dataset.adata.obsm[PCA_KEY], dtype=np.float32)
    return pcs[:, :n_pcs]


def _bare(n: int, pcs: np.ndarray) -> ad.AnnData:
    """An AnnData of just the cells' PCs - all UMAP / t-SNE need, without a copy of the expression."""
    out = ad.AnnData(obs=pd.DataFrame(index=pd.Index(np.arange(n).astype(str))))
    out.obsm[PCA_KEY] = pcs
    return out


def compute_umap(dataset, n_components: int = N_COMPONENTS, report=_no_report, gene_filter=None, cells=None,
                 name: str | None = None, n_pcs: int = N_PCS_USED, n_neighbors: int = N_NEIGHBORS,
                 min_dist: float = MIN_DIST) -> str:
    """obsm['X_umap'] (`n_components` columns), from a neighbor graph on the PCs - with
    `cells` (selection `name`), of only those cells (obsm['X_umap_<name>'])."""
    pcs = _pcs(dataset, report, gene_filter, n_pcs, cells)
    n = len(pcs)
    tmp = _bare(n, pcs)
    k = max(2, min(int(n_neighbors), n - 1))
    report(f"Building the neighbor graph ({k} neighbors per cell, {pcs.shape[1]} PCs)")
    sc.pp.neighbors(tmp, n_neighbors=k, use_rep=PCA_KEY, transformer=clustering._knn_transformer(n, k))
    report(f"Computing a {n_components}-D UMAP of {n:,} cells (min_dist {min_dist:g})")
    sc.tl.umap(tmp, n_components=n_components, min_dist=float(min_dist), random_state=0)
    key = subset_key(UMAP_KEY, name if cells is not None else None)
    _store(dataset, key, tmp.obsm["X_umap"], cells)
    return key


def compute_tsne(dataset, n_components: int = N_COMPONENTS, report=_no_report, gene_filter=None, cells=None,
                 name: str | None = None, n_pcs: int = N_PCS_USED, perplexity: float = PERPLEXITY) -> str:
    """obsm['X_tsne'] (`n_components` columns, at most MAX_TSNE_COMPONENTS), from the PCs -
    with `cells` (selection `name`), of only those cells."""
    n_components = max(2, min(int(n_components), MAX_TSNE_COMPONENTS))
    pcs = _pcs(dataset, report, gene_filter, n_pcs, cells)
    n = len(pcs)
    tmp = _bare(n, pcs)
    perplexity = float(min(perplexity, max(1.0, (n - 1) / 3)))  # t-SNE needs perplexity < n / 3
    report(f"Computing a {n_components}-D t-SNE of {n:,} cells (perplexity {perplexity:g})")
    sc.tl.tsne(tmp, use_rep=PCA_KEY, n_components=n_components, perplexity=perplexity, random_state=0)
    key = subset_key(TSNE_KEY, name if cells is not None else None)
    _store(dataset, key, tmp.obsm["X_tsne"], cells)
    return key


def cell_outlines(xy: np.ndarray, cells: np.ndarray, grid: int = OUTLINE_GRID,
                  fill_holes: bool = True) -> list[np.ndarray]:
    """Closed outlines ((k, 2) arrays) around where `cells` lie among all the points `xy`
    (n, 2), as drawn: the cells are binned on a grid (`grid` bins along the longer side of
    all the points' extent, coarser for sparse cells), gaps and holes closed and the edge smoothed, and clumps holding only a
    few strays left out. Several outlines if the cells lie in separate places. `fill_holes`:
    False keeps the holes (a region with parts cut out), as outlines of their own."""
    finite = np.isfinite(xy).all(axis=1)
    pts = xy[cells]
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 3 or not finite.any():
        return []
    lo, hi = xy[finite].min(axis=0), xy[finite].max(axis=0)
    # Bins no smaller than the cells' own typical spacing, so a sparse selection makes one smooth
    # outline rather than many fragments.
    spacing = float(np.sqrt(np.prod(np.ptp(pts, axis=0) + 1e-12) / len(pts)))
    step = max(float(max(hi - lo)) / grid, spacing) or 1.0
    pad = 4
    origin = lo - pad * step
    nx, ny = (np.ceil((hi - lo) / step).astype(int) + 2 * pad + 1)
    ij = np.clip(((pts - origin) / step).astype(int), 0, [nx - 1, ny - 1])
    counts = np.zeros((ny, nx))
    np.add.at(counts, (ij[:, 1], ij[:, 0]), 1)
    mask = ndimage.binary_closing(counts > 0, iterations=2) | (counts > 0)
    if fill_holes:
        mask = ndimage.binary_fill_holes(mask)
    labels, k = ndimage.label(mask)
    if k > 1:  # leave out clumps of a few strays
        per_clump = ndimage.sum(counts, labels, index=np.arange(1, k + 1))
        keep = np.flatnonzero(per_clump >= max(3, 0.02 * len(pts))) + 1
        mask = np.isin(labels, keep)
    mask = ndimage.binary_dilation(mask)
    z = ndimage.gaussian_filter(mask.astype(float), 1.0)
    xs = origin[0] + (np.arange(nx) + 0.5) * step
    ys = origin[1] + (np.arange(ny) + 0.5) * step
    lines = contourpy.contour_generator(x=xs, y=ys, z=z).lines(0.5)
    return [line for line in lines if len(line) >= 4]


def rotation(yaw: float, pitch: float) -> np.ndarray:
    """(2, 3) matrix projecting 3-D points onto the screen after turning them `yaw` around the
    vertical axis, then `pitch` around the horizontal one - the same as the browser's _PROJECT_JS."""
    ca, sa, cb, sb = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    return np.array([[ca, 0.0, sa],
                     [sb * sa, cb, -sb * ca]])


def unit_cube(points: np.ndarray) -> np.ndarray:
    """`points` (n, 3) centered on their middle and scaled so the farthest is ~1 away
    (robustly: the 99.5th percentile), each axis by the same factor."""
    pts = np.asarray(points, dtype=np.float64)
    if not len(pts):
        return pts.astype(np.float32)
    center = (np.nanpercentile(pts, 0.5, axis=0) + np.nanpercentile(pts, 99.5, axis=0)) / 2
    pts = pts - center
    r = np.nanpercentile(np.linalg.norm(pts, axis=1), 99.5)
    return (pts / (r if r > 0 else 1.0)).astype(np.float32)
