"""Low-dimensional embeddings of the cells, for the Single cell tab: which obsm entries can
be shown, and PCA / UMAP / t-SNE computed on demand.

PCA is made like the clustering's (clustering._analysis_genes: highly variable genes,
background genes left out, scaled); UMAP and t-SNE are made from the PCA, so a file's own
X_pca is used as it is. An embedding of only some cells (a lasso selection) gets its own
PCA, on the genes most variable within those cells, and NaN for the other cells.

By default each is fit on the cells not left out (erased, or by the Cell filter), and the
left-out ones are placed in it afterwards (projected onto the PCA's axes; in UMAP / t-SNE
at their nearest kept cells): hidden while left out, where they belong if brought back.
"""
from __future__ import annotations

import hashlib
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
    rows are all numbers; or the viewer's own X_pca, which has NaN rows for cells left
    out), or None."""
    if PCA_KEY in embedding_keys(adata):
        return PCA_KEY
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


class _Cells:
    """Which cells an embedding covers (`scope`: a selection's cells, or every cell), which
    of them it's fit on (`fit`) and which are only placed in it afterwards (`rest`, the
    ones left out - erased, or by the Cell filter - when fitting on the kept cells only)."""

    def __init__(self, dataset, cells: np.ndarray | None, kept_only: bool):
        n = dataset.adata.n_obs
        self.kept_only = kept_only
        self.subset = cells is not None
        self.scope = np.arange(n) if cells is None else np.asarray(cells)
        out = dataset.left_out
        if kept_only and out is not None:
            left = out[self.scope]
            self.fit, self.rest = self.scope[~left], self.scope[left]
        else:
            self.fit, self.rest = self.scope, self.scope[:0]

    def signature(self, dataset) -> bytes:
        """Identifies the fit cells (and the cells covered), to tell whether a stored PCA fits."""
        mask = np.zeros(dataset.adata.n_obs, dtype=np.uint8)
        mask[self.scope] = 1
        mask[self.fit] = 2
        return hashlib.sha1(mask.tobytes()).digest()


def _fits(dataset) -> dict:
    """{obsm key: _Cells.signature} of the embeddings the viewer computed."""
    return dataset.__dict__.setdefault("embedding_fits", {})


def _check_cells(cells: np.ndarray | None, at_least: int = MIN_SUBSET_CELLS):
    if cells is not None and len(cells) < at_least:
        raise ValueError(f"The selection has {len(cells):,} cells to fit on - at least {at_least} are needed.")


def _pca_fit_and_place(dataset, which: _Cells, report, gene_filter, n_comps: int) -> np.ndarray:
    """(len(which.scope), k) PCs: a PCA fit on which.fit's cells (the genes the clustering
    uses; for a selection, the ones most variable within it, as the file's highly_variable
    choice was made on all cells), with which.rest's cells projected onto the same axes -
    scaled with the fit cells' gene scales, centered on their means. Rows in scope order."""
    units = dataset.expression()
    fit_units = units if len(which.fit) == units.n_obs else units[which.fit]
    genes = clustering._analysis_genes(fit_units, report, gene_filter, use_file_hvg=not which.subset)
    report(f"Scaling {int(genes.sum()):,} genes in {len(which.fit):,} cells")
    tmp = fit_units[:, genes].copy()
    zero_center = not sp.issparse(tmp.X)
    sc.pp.scale(tmp, zero_center=zero_center, max_value=10)
    n = max(2, min(n_comps, tmp.n_vars - 1, tmp.n_obs - 1))
    report(f"Computing PCA ({n} components)")
    sc.pp.pca(tmp, n_comps=n, svd_solver="arpack")
    scores = np.full((len(which.scope), n), np.nan, dtype=np.float32)
    pos = {"fit": np.searchsorted(which.scope, which.fit), "rest": np.searchsorted(which.scope, which.rest)}
    scores[pos["fit"]] = tmp.obsm["X_pca"]
    if len(which.rest):
        report(f"Placing the {len(which.rest):,} left-out cells on the same axes")
        loadings = np.asarray(tmp.varm["PCs"], dtype=np.float64)
        std = np.array(tmp.var["std"], dtype=np.float64)
        std[std == 0] = 1
        mean = np.asarray(tmp.var["mean"], dtype=np.float64) if zero_center else 0.0
        fit_mean = np.asarray(tmp.X.mean(axis=0), dtype=np.float64).ravel()
        offset = fit_mean @ loadings
        cols = np.flatnonzero(genes)
        for start in range(0, len(which.rest), 50_000):
            X = units.X[which.rest[start:start + 50_000]][:, cols]
            if sp.issparse(X):
                X = sp.csr_matrix(X.multiply(1 / std), dtype=np.float64)
                np.minimum(X.data, 10, out=X.data)
                part = X @ loadings
            else:
                X = np.clip((np.asarray(X, dtype=np.float64) - mean) / std, -10 if zero_center else None, 10)
                part = X @ loadings
            scores[pos["rest"][start:start + 50_000]] = np.asarray(part) - offset
    return scores


def compute_pca(dataset, report=_no_report, gene_filter=None, n_comps: int = N_PCS, cells=None,
                name: str | None = None, kept_only: bool = True) -> str:
    """obsm['X_pca'] of the cells' log-normalized expression (Dataset.expression) - or, with
    `cells` (selection `name`), obsm['X_pca_<name>'] of only those cells. `kept_only`: fit on
    the cells not left out (erased, or by the Cell filter), and place those left out on the
    same axes, so they show up there if they're brought back; else fit on all of them."""
    which = _Cells(dataset, cells if name is not None else None, kept_only)
    if which.subset:
        _check_cells(which.fit)
    key = subset_key(PCA_KEY, name if which.subset else None)
    _store(dataset, key, _pca_fit_and_place(dataset, which, report, gene_filter, n_comps),
           which.scope if which.subset else None)
    _fits(dataset)[key] = which.signature(dataset)
    return key


def _pcs(dataset, which: _Cells, report, gene_filter, n_pcs: int) -> np.ndarray:
    """The PCs UMAP / t-SNE start from, in which.scope's order: the first `n_pcs` of
    obsm['X_pca'] if fit on the same cells (or the file's own, with nothing left out),
    else of a PCA made now (a selection's is made every time, as it may have changed)."""
    if which.subset:
        return _pca_fit_and_place(dataset, which, report, gene_filter, max(N_PCS, n_pcs))[:, :n_pcs]
    obsm = dataset.adata.obsm
    stored = _fits(dataset).get(PCA_KEY)
    usable = PCA_KEY in obsm and (
        stored == which.signature(dataset) if stored is not None
        else dataset.left_out is None and np.isfinite(np.asarray(obsm[PCA_KEY])[:, 0]).all())
    if not usable:
        compute_pca(dataset, report, gene_filter, n_comps=max(N_PCS, n_pcs), kept_only=which.kept_only)
    return np.asarray(obsm[PCA_KEY], dtype=np.float32)[which.scope, :n_pcs]


def _bare(n: int, pcs: np.ndarray) -> ad.AnnData:
    """An AnnData of just the cells' PCs - all UMAP / t-SNE need, without a copy of the expression."""
    out = ad.AnnData(obs=pd.DataFrame(index=pd.Index(np.arange(n).astype(str))))
    out.obsm[PCA_KEY] = pcs
    return out


#: how many of the nearest fit cells (in PC space) a placed cell's position averages
N_PLACE_NEIGHBORS = 10


def _place(fit_pcs: np.ndarray, fit_coords: np.ndarray, rest_pcs: np.ndarray, report) -> np.ndarray:
    """Positions in an embedding of cells it wasn't fit on: the mean of their nearest fit
    cells' positions (by PCs), weighted by closeness - how scanpy's ingest maps cells too."""
    k = min(N_PLACE_NEIGHBORS, len(fit_pcs))
    report(f"Placing {len(rest_pcs):,} left-out cells by their {k} nearest kept cells")
    if len(fit_pcs) < 50_000:
        from sklearn.neighbors import NearestNeighbors
        dist, idx = NearestNeighbors(n_neighbors=k).fit(fit_pcs).kneighbors(rest_pcs)
    else:
        from pynndescent import NNDescent
        idx, dist = NNDescent(fit_pcs, n_neighbors=max(k, 15), random_state=0).query(rest_pcs, k=k)
    weights = 1.0 / (dist + 1e-6)
    weights /= weights.sum(axis=1, keepdims=True)
    return np.einsum("rk,rkd->rd", weights, fit_coords[idx]).astype(np.float32)


def _fit_and_place(dataset, which: _Cells, pcs: np.ndarray, embed, report) -> np.ndarray:
    """(len(which.scope), d): `embed`(PCs of the fit cells) for them, the rest placed in it."""
    fit_pos = np.searchsorted(which.scope, which.fit)
    fit_coords = np.asarray(embed(pcs[fit_pos]), dtype=np.float32)
    out = np.full((len(which.scope), fit_coords.shape[1]), np.nan, dtype=np.float32)
    out[fit_pos] = fit_coords
    if len(which.rest):
        rest_pos = np.searchsorted(which.scope, which.rest)
        out[rest_pos] = _place(pcs[fit_pos], fit_coords, pcs[rest_pos], report)
    return out


def compute_umap(dataset, n_components: int = N_COMPONENTS, report=_no_report, gene_filter=None, cells=None,
                 name: str | None = None, n_pcs: int = N_PCS_USED, n_neighbors: int = N_NEIGHBORS,
                 min_dist: float = MIN_DIST, kept_only: bool = True) -> str:
    """obsm['X_umap'] (`n_components` columns), from a neighbor graph on the PCs - with
    `cells` (selection `name`), of only those cells (obsm['X_umap_<name>']). `kept_only`:
    as compute_pca."""
    which = _Cells(dataset, cells if name is not None else None, kept_only)
    _check_cells(which.fit if which.subset else None)
    pcs = _pcs(dataset, which, report, gene_filter, n_pcs)

    def embed(fit_pcs):
        n = len(fit_pcs)
        tmp = _bare(n, fit_pcs)
        k = max(2, min(int(n_neighbors), n - 1))
        report(f"Building the neighbor graph ({k} neighbors per cell, {fit_pcs.shape[1]} PCs)")
        sc.pp.neighbors(tmp, n_neighbors=k, use_rep=PCA_KEY, transformer=clustering._knn_transformer(n, k))
        report(f"Computing a {n_components}-D UMAP of {n:,} cells (min_dist {min_dist:g})")
        sc.tl.umap(tmp, n_components=n_components, min_dist=float(min_dist), random_state=0)
        return tmp.obsm["X_umap"]

    key = subset_key(UMAP_KEY, name if which.subset else None)
    _store(dataset, key, _fit_and_place(dataset, which, pcs, embed, report), which.scope if which.subset else None)
    return key


def compute_tsne(dataset, n_components: int = N_COMPONENTS, report=_no_report, gene_filter=None, cells=None,
                 name: str | None = None, n_pcs: int = N_PCS_USED, perplexity: float = PERPLEXITY,
                 kept_only: bool = True) -> str:
    """obsm['X_tsne'] (`n_components` columns, at most MAX_TSNE_COMPONENTS), from the PCs -
    with `cells` (selection `name`), of only those cells. `kept_only`: as compute_pca."""
    n_components = max(2, min(int(n_components), MAX_TSNE_COMPONENTS))
    which = _Cells(dataset, cells if name is not None else None, kept_only)
    _check_cells(which.fit if which.subset else None)
    pcs = _pcs(dataset, which, report, gene_filter, n_pcs)

    def embed(fit_pcs):
        n = len(fit_pcs)
        tmp = _bare(n, fit_pcs)
        perp = float(min(perplexity, max(1.0, (n - 1) / 3)))  # t-SNE needs perplexity < n / 3
        report(f"Computing a {n_components}-D t-SNE of {n:,} cells (perplexity {perp:g})")
        sc.tl.tsne(tmp, use_rep=PCA_KEY, n_components=n_components, perplexity=perp, random_state=0)
        return tmp.obsm["X_tsne"]

    key = subset_key(TSNE_KEY, name if which.subset else None)
    _store(dataset, key, _fit_and_place(dataset, which, pcs, embed, report), which.scope if which.subset else None)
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
