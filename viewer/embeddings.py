"""Low-dimensional embeddings of the cells, for the Single cell tab: which obsm entries can
be shown, and PCA / UMAP / t-SNE computed on demand.

PCA is made like the clustering's (clustering._analysis_genes: highly variable genes,
background genes left out, scaled); UMAP and t-SNE are made from the PCA, so a file's own
X_pca is used as it is.
"""
from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

from . import clustering
from .state import SPATIAL_KEYS

PCA_KEY = "X_pca"
UMAP_KEY = "X_umap"
UMAP_3D_KEY = "X_umap_3d"
TSNE_KEY = "X_tsne"
#: principal components computed
N_PCS = 50
#: ...of which UMAP / t-SNE use the first this many
N_PCS_USED = 30
N_NEIGHBORS = 15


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


def default_key(keys: list[str]) -> str | None:
    """The embedding to open on: a UMAP, else t-SNE, else PCA, else the first."""
    for wanted in ("umap", "tsne", "pca"):
        found = [k for k in keys if wanted in k.lower()]
        if found:
            return min(found, key=len)
    return keys[0] if keys else None


def compute_pca(dataset, report=_no_report, gene_filter=None, n_comps: int = N_PCS) -> str:
    """obsm['X_pca'] of the cells' log-normalized expression (Dataset.expression)."""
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


def _pcs(dataset, report, gene_filter) -> np.ndarray:
    if PCA_KEY not in dataset.adata.obsm:
        compute_pca(dataset, report, gene_filter)
    pcs = np.asarray(dataset.adata.obsm[PCA_KEY], dtype=np.float32)
    return pcs[:, :N_PCS_USED]


def _bare(n: int, pcs: np.ndarray) -> ad.AnnData:
    """An AnnData of just the cells' PCs - all UMAP / t-SNE need, without a copy of the expression."""
    out = ad.AnnData(obs=pd.DataFrame(index=pd.Index(np.arange(n).astype(str))))
    out.obsm[PCA_KEY] = pcs
    return out


def compute_umap(dataset, n_components: int = 2, report=_no_report, gene_filter=None) -> str:
    """obsm['X_umap'] (or 'X_umap_3d' for 3 dimensions), from a neighbor graph on the PCs."""
    pcs = _pcs(dataset, report, gene_filter)
    n = dataset.adata.n_obs
    tmp = _bare(n, pcs)
    k = max(2, min(N_NEIGHBORS, n - 1))
    report(f"Building the neighbor graph ({k} neighbors per cell, {pcs.shape[1]} PCs)")
    sc.pp.neighbors(tmp, n_neighbors=k, use_rep=PCA_KEY, transformer=clustering._knn_transformer(n, k))
    report(f"Computing a {n_components}-D UMAP of {n:,} cells")
    sc.tl.umap(tmp, n_components=n_components, random_state=0)
    key = UMAP_KEY if n_components == 2 else UMAP_3D_KEY
    dataset.adata.obsm[key] = tmp.obsm["X_umap"].astype(np.float32)
    return key


def compute_tsne(dataset, report=_no_report, gene_filter=None) -> str:
    """obsm['X_tsne'], from the PCs."""
    pcs = _pcs(dataset, report, gene_filter)
    tmp = _bare(dataset.adata.n_obs, pcs)
    report(f"Computing t-SNE of {dataset.adata.n_obs:,} cells")
    sc.tl.tsne(tmp, use_rep=PCA_KEY, random_state=0)
    dataset.adata.obsm[TSNE_KEY] = tmp.obsm["X_tsne"].astype(np.float32)
    return TSNE_KEY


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
