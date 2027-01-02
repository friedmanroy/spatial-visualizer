"""Shared scanpy preprocessing (HVG -> scale -> PCA -> neighbor graph) used for
Leiden clustering.

Always works on a highly-variable-gene subset *copy*, so the dataset's own .X (used
elsewhere for gene-expression coloring) is never mutated by scaling.

Sub-cellular spots (Xenium transcripts, Open-ST, Visium HD...) are too sparse to cluster
or type one by one, so everything here can instead work on hexagonal bins, and each spot
gets its bin's result. A bin's profile is its spots' summed raw counts, optionally
normalized and always log1p'd as one unit (see hex_profiles) - not an average of the spots'
own log values. Bins with too little data are left out first (hexbin.HexFilter), and their
spots stay unlabeled.

Broadly expressed "background" genes (mitochondrial, ribosomal, or detected almost
everywhere) can be left out of the genes PCA / Leiden use - see GeneFilter.
"""
from __future__ import annotations

from dataclasses import dataclass

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

DEFAULT_N_PCS = 10
DEFAULT_N_NEIGHBORS = 15
DEFAULT_LEIDEN_RESOLUTION = 1.0
#: principal components added as fields when a file is opened (add_principal_components)
N_LOAD_PCS = 5
#: sparse hexagon profiles are summed this many hexagons at a time
_PROFILE_CHUNK = 2_000
#: gene-name prefixes (case-insensitive) of mitochondrial and ribosomal-protein genes
MITO_PREFIXES = ("MT-", "MT.")
RIBO_PREFIXES = ("RPS", "RPL", "MRPS", "MRPL")


@dataclass(frozen=True)
class GeneFilter:
    """Background genes to leave out of PCA / Leiden (and cell typing)."""
    mito: bool = True
    ribo: bool = False
    #: leave out genes detected (> 0) in more than this fraction of the cells / hexagons
    #: being analysed; None = keep them
    max_detected: float | None = None
    #: genes outside the Gene filter's ranges (cells detected in, total counts): left out too
    excluded: frozenset = frozenset()
    #: the highly variable genes chosen (Preprocessing -> Highly variable genes): PCA / Leiden
    #: use these (less any left out) instead of finding their own; None = find their own
    hvg: frozenset | None = None

    def describe(self) -> str:
        parts = (["mitochondrial"] if self.mito else []) + (["ribosomal"] if self.ribo else [])
        if self.max_detected is not None:
            parts.append(f"detected in >{self.max_detected:.0%}")
        text = ("without " + ", ".join(parts) + " genes") if parts else "all genes"
        if self.excluded:
            text += f", without {len(self.excluded):,} genes outside the gene filter's ranges"
        return text + (f", {len(self.hvg):,} highly variable genes" if self.hvg is not None else "")


NO_FILTER = GeneFilter(mito=False)


def background_genes(adata, gene_filter: GeneFilter | None) -> np.ndarray:
    """Boolean mask over adata.var_names of the genes `gene_filter` leaves out. The
    detection rate is measured on `adata` itself (cells, or hexagon profiles)."""
    out = np.zeros(adata.n_vars, dtype=bool)
    if gene_filter is None:
        return out
    upper = np.array([str(g).upper() for g in adata.var_names])
    if gene_filter.mito:
        out |= np.char.startswith(upper, MITO_PREFIXES[0]) | np.char.startswith(upper, MITO_PREFIXES[1])
    if gene_filter.ribo:
        for prefix in RIBO_PREFIXES:
            out |= np.char.startswith(upper, prefix)
    if gene_filter.max_detected is not None and adata.n_obs:
        X = adata.X
        detected = (np.asarray((X > 0).sum(axis=0)).ravel() if sp.issparse(X)
                    else np.asarray((np.asarray(X) > 0).sum(axis=0)).ravel())
        out |= detected / adata.n_obs > gene_filter.max_detected
    if gene_filter.excluded:
        out |= np.isin(np.asarray(adata.var_names).astype(str), list(gene_filter.excluded))
    return out


#: how many stored values `looks_like_raw_counts` inspects (enough to be reliable, cheap on huge files)
_RAW_CHECK_SAMPLE = 100_000


def looks_like_raw_counts(adata) -> bool:
    """True if .X holds non-negative whole numbers (judged on a random sample of its
    stored values, not just the first rows'), i.e. raw counts that still need
    normalizing. Normalized / log1p data has fractions."""
    X = adata.X
    values = X.data if sp.issparse(X) else np.asarray(X).ravel()
    if values.size == 0:
        return False
    if values.size > _RAW_CHECK_SAMPLE:
        values = values[np.random.default_rng(0).choice(values.size, _RAW_CHECK_SAMPLE, replace=False)]
    return bool(np.all(values >= 0) and np.all(values == np.round(values)))


def normalize_if_raw(adata) -> bool:
    """normalize_total + log1p, but only if .X still looks like raw counts, so loading
    an already-normalized file doesn't log-transform it a second time. Returns whether
    it normalized."""
    if not looks_like_raw_counts(adata):
        return False
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    return True


# log1p of any count is far below this: a larger value means .X isn't log-scale.
_MAX_LOG_VALUE = 50.0


def seurat_hvg(adata, **kwargs) -> pd.DataFrame:
    """sc.pp.highly_variable_genes(adata, flavor="seurat", inplace=False, **kwargs). That
    flavor expects log-scale values and undoes the log with expm1, which overflows to
    infinity on values that aren't (a normalized but unlogged layer, say) and fails. So
    when .X holds such values, or non-finite ones, it runs on a log1p'd copy instead."""
    X = adata.X
    values = X.data if sp.issparse(X) else np.asarray(X)
    finite = bool(np.all(np.isfinite(values)))
    if values.size and (not finite or np.max(values) > _MAX_LOG_VALUE):
        X = X.copy() if sp.issparse(X) else np.array(values, dtype=np.float32)
        fixed = X.data if sp.issparse(X) else X
        if not finite:
            np.nan_to_num(fixed, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        if np.max(fixed, initial=0) > _MAX_LOG_VALUE:
            np.log1p(np.clip(fixed, 0, None, out=fixed), out=fixed)
        adata = ad.AnnData(X, var=pd.DataFrame(index=adata.var_names))
    return sc.pp.highly_variable_genes(adata, flavor="seurat", inplace=False, **kwargs)


def normalize_keeping_counts(adata, normalize_total: bool = True):
    """normalize_total (if `normalize_total`) + log1p on .X (whatever it holds), returning a copy of the values
    from before - kept so hexagonal bins can sum raw counts before normalizing
    (hex_profiles). A full copy: sharing a sparse matrix's index arrays would let an
    in-place sort_indices / eliminate_zeros on either one silently corrupt the other."""
    X = adata.X
    if sp.issparse(X):
        X = adata.X = sp.csr_matrix(X)
        counts = X.copy()
    else:
        counts = np.array(X, copy=True)
    if normalize_total:
        sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    return counts


def log_normalized(X, like, normalize_total: bool = True) -> ad.AnnData:
    """A new AnnData holding `X` (raw counts, rows of `like`'s cells; modified in place,
    so pass a copy) after normalize_total (if `normalize_total`) + log1p, with `like`'s genes (var)."""
    out = ad.AnnData(X, var=like.var.copy())
    if normalize_total:
        sc.pp.normalize_total(out)
    sc.pp.log1p(out)
    return out


def _no_report(text: str):
    pass


def neighbors_graph(adata, n_pcs: int, n_neighbors: int, report=_no_report,
                    gene_filter: GeneFilter | None = None):
    """Returns a scaled HVG-subset copy of `adata` with PCA and a neighbor graph
    computed, leaving out the background genes `gene_filter` names. Also stores the PCA
    on `adata.obsm['X_pca']` (unless `adata` is a view)."""
    hvg_mask = _analysis_genes(adata, report, gene_filter)
    unit = adata.uns.get("unit", "cells")  # hex_profiles' bins say "hexagons"
    report(f"Scaling the expression of {int(hvg_mask.sum()):,} genes in {adata.n_obs:,} {unit}")
    tmp = adata[:, hvg_mask].copy()
    sc.pp.scale(tmp, max_value=10)
    n_comps = max(2, min(n_pcs, tmp.n_vars - 1, tmp.n_obs - 1))
    report(f"Computing PCA ({n_comps} components)")
    sc.pp.pca(tmp, n_comps=n_comps, svd_solver="arpack")
    if not adata.is_view:  # a view (the kept cells) would be copied whole to store it
        adata.obsm["X_pca"] = tmp.obsm["X_pca"]

    n_neigh = max(2, min(n_neighbors, tmp.n_obs - 1))
    report(f"Building the neighbor graph ({n_neigh} neighbors per {unit[:-1]})")
    sc.pp.neighbors(tmp, n_neighbors=n_neigh, n_pcs=n_comps,
                    transformer=_knn_transformer(tmp.n_obs, n_neigh))
    return tmp


def _knn_transformer(n_obs: int, n_neighbors: int):
    """None (scanpy's own exact search) below scanpy's 8192-cell cutoff; above it, the
    pynndescent search scanpy would pick, with the settings it would use, but handing
    back a csr_matrix: pynndescent 0.7 returns a csr_array, which scanpy 1.12 can't read
    (it calls getnnz, which scipy's sparse arrays don't have)."""
    if n_obs < 8192:
        return None
    from pynndescent import PyNNDescentTransformer

    class CsrMatrixNNDescent(PyNNDescentTransformer):
        def fit_transform(self, X, y=None, **fit_params):
            return sp.csr_matrix(super().fit_transform(X, y, **fit_params))

        def transform(self, X, y=None):
            return sp.csr_matrix(super().transform(X, y))

    return CsrMatrixNNDescent(
        n_neighbors=n_neighbors, metric="euclidean", random_state=0,
        n_jobs=sc.settings.n_jobs,
        n_trees=min(64, 5 + round(n_obs ** 0.5 / 20.0)),
        n_iters=max(5, round(np.log2(n_obs))),
    )


def _analysis_genes(adata, report=_no_report, gene_filter: GeneFilter | None = None,
                    use_file_hvg: bool = True) -> np.ndarray:
    """Boolean mask over adata's genes that PCA uses: the highly variable ones (the file's
    own choice if `use_file_hvg`, else the 2000 most variable), leaving out background genes."""
    keep = ~background_genes(adata, gene_filter)
    if keep.sum() < 2:
        raise ValueError("Leaving out the background genes leaves fewer than 2 genes - "
                         "relax the background-gene filter.")
    if gene_filter is not None and gene_filter.hvg is not None:  # chosen in the Highly variable genes dialog
        hvg_mask = np.isin(np.asarray(adata.var_names).astype(str), list(gene_filter.hvg)) & keep
    elif use_file_hvg and "highly_variable" in adata.var.columns:  # the file's own choice of genes
        hvg_mask = adata.var["highly_variable"].to_numpy(dtype=bool) & keep
    else:
        candidates = keep
        min_detection = adata.uns.get("min_gene_detection")  # hex_profiles' bins say
        if min_detection:
            detected = keep & (np.asarray((adata.X > 0).sum(axis=0)).ravel() >= min_detection * adata.n_obs)
            if detected.sum() >= 2:
                candidates = detected
        n_top = min(2000, int(candidates.sum()))
        report(f"Finding the {n_top:,} most variable genes")
        hvg = seurat_hvg(adata[:, candidates], n_top_genes=n_top)
        hvg_mask = np.zeros(adata.n_vars, dtype=bool)
        hvg_mask[np.flatnonzero(candidates)] = hvg["highly_variable"].to_numpy(dtype=bool)
    if hvg_mask.sum() < 2:
        hvg_mask = keep
    return hvg_mask


def add_principal_components(dataset, n: int = N_LOAD_PCS, report=_no_report,
                             gene_filter: GeneFilter | None = None) -> list[str]:
    """Adds the first `n` principal components of the expression as obs columns PC1, PC2...
    (returning their names): of the hexagons the load page pooled the spots into
    (dataset.analysis_width; each spot gets its hexagon's value, NaN if the hexagon filter
    leaves it out), else of the cells. Same genes as clustering (_analysis_genes), each
    scaled to unit variance; sparse data stays sparse (centered implicitly by the PCA), so
    this doesn't need a dense copy of a million-cell matrix."""
    width = dataset.analysis_width
    binnings = rows = None
    from . import embeddings
    if width is None and embeddings.PCA_KEY not in dataset.adata.obsm:
        # Of the cells, with no PCA in the file: the Single cell view's full PCA, kept in
        # obsm['X_pca'] (so that view opens on it without computing another); the first `n`
        # are the fields. Fit on the same cells and genes, scaled the same way, as below.
        report(f"Computing the principal components of {dataset.adata.n_obs:,} cells")
        key = embeddings.compute_pca(dataset, report, gene_filter, n_comps=max(n, embeddings.N_PCS))
        scores = np.asarray(dataset.adata.obsm[key], dtype=np.float32)
        rows = dataset.analysis_cells()
        return _pc_fields(dataset, scores if rows is None else scores[rows], None, rows, n)
    if width is not None:
        report(f"{hex_profile_verb(dataset)} within hexagonal bins ({len(dataset.sample_ids)} sample(s))")
        units, binnings = hex_profiles(dataset, width)
    else:
        units, rows = dataset.analysis_expression()
    genes = _analysis_genes(units, report, gene_filter)
    unit = units.uns.get("unit", "cells")
    report(f"Computing the first {n} principal components of {units.n_obs:,} {unit} ({int(genes.sum()):,} genes)")
    tmp = units[:, genes].copy()
    sc.pp.scale(tmp, zero_center=not sp.issparse(tmp.X), max_value=10)
    n_comps = max(1, min(n, tmp.n_vars - 1, tmp.n_obs - 1))
    sc.pp.pca(tmp, n_comps=n_comps, svd_solver="arpack")
    return _pc_fields(dataset, tmp.obsm["X_pca"].astype(np.float32), binnings, rows, n_comps)


def _pc_fields(dataset, scores: np.ndarray, binnings, rows, n: int) -> list[str]:
    """Adds the first `n` columns of `scores` (rows: the hexagons of `binnings`, the cells
    `rows`, or every cell) as obs columns PC1, PC2... and returns their names."""
    columns = []
    for k in range(min(n, scores.shape[1])):
        col = f"PC{k + 1}"
        if binnings is not None:
            values = bins_to_cells(scores[:, k], binnings, dataset.adata.n_obs, fill=np.nan)
        elif rows is not None:  # cells left out (erased, or by the Cell filter): NaN
            values = np.full(dataset.adata.n_obs, np.nan, dtype=np.float32)
            values[rows] = scores[:, k]
        else:
            values = scores[:, k]
        dataset.remove_field(col)
        dataset.adata.obs[col] = values
        dataset.signed_fields.add(col)
        columns.append(col)
    return columns


def clustering_columns(adata) -> list[str]:
    """obs columns holding Leiden clusterings made by the viewer (not the cell-type /
    confidence columns derived from them)."""
    return [c for c in adata.obs.columns
            if c.startswith("leiden_res") and not c.endswith(("_celltype", "_confidence"))]


def leiden_column_name(resolution: float, hex_width: float | None = None) -> str:
    name = f"leiden_res{resolution:g}"
    return name if hex_width is None else f"{name}_hex{hex_width:g}"


def _leiden_labels(adata, resolution: float, n_pcs: int, n_neighbors: int, report=_no_report,
                   gene_filter: GeneFilter | None = None) -> np.ndarray:
    tmp = neighbors_graph(adata, n_pcs, n_neighbors, report, gene_filter)
    report(f"Running Leiden (resolution {resolution:g})")
    sc.tl.leiden(tmp, resolution=resolution, key_added="leiden", flavor="igraph",
                 n_iterations=2, directed=False, random_state=0)
    return tmp.obs["leiden"].to_numpy()


def _as_categorical(labels: np.ndarray) -> pd.Categorical:
    """Cluster labels ('0', '1', ... or None) with their categories in numeric order."""
    present = {label for label in labels if label is not None}
    return pd.Categorical(labels, categories=sorted(present, key=int))


def _drop_derived_fields(dataset, col: str):
    """Removes the cell-type fields made from an earlier clustering stored under `col`,
    which would otherwise go on describing the old clusters."""
    for derived in (f"{col}_celltype", f"{col}_celltype_confidence"):
        dataset.remove_field(derived)


def run_leiden(dataset, resolution: float, n_pcs: int = DEFAULT_N_PCS,
               n_neighbors: int = DEFAULT_N_NEIGHBORS, report=_no_report,
               gene_filter: GeneFilter | None = None) -> str:
    """Leiden-clusters the dataset's individual cells (their log-normalized expression,
    Dataset.expression) and stores the labels as a categorical obs column, returning that
    column's name (one per resolution, so different runs can be compared). Cells left out
    (erased, or by the Cell filter) aren't clustered and stay unlabeled."""
    col = leiden_column_name(resolution)
    units, rows = dataset.analysis_expression()
    labels = _leiden_labels(units, resolution, n_pcs, n_neighbors, report, gene_filter)
    if rows is not None:
        full = np.full(dataset.adata.n_obs, None, dtype=object)
        full[rows] = labels
        labels = full
    _drop_derived_fields(dataset, col)
    dataset.adata.obs[col] = _as_categorical(labels)
    dataset.hex_clusterings.pop(col, None)
    dataset.hex_cluster_filters.pop(col, None)
    return col


def _stack_csr(parts: list[sp.csr_matrix], n_cols: int) -> sp.csr_matrix:
    """`parts` as one CSR matrix, emptying the list as it goes: summed hexagons are nearly
    dense, and sp.vstack would hold every part and the whole result at once."""
    nnz = sum(p.nnz for p in parts)
    data = np.empty(nnz, dtype=np.float32)
    indices = np.empty(nnz, dtype=np.int32)
    indptr = np.zeros(sum(p.shape[0] for p in parts) + 1, dtype=np.int64)
    parts.reverse()
    row = at = 0
    while parts:
        p = parts.pop()
        data[at:at + p.nnz], indices[at:at + p.nnz] = p.data, p.indices
        indptr[row + 1:row + 1 + p.shape[0]] = at + p.indptr[1:]
        row += p.shape[0]
        at += p.nnz
    return sp.csr_matrix((data, indices, indptr), shape=(row, n_cols), copy=False)


def pool_chunks(X, idx: np.ndarray, weights) -> list:
    """`weights` (bins x the cells `idx`) @ X[idx] - e.g. each bin's summed counts - as a
    list of row chunks (CSR if X is sparse), without copying X[idx]. X should be CSR."""
    weights = sp.csr_matrix(weights)
    # Columns over all of X's cells: X[idx] would copy this sample's whole part of the matrix.
    weights = sp.csr_matrix((weights.data, idx[weights.indices], weights.indptr), shape=(weights.shape[0], X.shape[0]))
    if sp.issparse(X):
        return [sp.csr_matrix(weights[start:start + _PROFILE_CHUNK] @ X, dtype=np.float32)
                for start in range(0, weights.shape[0], _PROFILE_CHUNK)]
    return [np.asarray(weights @ X)]


def hex_profiles(dataset, width_factor: float, genes: list[str] | None = None, hex_filter=None):
    """(AnnData with one row per hexagonal bin - `width_factor` cell spacings wide - that
    `hex_filter` (by default dataset.hex_filter) analyses, of every sample; [(cell indices,
    HexBinning)] per sample, of only those bins and their cells, in the same order as the
    rows). obs holds each bin's sample and cell count, obsm['spatial'] its center.

    If the app normalized the data (dataset.counts holds the values from before), a bin's
    profile is its cells' summed counts, then normalize_total (if hex_filter.normalize)
    + log1p over the analysed bins - the bin is treated as one deeper-sequenced spot.
    Otherwise .X was used as-is, and a bin holds its cells' mean. `genes` keeps only those
    columns (after normalizing, which needs every gene's counts)."""
    adata = dataset.adata
    hex_filter = hex_filter or dataset.hex_filter
    summed = dataset.counts is not None
    X = dataset.counts if summed else adata.X
    if sp.issparse(X) and X.format != "csr":  # once, not for every chunk below
        X = sp.csr_matrix(X)
    profiles, binnings, samples, counts, centers = [], [], [], [], []
    for sid in dataset.sample_ids:
        idx, binning = dataset.kept_binning(sid, width_factor, hex_filter)
        if binning.n_bins == 0:
            continue
        profiles += pool_chunks(X, idx, binning.sum_matrix if summed else binning.mean_matrix)
        binnings.append((idx, binning))
        samples += [sid] * binning.n_bins
        counts.append(binning.counts)
        centers.append(binning.centers)
    if not profiles:
        raise ValueError("The hexagon filter leaves no hexagons - lower its minimum spots or counts.")
    stacked = _stack_csr(profiles, X.shape[1]) if sp.issparse(profiles[0]) else np.vstack(profiles)
    bins = ad.AnnData(stacked)
    bins.var_names = adata.var_names
    if summed:
        if hex_filter.normalize:
            sc.pp.normalize_total(bins)
        sc.pp.log1p(bins)
    if genes is not None:
        bins = bins[:, genes].copy()
    bins.obs["sample"] = pd.Categorical(samples, categories=dataset.sample_ids)
    bins.obs["n_cells"] = np.concatenate(counts)
    bins.obs_names = [f"hex{i}" for i in range(bins.n_obs)]
    bins.obsm["spatial"] = np.vstack(centers)
    bins.uns["unit"] = "hexagons"
    bins.uns["min_gene_detection"] = hex_filter.min_gene_detection
    return bins, binnings


def hex_profile_verb(dataset) -> str:
    """How hex_profiles makes the bins' profiles, for progress messages."""
    if dataset.counts is None:
        return "Averaging expression"
    return "Summing counts and normalizing" if dataset.hex_filter.normalize else "Summing counts"


def bins_to_cells(bin_values: np.ndarray, binnings, n_obs: int, fill=None) -> np.ndarray:
    """Gives every cell its bin's value (cells outside every sample get `fill`)."""
    out = np.full(n_obs, fill, dtype=object if fill is None else bin_values.dtype)
    offset = 0
    for idx, binning in binnings:
        out[idx] = bin_values[offset + binning.cell_bin]
        offset += binning.n_bins
    return out


def cells_to_bins(codes: np.ndarray, binnings) -> np.ndarray:
    """Each bin's most common non-negative code among its cells (-1 if none)."""
    return np.concatenate([binning.majority(codes[idx]) for idx, binning in binnings])


def run_leiden_on_hexbins(dataset, width_factor: float, resolution: float,
                          n_pcs: int = DEFAULT_N_PCS,
                          n_neighbors: int = DEFAULT_N_NEIGHBORS, report=_no_report,
                          gene_filter: GeneFilter | None = None) -> tuple[str, int]:
    """Leiden-clusters the hexagonal bins (`width_factor` cell spacings wide) of every
    sample (each bin's profile as in hex_profiles), then gives every cell
    its bin's cluster - the way to cluster sub-cellular spots, and far faster than
    per-cell clustering on million-cell data. Stores the labels as an obs column
    (remembering the bin width in dataset.hex_clusterings, so cell typing can work on
    the same bins) and returns (column name, number of bins clustered). Spots of bins
    dataset.hex_filter leaves out stay unlabeled."""
    adata = dataset.adata
    hex_filter = dataset.hex_filter
    report(f"{hex_profile_verb(dataset)} within hexagonal bins ({len(dataset.sample_ids)} sample(s))")
    bins, binnings = hex_profiles(dataset, width_factor, hex_filter=hex_filter)
    bin_labels = _leiden_labels(bins, resolution, n_pcs, n_neighbors, report, gene_filter)
    report(f"Giving each cell its bin's cluster ({bins.n_obs:,} bins)")
    # Cells outside every sample (missing sample value) stay unlabeled.
    cell_labels = bins_to_cells(np.asarray(bin_labels, dtype=object), binnings, adata.n_obs)
    col = leiden_column_name(resolution, width_factor)
    _drop_derived_fields(dataset, col)
    adata.obs[col] = _as_categorical(cell_labels)
    dataset.hex_clusterings[col] = width_factor
    dataset.hex_cluster_filters[col] = hex_filter
    return col, bins.n_obs
