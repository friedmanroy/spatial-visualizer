"""Per-gene and per-cell numbers the Preprocessing filters show and filter on: how many
cells a gene is detected in and its total counts; how many genes a cell has and its total
counts. Counted on the raw counts the app keeps (Dataset.counts), else on .X."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from . import clustering


def count_matrix(dataset):
    """The matrix counted on: the raw counts if kept, else .X."""
    return dataset.counts if dataset.counts is not None else dataset.adata.X


def counts_label(dataset) -> str:
    """"counts" if count_matrix holds raw counts, else "expression" (a normalized file's .X)."""
    if dataset.counts is not None or clustering.looks_like_raw_counts(dataset.adata):
        return "counts"
    return "expression"


def _rows(X, rows):
    return X if rows is None else X[rows]


def gene_stats(dataset, rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(cells each gene is detected (> 0) in, each gene's total) over the cells `rows` (all if None)."""
    X = _rows(count_matrix(dataset), rows)
    if sp.issparse(X):
        X = sp.csr_matrix(X)
        detected = np.bincount(X.indices[X.data > 0], minlength=X.shape[1])
        totals = np.asarray(X.sum(axis=0)).ravel()
    else:
        X = np.asarray(X)
        detected = (X > 0).sum(axis=0)
        totals = X.sum(axis=0)
    return detected.astype(np.int64), np.asarray(totals, dtype=float)


def cell_stats(dataset) -> tuple[np.ndarray, np.ndarray]:
    """(genes detected (> 0) in each cell, each cell's total), over all cells."""
    X = count_matrix(dataset)
    if sp.issparse(X):
        X = sp.csr_matrix(X)
        positive = np.concatenate([[0], np.cumsum(X.data > 0)])  # positive values before each index
        genes = positive[X.indptr[1:]] - positive[X.indptr[:-1]]
        totals = np.asarray(X.sum(axis=1)).ravel()
    else:
        X = np.asarray(X)
        genes = (X > 0).sum(axis=1)
        totals = X.sum(axis=1)
    return np.asarray(genes, dtype=np.int64), np.asarray(totals, dtype=float)


#: the gene groups the Cell filter measures each cell's share of counts from, as scanpy's
#: tutorials do: mitochondrial (MT-), ribosomal-protein (RPS / RPL) and hemoglobin (_is_hemoglobin)
GENE_GROUPS = ("mitochondrial", "ribosomal", "hemoglobin")


def _is_hemoglobin(upper: str) -> bool:
    """HBA1, HBB, HBD, HBG1, HBZ, HBM, HBQ1 (human) / Hba-a1, Hbb-bs... (mouse) - not HBP1,
    HBEGF or HBS1L, which merely start with HB (scanpy's tutorials' "^HB[^(P)]", tightened)."""
    if not upper.startswith("HB") or len(upper) < 3:
        return False
    return upper[2] in "ABDEGMQZ" and not upper.startswith(("HBEGF", "HBS1"))


def gene_group_masks(var_names) -> dict[str, np.ndarray]:
    """{group: boolean mask over var_names} for GENE_GROUPS."""
    upper = [str(g).upper() for g in var_names]
    return {
        "mitochondrial": np.array([u.startswith(clustering.MITO_PREFIXES) for u in upper], dtype=bool),
        "ribosomal": np.array([u.startswith(("RPS", "RPL")) for u in upper], dtype=bool),
        "hemoglobin": np.array([_is_hemoglobin(u) for u in upper], dtype=bool),
    }


def cell_group_percents(dataset, totals: np.ndarray) -> dict[str, np.ndarray | None]:
    """{group: each cell's % of its total from the group's genes} (None for a group this data
    has no genes of). `totals`: each cell's total (cell_stats')."""
    X = count_matrix(dataset)
    out = {}
    safe = np.where(totals > 0, totals, 1.0)
    for group, mask in gene_group_masks(dataset.adata.var_names).items():
        if not mask.any():
            out[group] = None
            continue
        part = X[:, np.flatnonzero(mask)]
        sums = np.asarray(part.sum(axis=1)).ravel().astype(float)
        out[group] = np.where(totals > 0, 100.0 * sums / safe, 0.0)
    return out
