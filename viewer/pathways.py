"""Loading pathways.json (default: viewer/data/pathways.json) and scoring gene sets against whichever AnnData is active.

Pathways the user adds on the Pathways tab are kept separately in
cache/custom_pathways.json and merged in on load, so the default pathways.json is never
modified (it lives inside the installed package, which the launchers replace on update).

Ported from the TNBC viewer's scanpy score_genes pattern, generalized to take the
target AnnData as a parameter (so the same scoring works for any dataset).
"""
from __future__ import annotations

import json
import os

import numpy as np
import scanpy as sc

from .cache import CACHE_DIR, write_json_atomic

CUSTOM_PATHWAYS_PATH = os.path.join(CACHE_DIR, "custom_pathways.json")
CUSTOM_SOURCE = "Custom (added in the viewer)"


def _read_pathway_file(path: str) -> dict:
    if not path or not os.path.exists(path):
        return {}
    with open(path) as f:
        raw = json.load(f)
    return {k: v for k, v in raw.items() if not k.startswith("_")}


def load_pathways(path: str, include_custom: bool = True) -> dict:
    """The pathways file at `path` plus (unless include_custom=False) the user's custom
    pathways; on a name clash the pathways file wins."""
    pathways = _read_pathway_file(path)
    if include_custom:
        for name, info in load_custom_pathways().items():
            pathways.setdefault(name, info)
    return pathways


def load_custom_pathways() -> dict:
    return _read_pathway_file(CUSTOM_PATHWAYS_PATH)


def _write_custom_pathways(custom: dict):
    write_json_atomic(CUSTOM_PATHWAYS_PATH, custom)


def save_custom_pathway(name: str, genes: list[str], description: str = ""):
    custom = load_custom_pathways()
    custom[name] = {"source": CUSTOM_SOURCE, "description": description, "genes": genes}
    _write_custom_pathways(custom)


def remove_custom_pathway(name: str):
    custom = load_custom_pathways()
    if custom.pop(name, None) is not None:
        _write_custom_pathways(custom)


def pathway_genes(dataset, pathway_name: str, pathways: dict) -> tuple[str, ...] | None:
    """The pathway's genes as spelled in this dataset, or None if fewer than 2 match."""
    info = pathways.get(pathway_name)
    if info is None:
        return None
    # Match case-insensitively so mouse-cased pathway gene lists (Col1a1) still
    # resolve against a human-cased dataset (COL1A1), or vice versa.
    matched = (dataset.match_gene(g) for g in info.get("genes", []))
    genes = tuple(sorted({g for g in matched if g is not None}))
    return genes if len(genes) >= 2 else None


def score_pathway(dataset, pathway_name: str, pathways: dict) -> np.ndarray | None:
    """Returns a per-cell score array (cached on `dataset`), or None if too few genes match."""
    cache = dataset.pathway_score_cache
    if pathway_name in cache:
        return cache[pathway_name]
    if pathway_name not in pathways:
        return None
    genes = pathway_genes(dataset, pathway_name, pathways)
    if genes is None:
        cache[pathway_name] = None
        return None
    # Log-normalized expression, never adata.raw (score_genes' default when there is
    # one): the genes were matched against .var_names, and .raw often holds raw counts.
    # Only the cells not left out (erased, or by the Cell filter); the others get NaN.
    adata, rows = dataset.analysis_expression()
    score_col = f"_pathway_score_{pathway_name}"
    if rows is None:
        sc.tl.score_genes(adata, gene_list=list(genes), score_name=score_col, random_state=0, use_raw=False)
        score = np.asarray(adata.obs[score_col].to_numpy(), dtype=np.float64)
        del adata.obs[score_col]
    else:  # a view: scored on a copy, as writing to it would copy it anyway
        scored = sc.tl.score_genes(adata, gene_list=list(genes), score_name=score_col, random_state=0,
                                   use_raw=False, copy=True)
        score = np.full(dataset.adata.n_obs, np.nan)
        score[rows] = scored.obs[score_col].to_numpy(dtype=np.float64)
    cache[pathway_name] = score
    return score


def score_pathway_bins(dataset, pathway_name: str, pathways: dict, idx: np.ndarray, binning,
                       mask: np.ndarray | None = None) -> np.ndarray | None:
    """Per-bin scores of `binning` (over the sample's cells `idx`; only those in `mask`, if
    given), each from the bin's pooled profile - see Dataset.bin_gene_set_scores - or None
    if too few genes match."""
    genes = pathway_genes(dataset, pathway_name, pathways)
    return None if genes is None else dataset.bin_gene_set_scores(genes, idx, binning, mask)
