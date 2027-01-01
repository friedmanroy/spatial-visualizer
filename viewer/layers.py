"""The .h5ad files' layers, read when the interactive code console first opens
(plans/interactive-code.md, phase 3): the viewer itself reads only .X, so layers would only cost
memory until code asks for them.

Each loaded file is recorded as a LayerSource: which rows of the viewer's AnnData it gave (one
after another, in the order the files were put together), its genes, and - when its spots were
pooled into hexagons on loading - each spot's hexagon. A layer is then read file by file, pooled
into the same hexagons as .X (summed when it holds raw counts, else averaged, as prepool does),
its genes lined up with the viewer's, and the files' rows stacked. Only layers every file has are
read. .rds files and Xenium folders have none.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import prepool
from .add_samples import lined_up_matrix
from .state import h5ad_layers, read_h5ad_matrix


@dataclass
class LayerSource:
    """One loaded file, as far as reading its layers goes."""
    path: str
    #: rows of the viewer's AnnData this file gave (hexagons, if pooled)
    n_rows: int
    #: the file's genes (its columns)
    var_names: pd.Index
    #: pooled files: each spot's hexagon (a row among this file's n_rows), -1 for spots left out
    hex_id: np.ndarray | None = None


def available(sources: list[LayerSource] | None) -> list[str]:
    """The layers every file has (none if a file isn't an .h5ad)."""
    if not sources:
        return []
    names = h5ad_layers(sources[0].path)
    for src in sources[1:]:
        theirs = set(h5ad_layers(src.path))
        names = [n for n in names if n in theirs]
    return names


def _reads_in_pieces(path: str, layer: str) -> bool:
    """Whether a layer can be read a block of rows at a time (CSR or dense), as prepool reads .X."""
    with h5py.File(path, "r") as f:
        x = f["layers"][layer]
        return isinstance(x, h5py.Dataset) or x.attrs.get("encoding-type", "") == "csr_matrix"


def _read_one(src: LayerSource, layer: str, report) -> object:
    """One file's layer, with as many rows as it gave the viewer (pooled if its spots were)."""
    if src.hex_id is None:
        X = read_h5ad_matrix(src.path, layer)
        if X.shape[0] != src.n_rows:
            raise ValueError(f"layer '{layer}' of {src.path} has {X.shape[0]:,} rows, not {src.n_rows:,}")
        return X
    n_vars = len(src.var_names)
    with h5py.File(src.path, "r") as f:
        raw = prepool._looks_raw(f["layers"][layer])
    if _reads_in_pieces(src.path, layer):
        header = SimpleNamespace(path=src.path, whole=False, layer=layer, adata=SimpleNamespace(n_vars=n_vars))
    else:
        header = SimpleNamespace(whole=True, adata=SimpleNamespace(X=read_h5ad_matrix(src.path, layer)))
    return prepool.pool_rows(prepool._row_chunks(header), src.hex_id, src.n_rows, n_vars, raw, report)


def read_layers(sources: list[LayerSource], genes: pd.Index, n_obs: int, report=lambda text: None) -> dict:
    """{layer name: matrix with the viewer's rows and genes} for the layers every file has."""
    if sum(src.n_rows for src in sources) != n_obs:
        raise ValueError("the files' rows don't add up to the cells shown (were samples added or deleted?)")
    genes = pd.Index(genes).astype(str)
    out = {}
    names = available(sources)
    for i, layer in enumerate(names, 1):
        parts = []
        for j, src in enumerate(sources, 1):
            report(f"Reading layer '{layer}' ({i} of {len(names)})"
                   + (f", file {j} of {len(sources)}" if len(sources) > 1 else ""))
            X = _read_one(src, layer, report)
            if not pd.Index(src.var_names).astype(str).equals(genes):
                X = lined_up_matrix(X, src.var_names, genes)
            parts.append(X)
        if len(parts) == 1:
            out[layer] = parts[0]
        elif any(sp.issparse(X) for X in parts):
            out[layer] = sp.vstack([sp.csr_matrix(X) for X in parts], format="csr")
        else:
            out[layer] = np.vstack([np.asarray(X) for X in parts])
    return out


def nbytes(X) -> int:
    """Memory a matrix takes (its stored values and indices, if sparse)."""
    if sp.issparse(X):
        return int(sum(getattr(X, a).nbytes for a in ("data", "indices", "indptr") if hasattr(X, a)))
    return int(getattr(X, "nbytes", 0))
