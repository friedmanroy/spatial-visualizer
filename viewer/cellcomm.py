"""Cell-cell communication scores: how strongly each cell (or hexagon) and its spatial
neighbors express a ligand-receptor (LR) pair - or every pair of a signaling pathway.

The pairs come from CellChatDB, downloaded on first use (lr_db.py). Each entry lists
its ligand and receptor as subunit lists (a complex is several), its CellChat pathway
and category.

Every sample is scored on its own: neighborhoods never cross samples, and genes are
scaled within the sample. Pure functions on arrays; the controls live in color_controls.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

SPECIES = ("Mouse", "Human")

#: (label, key) of each score. Explanations are in SCORE_HELP.
SCORES = {
    "Geometric mean": "geo_mean",
    "Mass action (saturating)": "mass_action",
    "Neighborhood co-expression": "niche",
    "Local bivariate (z-scores)": "local_bivariate",
}
SCORE_HELP = (
    "Geometric mean: √(receptor of the cell × mean ligand of its neighbors) - or, sending, "
    "√(ligand × mean receptor of the neighbors). "
    "Mass action: the same product x, saturating as x/(0.5 + x), as CellChat scores pairs. "
    "Neighborhood co-expression: √(mean ligand × mean receptor) over the neighbors - "
    "no direction. "
    "Local bivariate: z(receptor) × mean z(ligand) of the neighbors, z-scored within the "
    "sample - positive where both are above their average together (or both below: low "
    "everywhere scores too), negative where one is high and the other low. "
    "Genes are scaled to their 99th percentile (of nonzero values) in the sample first, "
    "and a complex is the geometric mean of its subunits. On the neighbors' side each "
    "subunit is averaged over the neighborhood before they're combined, so a complex whose "
    "subunits are rarely detected in the same cell (sparse data) still scores; the cell's "
    "own side is pooled the same way over its nearest cells if \"Own side: nearest\" is "
    "above 1."
)
#: Michaelis-Menten constant of the mass action score, on scaled (0-1) expression
_MASS_ACTION_K = 0.5
#: values a gene is scaled by: this percentile of its positive values within the sample
_SCALE_PERCENTILE = 99
#: prefix of a channel value naming a whole pathway (all its pairs, summed)
PATHWAY_PREFIX = "pathway:"


@dataclass(frozen=True)
class Neighborhood:
    """Which units count as a unit's neighbors: its k nearest ("knn"), or every one within
    radius_um µm ("radius" - only where the coordinates' scale is known)."""
    kind: str = "knn"
    k: int = 30
    radius_um: float | None = None
    include_self: bool = False  # autocrine: the unit is its own neighbor too


@dataclass(frozen=True)
class Settings:
    """Everything a score depends on besides the pair and the units scored."""
    method: str = "geo_mean"
    direction: str = "receiving"  # or "sending"
    neighborhood: Neighborhood = Neighborhood()
    own_k: int = 1  # the unit's own side is pooled over its own_k nearest (itself included)

    @property
    def bipolar(self) -> bool:
        """Whether scores are signed (colored both ways around 0)."""
        return self.method == "local_bivariate"


# -- the database ------------------------------------------------------------------

def guess_species(var_names) -> str:
    """Mouse when most gene symbols are written like Col1a1, human like COL1A1."""
    names = [str(g) for g in list(var_names)[:2000] if any(c.isalpha() for c in str(g))]
    upper = sum(g == g.upper() for g in names)
    return "Human" if names and upper > len(names) / 2 else "Mouse"


def pair_label(pair: dict) -> str:
    return f"{' + '.join(pair['ligand'])} → {' + '.join(pair['receptor'])}"


def available_pairs(dataset, db: list[dict]) -> list[dict]:
    """The pairs whose every subunit is among the dataset's genes - with `ligand` and
    `receptor` spelled as in the dataset - in pathway, then pair order."""
    out = []
    for pair in db:
        lig = [dataset.match_gene(g) for g in pair["ligand"]]
        rec = [dataset.match_gene(g) for g in pair["receptor"]]
        if all(lig) and all(rec):
            out.append({**pair, "ligand": lig, "receptor": rec})
    return sorted(out, key=lambda p: (p["pathway"].lower(), pair_label(p).lower()))


def resolve(name: str, pairs: list[dict]) -> list[dict]:
    """The pairs a channel value stands for: one pair (by its name), or every pair of a
    pathway (PATHWAY_PREFIX + its name)."""
    if name.startswith(PATHWAY_PREFIX):
        pathway = name[len(PATHWAY_PREFIX):]
        return [p for p in pairs if p["pathway"] == pathway]
    return [p for p in pairs if p["name"] == name]


# -- neighborhoods -------------------------------------------------------------------

def neighborhood_weights(coords: np.ndarray, nbhd: Neighborhood, keep: np.ndarray | None = None,
                         um_per_unit: float | None = None) -> sp.csr_matrix:
    """(n, n) row-normalized weights: W @ values = each unit's mean over its neighbors.
    Units with `keep` False are neither centers nor neighbors (their rows are empty).
    This is the only place neighborhoods are made. A "radius" neighborhood needs
    `um_per_unit`, the coordinates' scale; a unit with nobody that near has no neighbors."""
    n = len(coords)
    keep = np.ones(n, dtype=bool) if keep is None else np.asarray(keep, dtype=bool)
    rows_in = np.flatnonzero(keep)
    if len(rows_in) < 2:
        return sp.csr_matrix((n, n))
    pts = coords[rows_in]
    tree = cKDTree(pts)
    if nbhd.kind == "radius":
        if not um_per_unit or not nbhd.radius_um:
            raise ValueError("A neighborhood radius in µm needs the coordinates' scale.")
        found = tree.query_ball_point(pts, nbhd.radius_um / um_per_unit, return_sorted=False)
        counts = np.fromiter((len(f) for f in found), dtype=np.int64, count=len(found))
        centers = np.repeat(np.arange(len(rows_in)), counts)  # (each unit finds itself too)
        neighbors = np.concatenate(found).astype(np.int64) if counts.sum() else np.zeros(0, dtype=np.int64)
    else:
        k = min(nbhd.k, len(rows_in) - 1)
        # k + 1: the nearest point found is the unit itself.
        _, nn = tree.query(pts, k=k + 1)
        nn = nn.reshape(len(rows_in), k + 1)
        centers = np.repeat(np.arange(len(rows_in)), k + 1)
        neighbors = nn.ravel()
    take = (neighbors != centers) | nbhd.include_self
    centers, neighbors = rows_in[centers[take]], rows_in[neighbors[take]]
    W = sp.csr_matrix((np.ones(len(centers)), (centers, neighbors)), shape=(n, n))
    deg = np.asarray(W.sum(axis=1)).ravel()
    with np.errstate(divide="ignore"):
        inv = np.where(deg > 0, 1.0 / deg, 0.0)
    return sp.csr_matrix(sp.diags(inv) @ W)


# -- scores ------------------------------------------------------------------------

def scale(values: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """`values` over the 99th percentile of their positive values among `keep` (so a
    gene's high expression is about 1), NaN-free."""
    values = np.nan_to_num(np.asarray(values, dtype=float))
    positive = values[keep & (values > 0)]
    top = np.percentile(positive, _SCALE_PERCENTILE) if len(positive) else 0.0
    return values / top if top > 0 else values


def complex_level(gene_values: list[np.ndarray]) -> np.ndarray:
    """A complex's level: the geometric mean of its (scaled) subunits - 0 if any is 0."""
    stacked = np.clip(np.vstack(gene_values), 0, None)
    return np.exp(np.log(stacked + 1e-12).mean(axis=0)) * (stacked > 0).all(axis=0)


def _z(values: np.ndarray, keep: np.ndarray) -> np.ndarray:
    sd = values[keep].std()
    return (values - values[keep].mean()) / sd if sd > 0 else np.zeros_like(values)


def _z_by(values: np.ndarray, ref: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """`values` standardized by the mean and spread of `ref` among `keep`."""
    sd = ref[keep].std()
    return (values - ref[keep].mean()) / sd if sd > 0 else np.zeros_like(values)


def pair_score(local: tuple, pooled: tuple, keep: np.ndarray, settings: Settings) -> np.ndarray:
    """One pair's score per unit. `local` is (ligand, receptor) of each unit's own
    surroundings, `pooled` the same over its neighborhood (each subunit averaged before
    they are combined). NaN for units not kept."""
    (L_own, R_own), (L_nb, R_nb) = local, pooled
    own, nb, nb_ref = (L_own, R_nb, R_own) if settings.direction == "sending" else (R_own, L_nb, L_own)
    method = settings.method
    if method == "local_bivariate":
        out = _z(own, keep) * _z_by(nb, nb_ref, keep)
    elif method == "niche":
        out = np.sqrt(L_nb * R_nb)
    else:
        x = own * nb
        out = np.sqrt(x) if method == "geo_mean" else x / (_MASS_ACTION_K + x)
    return np.where(keep, out, np.nan)


def score_units(gene_values, pairs: list[dict], coords: np.ndarray, keep: np.ndarray,
                settings: Settings, um_per_unit: float | None = None) -> np.ndarray:
    """Summed score of `pairs` over one sample's units (cells or hexagons) at `coords`
    (`um_per_unit` µm per unit, for a radius). `gene_values(gene)` gives a gene's values
    over those units (NaN where not kept).

    Subunits are pooled before a complex is formed: averaged over the neighborhood for the
    neighbors' side, and over the unit's settings.own_k nearest (itself included; 1 = the
    unit alone) for its own side. Otherwise a complex needs all its subunits detected in
    one unit, which sparse data rarely has."""
    keep = keep & np.ones(len(coords), dtype=bool)
    W = neighborhood_weights(coords, settings.neighborhood, keep, um_per_unit)
    W_local = (neighborhood_weights(coords, Neighborhood("knn", k=settings.own_k - 1, include_self=True), keep)
               if settings.own_k > 1 else None)
    smoothed = {}

    def gene(g, which):
        if (g, which) not in smoothed:
            if (g, None) not in smoothed:
                smoothed[g, None] = scale(gene_values(g), keep)
            M = W if which == "nb" else W_local
            smoothed[g, which] = smoothed[g, None] if M is None else M @ smoothed[g, None]
        return smoothed[g, which]

    def level(genes, which):
        return complex_level([gene(g, which) for g in genes])

    total = np.zeros(len(coords))
    for pair in pairs:
        lig, rec = pair["ligand"], pair["receptor"]
        local = (level(lig, "own"), level(rec, "own"))
        pooled = (level(lig, "nb"), level(rec, "nb"))
        total += np.nan_to_num(pair_score(local, pooled, keep, settings))
    return np.where(keep, total, np.nan)


# -- per cell and per hexagon, over a dataset -------------------------------------

def _scales(dataset) -> tuple:
    """Each sample's µm per unit: scores made with a radius change with them (an alignment)."""
    return tuple(dataset.sample_um_per_unit(s) for s in dataset.sample_ids)


def _sample_codes(dataset) -> np.ndarray:
    codes = np.full(dataset.adata.n_obs, -1)
    for i, sid in enumerate(dataset.sample_ids):
        codes[dataset.sample_indices(sid)] = i
    return codes


def _cell_gene_values(dataset, gene: str) -> np.ndarray:
    """A gene's log-normalized expression in every cell (Dataset.expression())."""
    cache = dataset.cellcomm_cache.setdefault("cell_genes", {})
    if gene not in cache:
        adata = dataset.expression()
        col = adata.X[:, adata.var_names.get_loc(gene)]
        cache[gene] = np.asarray(col.todense()).ravel() if sp.issparse(col) else np.asarray(col).ravel()
    return cache[gene]


def cell_scores(dataset, name: str, pairs: list[dict], settings: Settings) -> np.ndarray | None:
    """Every cell's score (each sample scored on its own), or None if `name` matches no
    available pair. Cached on the dataset."""
    chosen = resolve(name, pairs)
    if not chosen:
        return None
    cache = dataset.cellcomm_cache.setdefault("cells", {})
    key = (name, settings, _scales(dataset))
    if key not in cache:
        out = np.full(dataset.adata.n_obs, np.nan)
        coords = np.asarray(dataset.adata.obsm["spatial"])[:, :2]
        for sid in dataset.sample_ids:
            idx = dataset.sample_indices(sid)
            out[idx] = score_units(lambda g: _cell_gene_values(dataset, g)[idx], chosen, coords[idx],
                                   np.ones(len(idx), dtype=bool), settings, dataset.sample_um_per_unit(sid))
        cache[key] = out
    return cache[key]


def is_cached(dataset, name: str, settings: Settings, binned: bool) -> bool:
    """Whether `name`'s scores with `settings` are computed: every cell's, or (`binned`)
    some binning's, with the current hexagon filter."""
    scales = _scales(dataset)
    if not binned:
        return (name, settings, scales) in dataset.cellcomm_cache.get("cells", {})
    return any(key[:2] == (name, settings) and key[3:] == (dataset.hex_filter, scales)
               for key in dataset.cellcomm_cache.get("bins", {}))


def bin_scores(dataset, name: str, pairs: list[dict], settings: Settings, idx: np.ndarray, binning) -> np.ndarray | None:
    """Each bin's score, for the bins of `binning` (over the cells `idx`): scored on the
    analysis hexagons (binning.base, or the binning itself) - their own expression, as
    Dataset.bin_gene_values makes it - then, for a coarser display level, averaged over
    its cells. Bins of each sample are scored on their own; bins the hexagon filter
    leaves out are NaN and nobody's neighbors. None if `name` matches no pair."""
    chosen = resolve(name, pairs)
    if not chosen:
        return None
    base = binning.base or binning
    cache = dataset.cellcomm_cache.setdefault("bins", {})
    key = (name, settings, id(base), dataset.hex_filter, _scales(dataset))
    cached = cache.get(key)
    if cached is not None and cached[0] is base:
        scores = cached[1]
    else:
        keep = dataset.kept_bins(idx, base)
        genes = {g for p in chosen for g in p["ligand"] + p["receptor"]}
        values = {g: dataset.bin_gene_values(g, idx, base) for g in genes}
        bin_sample = base.majority(_sample_codes(dataset)[idx])
        scores = np.full(base.n_bins, np.nan)
        for code in np.unique(bin_sample[bin_sample >= 0]):
            rows = np.flatnonzero(bin_sample == code)
            scores[rows] = score_units(lambda g: values[g][rows], chosen, base.centers[rows], keep[rows], settings,
                                       dataset.sample_um_per_unit(dataset.sample_ids[code]))
        if len(cache) >= 64:
            cache.pop(next(iter(cache)))
        cache[key] = (base, scores)
    if binning.base is None:
        return scores
    per_cell = scores[base.cell_bin]
    return binning.mean(per_cell, np.isfinite(per_cell))
