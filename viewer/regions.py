"""Regions drawn with the lasso: on the tissue (the Spatial view), or on an embedding (the
Single cell view, plans/editor-layout.md phase 1b).

A region is one or more polygons (in obsm['spatial'] units) on one sample, plus the
cells inside them. Membership is tested against every cell of the sample - not just
what the plot happens to draw (hexagonal bins, or the zoomed-in cells) - so a region
is always a set of real cells. Only the polygons are saved (in the dataset's cache
file, with the obs column that split the samples); the cells are found again when the
file is next opened. Regions drawn while the samples were split by another column are
kept in the cache untouched, and come back when that column is chosen again.

A region drawn on an embedding (`coords`: the obsm key, e.g. "X_umap") covers the cells of every
sample inside its outline, as drawn: each outline keeps the projection it was drawn in (the
components shown and, in 3-D, the angle), so its cells are found again the same way when the file
is next opened. Each view has its own Regions store (`kind`); both save to the same cache list
without touching each other's entries.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from matplotlib.path import Path

from . import embeddings
from .colors import default_categorical_palette

#: obs column "Save as field" writes the regions to (see field_name)
FIELD_NAME = "regions"
#: a region's `coords` when it's drawn on the tissue
SPATIAL = "spatial"
#: Regions(kind=...): the store of the Spatial view, or of the Single cell view
SPATIAL_KIND, EMBEDDING_KIND = "spatial", "embedding"


def field_name(adata, coords: str = SPATIAL) -> str:
    """FIELD_NAME (for an embedding's regions, FIELD_NAME_<key>), or with _2, _3... if the
    file itself already has such a column, so saving the regions never overwrites the
    file's own data."""
    base = FIELD_NAME if coords == SPATIAL else f"{FIELD_NAME}_{coords}"
    name, i = base, 1
    while name in adata.obs.columns:
        i += 1
        name = f"{base}_{i}"
    return name


@dataclass
class Region:
    name: str
    sample: str
    color: str
    polygons: list[tuple[list[float], list[float]]] = field(default_factory=list)  # (xs, ys) each
    cells: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))  # obs indices
    #: where it was drawn: SPATIAL, or the obsm key of an embedding
    coords: str = SPATIAL
    #: on an embedding, each polygon's projection (see project): {"comps": [...], "yaw", "pitch"}
    projections: list[dict] = field(default_factory=list)

    def to_json(self) -> dict:
        out = {"name": self.name, "sample": self.sample, "color": self.color,
               "polygons": [[list(map(float, xs)), list(map(float, ys))] for xs, ys in self.polygons]}
        if self.coords != SPATIAL:
            out.update(coords=self.coords, projections=self.projections)
        return out


def project(adata, key: str, projection: dict) -> np.ndarray:
    """(n, 2): every cell where it's drawn on the embedding `key` in `projection` - its
    components (2: as they are; 3: in the unit cube, turned by yaw and pitch), as the Single
    cell view draws them."""
    E = np.asarray(adata.obsm[key])
    comps = [int(c) for c in projection["comps"]]
    if len(comps) == 3:
        pts = embeddings.unit_cube(E[:, comps])
        return pts @ embeddings.rotation(float(projection.get("yaw", 0.0)), float(projection.get("pitch", 0.0))).T
    return E[:, comps].astype(np.float64)


def cells_in_polygon(coords: np.ndarray, xs, ys) -> np.ndarray:
    """Boolean mask of the rows of `coords` inside the polygon (xs, ys)."""
    if len(xs) < 3 or len(coords) == 0:
        return np.zeros(len(coords), dtype=bool)
    path = Path(np.column_stack([xs, ys]))
    # Only test the cells inside the polygon's bounding box - lassos are usually small
    # next to the sample, and the box test is much cheaper on million-cell samples.
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    in_box = ((coords[:, 0] >= x0) & (coords[:, 0] <= x1)
              & (coords[:, 1] >= y0) & (coords[:, 1] <= y1))
    out = np.zeros(len(coords), dtype=bool)
    box_rows = np.flatnonzero(in_box)
    out[box_rows] = path.contains_points(coords[box_rows])
    return out


#: a lasso outline is simplified to at most this many corner points (each one a handle
#: when the outline is edited)
MAX_OUTLINE_POINTS = 60
#: ...dropping only corners closer than this fraction of the outline's size (its bounding
#: box's diagonal) to the simplified line, at first: well under a cell on usual regions
_SIMPLIFY_TOLERANCE = 0.004


def _simplify_open(pts: np.ndarray, tol: float) -> np.ndarray:
    """Ramer-Douglas-Peucker: indices of `pts` kept (the two ends always)."""
    keep = np.zeros(len(pts), dtype=bool)
    keep[[0, -1]] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = pts[i], pts[j]
        seg = b - a
        length = np.hypot(*seg)
        mid = pts[i + 1:j] - a
        if length == 0:
            dist = np.hypot(mid[:, 0], mid[:, 1])
        else:
            dist = np.abs(seg[0] * mid[:, 1] - seg[1] * mid[:, 0]) / length
        k = int(np.argmax(dist))
        if dist[k] > tol:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return np.flatnonzero(keep)


def simplify_outline(xs, ys, max_points: int = MAX_OUTLINE_POINTS) -> tuple[list[float], list[float]]:
    """The closed outline (xs, ys) with the corners that barely change its shape dropped,
    keeping at most `max_points` of them."""
    pts = np.column_stack([np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)])
    if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]  # the outline closes itself
    if len(pts) <= 3:
        return list(map(float, pts[:, 0])), list(map(float, pts[:, 1]))
    # Split the ring at its first point and the point farthest from it: two open lines.
    far = int(np.argmax(np.hypot(*(pts - pts[0]).T)))
    first, second = pts[:far + 1], np.vstack([pts[far:], pts[:1]])
    tol = float(np.hypot(*np.ptp(pts, axis=0))) * _SIMPLIFY_TOLERANCE
    while True:
        a = _simplify_open(first, tol)
        b = _simplify_open(second, tol)
        kept = np.vstack([first[a], second[b][1:-1]])
        if len(kept) <= max_points or tol == 0:
            break
        tol *= 1.5
    return list(map(float, kept[:, 0])), list(map(float, kept[:, 1]))


class Regions:
    """The regions drawn in one view (`kind`) of one dataset. Calls each of `listeners`
    after every change, and saves the regions to the dataset's cache file (if it has one),
    leaving the other view's - and other sample splits' - saved regions as they are."""

    def __init__(self, dataset, kind: str = SPATIAL_KIND):
        self.dataset = dataset
        self.kind = kind
        self.items: list[Region] = []
        self.listeners: list = []
        self._next_number = 1
        self.load_saved()

    def _owns(self, saved: dict) -> bool:
        """Whether a saved region is one of this store's (to load, and to replace on saving)."""
        coords = saved.get("coords", SPATIAL)
        if self.kind == SPATIAL_KIND:
            # Regions saved before the column was recorded count as drawn on the current one.
            same_split = saved.get("sample_column", self.dataset.sample_col) == self.dataset.sample_col
            return coords == SPATIAL and same_split and saved.get("sample") in self.dataset.sample_ids
        # On an embedding not (yet) computed in this session: kept as saved, until it is.
        return coords != SPATIAL and coords in self.dataset.adata.obsm

    def load_saved(self) -> int:
        """Loads the saved regions this store owns and doesn't have yet (e.g. after an
        embedding they were drawn on was computed); returns how many."""
        cache = self.dataset.color_cache
        have = {(r.coords, r.name) for r in self.items}
        added = 0
        for saved in (cache.get_regions() if cache is not None else []):
            coords = saved.get("coords", SPATIAL)
            if not self._owns(saved) or (coords, saved["name"]) in have:
                continue
            # Outlines saved before they were simplified on drawing get simplified now.
            region = Region(saved["name"], saved.get("sample", ""), saved["color"],
                            [(xs, ys) if len(xs) <= MAX_OUTLINE_POINTS else simplify_outline(xs, ys)
                             for xs, ys in saved.get("polygons", [])],
                            coords=coords, projections=list(saved.get("projections", [])))
            try:
                self._update_cells(region)
            except (KeyError, IndexError, ValueError):  # (an embedding since replaced by a smaller one)
                continue
            self.items.append(region)
            added += 1
        self._next_number = len(self.items) + 1
        return added

    # -- queries -------------------------------------------------------------------
    def field_name(self, coords: str = SPATIAL) -> str:
        """The obs column this store's regions on `coords` are saved as ("Save as field",
        .h5ad export): chosen once per session, so both always use the same one."""
        names = self.__dict__.setdefault("_field_names", {})
        if coords not in names:
            names[coords] = field_name(self.dataset.adata, coords)
        return names[coords]

    def export_sets(self) -> list[tuple["RegionView", str]]:
        """(regions, obs column) for each set of coordinates with regions - what .h5ad export saves."""
        return [(self.in_coords(c), self.field_name(c)) for c in dict.fromkeys(r.coords for r in self.items)]

    def get(self, name: str) -> Region | None:
        return next((r for r in self.items if r.name == name), None)

    def in_sample(self, sample: str) -> list[Region]:
        return [r for r in self.items if r.sample == sample]

    def in_coords(self, coords: str) -> "RegionView":
        """The regions drawn on `coords` (an embedding's key), shaped like a Regions for
        de.comparisons, h5ad export and the like."""
        return RegionView(self.dataset, [r for r in self.items if r.coords == coords])

    def names(self) -> list[str]:
        return [r.name for r in self.items]

    def mask(self, sample: str | None = None) -> np.ndarray:
        """Boolean mask over all obs of the cells in any region (of `sample`, if given)."""
        out = np.zeros(self.dataset.adata.n_obs, dtype=bool)
        for r in (self.items if sample is None else self.in_sample(sample)):
            out[r.cells] = True
        return out

    def as_field(self) -> pd.Categorical:
        """Each cell's region (the latest-drawn one where regions overlap), NaN outside."""
        labels = np.full(self.dataset.adata.n_obs, None, dtype=object)
        for r in self.items:
            labels[r.cells] = r.name
        return pd.Categorical(labels, categories=self.names())

    # -- changes -------------------------------------------------------------------
    def add_polygon(self, sample: str, xs, ys, to: str | None = None, coords: str = SPATIAL,
                    projection: dict | None = None) -> Region:
        """Adds the lasso polygon (xs, ys) drawn on `sample` - or, on an embedding (`coords`),
        in `projection` (see project) over every sample - to the region named `to`, or as a
        new region if None."""
        region = self.get(to) if to else None
        if region is None:
            region = Region(self._new_name(), sample, self._new_color(), coords=coords)
            self.items.append(region)
        region.polygons.append(simplify_outline(xs, ys))
        if region.coords != SPATIAL:
            region.projections.append(dict(projection or {}))
        self._update_cells(region)
        self._changed()
        return region

    def set_polygons(self, name: str, polygons: list[tuple[list[float], list[float]]]):
        """Replaces the region's outlines (after they were edited on the plot); a region
        left without any outline of 3 or more corners is removed."""
        region = self.get(name)
        if region is None:
            return
        polygons = [(list(map(float, xs)), list(map(float, ys))) for xs, ys in polygons if len(xs) >= 3]
        if not polygons:
            self.remove(name)
            return
        region.polygons = polygons
        self._update_cells(region)
        self._changed()

    def remove(self, name: str):
        self.items = [r for r in self.items if r.name != name]
        self._changed()

    def remove_sample(self, sample: str) -> int:
        """Removes the regions drawn on `sample` (on the tissue); returns how many there were."""
        n = len(self.in_sample(sample))
        if n:
            self.items = [r for r in self.items if r.sample != sample]
            self._changed()
        return n

    def clear(self):
        self.items = []
        self._next_number = 1
        self._changed()

    def rename(self, old: str, new: str) -> bool:
        """False (and nothing changed) if `new` is empty or another region's name."""
        new = new.strip()
        region = self.get(old)
        if region is None or not new or (new != old and self.get(new) is not None):
            return False
        region.name = new
        self._changed()
        return True

    def set_color(self, name: str, color: str):
        region = self.get(name)
        if region is not None and region.color != color:
            region.color = color
            self._changed()

    def _update_cells(self, region: Region):
        if region.coords != SPATIAL:
            adata = self.dataset.adata
            inside = np.zeros(adata.n_obs, dtype=bool)
            drawn = {}  # (each projection is computed once)
            for (xs, ys), projection in zip(region.polygons, region.projections):
                key = repr(sorted(projection.items()))
                if key not in drawn:
                    drawn[key] = project(adata, region.coords, projection)
                xy = drawn[key]
                inside |= cells_in_polygon(np.where(np.isfinite(xy), xy, np.inf), xs, ys)
            region.cells = np.flatnonzero(inside)
            return
        idx = self.dataset.sample_indices(region.sample)
        coords = self.dataset.sample_coords(region.sample)
        inside = np.zeros(len(idx), dtype=bool)
        for xs, ys in region.polygons:
            inside |= cells_in_polygon(coords, xs, ys)
        region.cells = idx[inside]

    def _new_name(self) -> str:
        while self.get(f"Region {self._next_number}") is not None:
            self._next_number += 1
        name = f"Region {self._next_number}"
        self._next_number += 1
        return name

    def _new_color(self) -> str:
        used = {r.color for r in self.items}
        palette = default_categorical_palette(20)
        # Every other color of Category20 first: its neighbours are light/dark pairs.
        for color in palette[::2] + palette[1::2]:
            if color not in used:
                return color
        return palette[len(self.items) % len(palette)]

    def _changed(self):
        cache = self.dataset.color_cache
        if cache is not None:
            column = self.dataset.sample_col
            others = [saved for saved in cache.get_regions() if not self._owns(saved)]
            cache.set_regions([{**r.to_json(), "sample_column": column} for r in self.items] + others)
        for listener in self.listeners:
            listener()


class RegionView:
    """Some of a store's regions (e.g. those on one embedding), with the queries that
    de.comparisons, h5ad export and the panels use."""

    def __init__(self, dataset, items: list[Region]):
        self.dataset, self.items = dataset, items

    def get(self, name: str) -> Region | None:
        return next((r for r in self.items if r.name == name), None)

    def names(self) -> list[str]:
        return [r.name for r in self.items]

    def mask(self) -> np.ndarray:
        out = np.zeros(self.dataset.adata.n_obs, dtype=bool)
        for r in self.items:
            out[r.cells] = True
        return out

    def as_field(self) -> pd.Categorical:
        labels = np.full(self.dataset.adata.n_obs, None, dtype=object)
        for r in self.items:
            labels[r.cells] = r.name
        return pd.Categorical(labels, categories=self.names())
