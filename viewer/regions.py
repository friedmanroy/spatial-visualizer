"""Regions of the tissue drawn with the lasso on the Spatial tab.

A region is one or more polygons (in obsm['spatial'] units) on one sample, plus the
cells inside them. Membership is tested against every cell of the sample - not just
what the plot happens to draw (hexagonal bins, or the zoomed-in cells) - so a region
is always a set of real cells. Only the polygons are saved (in the dataset's cache
file, with the obs column that split the samples); the cells are found again when the
file is next opened. Regions drawn while the samples were split by another column are
kept in the cache untouched, and come back when that column is chosen again.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from matplotlib.path import Path

from .colors import default_categorical_palette

#: obs column "Save as field" writes the regions to (see field_name)
FIELD_NAME = "regions"


def field_name(adata) -> str:
    """FIELD_NAME, or FIELD_NAME_2, _3... if the file itself already has such a column,
    so saving the regions never overwrites the file's own data."""
    name, i = FIELD_NAME, 1
    while name in adata.obs.columns:
        i += 1
        name = f"{FIELD_NAME}_{i}"
    return name


@dataclass
class Region:
    name: str
    sample: str
    color: str
    polygons: list[tuple[list[float], list[float]]] = field(default_factory=list)  # (xs, ys) each
    cells: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))  # obs indices

    def to_json(self) -> dict:
        return {"name": self.name, "sample": self.sample, "color": self.color,
                "polygons": [[list(map(float, xs)), list(map(float, ys))] for xs, ys in self.polygons]}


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
    """The regions drawn on one dataset. Calls each of `listeners` after every change,
    and saves the regions to the dataset's cache file (if it has one)."""

    def __init__(self, dataset):
        self.dataset = dataset
        self.items: list[Region] = []
        self.listeners: list = []
        self._next_number = 1
        # Saved regions of other sample splits: kept as they are, and saved back with ours.
        self._other_saved: list[dict] = []
        cache = dataset.color_cache
        for saved in (cache.get_regions() if cache is not None else []):
            # Regions saved before the column was recorded count as drawn on the current one.
            same_split = saved.get("sample_column", dataset.sample_col) == dataset.sample_col
            if not same_split or saved.get("sample") not in dataset.sample_ids:
                self._other_saved.append(saved)
                continue
            # Outlines saved before they were simplified on drawing get simplified now.
            region = Region(saved["name"], saved["sample"], saved["color"],
                            [(xs, ys) if len(xs) <= MAX_OUTLINE_POINTS else simplify_outline(xs, ys)
                             for xs, ys in saved.get("polygons", [])])
            self._update_cells(region)
            self.items.append(region)
        self._next_number = len(self.items) + 1

    # -- queries -------------------------------------------------------------------
    def get(self, name: str) -> Region | None:
        return next((r for r in self.items if r.name == name), None)

    def in_sample(self, sample: str) -> list[Region]:
        return [r for r in self.items if r.sample == sample]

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
    def add_polygon(self, sample: str, xs, ys, to: str | None = None) -> Region:
        """Adds the lasso polygon (xs, ys) drawn on `sample` to the region named `to`,
        or as a new region if None."""
        region = self.get(to) if to else None
        if region is None:
            region = Region(self._new_name(), sample, self._new_color())
            self.items.append(region)
        region.polygons.append(simplify_outline(xs, ys))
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
        """Removes the regions drawn on `sample`; returns how many there were."""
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
        if self.dataset.color_cache is not None:
            column = self.dataset.sample_col
            self.dataset.color_cache.set_regions(
                [{**r.to_json(), "sample_column": column} for r in self.items] + self._other_saved)
        for listener in self.listeners:
            listener()
