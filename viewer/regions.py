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

import copy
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


def geometry_mask(region, points: np.ndarray) -> np.ndarray:
    """Which of `points` (n, 2) lie in the region's shape (spatial outlines): inside one of
    its polygons and outside the holes cut out of that polygon."""
    holes = [cells_in_polygon(points, xs, ys) for xs, ys in region.holes]
    inside = np.zeros(len(points), dtype=bool)
    for (xs, ys), cuts in zip(region.polygons, region.cut_lists()):
        part = cells_in_polygon(points, xs, ys)
        for h in cuts:
            part &= ~holes[h]
        inside |= part
    return inside


def _trace(inside_of, pts: np.ndarray, grid: int, blur: float) -> list[np.ndarray]:
    """The edges of the area where `inside_of(points)` holds, as closed rings (n, 2), traced
    on a grid over the extent of `pts`, `grid` steps along its longer side."""
    import contourpy
    from scipy import ndimage
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    step = float(max(hi - lo)) / grid or 1.0
    lo, hi = lo - 2 * step, hi + 2 * step
    gx = np.arange(lo[0], hi[0] + step, step)
    gy = np.arange(lo[1], hi[1] + step, step)
    mx, my = np.meshgrid(gx, gy)
    z = inside_of(np.column_stack([mx.ravel(), my.ravel()])).reshape(mx.shape).astype(float)
    if blur:
        z = ndimage.gaussian_filter(z, blur)
    return [line for line in contourpy.contour_generator(x=gx, y=gy, z=z).lines(0.5) if len(line) >= 4]


def shape_rings(region, grid: int = 480) -> list[tuple[np.ndarray, np.ndarray]]:
    """The edges of a region's shape once holes are cut out (spatial outlines), as closed
    rings - outer edges and the edges of the holes alike - for drawing."""
    pts = np.concatenate([np.column_stack([xs, ys]) for xs, ys in region.polygons]) if region.polygons \
        else np.zeros((0, 2))
    if len(pts) < 3:
        return []
    rings = _trace(lambda p: geometry_mask(region, p), pts, grid, 0.6)
    return [tuple(simplify_outline(r[:, 0], r[:, 1])) for r in rings]


#: overlapping parts of a region are joined by tracing their shape on a grid this fine
_JOIN_GRID = 1000


def join_overlaps(region) -> bool:
    """Joins the parts of a spatial region that overlap into one outline each (holes inside
    the joined shape become its own holes). Which cells are in doesn't change, beyond the
    width of a grid step along the joined edges. True if any parts were joined."""
    if region.coords != SPATIAL or len(region.polygons) < 2:
        return False
    cuts = region.cut_lists()
    holes = region.holes

    def part_mask(i, points):
        xs, ys = region.polygons[i]
        m = cells_in_polygon(points, xs, ys)
        for h in cuts[i]:
            m &= ~cells_in_polygon(points, *holes[h])
        return m

    # Which parts overlap: a shared point of a grid over each pair's common box.
    n = len(region.polygons)
    boxes = [(min(xs), max(xs), min(ys), max(ys)) for xs, ys in region.polygons]
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            a, b = boxes[i], boxes[j]
            x0, x1, y0, y1 = max(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), min(a[3], b[3])
            if x0 > x1 or y0 > y1 or root(i) == root(j):
                continue
            step = max(a[1] - a[0], a[3] - a[2], b[1] - b[0], b[3] - b[2]) / _JOIN_GRID or 1.0
            gx = np.arange(x0, x1 + step, step)
            gy = np.arange(y0, y1 + step, step)
            mx, my = np.meshgrid(gx, gy)
            pts = np.column_stack([mx.ravel(), my.ravel()])
            if (part_mask(i, pts) & part_mask(j, pts)).any():
                parent[root(j)] = root(i)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    joined = [g for g in groups.values() if len(g) > 1]
    if not joined:
        return False

    polygons, new_cuts = [], []
    for g in groups.values():
        if len(g) == 1:
            polygons.append(region.polygons[g[0]])
            new_cuts.append(list(cuts[g[0]]))
            continue
        pts = np.concatenate([np.column_stack(region.polygons[i]) for i in g])

        def inside(points, g=g):
            m = np.zeros(len(points), dtype=bool)
            for i in g:
                m |= part_mask(i, points)
            return m

        rings = _trace(inside, pts, _JOIN_GRID, 0)
        # A ring inside an odd number of the others is a hole in the joined shape.
        firsts = np.array([r[0] for r in rings])
        depth = np.zeros(len(rings), dtype=int)
        for k, r in enumerate(rings):
            inside_k = cells_in_polygon(firsts, r[:, 0], r[:, 1])
            inside_k[k] = False
            depth += inside_k
        outer = [simplify_outline(r[:, 0], r[:, 1]) for r, d in zip(rings, depth) if d % 2 == 0]
        inner = [simplify_outline(r[:, 0], r[:, 1]) for r, d in zip(rings, depth) if d % 2 == 1]
        first_hole = len(region.holes)
        region.holes.extend(inner)
        for o in outer:
            polygons.append(o)
            new_cuts.append(list(range(first_hole, first_hole + len(inner))))
    region.polygons = polygons
    region.cuts = new_cuts
    # Holes no part is cut by any more are dropped (and the others renumbered).
    used = sorted({h for c in region.cuts for h in c})
    renumber = {h: k for k, h in enumerate(used)}
    region.holes = [region.holes[h] for h in used]
    region.cuts = [[renumber[h] for h in c] for c in region.cuts]
    return True


def drawn_outlines(region) -> list:
    """What to draw for a region (spatial): its polygons, or with parts cut out the edges of
    what's left (shape_rings)."""
    return [(list(xs), list(ys)) for xs, ys in shape_rings(region)] if region.holes else list(region.polygons)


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
    #: outlines cut out of the region (Subtract, or Alt), and on an embedding their projections
    holes: list[tuple[list[float], list[float]]] = field(default_factory=list)
    hole_projections: list[dict] = field(default_factory=list)
    #: for each polygon, the holes cut out of it: those cut after it was drawn, so an area cut out
    #: and drawn again is in. Missing (saved before this): every hole cuts every polygon.
    cuts: list[list[int]] = field(default_factory=list)
    #: drawn (outline and grey-out) or hidden; still listed, exported and compared either way
    visible: bool = True

    def cut_lists(self) -> list[list[int]]:
        """`cuts`, one list per polygon (a missing one: cut by every hole, as saved before)."""
        every = list(range(len(self.holes)))
        return [list(self.cuts[i]) if i < len(self.cuts) else list(every) for i in range(len(self.polygons))]

    def to_json(self) -> dict:
        out = {"name": self.name, "sample": self.sample, "color": self.color,
               "polygons": [[list(map(float, xs)), list(map(float, ys))] for xs, ys in self.polygons]}
        if self.holes:
            out["holes"] = [[list(map(float, xs)), list(map(float, ys))] for xs, ys in self.holes]
            out["cuts"] = [list(map(int, c)) for c in self.cut_lists()]
        if not self.visible:
            out["visible"] = False
        if self.coords != SPATIAL:
            out.update(coords=self.coords, projections=self.projections)
            if self.holes:
                out["hole_projections"] = self.hole_projections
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
        # Every change is recorded for undo when a history (history.History) is set.
        self.history = None
        self._snap = self.snapshot()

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
                            coords=coords, projections=list(saved.get("projections", [])),
                            holes=[(xs, ys) for xs, ys in saved.get("holes", [])],
                            hole_projections=list(saved.get("hole_projections", [])),
                            cuts=[list(c) for c in saved.get("cuts", [])],
                            visible=bool(saved.get("visible", True)))
            try:
                self._update_cells(region)
            except (KeyError, IndexError, ValueError):  # (an embedding since replaced by a smaller one)
                continue
            self.items.append(region)
            added += 1
        self._next_number = len(self.items) + 1
        if added and hasattr(self, "_snap"):
            self._snap = self.snapshot()  # (loaded, not drawn: nothing to undo)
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
            if r.visible:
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
                    projection: dict | None = None, subtract: bool = False) -> Region | None:
        """Adds the lasso polygon (xs, ys) drawn on `sample` - or, on an embedding (`coords`),
        in `projection` (see project) over every sample - to the region named `to`, or as a
        new region if None. `subtract`: cuts it out of the region `to` instead (None if
        there's no such region)."""
        region = self.get(to) if to else None
        outline = simplify_outline(xs, ys)
        if subtract:
            if region is None:
                return None
            self._cut(region, [outline], projection)
            if getattr(region, "picked", False):  # its cells are exact: those inside the cut go
                region.cells = np.setdiff1d(region.cells, self._inside(region, [outline], projection))
            else:
                self._update_cells(region)
            self._changed()
            return region
        if region is None:
            region = Region(self._new_name(), sample, self._new_color(), coords=coords)
            self.items.append(region)
        self._grow(region, [outline], projection)
        if getattr(region, "picked", False):
            region.cells = np.union1d(region.cells, self._inside(region, [outline], projection))
        else:
            self._update_cells(region)
        self._changed()
        return region

    def add_cells(self, name: str, polygons: list, cells: np.ndarray, subtract: bool = False,
                  projection: dict | None = None) -> Region | None:
        """Adds exactly `cells` (outlined by `polygons`) to the region `name`, or with
        `subtract` takes them out of it: the wand's Add to / Subtract. The region's cells are
        exact from then on (as a wand region's are)."""
        region = self.get(name)
        if region is None:
            return None
        outlines = [simplify_outline(xs, ys) for xs, ys in polygons]
        cells = np.asarray(cells, dtype=np.int64)
        if subtract:
            self._cut(region, outlines, projection)
            region.cells = np.setdiff1d(region.cells, cells)
        else:
            self._grow(region, outlines, projection)
            region.cells = np.union1d(region.cells, cells)
        region.picked = True
        self._changed()
        return region

    def _grow(self, region: Region, outlines: list, projection: dict | None):
        region.cuts = region.cut_lists()
        for outline in outlines:
            region.polygons.append(outline)
            region.cuts.append([])
            if region.coords != SPATIAL:
                region.projections.append(dict(projection or {}))
        join_overlaps(region)

    def _cut(self, region: Region, outlines: list, projection: dict | None):
        region.cuts = region.cut_lists()
        for outline in outlines:
            h = len(region.holes)
            region.holes.append(outline)
            if region.coords != SPATIAL:
                region.hole_projections.append(dict(projection or {}))
            for c in region.cuts:  # it cuts what's drawn so far, not what's drawn later
                c.append(h)

    def _inside(self, region: Region, outlines: list, projection: dict | None) -> np.ndarray:
        """The obs rows inside any of `outlines` (drawn on the region's sample, or embedding)."""
        if region.coords != SPATIAL:
            xy = project(self.dataset.adata, region.coords, dict(projection or {}))
            xy = np.where(np.isfinite(xy), xy, np.inf)
            inside = np.zeros(len(xy), dtype=bool)
            for xs, ys in outlines:
                inside |= cells_in_polygon(xy, xs, ys)
            return np.flatnonzero(inside)
        idx = self.dataset.sample_indices(region.sample)
        coords = self.dataset.sample_coords(region.sample)
        inside = np.zeros(len(idx), dtype=bool)
        for xs, ys in outlines:
            inside |= cells_in_polygon(coords, xs, ys)
        return idx[inside]

    def add_cells_region(self, sample: str, polygons: list, cells: np.ndarray, coords: str = SPATIAL,
                         projection: dict | None = None) -> Region:
        """A new region of exactly `cells` (the wand's pick), outlined by `polygons`."""
        region = Region(self._new_name(), sample, self._new_color(), coords=coords,
                        polygons=[simplify_outline(xs, ys) for xs, ys in polygons])
        if coords != SPATIAL:
            region.projections = [dict(projection or {}) for _ in region.polygons]
        self._update_cells(region)
        # The outline is traced around the picked cells; cells of other values inside it stay out.
        region.cells = np.intersect1d(region.cells, np.asarray(cells, dtype=np.int64)) if len(region.cells) \
            else np.asarray(cells, dtype=np.int64)
        region.picked = True
        self.items.append(region)
        self._changed()
        return region

    def merge(self, names: list[str]) -> Region | None:
        """Merges the regions `names` (drawn on the same sample or embedding) into the first."""
        regions = [r for r in (self.get(n) for n in names) if r is not None]
        if len(regions) < 2:
            return None
        first = regions[0]
        if any((r.coords, r.sample) != (first.coords, first.sample) for r in regions[1:]):
            raise ValueError("Only regions drawn on the same sample (or embedding) can be merged.")
        first.cuts = first.cut_lists()
        for r in regions[1:]:
            offset = len(first.holes)
            first.cuts += [[h + offset for h in c] for c in r.cut_lists()]
            first.polygons += r.polygons
            first.projections += r.projections
            first.holes += r.holes
            first.hole_projections += r.hole_projections
            cells = r.cells
            first.cells = np.union1d(first.cells, cells)
        self.items = [r for r in self.items if r not in regions[1:]]
        join_overlaps(first)
        if not any(getattr(r, "picked", False) for r in regions):
            self._update_cells(first)
        self._changed()
        return first

    def reorder(self, names: list[str]):
        """Puts the regions in this order (drawing order: later ones on top, and they win
        where regions overlap when saved as a field)."""
        # Only the regions named move (e.g. those of one embedding); the others keep their places.
        named = [r for r in (self.get(n) for n in names) if r is not None]
        slots = [i for i, r in enumerate(self.items) if r in named]
        for i, r in zip(slots, named):
            self.items[i] = r
        self._changed()

    def set_visible(self, name: str, visible: bool):
        region = self.get(name)
        if region is not None and region.visible != visible:
            region.visible = visible
            self._changed()

    def shift_sample(self, sample: str, dx: float, dy: float):
        """Moves the outlines on `sample` by (dx, dy) (its cells were moved: Move sample)."""
        moved = False
        for r in self.in_sample(sample):
            r.polygons = [([x + dx for x in xs], [y + dy for y in ys]) for xs, ys in r.polygons]
            r.holes = [([x + dx for x in xs], [y + dy for y in ys]) for xs, ys in r.holes]
            moved = True
        if moved:
            self._changed()

    def refresh_cells(self):
        """Finds every region's cells again (cells were hidden or shown again)."""
        for r in self.items:
            keep = r.cells if getattr(r, "picked", False) else None
            try:
                self._update_cells(r)
            except (KeyError, IndexError, ValueError):
                continue
            if keep is not None:
                r.cells = np.intersect1d(r.cells, keep)
        self._changed(record=False)

    # -- undo (history.py) ---------------------------------------------------------
    def snapshot(self):
        """Everything about the regions, to put back with restore()."""
        return [copy.deepcopy(r) for r in self.items], self._next_number

    def restore(self, snap):
        items, number = snap
        self.items = [copy.deepcopy(r) for r in items]
        self._next_number = number
        self._changed()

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
        if len(polygons) != len(region.polygons):  # (which outline is which isn't known)
            region.cuts = []
        region.polygons = polygons
        join_overlaps(region)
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
            drawn = {}  # (each projection is computed once)

            def inside_of(polygons, projections):
                inside = np.zeros(adata.n_obs, dtype=bool)
                for (xs, ys), projection in zip(polygons, projections):
                    key = repr(sorted(projection.items()))
                    if key not in drawn:
                        drawn[key] = project(adata, region.coords, projection)
                    xy = drawn[key]
                    inside |= cells_in_polygon(np.where(np.isfinite(xy), xy, np.inf), xs, ys)
                return inside

            holes = [inside_of([h], [p]) for h, p in zip(region.holes, region.hole_projections)]
            inside = np.zeros(adata.n_obs, dtype=bool)
            for poly, proj, cuts in zip(region.polygons, region.projections, region.cut_lists()):
                part = inside_of([poly], [proj])
                for h in cuts:
                    part &= ~holes[h]
                inside |= part
            hidden = getattr(self.dataset, "hidden", None)
            if hidden is not None:
                inside &= ~hidden
            region.cells = np.flatnonzero(inside)
            return
        idx = self.dataset.sample_indices(region.sample)
        coords = self.dataset.sample_coords(region.sample)
        region.cells = idx[geometry_mask(region, coords)]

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

    def _changed(self, label: str = "region change", merge: object = None, record: bool = True):
        """`record`: False for changes that follow from others (cells found again after
        cells were erased), which aren't undo steps of their own."""
        if self.history is not None:
            now = self.snapshot()
            if record and not self.history.replaying:
                before = self._snap
                self.history.record(label, lambda: self.restore(before), lambda: self.restore(now), merge=merge)
            self._snap = now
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
            if r.visible:
                out[r.cells] = True
        return out

    def as_field(self) -> pd.Categorical:
        labels = np.full(self.dataset.adata.n_obs, None, dtype=object)
        for r in self.items:
            labels[r.cells] = r.name
        return pd.Categorical(labels, categories=self.names())
