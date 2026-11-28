"""Automatic alignment of a sample's cells to a tissue image (the Align image tab), three ways -
each tried on the spots pooled into hexagons of several sizes (pool_hexagons; spots alone are
too sparse to show the tissue's structure). align_auto judges every fit by where it lays the
cells - how many land on the image's tissue, how well they cover it, and how alike the two
pictures are there (placed_match) - and keeps the template or features fit whose pictures match
best, else the outline fit covering the tissue best.

By template matching (align_template): the cells' picture is slid over the image - every turn,
a range of sizes (narrow when the image has a scale factor), both mirror images - for where
the two correlate best (masked normalized cross-correlation by FFT), with both pictures
high-passed so the tissue's structures, not gradual changes in density or staining, decide.
The sign the correlation must have follows from the image: negative where the tissue is darker
than the background (an H&E stain is dark where counts are high). The best few placements are
fine-tuned. Works for a tile cut from a larger section.

By features (align): SIFT features of the image are matched with those of a picture of the
cells - their total counts, spots, a gene or any numeric field, drawn as a grayscale image -
and a similarity transform (shift, uniform scale, rotation) is fitted to the matches with
RANSAC, so the many wrong matches between two such different pictures are ignored.

The image and the cells' picture don't look alike pixel for pixel (an H&E stain is dark
where counts are high), so both contrasts of the image are tried, and the image mirrored
too: the best of the four - the most matches agreeing on one transform - wins.

SIFT comes from OpenCV (opencv-python-headless) if installed, else scikit-image; matching
and RANSAC are done here.

By the tissue's outline (align_outline): the cells and the image are each turned into a
tissue / no-tissue mask, and the masks are laid over each other - every turn (in
OUTLINE_ANGLE_STEP steps), a range of sizes and both mirror images, each slid to where it
overlaps most (by FFT cross-correlation) - then the best one is fine-tuned. Needs no texture,
only an outline; but the cells must cover about the same tissue the image shows, and a
nearly round or symmetric outline can fit more than one way.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, optimize, signal
from sklearn.neighbors import NearestNeighbors

from . import hexbin
from .alignment import compose, fit_similarity

#: the cells' picture is about this many pixels along its long side
RASTER_LONG_SIDE = 1000
#: the image is shrunk to at most this many pixels along its long side
IMAGE_LONG_SIDE = 1600
#: Lowe's ratio test: a match counts if its nearest descriptor is closer than this times the second
RATIO = 0.8
#: RANSAC samples tried
RANSAC_ITERATIONS = 4000
#: a match agrees with a transform if it lands within this share of the image's long side
INLIER_SHARE = 0.008
#: fewer agreeing matches than this is no alignment
MIN_INLIERS = 8
#: SIFT keypoints kept per picture (the strongest)
MAX_FEATURES = 6000
#: SIFT's contrast threshold (OpenCV's default is 0.04): lower finds features in the smooth,
#: low-contrast pictures counts make
SIFT_CONTRAST = 0.01
#: both pictures' brightness is stretched between these percentiles of their values
STRETCH = (1, 99.5)
#: the shrunk image is smoothed this much (px) first: pixel noise only makes false features
IMAGE_SIGMA = 1.5


#: the spots are pooled into hexagons this many of which fit along the cells' long side (each
#: pooling tried in turn)...
POOL_HEXAGONS_ACROSS = (300, 150, 75, 40)
#: ...but never narrower than this many spot spacings
POOL_MIN_SPACINGS = 2.0
#: hexagons with fewer spots than this share of the median (slivers at the edge) are left out
POOL_MIN_SHARE = 0.25

#: template matching: the image is searched at about this many pixels along its long side...
TEMPLATE_COARSE_SIDE = 320
#: ...at these sizes (multiples of the size the image's scale factor implies) - near it when the
#: image has a scale factor (a smaller picture of the cells correlates by chance more easily, so a
#: wide range finds wrong placements), much wider when it's only assumed...
TEMPLATE_SCALES_KNOWN = 2.0 ** np.linspace(-0.25, 0.25, 5)
TEMPLATE_SCALES = 2.0 ** np.linspace(-1.0, 1.0, 7)
#: ...and turns this many degrees apart
TEMPLATE_ANGLE_STEP = 10
#: the cells' picture is compared with the image at (at most) this many of its pixels
TEMPLATE_POINTS = 20_000
#: the best this many distinct placements the search finds are each fine-tuned (the coarse
#: search's best isn't always the best once fine-tuned)
TEMPLATE_CANDIDATES = 3
#: both pictures lose structure larger than this share of the cells' long side (a high-pass):
#: gradual changes - cell density rising across a tile, uneven staining or lighting - would
#: otherwise outweigh the tissue's structures in the correlation
TEMPLATE_HIGHPASS = 0.1
#: a fit counts as matching the image if the two pictures correlate at least this much (high-
#: passed, the right way round): on a real tile the true placement gave about 0.45-0.55, random
#: placements at most about 0.1-0.2
MIN_MATCH = 0.3
#: under the cells, the image must vary at least this share of its overall variance: blank glass
#: correlates with anything by chance
TEMPLATE_MIN_VARIANCE = 0.05

#: tissue-outline alignment: the search runs on masks about this many pixels along their long side...
OUTLINE_COARSE_SIDE = 200
#: ...and the fine-tuning on masks about this many
OUTLINE_FINE_SIDE = 600
#: turns tried, in degrees apart
OUTLINE_ANGLE_STEP = 10
#: sizes tried, as multiples of the size that makes the two masks' areas equal (smaller ones
#: too: the image may show more tissue than the cells cover)
OUTLINE_SCALES = 2.0 ** np.linspace(-1.0, 0.25, 7)
#: the masks must overlap at least this much (Dice: 2 |A and B| / (|A| + |B|)) for a fit
MIN_OVERLAP = 0.5


@dataclass
class Result:
    matrix: np.ndarray  # 2x3: the cells' original coordinates -> the stored image's (coordinate units)
    mirrored: bool  # the image matched mirrored (left-right): the matrix mirrors
    inverted: bool  # the image matched with its contrast inverted (outline: the tissue is darker)
    n_inliers: int = 0  # features: matches agreeing with the transform
    n_matches: int = 0  # features: matches passing the ratio test
    rms: float = float("nan")  # features: distance left between the agreeing matches (coordinate units)
    method: str = "features"  # "features" (SIFT + RANSAC) or "outline"
    overlap: float = float("nan")  # how well the placed cells cover the image's tissue (Dice)
    on_tissue: float = float("nan")  # the share of the placed cells landing on the image's tissue
    pool_width: float = float("nan")  # the hexagons the spots were pooled into (flat-to-flat width)
    n_hexagons: int = 0  # ...and how many there were
    match: float = float("nan")  # how alike the placed cells' picture and the image are (|correlation|)


def backend() -> str | None:
    """'opencv' or 'scikit-image' - whichever SIFT is available - or None."""
    try:
        import cv2  # noqa: F401
        return "opencv" if hasattr(cv2, "SIFT_create") else None
    except ImportError:
        pass
    try:
        from skimage.feature import SIFT  # noqa: F401
        return "scikit-image"
    except ImportError:
        return None


MISSING_BACKEND = ("Automatic alignment needs SIFT from OpenCV or scikit-image, and neither is installed - "
                   "e.g. <code>pip install opencv-python-headless</code> in the viewer's environment.")


def _sift(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n, 2) keypoint positions (x = column, y = row; pixel centers at whole numbers) and their
    (n, 128) float32 descriptors, of the uint8 image `img`."""
    if backend() == "opencv":
        import cv2
        kps, des = cv2.SIFT_create(nfeatures=MAX_FEATURES, contrastThreshold=SIFT_CONTRAST).detectAndCompute(np.ascontiguousarray(img), None)
        if des is None or not kps:
            return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
        return np.array([k.pt for k in kps], dtype=np.float64), des.astype(np.float32)
    from skimage.feature import SIFT
    sift = SIFT(n_hist=4, n_ori=8)
    try:
        sift.detect_and_extract(img.astype(np.float32) / 255.0)
    except RuntimeError:  # no keypoints at all
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
    pts = sift.keypoints[:, ::-1].astype(np.float64)  # (row, col) -> (x, y)
    des = sift.descriptors.astype(np.float32)
    return pts[:MAX_FEATURES], des[:MAX_FEATURES]


def _to_uint8(values: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """8-bit picture of `values`, stretched between their STRETCH percentiles (over the `mask`ed
    pixels; the others black). Not histogram-equalized: that turns a flat, slightly noisy
    background (most of a tissue image) into full-contrast noise, full of false features."""
    finite = np.isfinite(values) if mask is None else (mask & np.isfinite(values))
    out = np.zeros(values.shape, dtype=np.uint8)
    if not finite.any():
        return out
    lo, hi = np.percentile(values[finite], STRETCH)
    scaled = np.clip((values[finite] - lo) / (hi - lo), 0, 1) if hi > lo else np.full(int(finite.sum()), 0.5)
    out[finite] = np.round(255 * scaled).astype(np.uint8)
    return out


def rasterize(coords: np.ndarray, values: np.ndarray, spacing: float, mean: bool = False):
    """(8-bit picture of the cells' `values`, 2x3 matrix taking original coordinates to its
    pixels, the smoothed density of cells per pixel). Each pixel sums its cells' values (or averages them, with `mean`), smoothed over
    about a cell spacing so gaps between cells don't show; summed values are log1p'd."""
    coords = np.asarray(coords, dtype=np.float64)[:, :2]
    values = np.nan_to_num(np.asarray(values, dtype=np.float64))
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    pix = max(float((hi - lo).max()) / RASTER_LONG_SIDE, 1e-12)
    sigma = max(1.0, 0.5 * spacing / pix)
    pad = int(np.ceil(3 * sigma))
    ij = np.floor((coords - lo) / pix).astype(np.int64) + pad
    w, h = int(ij[:, 0].max()) + 1 + pad, int(ij[:, 1].max()) + 1 + pad
    flat = ij[:, 1] * w + ij[:, 0]
    sums = np.bincount(flat, weights=values, minlength=w * h).reshape(h, w)
    counts = np.bincount(flat, minlength=w * h).reshape(h, w).astype(np.float64)
    sums = ndimage.gaussian_filter(sums, sigma)
    counts = ndimage.gaussian_filter(counts, sigma)
    tissue = counts > counts.max() * 1e-3
    if mean:
        with np.errstate(invalid="ignore", divide="ignore"):
            picture = np.where(tissue, sums / counts, np.nan)
    else:
        picture = np.log1p(np.maximum(sums, 0) / (sigma * sigma))
    # Pixel (i, j)'s center is at lo + (i - pad + 0.5) * pix, and at i in SIFT's pixel units.
    to_pixels = np.array([[1 / pix, 0, pad - 0.5 - lo[0] / pix],
                          [0, 1 / pix, pad - 0.5 - lo[1] / pix]])
    return _to_uint8(picture, tissue if mean else None), to_pixels, counts


def cells_mask(density: np.ndarray) -> np.ndarray:
    """Where the cells are, from rasterize's smoothed density: above half its typical value
    inside the tissue - the smoothing spreads the density past the tissue's edge, where it
    falls to about half."""
    inside = density[density > 0.05 * density.max()]
    return _clean(density > 0.5 * float(np.median(inside))) if len(inside) else density > 0


def shrink_image(img: np.ndarray) -> tuple[np.ndarray, int]:
    """(grayscale float32 of `img` shrunk by a whole factor to at most IMAGE_LONG_SIDE pixels
    along its long side - each pixel the mean of a block -, that factor). Read in bands, so a
    huge image is never held as floats whole."""
    h, w = img.shape[:2]
    k = max(1, int(np.ceil(max(h, w) / IMAGE_LONG_SIDE)))
    hc, wc = h // k * k, w // k * k
    rows = []
    band = k * 128
    for r0 in range(0, hc, band):
        block = np.asarray(img[r0:min(r0 + band, hc), :wc], dtype=np.float32)
        if block.ndim == 3:
            block = block[..., :3].mean(axis=2) if block.shape[2] >= 3 else block[..., 0]
        rows.append(block.reshape(block.shape[0] // k, k, wc // k, k).mean(axis=(1, 3)))
    return np.vstack(rows), k


def _matches(des_a: np.ndarray, des_b: np.ndarray) -> np.ndarray:
    """(m, 2) index pairs (into a, into b) of the matches passing the ratio test."""
    if len(des_a) < 2 or len(des_b) < 2:
        return np.zeros((0, 2), dtype=np.int64)
    dist, ind = NearestNeighbors(n_neighbors=2).fit(des_b).kneighbors(des_a)
    good = dist[:, 0] < RATIO * dist[:, 1]
    return np.column_stack([np.flatnonzero(good), ind[good, 0]])


def ransac_similarity(src: np.ndarray, dst: np.ndarray, threshold: float, seed: int = 0):
    """(2x3 similarity taking `src` points to `dst`, boolean inlier mask) - RANSAC over random
    pairs of matches (two fix a similarity: as complex numbers, w = a z + b), refitted on the
    largest set of matches agreeing within `threshold`. None if there are fewer than 2."""
    m = len(src)
    if m < 2:
        return None, np.zeros(m, dtype=bool)
    z = src[:, 0] + 1j * src[:, 1]
    w = dst[:, 0] + 1j * dst[:, 1]
    rng = np.random.default_rng(seed)
    best = np.zeros(m, dtype=bool)
    for chunk in np.array_split(np.arange(RANSAC_ITERATIONS), max(1, RANSAC_ITERATIONS * m // 4_000_000)):
        i = rng.integers(0, m, len(chunk))
        j = rng.integers(0, m, len(chunk))
        ok = z[i] != z[j]
        i, j = i[ok], j[ok]
        a = (w[i] - w[j]) / (z[i] - z[j])
        b = w[i] - a * z[i]
        inliers = np.abs(a[:, None] * z[None, :] + b[:, None] - w[None, :]) < threshold
        counts = inliers.sum(axis=1)
        if len(counts) and counts.max() > best.sum():
            best = inliers[int(np.argmax(counts))]
    if best.sum() < 2:
        return None, best
    for _ in range(3):  # refit on the agreeing matches, which may gather a few more
        M, _ = fit_similarity(src[best], dst[best])
        moved = src @ M[:, :2].T + M[:, 2]
        now = np.hypot(*(moved - dst).T) < threshold
        if now.sum() < best.sum():
            break
        best = now
    M, _ = fit_similarity(src[best], dst[best])
    return M, best


@dataclass
class _Prepared:
    """The pictures both methods work on, made once."""
    raster: np.ndarray  # the cells' 8-bit picture
    to_pixels: np.ndarray  # original coordinates -> its pixels
    cells: np.ndarray  # where the cells are (mask over the raster)
    gray: np.ndarray  # the image, shrunk
    k: int  # ...by this factor
    scalef: float
    _tissue: tuple | None = None

    @property
    def tissue(self) -> tuple[np.ndarray, bool]:
        if self._tissue is None:
            self._tissue = image_tissue(self.gray)
        return self._tissue


def prepare(coords, values, spacing, img, scalef, mean=False, report=lambda text: None,
            shrunk: tuple | None = None) -> _Prepared:
    """`shrunk`: shrink_image(img), if already made."""
    report("Drawing the cells as a picture")
    raster, to_pixels, density = rasterize(coords, values, spacing, mean)
    if shrunk is None:
        report("Shrinking the image")
        shrunk = shrink_image(img)
    return _Prepared(raster, to_pixels, cells_mask(density), shrunk[0], shrunk[1], scalef)


def pooling_widths(coords: np.ndarray, spacing: float) -> list[float]:
    """The hexagon widths the spots are pooled at (POOL_HEXAGONS_ACROSS), finest first."""
    long = float(np.ptp(np.asarray(coords)[:, :2], axis=0).max()) if len(coords) else 0.0
    widths = []
    for n in POOL_HEXAGONS_ACROSS:
        w = max(long / n, POOL_MIN_SPACINGS * spacing)
        if not widths or w > widths[-1] * 1.25:  # (sizes clamped to the same minimum: once)
            widths.append(w)
    return widths


def pool_hexagons(coords: np.ndarray, values: np.ndarray, width: float, mean: bool = False):
    """(hexagon centers, each hexagon's pooled value) of the spots pooled into hexagons `width`
    wide: their values summed - or, with `mean`, averaged (missing values left out). Slivers
    holding few spots (under POOL_MIN_SHARE of the median) are left out."""
    cell_bin, counts, centers = hexbin.hex_cells(np.asarray(coords, dtype=np.float64)[:, :2], width)
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    n = len(counts)
    sums = np.bincount(cell_bin, weights=np.where(finite, values, 0.0), minlength=n)
    if mean:
        with np.errstate(invalid="ignore", divide="ignore"):
            sums = sums / np.bincount(cell_bin, weights=finite.astype(float), minlength=n)
    keep = counts >= POOL_MIN_SHARE * np.median(counts)
    return centers[keep], sums[keep]


def placed_overlap(M: np.ndarray, prep: _Prepared) -> float:
    """How well the cells placed by `M` (original coordinates -> the stored image's) cover the
    image's tissue: the Dice overlap of the two masks."""
    return _placed(M, prep)[0]


def _placed(M: np.ndarray, prep: _Prepared) -> tuple[float, float]:
    """(placed_overlap, the share of the placed cells landing on the image's tissue - unlike the
    overlap, high too for cells covering only part of the tissue: a tile of a larger section)."""
    to_stored = np.array([[prep.k / prep.scalef, 0, 0.5 * prep.k / prep.scalef],
                          [0, prep.k / prep.scalef, 0.5 * prep.k / prep.scalef]])
    T = compose(_invert(to_stored), compose(M, _invert(prep.to_pixels)))  # raster px -> shrunk image px
    if not np.isfinite(T).all() or abs(np.linalg.det(T[:, :2])) < 1e-6:  # shrinks the cells to nothing
        return 0.0, 0.0
    A, a = _shrink_mask(prep.cells, OUTLINE_FINE_SIDE)
    B, b = _shrink_mask(prep.tissue[0], OUTLINE_FINE_SIDE)
    W = _warp(A, compose(b, compose(T, _invert(a))), B.shape) > 0.5
    Bm = B > 0.5
    both = float((W & Bm).sum())
    return 2 * both / max(float(W.sum() + Bm.sum()), 1.0), both / max(float(W.sum()), 1.0)


#: a features fit counts if at least this share of the placed cells lands on the image's tissue
MIN_ON_TISSUE = 0.8
#: the cells form a tile (a capture area cut from a larger section) if they fill at least this
#: share of the smallest rectangle around them: their outline is then the tile's, not the tissue's
TILE_FILL = 0.9


def is_tile(mask: np.ndarray) -> bool:
    """Whether the mask is (nearly) a filled rectangle, at any turn."""
    rows, cols = np.nonzero(mask)
    if len(rows) < 100:
        return False
    pts = np.column_stack([cols, rows]).astype(float)
    pts -= pts.mean(axis=0)
    smallest = np.inf
    for angle in np.radians(np.arange(0, 90, 1.0)):
        c, s = np.cos(angle), np.sin(angle)
        x, y = pts @ np.array([c, -s]), pts @ np.array([s, c])
        smallest = min(smallest, (np.ptp(x) + 1) * (np.ptp(y) + 1))
    return len(rows) / smallest >= TILE_FILL




def align_auto(coords, values, spacing, img, scalef, mean=False, report=lambda text: None,
               methods: tuple[str, ...] = ("features", "template", "outline"), scale_known: bool = True) -> Result:
    """The spots (original `coords`, `values`; `spacing` apart) pooled into hexagons of each
    of pooling_widths' sizes, and each pooling fitted by each of `methods`. Every fit is judged
    where it lays the cells: how many land on the image's tissue, how well they cover it
    (placed_overlap) and how alike the two pictures are there (placed_match) - a few wrong
    feature matches can agree by chance, which this catches. The SIFT or template fit whose
    pictures match best wins; failing those, the outline fit covering the tissue best.
    `scale_known`: whether the image's scale factor came with it (template matching then
    searches sizes near it only). Raises ValueError if nothing fits."""
    report("Shrinking the image")
    shrunk = shrink_image(img)
    run = {"features": align, "outline": align_outline,
           "template": functools.partial(align_template, scale_known=scale_known)}
    use = [m for m in methods if m != "features" or backend() is not None]
    fits, errors, tile = [], [], False
    widths = pooling_widths(coords, spacing)
    for i, width in enumerate(widths, 1):
        centers, pooled = pool_hexagons(coords, values, width, mean)
        report(f"Pooling {i} of {len(widths)}: {len(centers):,} hexagons {width:.3g} units wide")
        if len(centers) < 10:
            continue
        prep = prepare(centers, pooled, width, img, scalef, mean, report, shrunk=shrunk)
        tile = tile or is_tile(prep.cells)
        for name in use:
            if name == "outline" and tile:  # the outline would be the tile's: it can't place the cells
                continue
            try:
                r = run[name](centers, pooled, width, img, scalef, mean, report, prep=prep)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            r.overlap, r.on_tissue = _placed(r.matrix, prep)
            r.match = placed_match(r.matrix, prep, width)
            r.pool_width, r.n_hexagons = width, len(centers)
            fits.append(r)
    matched = max((r for r in fits if r.method in ("features", "template")
                   and r.on_tissue >= MIN_ON_TISSUE and r.match >= MIN_MATCH),
                  key=lambda r: r.match, default=None)
    if matched is not None:
        return matched
    outline = max((r for r in fits if r.method == "outline" and r.overlap >= MIN_OVERLAP),
                  key=lambda r: r.overlap, default=None)
    if outline is not None:
        return outline
    if tile:
        raise ValueError(
            f"No alignment found. The cells fill a rectangle - a capture area cut from a larger section - so "
            f"their outline is the tile's, not the tissue's, and can't place them; and neither SIFT features "
            f"nor sliding the cells' picture over the image matched it at any of the {len(widths)} hexagon "
            f"sizes tried. Place landmarks instead.")
    raise ValueError(f"No alignment found at any of the {len(widths)} hexagon sizes tried. "
                     + (errors[-1] if errors else ""))


def align(coords: np.ndarray, values: np.ndarray, spacing: float, img: np.ndarray, scalef: float,
          mean: bool = False, report=lambda text: None, prep: _Prepared | None = None) -> Result:
    """Fits the cells (original `coords`, colored by `values`; see rasterize) to the image
    `img` (pixels / `scalef` = coordinate units) by SIFT features. Raises ValueError if
    nothing fits."""
    if backend() is None:
        raise RuntimeError("Neither OpenCV nor scikit-image is installed (pip install opencv-python-headless).")
    prep = prep or prepare(coords, values, spacing, img, scalef, mean, report)
    raster, to_pixels = prep.raster, prep.to_pixels
    report("Finding SIFT features of the cells")
    pts_a, des_a = _sift(raster)
    if len(pts_a) < MIN_INLIERS:
        raise ValueError(f"Only {len(pts_a)} features found on the cells' picture - try coloring them by "
                         "something with more structure (e.g. total counts, or a marker gene).")
    k = prep.k
    gray = ndimage.gaussian_filter(prep.gray, IMAGE_SIGMA)
    hs, ws = gray.shape
    threshold = max(3.0, INLIER_SHARE * max(hs, ws))
    tried = []
    for mirrored in (False, True):
        for inverted in (False, True):
            picture = gray[:, ::-1] if mirrored else gray
            picture = _to_uint8(-picture if inverted else picture)
            report(f"Matching the cells with the image{' mirrored' if mirrored else ''}"
                   f"{', contrast inverted' if inverted else ''}")
            pts_b, des_b = _sift(picture)
            pairs = _matches(des_a, des_b)
            M, inl = ransac_similarity(pts_a[pairs[:, 0]], pts_b[pairs[:, 1]], threshold) if len(pairs) else (None, [])
            if M is not None:
                used = pairs[inl]
                tried.append((int(np.sum(inl)), len(pairs), mirrored, inverted, M,
                              pts_a[used[:, 0]], pts_b[used[:, 1]]))
    if not tried or max(t[0] for t in tried) < MIN_INLIERS:
        best = max((t[0] for t in tried), default=0)
        raise ValueError(f"No alignment found: at most {best} matching features agreed on one placement "
                         f"(needs {MIN_INLIERS}). Try coloring the cells by something that looks more like the "
                         "image (e.g. total counts for the tissue's outline), or place landmarks.")
    n_in, n_matches, mirrored, inverted, M_pix, src_in, dst_in = max(tried, key=lambda t: t[0])
    rms_px = float(np.sqrt(np.mean(np.sum((src_in @ M_pix[:, :2].T + M_pix[:, 2] - dst_in) ** 2, axis=1))))
    M = _to_stored(M_pix, to_pixels, mirrored, ws, k, scalef)
    return Result(M, mirrored, inverted, n_in, n_matches, rms_px * k / scalef)


def _to_stored(M_pix: np.ndarray, to_pixels: np.ndarray, mirrored: bool, ws: int, k: int, scalef: float):
    """The cells' original coordinates -> the stored image's (coordinate units), given `M_pix`:
    raster pixels -> the (mirrored, if so) shrunk image's pixels. A shrunk pixel j spans the
    full image's pixels [jk, jk + k); the shrunk image is `ws` pixels wide."""
    M = compose(M_pix, to_pixels)
    if mirrored:
        M = compose(np.array([[-1.0, 0, ws - 1], [0, 1.0, 0]]), M)
    to_stored = np.array([[k / scalef, 0, 0.5 * k / scalef], [0, k / scalef, 0.5 * k / scalef]])
    return compose(to_stored, M)


# -- by the tissue's outline ------------------------------------------------------------------
def _otsu(values: np.ndarray) -> float:
    """Otsu's threshold: the cut splitting `values` into two classes as far apart as possible."""
    hist, edges = np.histogram(values, 256)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist).astype(float)
    w1 = w0[-1] - w0
    m = np.cumsum(hist * centers)
    with np.errstate(invalid="ignore", divide="ignore"):
        between = w0 * w1 * (m / w0 - (m[-1] - m) / w1) ** 2
    return float(centers[np.nanargmax(between)])


def _clean(mask: np.ndarray) -> np.ndarray:
    """`mask` without specks (opened), its pieces smaller than a tenth of the largest dropped,
    and holes filled."""
    mask = ndimage.binary_opening(mask, iterations=2)
    labels, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = np.bincount(labels.ravel())[1:]
    return ndimage.binary_fill_holes(np.isin(labels, np.flatnonzero(sizes >= 0.1 * sizes.max()) + 1))


def image_tissue(gray: np.ndarray) -> tuple[np.ndarray, bool]:
    """(the tissue in the grayscale image, as a mask; whether it's darker than the background).
    Otsu's threshold either way round; the side touching the image's border less is the tissue."""
    smooth = ndimage.gaussian_filter(gray, 2)
    t = _otsu(smooth)
    best = None
    for dark in (True, False):
        m = _clean(smooth < t if dark else smooth > t)
        border = np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]]).mean()
        if best is None or border < best[0]:
            best = (border, m, dark)
    return best[1], best[2]


def _shrink_mask(mask: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray]:
    """(`mask` as floats shrunk by a whole factor to about `side` pixels along its long side -
    each pixel its block's share of the mask -, 2x3 matrix taking its pixels to the result's)."""
    k = max(1, int(np.ceil(max(mask.shape) / side)))
    h, w = -(-mask.shape[0] // k) * k, -(-mask.shape[1] // k) * k
    padded = np.zeros((h, w), dtype=np.float32)
    padded[:mask.shape[0], :mask.shape[1]] = mask
    small = padded.reshape(h // k, k, w // k, k).mean(axis=(1, 3))
    return small, np.array([[1 / k, 0, 0.5 / k - 0.5], [0, 1 / k, 0.5 / k - 0.5]])


def _invert(M: np.ndarray) -> np.ndarray:
    A_inv = np.linalg.inv(M[:, :2])
    return np.column_stack([A_inv, -A_inv @ M[:, 2]])


def _warp(src: np.ndarray, T: np.ndarray, shape) -> np.ndarray:
    """`src` moved by the 2x3 (x, y) transform `T` onto an array of `shape` (linear interpolation)."""
    Ti = _invert(T)
    swap = np.array([[0.0, 1.0], [1.0, 0.0]])  # ndimage works in (row, column)
    return ndimage.affine_transform(src, swap @ Ti[:, :2] @ swap, offset=swap @ Ti[:, 2], output_shape=shape,
                                    order=1)


def _similarity(angle: float, scale: float, center_in, center_out) -> np.ndarray:
    """2x3 matrix: p -> center_out + scale * R(angle) (p - center_in)."""
    c, s = np.cos(angle), np.sin(angle)
    A = scale * np.array([[c, -s], [s, c]])
    return np.column_stack([A, np.asarray(center_out, float) - A @ np.asarray(center_in, float)])


def _centroid(mask: np.ndarray) -> np.ndarray:
    rows, cols = np.nonzero(mask > 0.5)
    return np.array([cols.mean(), rows.mean()]) if len(rows) else np.array(mask.shape[::-1]) / 2


def _search(A: np.ndarray, B: np.ndarray) -> tuple[float, np.ndarray]:
    """(best Dice overlap, 2x3 transform of `A`'s pixels onto `B`'s) over every turn and size
    tried, each slid by FFT cross-correlation to where it overlaps `B` most."""
    area_b = float((B > 0.5).sum())
    Bm = (B > 0.5).astype(np.float32)
    s0 = np.sqrt(area_b / max(float((A > 0.5).sum()), 1.0))
    cA = _centroid(A)
    reach = np.hypot(*A.shape)
    best = (-1.0, None)
    for scale in s0 * OUTLINE_SCALES:
        D = int(np.ceil(scale * reach)) + 3
        for angle in np.radians(np.arange(0, 360, OUTLINE_ANGLE_STEP)):
            T = _similarity(angle, scale, cA, ((D - 1) / 2, (D - 1) / 2))
            Aw = (_warp(A, T, (D, D)) > 0.5).astype(np.float32)
            area_a = float(Aw.sum())
            if area_a == 0:
                continue
            corr = signal.fftconvolve(Bm, Aw[::-1, ::-1], mode="full")
            i, j = np.unravel_index(int(np.argmax(corr)), corr.shape)
            dice = 2 * float(corr[i, j]) / (area_a + area_b)
            if dice > best[0]:
                T = T.copy()
                T[:, 2] += (j - (D - 1), i - (D - 1))
                best = (dice, T)
    return best


def _refine(A: np.ndarray, B: np.ndarray, T0: np.ndarray) -> np.ndarray:
    """`T0` (A's pixels -> B's) fine-tuned - a small turn, resize and shift - to lay the blurred
    masks over each other best (normalized correlation)."""
    Ab, Bb = ndimage.gaussian_filter(A, 2.0), ndimage.gaussian_filter(B, 2.0)
    norm_b = float(np.sqrt((Bb ** 2).sum())) or 1.0
    c = T0[:, :2] @ _centroid(A) + T0[:, 2]
    unit = max(B.shape) / 100  # shifts in 1% steps of the mask, so all parameters vary alike

    def placed(params):
        dθ, ds, dx, dy = params
        return compose(_similarity(dθ, np.exp(ds), c, c + unit * np.array([dx, dy])), T0)

    def cost(params):
        W = _warp(Ab, placed(params), B.shape)
        return -float((W * Bb).sum()) / ((float(np.sqrt((W ** 2).sum())) or 1.0) * norm_b)

    found = optimize.minimize(cost, np.zeros(4), method="Powell",
                              options={"xtol": 1e-3, "ftol": 1e-5, "maxfev": 400})
    return placed(found.x)


def align_outline(coords: np.ndarray, values: np.ndarray, spacing: float, img: np.ndarray, scalef: float,
                  mean: bool = False, report=lambda text: None, prep: _Prepared | None = None) -> Result:
    """Fits the cells (original `coords`) to the image `img` (pixels / `scalef` = coordinate
    units) by laying their tissue outlines over each other; `values` only matter through where
    there are cells. Raises ValueError if the outlines don't overlap well anywhere."""
    prep = prep or prepare(coords, values, spacing, img, scalef, mean, report)
    to_pixels, cells, gray, k = prep.to_pixels, prep.cells, prep.gray, prep.k
    report("Finding the tissue in the image")
    tissue, dark = prep.tissue
    hs, ws = gray.shape
    A_c, a_c = _shrink_mask(cells, OUTLINE_COARSE_SIDE)
    A_f, a_f = _shrink_mask(cells, OUTLINE_FINE_SIDE)
    best = None
    for mirrored in (False, True):
        B = tissue[:, ::-1] if mirrored else tissue
        B_c, b_c = _shrink_mask(B, OUTLINE_COARSE_SIDE)
        report(f"Trying every turn and size{' of the mirrored image' if mirrored else ''}")
        dice, T = _search(A_c, B_c)
        if T is not None and (best is None or dice > best[0]):
            best = (dice, T, mirrored, B, b_c)
    if best is None or best[0] < MIN_OVERLAP * 0.8:  # (coarse masks overlap a bit less)
        raise ValueError(f"No alignment found: the cells' outline overlaps the image's tissue by at most "
                         f"{0 if best is None else best[0]:.0%} however it's placed. The image's tissue may not "
                         "stand out from its background, or the cells cover only part of it - try the "
                         "feature matching, or place landmarks.")
    _, T_c, mirrored, B, b_c = best
    report("Fine-tuning the best placement")
    B_f, b_f = _shrink_mask(B, OUTLINE_FINE_SIDE)
    # the coarse placement, in the fine masks' pixels
    T_f = compose(b_f, compose(_invert(b_c), compose(T_c, compose(a_c, _invert(a_f)))))
    T_f = _refine(A_f, B_f, T_f)
    W = _warp(A_f, T_f, B_f.shape) > 0.5
    Bm = B_f > 0.5
    overlap = 2 * float((W & Bm).sum()) / max(float(W.sum() + Bm.sum()), 1.0)
    if overlap < MIN_OVERLAP:
        raise ValueError(f"No good alignment found: the outlines overlap by only {overlap:.0%} at best - "
                         "try the feature matching, or place landmarks.")
    M_pix = compose(_invert(b_f), compose(T_f, a_f))  # raster px -> the (mirrored) shrunk image's px
    return Result(_to_stored(M_pix, to_pixels, mirrored, ws, k, scalef), mirrored, dark, method="outline",
                  overlap=overlap)


# -- by template matching ------------------------------------------------------------------------
def _highpass(picture: np.ndarray, sigma: float, mask: np.ndarray | None = None) -> np.ndarray:
    """`picture` less its blur over `sigma` px (within `mask` only, if given: the blur averages
    only the pixels in it, so its edge doesn't bleed in)."""
    picture = picture.astype(np.float64)
    if mask is None:
        return picture - ndimage.gaussian_filter(picture, sigma)
    m = mask.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        low = ndimage.gaussian_filter(picture * m, sigma) / ndimage.gaussian_filter(m, sigma)
    return np.where(mask, picture - np.nan_to_num(low), 0.0)


def _template_points(picture: np.ndarray, mask: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """((n, 2) raster pixels (x, y) in `mask`, their values in `picture`) - at most
    TEMPLATE_POINTS of them, chosen at random."""
    rows, cols = np.nonzero(mask)
    if len(rows) > TEMPLATE_POINTS:
        pick = np.random.default_rng(seed).choice(len(rows), TEMPLATE_POINTS, replace=False)
        rows, cols = rows[pick], cols[pick]
    return np.column_stack([cols, rows]).astype(np.float64), picture[rows, cols].astype(np.float64)


def _blurred_gray(prep: "_Prepared", width: float) -> np.ndarray:
    """The shrunk image smoothed to about the cells' picture's detail: half a hexagon `width`."""
    return ndimage.gaussian_filter(prep.gray, max(1.0, 0.5 * width * prep.scalef / prep.k))


def match_score(T: np.ndarray, pts: np.ndarray, vals: np.ndarray, gray: np.ndarray) -> float:
    """The correlation of the cells' picture (values `vals` at raster pixels `pts`) with
    `gray` where `T` (raster px -> `gray`'s px) lays them; 0 if a tenth of them fall off it.
    Negative where the image is dark where the cells are bright (an H&E stain)."""
    q = pts @ T[:, :2].T + T[:, 2]
    sampled = ndimage.map_coordinates(gray, [q[:, 1], q[:, 0]], order=1, mode="constant", cval=np.nan)
    ok = np.isfinite(sampled)
    if ok.mean() < 0.9 or ok.sum() < 10:
        return 0.0
    a, b = vals[ok] - vals[ok].mean(), sampled[ok] - sampled[ok].mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum()) / denom if denom > 0 else 0.0


def _template_search(prep: "_Prepared", picture: np.ndarray, gray: np.ndarray, tissue: np.ndarray, sign: float,
                     scales):
    """[(correlation of the given `sign`, as a positive number; 2x3 raster px -> `gray`'s px)] of
    the best placement of each turn and size tried, best first, each slid over a coarse `gray` (masked normalized
    cross-correlation by FFT). Only placements with the cells wholly on the image, and at least
    MIN_ON_TISSUE of them on its `tissue` (a mask over `gray`), count."""
    I, i_m = _shrink_mask(gray, TEMPLATE_COARSE_SIDE)  # (a float picture shrinks the same way)
    tissue_c, _ = _shrink_mask(tissue, TEMPLATE_COARSE_SIDE)
    I = I.astype(np.float64)
    I2 = I * I
    var_all = float(I.var()) or 1.0
    mask = prep.cells.astype(np.float64)
    center = _centroid(mask)
    reach = np.hypot(*mask.shape)
    # Raster pixels -> coarse image pixels at the size the image's scale factor implies.
    prior = (1.0 / prep.to_pixels[0, 0]) * prep.scalef / prep.k * i_m[0, 0]
    found = []
    for mult in scales:
        sc = prior * mult
        D = int(np.ceil(sc * reach)) + 3
        if D < 8:
            continue
        smooth = ndimage.gaussian_filter(picture, max(0.0, 0.5 / sc - 0.5))  # no aliasing when shrunk
        for angle in np.radians(np.arange(0, 360, TEMPLATE_ANGLE_STEP)):
            T = _similarity(angle, sc, center, ((D - 1) / 2, (D - 1) / 2))
            M = _warp(mask, T, (D, D)) > 0.5
            rows, cols = np.nonzero(M)
            if len(rows) < 20:
                continue
            r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
            if r1 - r0 > I.shape[0] or c1 - c0 > I.shape[1]:
                continue  # bigger than the image: no placement has it wholly on it
            M = M[r0:r1, c0:c1].astype(np.float64)
            P = _warp(smooth, T, (D, D))[r0:r1, c0:c1]
            n = M.sum()
            P = (P - (P * M).sum() / n) * M
            norm_p = float(np.sqrt((P * P).sum()))
            if norm_p == 0:
                continue
            flipK, flipM = P[::-1, ::-1], M[::-1, ::-1]
            c1_ = signal.fftconvolve(I, flipK, mode="valid")
            sI = signal.fftconvolve(I, flipM, mode="valid")
            sI2 = signal.fftconvolve(I2, flipM, mode="valid")
            var_i = sI2 - sI * sI / n
            on_tissue = signal.fftconvolve(tissue_c, flipM, mode="valid") / n
            ok = (var_i > TEMPLATE_MIN_VARIANCE * var_all * n) & (on_tissue >= MIN_ON_TISSUE)
            ncc = np.where(ok, sign * c1_ / (norm_p * np.sqrt(np.maximum(var_i, 1e-12))), -np.inf)
            i, j = np.unravel_index(int(np.argmax(ncc)), ncc.shape)
            if ncc[i, j] > 0:
                T = T.copy()
                T[:, 2] += (j - c0, i - r0)
                found.append((float(ncc[i, j]), compose(_invert(i_m), T)))
    return sorted(found, key=lambda f: -f[0])


def _distinct(candidates, pts: np.ndarray, apart: float, n: int):
    """The first `n` of `candidates` [(score, T, ...)] whose placements of `pts` differ from
    every one kept before by more than `apart` (median distance)."""
    kept = []
    for cand in candidates:
        moved = pts @ cand[1][:, :2].T + cand[1][:, 2]
        if all(np.median(np.hypot(*(moved - k[-1]).T)) > apart for k in kept):
            kept.append((*cand, moved))
            if len(kept) == n:
                break
    return [k[:-1] for k in kept]


def _refine_template(T0: np.ndarray, sign: float, pts, vals, gray) -> np.ndarray:
    """`T0` (raster px -> `gray`'s px) fine-tuned - a small turn, resize and shift - for the
    best correlation of the given `sign`."""
    c = T0[:, :2] @ pts.mean(axis=0) + T0[:, 2]
    unit = max(gray.shape) / 200  # shifts in 0.5% steps of the image, so all parameters vary alike

    def placed(params):
        dθ, ds, dx, dy = params
        return compose(_similarity(dθ, np.exp(ds), c, c + unit * np.array([dx, dy])), T0)

    found = optimize.minimize(lambda p: -sign * match_score(placed(p), pts, vals, gray), np.zeros(4),
                              method="Powell", options={"xtol": 1e-3, "ftol": 1e-5, "maxfev": 600})
    return placed(found.x)


def _template_inputs(prep: "_Prepared", width: float):
    """(the cells' picture and the shrunk image, both high-passed at the same physical scale - a
    share of the cells' long side -, the picture's sampled points and values, the sign the
    correlation should have: negative where the tissue is darker than the background)."""
    tissue, dark = prep.tissue
    rows, cols = np.nonzero(prep.cells)
    long_px = max(np.ptp(rows), np.ptp(cols)) + 1 if len(rows) else max(prep.cells.shape)
    sigma_raster = TEMPLATE_HIGHPASS * long_px
    sigma_image = sigma_raster / prep.to_pixels[0, 0] * prep.scalef / prep.k
    picture = _highpass(prep.raster, sigma_raster, prep.cells)
    gray = _highpass(_blurred_gray(prep, width), sigma_image)
    pts, vals = _template_points(picture, prep.cells)
    return picture, gray, pts, vals, (-1.0 if dark else 1.0)


def placed_match(M: np.ndarray, prep: "_Prepared", width: float) -> float:
    """How alike the cells' picture and the image are where `M` (original coordinates -> the
    stored image's) lays the cells: their high-passed correlation, positive when it has the
    expected sign."""
    to_stored = np.array([[prep.k / prep.scalef, 0, 0.5 * prep.k / prep.scalef],
                          [0, prep.k / prep.scalef, 0.5 * prep.k / prep.scalef]])
    T = compose(_invert(to_stored), compose(M, _invert(prep.to_pixels)))  # raster px -> shrunk image px
    if not np.isfinite(T).all() or abs(np.linalg.det(T[:, :2])) < 1e-6:
        return 0.0
    _, gray, pts, vals, sign = _template_inputs(prep, width)
    return sign * match_score(T, pts, vals, gray)


def align_template(coords: np.ndarray, values: np.ndarray, spacing: float, img: np.ndarray, scalef: float,
                   mean: bool = False, report=lambda text: None, prep: "_Prepared | None" = None,
                   scale_known: bool = True) -> Result:
    """Fits the cells (original `coords`, colored by `values`; `spacing`: the hexagons' width
    when pooled) by sliding their picture over the image at every turn, size and mirror image,
    for the placement on the image's tissue where the two correlate best, then fine-tuning it.
    Where the tissue is darker than the background (a brightfield stain such as H&E), the cells
    must be bright where the image is dark (a negative correlation); where it's brighter
    (fluorescence), bright where it's bright. Raises ValueError if nothing correlates."""
    prep = prep or prepare(coords, values, spacing, img, scalef, mean, report)
    tissue = prep.tissue[0]
    picture, gray, pts, vals, sign = _template_inputs(prep, spacing)
    hs, ws = gray.shape
    candidates = []
    mirrors = {}
    for mirrored in (False, True):
        report(f"Sliding the cells' picture over the image{' mirrored' if mirrored else ''}")
        g = np.ascontiguousarray(gray[:, ::-1]) if mirrored else gray
        t = tissue[:, ::-1] if mirrored else tissue
        mirrors[mirrored] = g
        found = _template_search(prep, picture, g, t, sign, TEMPLATE_SCALES_KNOWN if scale_known else TEMPLATE_SCALES)
        candidates += [(score, T, mirrored) for score, T in found]
    if not candidates:
        raise ValueError("No placement found: the cells' picture doesn't fit on the image's tissue at any size "
                         "tried - template matching places a tile inside a larger image.")
    candidates.sort(key=lambda c: -c[0])
    # Distinct placements: apart by more than a tenth of the cells' picture, as laid on the image.
    span = float(np.ptp(pts, axis=0).max()) * abs(np.linalg.det(candidates[0][1][:, :2])) ** 0.5
    best = None
    for i, (_, T, mirrored) in enumerate(_distinct(candidates, pts, 0.1 * span, TEMPLATE_CANDIDATES), 1):
        report(f"Fine-tuning placement {i} of {TEMPLATE_CANDIDATES}")
        g = mirrors[mirrored]
        T = _refine_template(T, sign, pts, vals, g)
        score = sign * match_score(T, pts, vals, g)
        if best is None or score > best[0]:
            best = (score, T, mirrored)
    score, T, mirrored = best
    return Result(_to_stored(T, prep.to_pixels, mirrored, ws, prep.k, scalef), mirrored, sign < 0,
                  method="template", match=score)
