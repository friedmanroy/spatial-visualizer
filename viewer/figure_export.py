"""Saving the Spatial (or Single cell) tab's current view as a publication-style matplotlib figure: the
same cells, colors, regions and background image, cropped to exactly what the canvas
shows, plus a legend for what the colors mean. The differential-expression pop-up's
volcano plot is saved the same way (render_volcano).

The Spatial tab collects what is drawn into a FigureSpec (spatial_page.figure_spec) and
render() turns it into a file. Every figure uses the same layout (FIGURE_SHORT_SIDE,
FONT_SIZE...): no axes, ticks, grid or frame; the map shows the canvas's view - cropped
closer to the cells where the view has empty space around them (zoomed out) - in that
area's aspect ratio; legends, the colorbar and channel names sit outside the map.

Uses matplotlib's object API (matplotlib.figure.Figure) rather than pyplot, since it
runs in a worker thread.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import patheffects
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

#: the map's shorter side (inches); legends etc. are added outside it
FIGURE_SHORT_SIDE = 5.0
FONT_SIZE = 18
#: resolution of PNG / JPEG files, and of the (rasterized) cells inside a PDF
DPI = 300
#: file formats offered (label -> (matplotlib format, extension))
FORMATS = {"PNG": ("png", ".png"), "PDF": ("pdf", ".pdf"), "JPEG": ("jpeg", ".jpg")}
#: channel name colors above a Gene & Pathway figure (as the viewer's channel labels)
CHANNEL_COLORS = {"R": "#ff4444", "G": "#44cc44", "B": "#4488ff"}
#: region outline width, and the contrasting line drawn just under it (points)
REGION_LINE_WIDTH = 2.0
REGION_HALO_WIDTH = 4.5
#: vertices used to draw a circle marker
_CIRCLE_VERTICES = 24
#: empty space around the cells is cropped to this margin (a fraction of the cells'
#: larger extent); a view tighter than that is kept as it is
CROP_MARGIN = 0.03


@dataclass
class Layer:
    """Markers drawn with one glyph: centers, packed colors (colors.pack_rgb) and the
    glyph's shape ("Hexagons" / "Squares" / "Circles") and properties (data units) - or
    "Points": dots `size` screen pixels across on a canvas showing `px_per_unit` pixels per
    data unit (the Single cell tab), drawn as big relative to the view as on screen."""
    x: np.ndarray
    y: np.ndarray
    colors: np.ndarray
    shape: str
    props: dict


@dataclass
class FigureSpec:
    box: tuple[float, float, float, float]  # x0, x1, y0, y1 in view (obsm['spatial'] units)
    layers: list[Layer]
    alpha: float = 1.0  # cell opacity
    expression: bool = False  # Gene & Pathway view: black background, channel names on top
    channels: dict[str, str] = field(default_factory=dict)  # "R"/"G"/"B" -> gene / pathway name
    legend: list[tuple[str, str]] = field(default_factory=list)  # (category, color) of a categorical field
    colorbar: tuple[str, list[str], list[float]] | None = None  # (field, bin colors, bin boundaries)
    regions: list[tuple[str, str, list]] = field(default_factory=list)  # (name, color, [(xs, ys), ...])
    image: tuple[np.ndarray, float, float, float, float] | None = None  # (RGBA uint8, x, y, dw, dh)
    y_down: bool = True  # the y axis points down (spatial coordinates); False: up (embeddings)


def unpack_colors(packed: np.ndarray) -> np.ndarray:
    """Packed 0xRRGGBBAA colors (colors.pack_rgb) -> (n, 3) RGB floats in 0-1."""
    b = np.ascontiguousarray(packed, dtype="<u4").view(np.uint8).reshape(-1, 4)  # bytes: A, B, G, R
    return b[:, [3, 2, 1]].astype(float) / 255.0


def _marker_vertices(layer: Layer) -> np.ndarray:
    """(n, k, 2) polygon vertices, in data coordinates, of the layer's markers as Bokeh
    draws them. Bokeh angles turn counter-clockwise on screen, and the viewer's y axis
    points down, so a screen offset (dx, dy) is (dx, -dy) in data coordinates."""
    p = layer.props
    angle = float(p.get("angle", 0.0) or 0.0)
    if layer.shape == "Squares":
        hw, hh = float(p["width"]) / 2, float(p["height"]) / 2
        local = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
    else:
        n = 6 if layer.shape == "Hexagons" else _CIRCLE_VERTICES
        theta = np.pi / 2 + 2 * np.pi * np.arange(n) / n  # Bokeh's ngon: pointy-top at angle 0
        local = float(p["radius"]) * np.c_[np.cos(theta), np.sin(theta)]
    c, s = np.cos(angle), np.sin(angle)
    rotated = local @ np.array([[c, s], [-s, c]])  # counter-clockwise rotation (screen)
    offsets = np.c_[rotated[:, 0], -rotated[:, 1]]  # screen y up -> data y down
    return np.stack([layer.x, layer.y], axis=1)[:, None, :] + offsets[None, :, :]


def cropped_box(box, layers: list[Layer]) -> tuple[float, float, float, float]:
    """`box` (x0, x1, y0, y1) shrunk to the markers' extent plus CROP_MARGIN, never grown
    past it - so a zoomed-out view loses its empty borders, a zoomed-in one is unchanged."""
    shown = [layer for layer in layers if len(layer.x)]
    if not shown:
        return box
    extents = []
    for layer in shown:
        if layer.shape == "Points":
            extents.append((layer.x.min(), layer.x.max(), layer.y.min(), layer.y.max()))
            continue
        verts = _marker_vertices(layer)
        extents.append((verts[..., 0].min(), verts[..., 0].max(), verts[..., 1].min(), verts[..., 1].max()))
    dx0, dx1 = min(e[0] for e in extents), max(e[1] for e in extents)
    dy0, dy1 = min(e[2] for e in extents), max(e[3] for e in extents)
    margin = CROP_MARGIN * max(dx1 - dx0, dy1 - dy0)
    x0, x1, y0, y1 = box
    return (max(x0, dx0 - margin), min(x1, dx1 + margin), max(y0, dy0 - margin), min(y1, dy1 + margin))


def _draw_regions(ax, regions, halo: str, y_down: bool = True):
    for name, color, polygons in regions:
        if not polygons:
            continue
        for xs, ys in polygons:
            xs, ys = list(xs) + [xs[0]], list(ys) + [ys[0]]
            ax.plot(xs, ys, color=halo, linewidth=REGION_HALO_WIDTH, solid_joinstyle="round", zorder=3)
            ax.plot(xs, ys, color=color, linewidth=REGION_LINE_WIDTH, solid_joinstyle="round", zorder=4)
        # Name just above the region's largest polygon (y pointing down, its smallest y is its top).
        xs, ys = max(polygons, key=lambda p: np.ptp(p[0]) * np.ptp(p[1]))
        top = min(ys) if y_down else max(ys)
        ax.annotate(name, (float(np.mean([min(xs), max(xs)])), float(top)), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", color=color,
                    fontsize=FONT_SIZE, zorder=5, annotation_clip=True,
                    path_effects=[patheffects.withStroke(linewidth=3, foreground=halo)])


@dataclass
class VolcanoSpec:
    """A volcano plot as shown in the DE pop-up: every gene's point, the checked genes'
    (drawn larger, on top), the labeled genes and the axes' current ranges."""
    x: np.ndarray  # log2 fold change
    y: np.ndarray  # -log10 adjusted p-value
    colors: list[str]
    picked: tuple[np.ndarray, np.ndarray, list[str]]  # (x, y, colors) of the checked genes
    labels: list[tuple[float, float, str]]  # (x, y, gene)
    xlabel: str
    ylabel: str
    lfc_threshold: float
    xlim: tuple[float, float] | None = None  # None: fit the points
    ylim: tuple[float, float] | None = None


def render_volcano(spec: VolcanoSpec, path: str, fmt: str):
    """Draws `spec` like the DE pop-up's volcano plot, in the same layout as the spatial
    figures (FIGURE_SHORT_SIDE, FONT_SIZE, no grid or frame - but with axes, which a
    volcano plot needs) and saves it to `path` as `fmt`."""
    with matplotlib.rc_context({"font.size": FONT_SIZE, "axes.grid": False}):
        fig = Figure(figsize=(FIGURE_SHORT_SIDE, FIGURE_SHORT_SIDE), facecolor="white")
        ax = fig.add_axes((0, 0, 1, 1))
        ax.scatter(spec.x, spec.y, c=spec.colors, s=14, alpha=0.75, linewidths=0, zorder=2)
        px, py, pc = spec.picked
        if len(px):
            ax.scatter(px, py, c=pc, s=50, edgecolors="black", linewidths=1, zorder=3)
        for value in (spec.lfc_threshold, -spec.lfc_threshold):
            ax.axvline(value, color="#999999", linestyle="--", linewidth=1, zorder=1)
        if spec.xlim is not None:
            ax.set_xlim(*spec.xlim)
        if spec.ylim is not None:
            ax.set_ylim(*spec.ylim)
        # Labels on the side facing the middle of the plot, as in the pop-up - spread
        # apart vertically (with a line back to the point) where they'd overlap.
        for (x, y, gene), dy in zip(spec.labels, _label_offsets(ax, spec.labels)):
            right = x > 0
            ax.annotate(gene, (x, y), xytext=(-5 if right else 5, dy), textcoords="offset points",
                        ha="right" if right else "left", va="center", fontsize=FONT_SIZE, color="#333333",
                        zorder=4, annotation_clip=True,
                        arrowprops=dict(arrowstyle="-", color="#999999", linewidth=0.8) if dy else None)
        ax.set_xlabel(spec.xlabel, fontsize=FONT_SIZE)
        ax.set_ylabel(spec.ylabel, fontsize=FONT_SIZE)
        ax.tick_params(labelsize=FONT_SIZE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.savefig(path, format=fmt, dpi=DPI, bbox_inches="tight", pad_inches=0.1, facecolor="white")


def _label_offsets(ax, labels: list[tuple[float, float, str]]) -> list[float]:
    """Vertical offsets (points) moving each label just far enough up from its point that
    labels on the same side (right of 0 / left of 0) don't overlap, in plot order."""
    to_points = 72.0 / ax.figure.dpi
    gap = FONT_SIZE * 1.15  # one line of text
    offsets = [0.0] * len(labels)
    for side in (True, False):
        rows = [i for i, (x, _, _) in enumerate(labels) if (x > 0) == side]
        heights = {i: ax.transData.transform((labels[i][0], labels[i][1]))[1] * to_points for i in rows}
        placed = None
        for i in sorted(rows, key=heights.get):
            target = heights[i] if placed is None else max(heights[i], placed + gap)
            offsets[i] = target - heights[i]
            placed = target
    return offsets


def render(spec: FigureSpec, path: str, fmt: str):
    """Draws `spec` and saves it to `path` as `fmt` ("png", "pdf" or "jpeg")."""
    x0, x1, y0, y1 = cropped_box(spec.box, spec.layers)
    w, h = x1 - x0, y1 - y0
    size = ((FIGURE_SHORT_SIDE * w / h, FIGURE_SHORT_SIDE) if w >= h
            else (FIGURE_SHORT_SIDE, FIGURE_SHORT_SIDE * h / w))
    background = "black" if spec.expression else "white"
    text_color = "white" if spec.expression else "black"
    with matplotlib.rc_context({"font.size": FONT_SIZE, "axes.grid": False}):
        fig = Figure(figsize=size, facecolor=background)
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_facecolor(background)
        if spec.image is not None:
            rgba, ix, iy, dw, dh = spec.image
            # The viewer draws image row 0 at y (the top, as y points down).
            ax.imshow(rgba, extent=(ix, ix + dw, iy, iy + dh), origin="lower", interpolation="nearest", zorder=0)
        for layer in spec.layers:
            if not len(layer.x):
                continue
            rgba = np.c_[unpack_colors(layer.colors), np.full(len(layer.x), spec.alpha)]
            if layer.shape == "Points":
                # As big next to the view as on screen: the map's short side is FIGURE_SHORT_SIDE inches.
                pt_per_unit = FIGURE_SHORT_SIDE * 72 / min(w, h)
                diameter = float(layer.props["size"]) * pt_per_unit / float(layer.props["px_per_unit"])
                ax.scatter(layer.x, layer.y, s=diameter ** 2, c=rgba, marker="o", linewidths=0, zorder=1,
                           rasterized=True)
                continue
            # Cells are rasterized in a PDF (vector text and lines stay sharp, the file stays small).
            ax.add_collection(PolyCollection(_marker_vertices(layer), facecolors=rgba, edgecolors="none",
                                             linewidths=0, antialiaseds=False, zorder=1, rasterized=True))
        _draw_regions(ax, spec.regions, halo="white" if spec.expression else "black", y_down=spec.y_down)

        ax.set_xlim(x0, x1)
        ax.set_ylim(*((y1, y0) if spec.y_down else (y0, y1)))  # as in the viewer
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

        if spec.expression:
            for label, (x, ha) in {"R": (0.0, "left"), "G": (0.5, "center"), "B": (1.0, "right")}.items():
                if spec.channels.get(label):
                    ax.text(x, 1.01, spec.channels[label], transform=ax.transAxes, ha=ha, va="bottom",
                            color=CHANNEL_COLORS[label], fontsize=FONT_SIZE)
        elif spec.legend:
            handles = [Patch(facecolor=color, edgecolor="none", label=label) for label, color in spec.legend]
            ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False,
                      fontsize=FONT_SIZE, labelcolor=text_color, borderaxespad=0,
                      ncol=int(np.ceil(len(handles) / 18)))
        elif spec.colorbar is not None:
            name, colors, bounds = spec.colorbar
            cax = fig.add_axes((1.04, 0.1, 0.04, 0.8))
            mappable = ScalarMappable(norm=BoundaryNorm(bounds, len(colors)), cmap=ListedColormap(colors))
            bar = fig.colorbar(mappable, cax=cax, spacing="uniform", ticks=bounds)
            bar.set_ticklabels([f"{b:.3g}" for b in bounds])
            bar.ax.tick_params(labelsize=FONT_SIZE, colors=text_color)
            bar.outline.set_visible(False)
            bar.set_label(name, fontsize=FONT_SIZE, color=text_color)
        fig.savefig(path, format=fmt, dpi=DPI, bbox_inches="tight", pad_inches=0.1, facecolor=background)
