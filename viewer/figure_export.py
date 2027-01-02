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
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PolyCollection
from matplotlib.colors import ListedColormap, Normalize, to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.transforms import blended_transform_factory, offset_copy

#: the map's shorter side (inches); legends etc. are added outside it
FIGURE_SHORT_SIDE = 5.0
FONT_SIZE = 18
#: resolution of PNG / JPEG files, and of the (rasterized) cells inside a PDF
DPI = 300
#: file formats offered (label -> (matplotlib format, extension))
FORMATS = {"PNG": ("png", ".png"), "PDF": ("pdf", ".pdf"), "JPEG": ("jpeg", ".jpg")}
#: channel name colors above a Gene & pathway & LR figure (as the viewer's channel labels)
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
    expression: bool = False  # Gene & pathway & LR view: black background, channel names on top
    channels: dict[str, str] = field(default_factory=dict)  # "R"/"G"/"B" -> gene / pathway name
    legend: list[tuple[str, str]] = field(default_factory=list)  # (category, color) of a categorical field
    colorbar: tuple[str, list[str], tuple[float, float]] | None = None  # (field, palette colors, (low, high))
    regions: list[tuple[str, str, list]] = field(default_factory=list)  # (name, color, [(xs, ys), ...])
    image: tuple[np.ndarray, float, float, float, float] | None = None  # (RGBA uint8, x, y, dw, dh)
    y_down: bool = True  # the y axis points down (spatial coordinates); False: up (embeddings)
    #: the Gene & pathway & LR view on black, as the Spatial tab shows it; False: always on white
    dark_expression: bool = True
    #: µm per unit of the coordinates, for a scale bar under the map; None: no scale bar
    um_per_unit: float | None = None
    #: text labels placed on the canvas (the Text tool): (x, y, text, font size in px, color)
    texts: list[tuple[float, float, str, float, str]] = field(default_factory=list)
    #: shapes (the Shapes tool): (outline xs, outline ys, color, line width in px, filled)
    shapes: list[tuple[list, list, str, float, bool]] = field(default_factory=list)
    #: measurements (the Ruler): (x0, y0, x1, y1, label)
    rulers: list[tuple[float, float, float, float, str]] = field(default_factory=list)
    #: the box is the export area (the Export area tool): saved exactly, not shrunk to the cells
    exact: bool = False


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


#: the scale bar is about this fraction of the map's width, rounded down to 1, 2 or 5 x 10^k µm
SCALE_BAR_FRACTION = 0.2


def scale_bar_length(view_um: float) -> float:
    """A round length (µm) of about SCALE_BAR_FRACTION of `view_um`: 1, 2 or 5 x 10^k."""
    target = SCALE_BAR_FRACTION * view_um
    if not target > 0:
        return 0.0
    power = 10.0 ** np.floor(np.log10(target))
    return max(m * power for m in (1, 2, 5) if m * power <= target)


def scale_bar_label(length_um: float) -> str:
    return f"{length_um / 1000:g} mm" if length_um >= 1000 else f"{length_um:g} µm"


def _draw_scale_bar(ax, x0: float, width_units: float, um_per_unit: float, color: str):
    """A scale bar under the map's bottom-left corner - outside the map, so it covers
    nothing - its length in data units (x) and its offset below the map in points (y)."""
    length = scale_bar_length(width_units * um_per_unit)
    if not length:
        return
    below = blended_transform_factory(ax.transData, ax.transAxes)  # x: data, y: the map's bottom = 0
    bar = offset_copy(below, fig=ax.figure, y=-9, units="points")
    text = offset_copy(below, fig=ax.figure, y=-15, units="points")
    ax.plot([x0, x0 + length / um_per_unit], [0, 0], transform=bar, color=color, linewidth=3,
            solid_capstyle="butt", clip_on=False, zorder=6)
    ax.text(x0, 0, scale_bar_label(length), transform=text, ha="left", va="top", color=color,
            fontsize=FONT_SIZE * 0.8, clip_on=False)


def render(spec: FigureSpec, path: str, fmt: str):
    """Draws `spec` and saves it to `path` as `fmt` ("png", "pdf" or "jpeg")."""
    fig, background, _ = _draw(spec, crop=not spec.exact)
    fig.savefig(path, format=fmt, dpi=DPI, bbox_inches="tight", pad_inches=0.1, facecolor=background)


def _draw(spec: FigureSpec, crop: bool = True):
    """(matplotlib Figure of `spec`, its background color, the scatter of its first "Points"
    layer or None). `crop`: shrink the view to the markers (cropped_box)."""
    x0, x1, y0, y1 = cropped_box(spec.box, spec.layers) if crop else spec.box
    w, h = x1 - x0, y1 - y0
    size = ((FIGURE_SHORT_SIDE * w / h, FIGURE_SHORT_SIDE) if w >= h
            else (FIGURE_SHORT_SIDE, FIGURE_SHORT_SIDE * h / w))
    dark = spec.expression and spec.dark_expression
    background = "black" if dark else "white"
    text_color = "white" if dark else "black"
    points = None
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
                drawn = ax.scatter(layer.x, layer.y, s=diameter ** 2, c=rgba, marker="o", linewidths=0, zorder=1,
                                   rasterized=True)
                if points is None:
                    points = drawn
                continue
            # Cells are rasterized in a PDF (vector text and lines stay sharp, the file stays small).
            ax.add_collection(PolyCollection(_marker_vertices(layer), facecolors=rgba, edgecolors="none",
                                             linewidths=0, antialiaseds=False, zorder=1, rasterized=True))
        _draw_regions(ax, spec.regions, halo="white" if dark else "black", y_down=spec.y_down)
        halo = "white" if dark else "black"
        for rx0, ry0, rx1, ry1, label in spec.rulers:
            ax.plot([rx0, rx1], [ry0, ry1], color=text_color, linewidth=1.6, zorder=6)
            ax.annotate(label, ((rx0 + rx1) / 2, (ry0 + ry1) / 2), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", color=text_color, fontsize=FONT_SIZE, zorder=6)
        for xs, ys, color, width, filled in spec.shapes:
            # The fill see-through, as on the canvas (shapes.columns' fill_alpha).
            ax.add_patch(MplPolygon(np.column_stack([xs, ys]), closed=True, edgecolor=color,
                                    facecolor=(*to_rgba(color)[:3], 0.35) if filled else "none",
                                    linewidth=float(width) * 0.75, zorder=6.5))
        for tx, ty, text, size, color in spec.texts:
            # Sized as on screen relative to the map: the canvas's pixels scale to the figure's points.
            ax.text(tx, ty, text, color=color, fontsize=max(4.0, float(size) * 0.75), ha="left", va="center",
                    zorder=7, path_effects=[patheffects.withStroke(linewidth=2.5, foreground=halo)]
                    if color.lower() in ("#000000", "#ffffff", "black", "white") else None)

        ax.set_xlim(x0, x1)
        ax.set_ylim(*((y1, y0) if spec.y_down else (y0, y1)))  # as in the viewer
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        if spec.um_per_unit:
            _draw_scale_bar(ax, x0, w, spec.um_per_unit, text_color)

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
            name, colors, (low, high) = spec.colorbar
            cax = fig.add_axes((1.04, 0.1, 0.04, 0.8))
            mappable = ScalarMappable(norm=Normalize(low, high), cmap=ListedColormap(colors))
            bar = fig.colorbar(mappable, cax=cax)
            bar.ax.tick_params(labelsize=FONT_SIZE, colors=text_color)
            bar.outline.set_visible(False)
            bar.set_label(name, fontsize=FONT_SIZE, color=text_color)
    return fig, background, points


# -- turntable videos (the Single cell tab's 3-D view) ------------------------------------

#: video file formats offered (label -> extension)
VIDEO_FORMATS = {"MP4": ".mp4", "GIF": ".gif"}
#: frames per second of each video format (GIFs: fewer, as each frame is stored whole)
VIDEO_FPS = {"MP4": 30, "GIF": 15}
#: video resolution (the map's short side is FIGURE_SHORT_SIDE inches)
VIDEO_DPI = 120
#: turntable directions: (label, screen axis turned around, sign). Turning around the
#: vertical axis, the front of the cells moves right (+1) or left (-1); around the
#: horizontal axis, it moves down (+1) or up (-1).
TURN_DIRECTIONS = {
    "Left to right (vertical axis)": ("vertical", 1),
    "Right to left (vertical axis)": ("vertical", -1),
    "Top to bottom (horizontal axis)": ("horizontal", 1),
    "Bottom to top (horizontal axis)": ("horizontal", -1),
}


def view_matrix(yaw: float, pitch: float) -> np.ndarray:
    """(3, 3) rotation of the 3-D view: rows are the screen's x (right), y (up) and z
    (toward the viewer) - the first two as embeddings.rotation / the browser's _PROJECT_JS."""
    ca, sa, cb, sb = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    return np.array([[ca, 0.0, sa],
                     [sb * sa, cb, -sb * ca],
                     [-sa * cb, sb, ca * cb]])


def _screen_turn(axis: str, theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    if axis == "vertical":  # x toward z: the front (+z) moves right for theta > 0
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])  # the front moves down for theta > 0


def _fit_canvas(fig, pad: float = 0.1):
    """Grows the figure so its canvas holds everything drawn outside it (legend, colorbar,
    channel names - savefig's bbox_inches="tight" without changing size frame to frame)."""
    fig.canvas.draw()
    bbox = fig.get_tightbbox(fig.canvas.get_renderer()).padded(pad)
    old_w, old_h = fig.get_size_inches()
    positions = [ax.get_position() for ax in fig.axes]
    fig.set_size_inches(bbox.width, bbox.height)
    for ax, pos in zip(fig.axes, positions):
        ax.set_position(((pos.x0 * old_w - bbox.x0) / bbox.width, (pos.y0 * old_h - bbox.y0) / bbox.height,
                         pos.width * old_w / bbox.width, pos.height * old_h / bbox.height))


def turntable_frames(spec: FigureSpec, points3: np.ndarray, yaw: float, pitch: float, direction: str,
                     n_frames: int, dpi: int = VIDEO_DPI):
    """Yields `n_frames` RGB frames (h, w, 3 uint8, even sides) of one full turn of the 3-D
    points `points3` (n, 3; spec's single "Points" layer colors them, in the same order),
    starting from the view at (yaw, pitch) and turning around the screen axis `direction`
    (TURN_DIRECTIONS) - nearer cells drawn over farther ones. spec.box stays the frame."""
    axis, sign = TURN_DIRECTIONS[direction]
    start = view_matrix(yaw, pitch)
    layer = spec.layers[0]
    rgba = np.c_[unpack_colors(layer.colors), np.full(len(layer.x), spec.alpha)]
    fig, _, points = _draw(spec, crop=False)
    if points is None:
        raise ValueError("The figure has no points to turn.")
    FigureCanvasAgg(fig)  # (draws into a pixel buffer each frame is read from)
    fig.set_dpi(dpi)
    _fit_canvas(fig)
    for k in range(n_frames):
        turned = points3 @ (_screen_turn(axis, sign * 2 * np.pi * k / n_frames) @ start).T
        order = np.argsort(turned[:, 2], kind="stable")  # far to near
        points.set_offsets(turned[order, :2])
        points.set_facecolors(rgba[order])
        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        h, w = frame.shape[0] // 2 * 2, frame.shape[1] // 2 * 2  # (MP4 encoders want even sides)
        yield np.ascontiguousarray(frame[:h, :w])


def save_turntable(frames, path: str, fmt: str, fps: int, report=None, n_frames: int | None = None):
    """Writes the RGB `frames` to `path`: "MP4" with OpenCV (H.264 where this OpenCV build
    has it, else MPEG-4), "GIF" with Pillow, looping. `report(text)` hears the progress."""
    def progress(k):
        if report is not None and n_frames and (k % 10 == 0 or k == n_frames):
            report(f"Drawing frame {k} of {n_frames}")

    if fmt == "GIF":
        from PIL import Image
        images = []
        for k, frame in enumerate(frames, 1):
            images.append(Image.fromarray(frame).quantize(colors=256, method=Image.Quantize.MEDIANCUT))
            progress(k)
        if not images:
            raise ValueError("No frames to save.")
        images[0].save(path, save_all=True, append_images=images[1:], duration=round(1000 / fps), loop=0,
                       optimize=False, disposal=1)
        return
    try:
        import cv2
    except ImportError:
        raise RuntimeError("Saving MP4 needs OpenCV (opencv-python-headless), which isn't installed here - "
                           "start the app with its launcher to install it, or save a GIF.") from None
    writer = None
    try:
        for k, frame in enumerate(frames, 1):
            if writer is None:
                h, w = frame.shape[:2]
                for codec in ("avc1", "mp4v"):
                    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), fps, (w, h))
                    if writer.isOpened():
                        break
                    writer.release()
                else:
                    raise RuntimeError("OpenCV couldn't open an MP4 encoder.")
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            progress(k)
    finally:
        if writer is not None:
            writer.release()
