"""Shapes drawn on the canvas with the Shapes tool (rectangles, ellipses, arrows, stars), as
annotations like the Text tool's labels.

A shape is a dict: kind, cx, cy (its middle), w, h (its box's size), angle (radians; positive
turns it clockwise on screen, as the y axis points down), color, width (line, px) and fill. Its
outline is a unit outline (in a box from -0.5 to 0.5) stretched to w x h, turned and moved to
(cx, cy) - here for drawing it and saving figures, and in the browser (_JS_COMMON) while it's
moved, stretched or turned with its transform box, with the same formulas.
"""
from __future__ import annotations

import math

import numpy as np

RECTANGLE, ELLIPSE, ARROW, STAR = "Rectangle", "Ellipse", "Arrow", "Star"
KINDS = [RECTANGLE, ELLIPSE, ARROW, STAR]
ELLIPSE_POINTS = 64
STAR_INNER = 0.382  #: a star's inner corners' distance from its middle, as a share of the outer ones'


def unit_outline(kind: str) -> list[tuple[float, float]]:
    """The shape's outline in a box from -0.5 to 0.5 (y down)."""
    if kind == RECTANGLE:
        return [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
    if kind == ARROW:  # pointing right
        return [(-0.5, -0.15), (0.15, -0.15), (0.15, -0.5), (0.5, 0.0), (0.15, 0.5), (0.15, 0.15), (-0.5, 0.15)]
    if kind == ELLIPSE:
        return [(0.5 * math.cos(2 * math.pi * k / ELLIPSE_POINTS), 0.5 * math.sin(2 * math.pi * k / ELLIPSE_POINTS))
                for k in range(ELLIPSE_POINTS)]
    # a five-pointed star, a point at the top
    return [((0.5 * STAR_INNER if k % 2 else 0.5) * math.cos(-math.pi / 2 + math.pi * k / 5),
             (0.5 * STAR_INNER if k % 2 else 0.5) * math.sin(-math.pi / 2 + math.pi * k / 5)) for k in range(10)]


def outline(shape: dict) -> tuple[list[float], list[float]]:
    """(xs, ys) of the shape's outline, in data coordinates."""
    c, s = math.cos(shape["angle"]), math.sin(shape["angle"])
    xs, ys = [], []
    for u, v in unit_outline(shape["kind"]):
        a, b = u * shape["w"], v * shape["h"]
        xs.append(shape["cx"] + a * c - b * s)
        ys.append(shape["cy"] + a * s + b * c)
    return xs, ys


def contains(shape: dict, x: float, y: float) -> bool:
    """Whether (x, y) is inside the shape's box (turned with it): where a click picks it."""
    dx, dy = x - shape["cx"], y - shape["cy"]
    c, s = math.cos(shape["angle"]), math.sin(shape["angle"])
    u, v = dx * c + dy * s, -dx * s + dy * c
    return abs(u) <= shape["w"] / 2 and abs(v) <= shape["h"] / 2


def moved(shape: dict, dx: float, dy: float) -> dict:
    return {**shape, "cx": shape["cx"] + dx, "cy": shape["cy"] + dy}


def columns(shapes: list[dict]) -> dict:
    """A Bokeh patches source's columns for these shapes (one row each, in order)."""
    outlines = [outline(s) for s in shapes]
    return {"xs": [o[0] for o in outlines], "ys": [o[1] for o in outlines],
            "line_color": [s["color"] for s in shapes], "line_width": [float(s["width"]) for s in shapes],
            "fill_color": [s["color"] for s in shapes], "fill_alpha": [0.35 if s["fill"] else 0.0 for s in shapes]}


def clean(shape) -> dict | None:
    """A saved shape, checked (None if it isn't one)."""
    try:
        out = {"kind": str(shape["kind"]), "cx": float(shape["cx"]), "cy": float(shape["cy"]),
               "w": float(shape["w"]), "h": float(shape["h"]), "angle": float(shape.get("angle", 0.0)),
               "color": str(shape.get("color", "#222222")), "width": float(shape.get("width", 2)),
               "fill": bool(shape.get("fill", False))}
    except (KeyError, TypeError, ValueError):
        return None
    ok = out["kind"] in KINDS and all(np.isfinite([out["cx"], out["cy"], out["w"], out["h"], out["angle"]]))
    return out if ok else None


#: Shared by the browser callbacks below. `fig`, `src` (the shapes' patches), `state`, `handles`
#: and `box` are their args. state.data: shapes (JSON of the sample's shapes), sel (the selected
#: one's index, or -1), on (the Shapes tool is active), kind (what a drag draws), color.
_JS_COMMON = f"""
const INNER = {STAR_INNER}, NE = {ELLIPSE_POINTS};
function unit(kind) {{
    if (kind === '{RECTANGLE}') return [[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]];
    if (kind === '{ARROW}') return [[-.5, -.15], [.15, -.15], [.15, -.5], [.5, 0], [.15, .5], [.15, .15], [-.5, .15]];
    const pts = [];
    if (kind === '{ELLIPSE}') {{
        for (let k = 0; k < NE; k++) pts.push([.5 * Math.cos(2 * Math.PI * k / NE), .5 * Math.sin(2 * Math.PI * k / NE)]);
    }} else {{
        for (let k = 0; k < 10; k++) {{
            const r = k % 2 ? .5 * INNER : .5, t = -Math.PI / 2 + Math.PI * k / 5;
            pts.push([r * Math.cos(t), r * Math.sin(t)]);
        }}
    }}
    return pts;
}}
function at(s, u, v) {{
    const c = Math.cos(s.angle), n = Math.sin(s.angle), a = u * s.w, b = v * s.h;
    return [s.cx + a * c - b * n, s.cy + a * n + b * c];
}}
function local(s, x, y) {{
    const dx = x - s.cx, dy = y - s.cy, c = Math.cos(s.angle), n = Math.sin(s.angle);
    return [dx * c + dy * n, -dx * n + dy * c];
}}
function poly(s) {{
    const xs = [], ys = [];
    for (const [u, v] of unit(s.kind)) {{ const p = at(s, u, v); xs.push(p[0]); ys.push(p[1]); }}
    return [xs, ys];
}}
const HANDLES = [[-.5, -.5], [0, -.5], [.5, -.5], [.5, 0], [.5, .5], [0, .5], [-.5, .5], [-.5, 0]];
const view = () => fig.document && fig.document.views_manager && fig.document.views_manager.find_one(fig);
function perPx(pv) {{  // data units per screen px
    return (Math.abs(fig.x_range.end - fig.x_range.start) / pv.frame.bbox.width
            + Math.abs(fig.y_range.end - fig.y_range.start) / pv.frame.bbox.height) / 2;
}}
function rotHandle(s, pv) {{  // above the middle of the top edge, 24 px out
    const top = at(s, 0, -.5), d = 24 * perPx(pv);
    return [top[0] + Math.sin(s.angle) * d, top[1] - Math.cos(s.angle) * d];
}}
function drawBox(s, pv) {{  // the transform box: outline, 8 stretch handles, the turn handle
    if (!s || !pv) {{ handles.data = {{x: [], y: [], marker: []}}; box.data = {{xs: [], ys: []}}; return; }}
    const corners = [[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5], [-.5, -.5]].map(([u, v]) => at(s, u, v));
    const top = at(s, 0, -.5), rot = rotHandle(s, pv);
    const hs = HANDLES.map(([u, v]) => at(s, u, v));
    handles.data = {{x: [...hs.map(p => p[0]), rot[0]], y: [...hs.map(p => p[1]), rot[1]],
                    marker: [...hs.map(() => 'square'), 'circle']}};
    box.data = {{xs: [corners.map(p => p[0]), [top[0], rot[0]]], ys: [corners.map(p => p[1]), [top[1], rot[1]]]}};
}}
function current() {{
    const st = state.data;
    const shapes = JSON.parse((st.shapes && st.shapes[0]) || '[]');
    const sel = st.sel && st.sel.length ? st.sel[0] : -1;
    return {{on: !!(st.on && st.on[0]), shapes, sel, s: sel >= 0 && sel < shapes.length ? shapes[sel] : null}};
}}
function setRow(i, s) {{  // the shape's outline, redrawn as it's moved
    const [xs, ys] = poly(s), d = src.data;
    const nxs = Array.from(d.xs), nys = Array.from(d.ys);
    if (i >= nxs.length) return;
    nxs[i] = xs; nys[i] = ys;
    src.data = {{...d, xs: nxs, ys: nys}};
}}
"""

#: Python changed the shapes or the selection, or the view moved: the transform box is redrawn.
#: Also listens (once) for Backspace / Delete, which delete the selected shape.
REDRAW_JS = _JS_COMMON + """
const cur = current();
drawBox(cur.on ? cur.s : null, view());
window._svShapeDone = done;
if (!window._svShapeKeys) {
    window._svShapeKeys = true;
    window.addEventListener('keydown', (e) => {
        const S = window._svShapeNow;
        if (!S || !S.on || S.sel < 0 || !['Backspace', 'Delete'].includes(e.key)) return;
        const path = e.composedPath ? e.composedPath() : [e.target];
        if (path.some((n) => n && n.tagName && (/^(INPUT|TEXTAREA|SELECT)$/.test(n.tagName) || n.isContentEditable))) return;
        e.preventDefault();
        window._svShapeDone.data = {action: ['delete'], json: [JSON.stringify({i: S.sel})]};
    });
}
window._svShapeNow = {on: cur.on, sel: cur.s ? cur.sel : -1};
"""

#: A drag with the Shapes tool: on the selected shape's handles it stretches or turns it, inside
#: it moves it, elsewhere it draws a new shape in the dragged box. Shown as it goes; sent to
#: Python (`done`) when the mouse is let go.
PAN_START_JS = _JS_COMMON + """
const cur = current();
if (!cur.on) return;
const pv = view();
if (!pv) return;
fig.x_range.have_updated_interactively = true;  // (the view stays put)
fig.y_range.have_updated_interactively = true;
const S = window._svShape = {mode: 'new', x0: cb_obj.x, y0: cb_obj.y, sx0: cb_obj.sx, sy0: cb_obj.sy,
                             sel: cur.sel, kind: state.data.kind[0], s: null};
const near = (p) => Math.hypot(pv.frame.x_scale.compute(p[0]) - cb_obj.sx, pv.frame.y_scale.compute(p[1]) - cb_obj.sy) < 10;
const s = cur.s;
if (s) {
    S.s0 = {...s};
    if (near(rotHandle(s, pv))) {
        S.mode = 'rotate';
        S.a0 = Math.atan2(cb_obj.y - s.cy, cb_obj.x - s.cx);
    } else {
        for (const [u, v] of HANDLES) if (near(at(s, u, v))) { S.mode = 'scale'; S.hu = u; S.hv = v; break; }
        if (S.mode === 'new') {
            const q = local(s, cb_obj.x, cb_obj.y);
            if (Math.abs(q[0]) <= s.w / 2 && Math.abs(q[1]) <= s.h / 2) S.mode = 'move';
        }
    }
}
"""

_JS_STEP = """
// The drag at (x, y): the shape as it is now, shown (and kept in S.s).
function step(S, x, y, shift, pv) {
let s;
if (S.mode === 'new') {
    let w = Math.abs(x - S.x0), h = Math.abs(y - S.y0);
    if (shift) w = h = Math.max(w, h);  // Shift: as wide as high
    s = {kind: S.kind, cx: S.x0 + Math.sign(x - S.x0) * w / 2, cy: S.y0 + Math.sign(y - S.y0) * h / 2,
         w, h, angle: 0};
    const [xs, ys] = poly(s);
    handles.data = {x: [], y: [], marker: []};
    box.data = {xs: [[...xs, xs[0]]], ys: [[...ys, ys[0]]]};
} else {
    const s0 = S.s0;
    s = {...s0};
    if (S.mode === 'move') {
        s.cx = s0.cx + x - S.x0; s.cy = s0.cy + y - S.y0;
    } else if (S.mode === 'rotate') {
        let a = s0.angle + Math.atan2(y - s0.cy, x - s0.cx) - S.a0;
        if (shift) a = Math.round(a / (Math.PI / 12)) * Math.PI / 12;  // Shift: 15 degree steps
        s.angle = a;
    } else {  // stretch: the handle opposite the one dragged stays put
        const q = local(s0, x, y), min = 4 * perPx(pv);
        let cu = 0, cv = 0;
        if (S.hu) {
            const anchor = -S.hu * s0.w;
            s.w = Math.max(min, (q[0] - anchor) * Math.sign(S.hu));
            cu = anchor + Math.sign(S.hu) * s.w / 2;
        }
        if (S.hv) {
            const anchor = -S.hv * s0.h;
            s.h = Math.max(min, (q[1] - anchor) * Math.sign(S.hv));
            cv = anchor + Math.sign(S.hv) * s.h / 2;
        }
        if (shift && S.hu && S.hv) {  // Shift on a corner: the same shape, only bigger or smaller
            const k = Math.max(s.w / s0.w, s.h / s0.h);
            s.w = s0.w * k; s.h = s0.h * k;
            cu = -S.hu * s0.w + Math.sign(S.hu) * s.w / 2;
            cv = -S.hv * s0.h + Math.sign(S.hv) * s.h / 2;
        }
        const c = Math.cos(s0.angle), n = Math.sin(s0.angle);
        s.cx = s0.cx + cu * c - cv * n; s.cy = s0.cy + cu * n + cv * c;
    }
    setRow(S.sel, s);
    drawBox(s, pv);
}
S.s = s;
}
"""

PAN_JS = _JS_COMMON + _JS_STEP + """
const S = window._svShape;
const pv = view();
if (S && S.mode && pv) step(S, cb_obj.x, cb_obj.y, !!(cb_obj.modifiers && cb_obj.modifiers.shift), pv);
"""


PAN_END_JS = _JS_COMMON + _JS_STEP + """
const S = window._svShape;
window._svShape = null;
const pv = view();
if (!S || !S.mode || !pv) return;
step(S, cb_obj.x, cb_obj.y, !!(cb_obj.modifiers && cb_obj.modifiers.shift), pv);  // (where it was let go)
if (S.mode === 'new') {
    box.data = {xs: [], ys: []};
    if (Math.hypot(cb_obj.sx - S.sx0, cb_obj.sy - S.sy0) < 5) return;  // (a click: picks, as a tap)
}
const {kind, cx, cy, w, h, angle} = S.s;
done.data = {action: [S.mode === 'new' ? 'new' : 'set'], json: [JSON.stringify({i: S.sel, kind, cx, cy, w, h, angle})]};
"""
