"""Hover tooltips for the cell plots: what the cell (or hex bin) under the mouse is -
its category in the current field (and, for suggested cell types, the confidence in
it), or its values for the genes / pathways being shown plus its most expressed genes.

Only numbers go into the plot's data source (category codes, confidences, channel
values), which Bokeh sends to the browser as compact binary arrays; one small JS
formatter turns them into text using labels sent once per field change.
"""
from __future__ import annotations

import json

import numpy as np
from bokeh.models import CustomJSHover, HoverTool

#: how many of each cell's (or bin's) most expressed genes the Gene & pathway & LR tooltip lists
N_TOP_GENES = 5
#: columns holding those genes, as codes into the tooltip meta's `top` names (-1: none)
TOP_COLUMNS = tuple(f"hv_t{j}" for j in range(N_TOP_GENES))
#: hover columns in the plot's ColumnDataSource, all one value per drawn cell / bin
COLUMNS = ("hv_code", "hv_conf", "hv_share", "hv_mean", "hv_n", "hv_r", "hv_g", "hv_b", *TOP_COLUMNS)

_JS = """
const TOP_COLUMNS = __TOP_COLUMNS__;
const i = special_vars.index;
const d = source.data;
const m = meta;
const lines = [];
const pct = (v) => Math.round(v * 100) + '%';
if (m.binned) lines.push(d.hv_n[i] + ' cells in this bin');
if (m.kind === 'field') {
    const c = d.hv_code[i];
    let text = m.field + ': ' + (c >= 0 ? m.labels[c] : (m.binned ? 'none selected' : 'missing'));
    if (m.continuous) text = m.field + ': ' + (c >= 0 ? Number(d.hv_mean[i].toPrecision(4)) + (m.binned ? ' (mean of its cells)' : '')
                                                    : (m.binned ? 'none in range' : 'missing'));
    else if (m.binned && c >= 0) text += '  (' + pct(d.hv_share[i]) + ' of its cells)';
    lines.push(text);
    const conf = d.hv_conf[i];
    if (m.has_conf && !isNaN(conf)) lines.push('Confidence in this cell type: ' + pct(conf) + (m.binned ? ' (mean)' : ''));
} else if (m.kind === 'channels') {
    const cols = {R: d.hv_r, G: d.hv_g, B: d.hv_b};
    for (const [ch, name] of m.channels) {
        const v = cols[ch][i];
        lines.push(name + ': ' + (isNaN(v) ? 'not shown' : v.toFixed(2)) + (m.binned ? ' (mean)' : ''));
    }
}
if (m.top) {
    const top = [];
    for (const col of TOP_COLUMNS) {
        const c = d[col] ? d[col][i] : -1;
        if (c >= 0) top.push(m.top[c]);
    }
    if (top.length) lines.push((m.binned ? 'Most expressed in this bin: ' : 'Most expressed: ') + top.join(', '));
}
return lines.join('\\n');
""".replace("__TOP_COLUMNS__", json.dumps(list(TOP_COLUMNS)))


def empty_columns(n: int) -> dict[str, np.ndarray]:
    nan = np.full(n, np.nan, dtype=np.float32)
    return {"hv_code": np.full(n, -1, dtype=np.int32), "hv_conf": nan, "hv_share": nan, "hv_mean": nan,
            "hv_n": np.ones(n, dtype=np.int32), "hv_r": nan, "hv_g": nan, "hv_b": nan,
            **{col: np.full(n, -1, dtype=np.int32) for col in TOP_COLUMNS}}


def top_gene_columns(top: np.ndarray, var_names) -> tuple[dict[str, np.ndarray], list[str]]:
    """(the TOP_COLUMNS, the meta's `top` names) for Dataset.top_genes' result `top`: each
    cell's (or bin's) most expressed genes as codes into a list of just the genes that
    occur, so the tooltip's labels stay short."""
    used, codes = np.unique(top, return_inverse=True)
    codes = codes.reshape(top.shape).astype(np.int32)
    offset = 1 if len(used) and used[0] == -1 else 0  # -1 (none) is the smallest
    codes -= offset
    cols = {col: codes[:, j] for j, col in enumerate(TOP_COLUMNS)}
    return cols, [str(var_names[g]) for g in used[offset:]]


def add_hover(fig, renderers, source) -> CustomJSHover:
    """Attaches the tooltip to `renderers`; returns the formatter whose `args['meta']`
    describes what's currently shown (see `ColorControls.hover_data`)."""
    formatter = CustomJSHover(args={"source": source, "meta": {"kind": "none"}}, code=_JS)
    fig.add_tools(HoverTool(
        renderers=list(renderers),
        tooltips='<div style="white-space:pre-line;font-size:12px;max-width:320px">@x{info}</div>',
        formatters={"@x": formatter},
    ))
    return formatter


def set_meta(formatter: CustomJSHover, meta: dict):
    if formatter.args.get("meta") != meta:
        formatter.args = {**formatter.args, "meta": meta}
