// The standalone page written by viewer/html_export.py: plain-HTML controls beside one Bokeh
// plot. Every value comes from the JSON in #sv-data; nothing is computed but colors.
//
// Data layout (all arrays base64, one entry per exported hexagon, samples one after another):
//   x, y, r (float32): hexagon centers and circumradii; sample (uint16); count (int32): cells
//   samples: [{name, start, n, edge, box: [x0, x1, y0, y1], label}]
//   genes: {names, chunks[sample][gene] (zlib'd uint8 codes), lo[sample], hi[sample] (float32
//           per gene)}: value = lo + code / 255 * (hi - lo)
//   pathways: [{name, values (float32)}]
//   fields: [{name, continuous, categories, colors, codes (int16, -1: none), share|means (float32)}]
//   regions: [{name, color, sample, polygons: [[xs, ys], ...]}]
(function () {
  "use strict";
  const D = JSON.parse(document.getElementById("sv-data").textContent);
  document.getElementById("sv-data").remove();  // the parsed copy is all that's needed

  // ---- decoding ----------------------------------------------------------------
  function bytes(s) {
    const bin = atob(s), out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  const f32 = s => new Float32Array(bytes(s).buffer);
  const X = f32(D.x), Y = f32(D.y), R = f32(D.r);
  const SAMPLE = new Uint16Array(bytes(D.sample).buffer), COUNT = new Int32Array(bytes(D.count).buffer);
  const N = X.length;
  const LO = D.genes.lo.map(f32), HI = D.genes.hi.map(f32);
  const GENE_INDEX = new Map(D.genes.names.map((g, i) => [g.toUpperCase(), i]));
  const PATHWAYS = D.pathways.map(p => ({name: p.name, values: f32(p.values)}));
  const FIELDS = D.fields.map(f => ({
    ...f, codes: new Int16Array(bytes(f.codes).buffer),
    extra: f32(f.continuous ? f.means : f.share), active: new Set(f.categories.map((_, i) => i)),
    custom: null, only: false,  // continuous fields: the color range typed, only values in it colored
  }));

  async function inflate(data) {
    const stream = new Blob([data]).stream().pipeThrough(new DecompressionStream("deflate"));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }
  const geneCache = new Map();  // gene index -> Float32Array, the most recently used last
  async function geneValues(g) {
    if (geneCache.has(g)) {
      const v = geneCache.get(g);
      geneCache.delete(g); geneCache.set(g, v);
      return v;
    }
    const out = new Float32Array(N);
    for (let s = 0; s < D.samples.length; s++) {
      const q = await inflate(bytes(D.genes.chunks[s][g]));
      const lo = LO[s][g], span = (HI[s][g] - lo) / 255, start = D.samples[s].start;
      for (let i = 0; i < q.length; i++) out[start + i] = lo + q[i] * span;
    }
    geneCache.set(g, out);
    if (geneCache.size > 24) geneCache.delete(geneCache.keys().next().value);
    return out;
  }

  // ---- colors (as viewer/colors.py) ------------------------------------------------
  const pack = (r, g, b) => (((r & 255) << 24) | ((g & 255) << 16) | ((b & 255) << 8) | 255) >>> 0;
  function hexToRgb(c) {
    let h = c.replace("#", "");
    if (h.length <= 4) h = h.split("").map(x => x + x).join("");
    return [0, 2, 4].map(i => parseInt(h.slice(i, i + 2), 16));
  }
  const GRAY = pack(...hexToRgb(D.meta.gray));
  const CHANNELS = {
    R: {primary: [1, 0, 0], complement: [0, 1, 1], css: "#ff4444"},
    G: {primary: [0, 1, 0], complement: [1, 0, 1], css: "#44cc44"},
    B: {primary: [0, 0, 1], complement: [1, 1, 0], css: "#4488ff"},
  };
  function percentile(sorted, p) {
    if (!sorted.length) return 0;
    const pos = (sorted.length - 1) * p / 100, lo = Math.floor(pos), hi = Math.ceil(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  }
  // (0, the 99th percentile of the values above 0); values never above 0: from their 1st
  // percentile up to the 99th percentile of those above it (colors._automatic_range).
  function automaticRange(values) {
    const above = Float32Array.from(values.filter(v => v > 0)).sort();
    if (above.length) return [0, percentile(above, 99)];
    const all = Float32Array.from(values).sort();
    const vmin = all.length ? percentile(all, 1) : 0;
    const over = all.filter(v => v > vmin);
    return [vmin, over.length ? percentile(over, 99) : vmin];
  }

  // ---- state -----------------------------------------------------------------------
  const state = {
    mode: FIELDS.length ? "Field" : "Gene",
    sample: -1,  // -1: all samples
    field: 0,
    // Per channel: the gene and pathway picked, and per mode the color range typed (null:
    // automatic) and the one last drawn.
    channels: Object.fromEntries(["R", "G", "B"].map(l => [l, {
      gene: "", pathway: "", range: {Gene: null, Pathway: null}, used: {Gene: null, Pathway: null}}])),
    regions: true,
  };
  if (state.mode === "Gene" && D.genes.names.length) state.channels.R.gene = D.genes.names[0];

  // ---- Bokeh models -----------------------------------------------------------------
  let fig, hexes, regionSource, regionRenderer;
  function setColumns(source, cols) {
    const d = source.data;
    if (d instanceof Map) {
      const m = new Map(d);
      for (const k in cols) m.set(k, cols[k]);
      source.data = m;
    } else {
      source.data = Object.assign({}, d, cols);
    }
  }

  // ---- the sidebar -------------------------------------------------------------------
  const side = document.getElementById("sv-side");
  const esc = s => String(s).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
  function el(tag, attrs = {}, ...children) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") e.className = v;
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
      else if (v !== false && v != null) e.setAttribute(k, v === true ? "" : v);
    }
    for (const c of children) e.append(c);
    return e;
  }
  const fmt = v => (v == null || !isFinite(v)) ? "–" : (Math.abs(v) >= 100 ? v.toFixed(0) : v.toPrecision(3));

  const sampleSelect = el("select", {onchange: e => { state.sample = +e.target.value; zoomToSample(); recolor(); }});
  if (D.samples.length > 1) sampleSelect.append(el("option", {value: -1}, "All samples"));
  D.samples.forEach((s, i) => sampleSelect.append(el("option", {value: i}, s.name)));
  if (D.samples.length === 1) state.sample = 0;

  const modeRow = el("div", {class: "sv-modes"});
  const modes = ["Field", "Gene", "Pathway"].filter(m => m !== "Field" || FIELDS.length)
    .filter(m => m !== "Pathway" || PATHWAYS.length);
  for (const m of modes) {
    modeRow.append(el("label", {}, el("input", {type: "radio", name: "sv-mode", value: m, checked: m === state.mode,
      onchange: () => { state.mode = m; showMode(); recolor(); }}), " " + m));
  }

  // Field mode
  const fieldSelect = el("select", {onchange: e => { state.field = +e.target.value; buildLegend(); recolor(); }});
  FIELDS.forEach((f, i) => fieldSelect.append(el("option", {value: i}, f.name)));
  const legend = el("div", {class: "sv-legend"});
  const fieldBox = el("div", {class: "sv-mode-box"},
    el("label", {class: "sv-label"}, "Field"), fieldSelect,
    el("div", {class: "sv-buttons", id: "sv-select-buttons"},
      el("button", {onclick: () => setAll(true)}, "Select all"),
      el("button", {onclick: () => setAll(false)}, "Select none")),
    legend);
  // A continuous field's color range: the automatic one over the shown sample's cells
  // (1st to 99th percentile, as in the viewer) unless one was typed.
  const fieldRange = f => f.custom || (state.sample < 0 ? f.range : f.sample_ranges[state.sample]);
  function continuousLegend(f) {
    const [lo, hi] = fieldRange(f);
    const low = el("input", {type: "number", step: "any", class: "sv-num", placeholder: fmt(lo), title: "Color range: low"});
    const high = el("input", {type: "number", step: "any", class: "sv-num", placeholder: fmt(hi), title: "Color range: high"});
    if (f.custom) { low.value = String(lo); high.value = String(hi); }
    const apply = () => {
      const [a0, b0] = fieldRange(f);
      const a = low.value === "" ? a0 : parseFloat(low.value), b = high.value === "" ? b0 : parseFloat(high.value);
      const ok = isFinite(a) && isFinite(b) && b > a;
      low.classList.toggle("sv-bad", !ok); high.classList.toggle("sv-bad", !ok);
      if (ok) { f.custom = [a, b]; recolor(); }
    };
    low.addEventListener("change", apply); high.addEventListener("change", apply);
    const stops = f.palette.filter((_, k) => k % 16 === 0 || k === f.palette.length - 1);
    legend.append(
      el("div", {class: "sv-gradient", style: `background:linear-gradient(to right,${stops.join(",")})`}),
      el("div", {class: "sv-range"}, low, el("span", {}, "to"), high,
        el("button", {title: "Back to the automatic range", onclick: () => { f.custom = null; buildLegend(); recolor(); }}, "Auto")),
      el("label", {class: "sv-check"}, el("input", {type: "checkbox", checked: f.only, onchange: e => { f.only = e.target.checked; recolor(); }}),
        " Only color values in this range"));
  }
  function setAll(on) {
    const f = FIELDS[state.field];
    f.active = new Set(on ? f.categories.map((_, i) => i) : []);
    buildLegend(); recolor();
  }
  function buildLegend() {
    legend.replaceChildren();
    const f = FIELDS[state.field];
    if (!f) return;
    document.getElementById("sv-select-buttons").style.display = f.continuous ? "none" : "";
    legend.classList.toggle("sv-legend-plain", Boolean(f.continuous));
    if (f.continuous) { continuousLegend(f); return; }
    const n = new Array(f.categories.length).fill(0);
    for (let i = 0; i < N; i++) if (f.codes[i] >= 0 && inSample(i)) n[f.codes[i]]++;
    f.categories.forEach((c, i) => {
      legend.append(el("label", {class: "sv-cat"},
        el("input", {type: "checkbox", checked: f.active.has(i), onchange: e => {
          if (e.target.checked) f.active.add(i); else f.active.delete(i);
          recolor();
        }}),
        el("span", {class: "sv-swatch", style: `background:${f.colors[i]}`}),
        el("span", {class: "sv-cat-name", title: c}, c),
        el("span", {class: "sv-cat-n"}, n[i].toLocaleString())));
    });
  }

  // Gene and Pathway modes: one row per channel, with its color range.
  // Gene suggestions, drawn by the page right under the box (a browser's own <datalist> can
  // open anywhere, and gets slow with tens of thousands of names): names starting with what's
  // typed first, then those containing it.
  const GENE_UPPER = D.genes.names.map(g => g.toUpperCase());
  const MAX_SUGGESTIONS = 50;
  function geneMatches(text) {
    const q = text.trim().toUpperCase();
    if (!q) return [];
    const starts = [], contains = [];
    for (let i = 0; i < GENE_UPPER.length && starts.length < MAX_SUGGESTIONS; i++) {
      const at = GENE_UPPER[i].indexOf(q);
      if (at === 0) starts.push(i);
      else if (at > 0 && contains.length < MAX_SUGGESTIONS) contains.push(i);
    }
    return starts.concat(contains).slice(0, MAX_SUGGESTIONS);
  }
  function withSuggestions(input) {
    const box = el("div", {class: "sv-suggest"});
    box.style.display = "none";
    let items = [], active = -1;
    const hide = () => { box.style.display = "none"; active = -1; };
    const pick = i => {
      input.value = D.genes.names[items[i]];
      hide();
      input.dispatchEvent(new Event("change"));
    };
    const highlight = () => [...box.children].forEach((c, k) => {
      c.classList.toggle("sv-active", k === active);
      if (k === active) c.scrollIntoView({block: "nearest"});
    });
    input.addEventListener("input", () => {
      items = geneMatches(input.value);
      active = -1;
      box.replaceChildren(...items.map((g, k) => el("div", {
        class: "sv-option", onmousedown: e => { e.preventDefault(); pick(k); },  // before the box loses focus
      }, D.genes.names[g])));
      box.style.display = items.length ? "" : "none";
    });
    input.addEventListener("keydown", e => {
      if (box.style.display === "none" || !items.length) return;
      if (e.key === "ArrowDown") { active = Math.min(active + 1, items.length - 1); highlight(); e.preventDefault(); }
      else if (e.key === "ArrowUp") { active = Math.max(active - 1, 0); highlight(); e.preventDefault(); }
      else if (e.key === "Enter" && active >= 0) { pick(active); e.preventDefault(); }
      else if (e.key === "Escape") hide();
    });
    input.addEventListener("blur", hide);
    return el("div", {class: "sv-picker"}, input, box);
  }
  const channelRows = {};
  function channelRow(label, kind) {
    const ch = state.channels[label];
    let picker;
    if (kind === "Gene") {
      picker = el("input", {type: "text", value: ch.gene, placeholder: "gene", spellcheck: "false", autocomplete: "off",
        onchange: e => {
          const v = e.target.value.trim(), g = GENE_INDEX.get(v.toUpperCase());
          e.target.classList.toggle("sv-bad", Boolean(v) && g === undefined);
          ch.gene = g === undefined ? "" : D.genes.names[g];
          if (g !== undefined) e.target.value = ch.gene;
          ch.range.Gene = null; recolor();
        }});
      picker = withSuggestions(picker);
    } else {
      picker = el("select", {onchange: e => { ch.pathway = e.target.value; ch.range.Pathway = null; recolor(); }},
        el("option", {value: ""}, "—"), ...PATHWAYS.map(p => el("option", {value: p.name, selected: p.name === ch.pathway}, p.name)));
    }
    const low = el("input", {type: "number", step: "any", class: "sv-num", title: "Color range: low",
      onchange: () => setRange()});
    const high = el("input", {type: "number", step: "any", class: "sv-num", title: "Color range: high",
      onchange: () => setRange()});
    const auto = el("button", {title: "Back to the automatic range", onclick: () => {
      ch.range[kind] = null; low.classList.remove("sv-bad"); high.classList.remove("sv-bad"); recolor();
    }}, "Auto");
    // A bound left empty keeps the one drawn now, so typing only one of them works.
    function setRange() {
      const used = ch.used[kind];
      if (!used) return;
      const a = low.value === "" ? used[0] : parseFloat(low.value);
      const b = high.value === "" ? used[1] : parseFloat(high.value);
      const ok = isFinite(a) && isFinite(b) && b > a;
      low.classList.toggle("sv-bad", !ok); high.classList.toggle("sv-bad", !ok);
      if (ok) { ch.range[kind] = [a, b]; recolor(); }
    }
    const row = el("div", {class: "sv-channel"},
      el("span", {class: "sv-dot", style: `background:${CHANNELS[label].css}`}, label), picker,
      el("div", {class: "sv-range"}, low, el("span", {}, "to"), high, auto));
    return {row, low, high};
  }
  const geneBox = el("div", {class: "sv-mode-box"}, el("label", {class: "sv-label"}, "Genes"));
  const pathwayBox = el("div", {class: "sv-mode-box"}, el("label", {class: "sv-label"}, "Pathways"));
  for (const label of ["R", "G", "B"]) {
    const g = channelRow(label, "Gene"), p = channelRow(label, "Pathway");
    geneBox.append(g.row); pathwayBox.append(p.row);
    channelRows[label] = {Gene: g, Pathway: p};
  }
  if (PATHWAYS.length) pathwayBox.append(el("div", {class: "sv-hint"},
    "Scores above 0 in the channel's color, below 0 in the opposite color."));

  const regionToggle = el("label", {class: "sv-check"},
    el("input", {type: "checkbox", checked: true, onchange: e => {
      state.regions = e.target.checked;
      if (regionRenderer) regionRenderer.visible = state.regions;
    }}), " Show region outlines");

  const m = D.meta;
  const info = el("div", {class: "sv-info"});
  info.innerHTML = [
    `<b>${esc(m.title)}</b>`,
    `${m.n_hexagons.toLocaleString()} hexagons · ${m.n_genes.toLocaleString()} genes`,
    m.summed ? `Hexagons sum their spots' counts${m.normalize ? ", normalized to the median total" : ""}, then log1p`
             : "Hexagons average their cells' values",
    `Exported ${esc(m.created)} from ${esc(m.app)}`,
  ].join("<br>");

  side.append(
    el("label", {class: "sv-label"}, "Sample"), sampleSelect,
    el("label", {class: "sv-label"}, "Color by"), modeRow,
    fieldBox, geneBox, pathwayBox,
    D.regions.length ? regionToggle : "",
    el("div", {class: "sv-status", id: "sv-status"}),
    info);
  if (D.samples.length === 1) sampleSelect.disabled = true;

  function showMode() {
    fieldBox.style.display = state.mode === "Field" ? "" : "none";
    geneBox.style.display = state.mode === "Gene" ? "" : "none";
    pathwayBox.style.display = state.mode === "Pathway" ? "" : "none";
  }
  const status = text => { document.getElementById("sv-status").textContent = text || ""; };

  // ---- coloring ----------------------------------------------------------------------
  const inSample = i => state.sample < 0 || SAMPLE[i] === state.sample;
  function sampleValues(values) {
    if (state.sample < 0) return values;
    const s = D.samples[state.sample];
    return values.subarray(s.start, s.start + s.n);
  }

  let recoloring = 0;
  async function recolor() {
    const ticket = ++recoloring;
    if (!hexes) return;
    const colors = new Uint32Array(N);
    const hv = new Array(N);
    for (let i = 0; i < N; i++) {
      hv[i] = `<b>${esc(D.samples[SAMPLE[i]].name)}</b><br>${COUNT[i].toLocaleString()} cells / spots`;
    }
    if (state.mode === "Field") {
      const f = FIELDS[state.field];
      if (f.continuous) {
        if (!f.lut) f.lut = f.palette.map(c => pack(...hexToRgb(c)));
        const [lo, hi] = fieldRange(f), span = Math.max(hi - lo, 1e-12), top = f.lut.length - 1;
        for (let i = 0; i < N; i++) {
          const v = f.extra[i];
          if (f.codes[i] < 0 || !isFinite(v)) { colors[i] = GRAY; continue; }
          hv[i] += `<br>${esc(f.name)}: <b>${fmt(v)}</b> (mean of its cells)`;
          colors[i] = f.only && (v < lo || v > hi) ? GRAY
            : f.lut[Math.round(Math.min(Math.max((v - lo) / span, 0), 1) * top)];
        }
        fig.background_fill_color = m.bg_field;
        status(""); setColumns(hexes, {fill_color: colors, hv: hv});
        return;
      }
      const lut = f.colors.map((c, k) => f.active.has(k) ? pack(...hexToRgb(c)) : GRAY);
      for (let i = 0; i < N; i++) {
        const c = f.codes[i];
        colors[i] = c >= 0 ? lut[c] : GRAY;
        if (c < 0) continue;
        hv[i] += `<br>${esc(f.name)}: <b>${esc(f.categories[c])}</b> (${Math.round(f.extra[i] * 100)}% of the hexagon)`;
      }
      fig.background_fill_color = m.bg_field;
    } else {
      const isGene = state.mode === "Gene";
      const rgb = new Float32Array(N * 3);
      for (const [label, ch] of Object.entries(state.channels)) {
        const rows = channelRows[label][state.mode];
        const name = isGene ? ch.gene : ch.pathway;
        let values = null;
        if (name) {
          if (isGene) {
            status(`Unpacking ${name}…`);
            values = await geneValues(GENE_INDEX.get(name.toUpperCase()));
            if (ticket !== recoloring) return;
          } else {
            values = PATHWAYS.find(p => p.name === name).values;
          }
        }
        if (!values) { ch.used[state.mode] = null; rows.low.value = rows.high.value = ""; rows.low.placeholder = rows.high.placeholder = ""; continue; }
        const chosen = ch.range[state.mode];
        const [low, high] = chosen || automaticRange(sampleValues(values));
        ch.used[state.mode] = [low, high];
        if (chosen) { rows.low.value = String(low); rows.high.value = String(high); }
        else { rows.low.value = ""; rows.high.value = ""; }
        rows.low.placeholder = fmt(low); rows.high.placeholder = fmt(high);
        const {primary, complement} = CHANNELS[label];
        const span = Math.max(high - low, 1e-12);
        for (let i = 0; i < N; i++) {
          const v = isFinite(values[i]) ? values[i] : 0;
          let pos, neg = 0;
          if (isGene) {
            pos = Math.min(Math.max((v - low) / span, 0), 1);
          } else if (low >= 0) {
            pos = Math.min(Math.max((v - low) / span, 0), 1);
          } else if (high <= 0) {
            pos = 0; neg = Math.min(Math.max((high - v) / span, 0), 1);
          } else {
            pos = Math.min(Math.max(v / Math.max(high, 1e-12), 0), 1);
            neg = Math.min(Math.max(v / Math.min(low, -1e-12), 0), 1);
          }
          for (let k = 0; k < 3; k++) rgb[i * 3 + k] += pos * primary[k] + neg * complement[k];
          hv[i] += `<br><span style="color:${CHANNELS[label].css}">■</span> ${esc(name)}: ${fmt(values[i])}`;
        }
      }
      for (let i = 0; i < N; i++) {
        const c = k => Math.round(Math.min(Math.max(rgb[i * 3 + k], 0), 1) * 255);
        colors[i] = pack(c(0), c(1), c(2));
      }
      fig.background_fill_color = m.bg_expression;
    }
    status("");
    setColumns(hexes, {fill_color: colors, hv: hv});
  }

  // ---- views -------------------------------------------------------------------------
  function fullBox() {
    const b = [Infinity, -Infinity, Infinity, -Infinity];
    for (const s of D.samples) {
      b[0] = Math.min(b[0], s.box[0]); b[1] = Math.max(b[1], s.box[1]);
      b[2] = Math.min(b[2], s.box[2] - (D.samples.length > 1 ? D.band : 0)); b[3] = Math.max(b[3], s.box[3]);
    }
    return b;
  }
  function zoomToSample() {
    if (!fig) return;
    let [x0, x1, y0, y1] = state.sample < 0 ? fullBox() : D.samples[state.sample].box;
    const w = fig.inner_width || 800, h = fig.inner_height || 600;
    const pad = 0.03 * Math.max(x1 - x0, y1 - y0);
    x0 -= pad; x1 += pad; y0 -= pad; y1 += pad;
    // The plot's aspect: widen whichever side is short, so hexagons stay hexagons.
    const sx = (x1 - x0) / w, sy = (y1 - y0) / h, scale = Math.max(sx, sy);
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    // The ranges follow the data unless moved on purpose: a sample's view is kept, "All samples"
    // goes back to following the data (Bokeh keeps the plot's aspect then).
    const own = state.sample >= 0;
    fig.x_range.have_updated_interactively = own;
    fig.y_range.have_updated_interactively = own;
    fig.x_range.setv({start: cx - scale * w / 2, end: cx + scale * w / 2});
    // y points down, as in the viewer (a flipped range runs from its largest value).
    fig.y_range.setv({start: cy + scale * h / 2, end: cy - scale * h / 2});
    if (state.mode === "Field") buildLegend();
  }

  function start(doc) {
    fig = doc.roots()[0];
    hexes = doc.get_model_by_name("sv_hexes");
    regionSource = doc.get_model_by_name("sv_regions");
    regionRenderer = doc.get_model_by_name("sv_region_renderer");
    const xs = [], ys = [], cs = [];
    for (const r of D.regions) for (const [px, py] of r.polygons) { xs.push(px.concat([px[0]])); ys.push(py.concat([py[0]])); cs.push(r.color); }
    setColumns(regionSource, {xs, ys, color: cs});
    setColumns(hexes, {x: X, y: Y, r: R, fill_color: new Uint32Array(N).fill(GRAY), hv: new Array(N).fill("")});
    showMode();
    buildLegend();
    recolor();
    // Once the plot has its size: the whole data in view, in the plot's own aspect.
    const fit = () => (fig.inner_width > 0 ? zoomToSample() : setTimeout(fit, 50));
    fit();
  }
  (function waitForBokeh() {
    const doc = window.Bokeh && Bokeh.documents && Bokeh.documents[0];
    if (doc && doc.get_model_by_name("sv_hexes")) start(doc);
    else setTimeout(waitForBokeh, 30);
  })();
})();
