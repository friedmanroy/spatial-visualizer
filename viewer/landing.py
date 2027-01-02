"""Landing page: loads the spatial .h5ad / .rds / Xenium output folder, then walks through the steps before the
main viewer opens - samples, pooling huge samples' spots into hexagons, normalizing,
optional Leiden clustering and optional cell typing.

Whether spots are pooled into hexagons follows from the data: samples of more than
hexbin.BINNING_THRESHOLD spots are too sparse to analyse spot by spot. Normalizing,
clustering and cell typing then all work on the hexagons; otherwise on the cells.

Files with samples of more than prepool.PREPOOL_THRESHOLD spots are too big to hold in
memory: a step before the others offers pooling each sample into about
prepool.PREPOOL_HEXAGONS hexagons while the file is read, which then stand in for its spots.

Several files can be loaded together, each a sample under the name given to it: the first
huge one (else the first) is read as a single file would be, the others the same way (pooled
alike, with the same coordinates and sample column), and add_samples.concat_files puts them
together - the union of their genes - before the steps.
"""
from __future__ import annotations

import asyncio
import os

import numpy as np
import panel as pn
import scipy.sparse as sp

from . import session_log
from . import add_samples, cell_cycle, clustering, embeddings, hexbin, prepool, windows, xenium
from . import scale as scale_mod
from . import pathways as pathways_mod
from .cache import ColorCache
from .color_controls import HINT_STYLE, keep_filled
from .tooltips import with_tooltip
from .file_picker import DATA_FILE_PATTERN, ask_open_paths, remember_folder_of
from .seurat import is_rds
from .layers import LayerSource
from .state import (X_LAYER, Dataset, coordinate_keys, guess_spatial_key, h5ad_layers, read_h5ad_matrix,
                    read_viewer_file)
from .version import print_exception

# First entry of the sample/FOV dropdown: don't split, treat the whole file as one sample.
NO_SPLIT = "None (single sample / FOV)"
# Last entry of the coordinates dropdown: the cells have no positions - single-cell data.
NOT_SPATIAL = "None - not spatial (single-cell data)"
_COORDS_LABEL = "Spatial coordinates (adata.obsm key)"
_COORDS_DESCRIPTION = ("The obsm entry holding each cell's x / y position. Choose None for single-cell "
                       "data: it's then shown on its embeddings (UMAP, PCA...) in a Single cell tab.")
_LAYER_LABEL = "Gene expression from"
_LAYER_DESCRIPTION = ("Which matrix the genes are read from - for coloring, normalizing, clustering, cell "
                      "typing and differential expression alike. Raw counts are normalized + log1p'd "
                      "when the viewer opens; normalized data is used as it is.")

# Shipped inside the package so it's found however the app was installed/launched.
DEFAULT_PATHWAYS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "pathways.json")


#: width of each of the load page's two columns of steps
_COLUMN_WIDTH = 580


def _step(title: str, *objects) -> pn.Column:
    return pn.Column(f"### {title}", *objects, margin=(10, 0, 0, 0), width=_COLUMN_WIDTH)



_PATH_LABEL = "Spatial .h5ad, Seurat .rds or Xenium output folder path"
#: the path box's tooltip: what can be opened
_PATH_DESCRIPTION = (
    "An AnnData .h5ad file - spatial (coordinates in an adata.obsm entry, e.g. obsm['spatial']) or "
    "single-cell; a Seurat object (v4 or v5) saved with saveRDS as .rds; or a Xenium output folder (or "
    "its experiment.xenium file), whose segmented cells, outlines, transcripts and morphology image are "
    "shown on the Spatial tab. Add more files to load several samples together.")

class _FileList:
    """The files to load: a path (typed or browsed - several at once) and, once there are
    several, a sample name for each, by default the file's name."""

    def __init__(self, busy, width: int):
        self.busy = busy
        self.rows: list[dict] = []
        self.rows_box = pn.Column(margin=0, width=width)
        self.add_btn = pn.widgets.Button(name="+ Add another file", button_type="light", width=160,
                                         margin=(0, 10, 5, 10),
                                         description="Load several files together, each as a sample")
        self.hint = pn.pane.HTML(
            "", styles=HINT_STYLE, width=width - 20, margin=(0, 10, 6, 10))
        self.add_btn.on_click(lambda e: self.add_row())
        self.layout = pn.Column(self.rows_box, pn.Row(self.add_btn, margin=0), self.hint, margin=0, width=width)
        self.add_row()

    def add_row(self, path: str = "") -> dict:
        first = not self.rows
        row = {
            "path": pn.widgets.TextInput(
                name=_PATH_LABEL if first else "", description=_PATH_DESCRIPTION if first else None,
                placeholder="/path/to/data.h5ad", sizing_mode="stretch_width"),
            "name": pn.widgets.TextInput(name="Sample name" if first else "", placeholder="sample name", width=170,
                                         description="What this file's sample is called in the viewer - "
                                                     "editable there too (Rename... on the Spatial tab)"),
            "browse": pn.widgets.Button(name="Browse...", width=100, align="end"),
            "remove": pn.widgets.Button(name="✕", width=36, align="end", button_type="light",
                                        description="Don't load this file"),
            "auto": "",  # the name filled in from the path (replaced when the path changes)
        }
        row["row"] = pn.Row(row["path"], row["name"], row["browse"], row["remove"], margin=0)
        row["path"].param.watch(lambda e, r=row: self._on_path(r), "value")
        async def on_browse(event, r=row):
            await self._browse(r)

        row["browse"].on_click(on_browse)
        row["remove"].on_click(lambda e, r=row: self.remove_row(r))
        self.rows.append(row)
        if path:
            row["path"].value = path
        self._refresh()
        return row

    def remove_row(self, row: dict):
        if len(self.rows) > 1:
            self.rows.remove(row)
            first = self.rows[0]
            first["path"].name = _PATH_LABEL
            first["path"].description = _PATH_DESCRIPTION
            first["name"].name = "Sample name"
            self._refresh()

    def _on_path(self, row: dict):
        path = row["path"].value.strip()
        auto = add_samples.default_sample_name(path) if path else ""
        if not row["name"].value.strip() or row["name"].value == row["auto"]:
            row["name"].value = auto
        row["auto"] = auto

    async def _browse(self, row: dict):
        row["browse"].disabled = True  # avoid stacking several dialogs
        try:
            paths = await ask_open_paths(DATA_FILE_PATTERN, row["path"].value.strip(), busy=self.busy)
        except Exception:
            print_exception()
            return
        finally:
            row["browse"].disabled = False
        if not paths:
            return
        with pn.io.hold():
            row["path"].value = paths[0]
            # The others: into the empty rows below this one, then new rows.
            empty = [r for r in self.rows[self.rows.index(row) + 1:] if not r["path"].value.strip()]
            for path in paths[1:]:
                if empty:
                    empty.pop(0)["path"].value = path
                else:
                    self.add_row(path)

    def _refresh(self):
        several = len(self.rows) > 1
        for r in self.rows:
            r["name"].visible = r["remove"].visible = several
        self.rows_box[:] = [r["row"] for r in self.rows]
        self.hint.object = (
            "Each file is loaded as a sample under its name; all of them are analysed together, over every "
            "gene any of them has." if several else "")

    def entries(self) -> list[tuple[str, str]]:
        """(path, sample name) of each row with a path."""
        out = []
        for r in self.rows:
            path = os.path.expanduser(r["path"].value.strip())
            if path:
                out.append((path, r["name"].value.strip() or add_samples.default_sample_name(path)))
        return out


def build_landing(state, on_ready) -> pn.viewable.Viewable:
    busy = state.busy
    typing = state.celltyping
    file_list = _FileList(busy, 760)
    load_btn = pn.widgets.Button(name="Load", button_type="primary", width=100)
    status = pn.pane.Markdown("")
    hint = lambda text="", **kw: pn.pane.HTML(text, styles=HINT_STYLE, width=_COLUMN_WIDTH - 20, margin=(0, 10, 6, 10), **kw)

    # Before the steps, for huge files only: pool each sample's spots into hexagons as .X is read.
    pool_sample_select = pn.widgets.Select(
        name="Does an obs column separate samples / fields of view? (leave as None if not)",
        options=[NO_SPLIT], width=_COLUMN_WIDTH - 20,
    )
    pool_coords_select = pn.widgets.Select(name=_COORDS_LABEL, options=[], width=_COLUMN_WIDTH - 20,
                                           description="The obsm entry holding each spot's x / y position.")
    pool_layer_select = pn.widgets.Select(name=_LAYER_LABEL, options=[X_LAYER], width=_COLUMN_WIDTH - 20,
                                          description=_LAYER_DESCRIPTION, visible=False)
    pool_checkbox = pn.widgets.Checkbox(
        name=f"Pool each sample into about {prepool.PREPOOL_HEXAGONS:,} hexagons (recommended)", value=True,
    )
    pool_hint = hint()
    pool_btn = pn.widgets.Button(name="Continue", button_type="primary", width=120)
    pool_step = pn.Column(
        _step("Huge samples", pool_hint, pool_coords_select, pool_layer_select, pool_sample_select, pool_checkbox),
        pn.Row(pool_btn, margin=(10, 0, 0, 0)), visible=False,
    )

    # 1. Data: where the positions and the expression come from, and the samples.
    coords_select = pn.widgets.Select(name=_COORDS_LABEL, options=[NOT_SPATIAL], width=_COLUMN_WIDTH - 20,
                                      description=_COORDS_DESCRIPTION)
    layer_select = pn.widgets.Select(name=_LAYER_LABEL, options=[X_LAYER], width=_COLUMN_WIDTH - 20,
                                     description=_LAYER_DESCRIPTION, visible=False)
    data_hint = hint()
    sample_col_select = pn.widgets.Select(
        name="Does an obs column separate samples / fields of view? (leave as None if not)",
        options=[NO_SPLIT], width=_COLUMN_WIDTH - 20,
    )

    # The coordinates' scale: µm per unit, as found in the file (scale.py) or entered - or
    # unknown, when lengths stay in coordinate units (pts).
    scale_input = pn.widgets.FloatInput(
        name="Scale (µm per coordinate unit)", value=1.0, start=1e-9, step=0.01, width=260,
        description="How many µm one unit of the coordinates is. Hexagon sizes, the scale bar and Cell-Cell "
                    "neighborhood radii use it. Filled in when the file says (Xenium, Visium scale factors, "
                    "Open-ST / spacemake puck variables); check it against the spot / cell spacing below.")
    keep_filled(scale_input)
    # (Level with the input's box: its top margin + label + half of the box less half the checkbox line.)
    scale_unknown = pn.widgets.Checkbox(name=scale_mod.UNKNOWN, value=True, margin=(29, 5, 5, 15))
    scale_hint = hint()
    scale_box = pn.Column(pn.Row(scale_input, scale_unknown, margin=0), scale_hint, margin=0, visible=False)

    # 2. Hexagons - only for samples too large to analyse spot by spot.
    unit_info = hint()
    hex_width = pn.widgets.FloatInput(
        name=hexbin.edge_label(None), value=None, width=340, description=hexbin.edge_description(None),
    )
    keep_filled(hex_width)
    hex_width_note = hint()
    hex_filter_card = pn.Card(state.hex_filter.layout, title="Leave out hexagons with too little data",
                              collapsed=True, width=_COLUMN_WIDTH - 20)
    hex_box = pn.Column(hex_width, hex_width_note, hex_filter_card, margin=0)

    # 3. Normalize
    normalize_checkbox = pn.widgets.Checkbox(name="Normalize total counts (normalize_total)", value=False)
    normalize_row, normalize_tip = with_tooltip(normalize_checkbox)
    normalize_hint = hint()

    # 4. Leiden
    leiden_checkbox = pn.widgets.Checkbox(name="Run Leiden clustering", value=False)
    leiden_resolution = pn.widgets.FloatInput(
        name="Resolution (higher = more clusters)", value=clustering.DEFAULT_LEIDEN_RESOLUTION,
        start=0.05, end=10, step=0.1, width=260, visible=False, margin=(5, 10, 5, 30),
    )
    keep_filled(leiden_resolution)

    # 5. Cell types
    typing_checkbox = pn.widgets.Checkbox(name="Suggest cell types", value=False)
    typing_row, typing_tip = with_tooltip(typing_checkbox)
    typing_options = pn.Column(typing.options, visible=False, width=_COLUMN_WIDTH - 20, margin=(0, 0, 0, 10))
    gene_filter_card = pn.Card(state.gene_filter.layout, title="Genes left out of clustering and cell typing",
                               collapsed=True, width=_COLUMN_WIDTH - 20, visible=False)

    open_btn = pn.widgets.Button(name="Open viewer", button_type="success", width=140)
    open_status = pn.pane.Markdown("")
    # Two columns: what the data is (samples, hexagons) on the left, what's done with it on the right.
    hex_step = _step("2. Hexagons", unit_info, hex_box)
    steps = pn.Row(
        pn.Column(
            _step("1. Data", coords_select, layer_select, data_hint, sample_col_select, scale_box),
            hex_step,
            width=_COLUMN_WIDTH, margin=(0, 40, 0, 0),
        ),
        pn.Column(
            _step("3. Normalize", normalize_row, normalize_hint),
            _step("4. Leiden clustering", leiden_checkbox, leiden_resolution),
            _step("5. Cell types", typing_row, typing_options),
            gene_filter_card,
            pn.Row(open_btn, margin=(15, 0, 0, 0)), open_status,
            width=_COLUMN_WIDTH, margin=0,
        ),
        visible=False,
    )

    holder = {"dataset": None, "raw": False, "aggregated": False, "extent": (0.0, 0.0), "spacing": 1.0,
              "width_subject": "The sample", "header": None,
              # µm per coordinate unit in effect (None: unknown), where it came from, and whether
              # its widgets are being set (not a choice of the user's)
              "scale": None, "scale_source": "", "scale_sync": False,
              # the file open, its AnnData, the file's own obsm['spatial'] (None if it has none),
              # the obsm key chosen for the coordinates (None: not spatial) and the layer read as .X
              "path": None, "adata": None, "file_spatial": None, "spatial_key": None, "layer": None,
              "pooled_from": None, "syncing": False, "key_chosen": False,
              # the files to load: (path, sample name) each; which one is read first (the lead);
              # once several were put together, (path, its genes) of each, in order
              "parts": [], "lead": 0, "multi": None,
              # each file's spots' hexagons when pooled (path -> prepool.FileHeader.hex_id), and
              # where each row of the data came from (layers.LayerSource per file), for reading
              # the files' layers later (the interactive code console)
              "hex_ids": {}, "sources": None}

    def unit_word(plural: bool = True) -> str:
        return ("hexagons" if plural else "hexagon") if holder["aggregated"] else ("cells" if plural else "cell")

    def edge_spacing() -> float:
        """The largest sample's spot spacing in the edge input's unit (µm if the scale is known)."""
        return hexbin.edge_spacing(holder["spacing"], holder["scale"])

    def chosen_factor() -> float | None:
        """The hexagon width asked for, in cell spacings (None if not pooling into hexagons)."""
        if not holder["aggregated"] or not hex_width.value:
            return None
        return hexbin.width_factor(hex_width.value, edge_spacing())

    def set_edge_input(factor: float):
        """The edge length input in the current unit, at `factor` cell spacings wide."""
        um = holder["scale"]
        hex_width.param.update(name=hexbin.edge_label(um), description=hexbin.edge_description(um),
                               **hexbin.edge_input_range(edge_spacing()))
        hex_width.value = hexbin.edge_length(factor, edge_spacing())

    def show_scale(value: float | None, source: str):
        """Puts a scale (found, remembered or None) in its widgets, without it counting as a change."""
        holder["scale"], holder["scale_source"] = value, source
        holder["scale_sync"] = True
        try:
            with pn.io.hold():
                scale_unknown.value = value is None
                scale_input.disabled = value is None
                if value is not None:
                    scale_input.value = value
        finally:
            holder["scale_sync"] = False

    def update_scale_hint():
        um, spacing = holder["scale"], holder["spacing"]
        unit = "spots / cells" if not holder["aggregated"] else "spots"
        source = holder["scale_source"]
        where = f"{source[0].upper()}{source[1:]}." if source else ""
        if um is None:
            scale_hint.object = (f"{where} Lengths are given in coordinate units (pts); "
                                 f"the {unit} are about {spacing:.3g} pts apart.").strip()
        else:
            scale_hint.object = (f"{where} The {unit} are about <b>{spacing * um:.3g} µm</b> apart; "
                                 "lengths are given in µm.").strip()

    def on_scale_change(*events):
        if holder["scale_sync"]:
            return
        factor = chosen_factor()  # (in the old unit)
        holder["scale"] = None if scale_unknown.value else float(scale_input.value)
        holder["scale_source"] = ""
        scale_input.disabled = scale_unknown.value
        with pn.io.hold():
            if holder["aggregated"]:
                set_edge_input(factor or hexbin.default_width_factor(holder["extent"], holder["spacing"]))
            update_texts()

    def update_texts(*events):
        """Labels and hints that name what is analysed - hexagons or cells."""
        ds = holder["dataset"]
        if ds is None:
            return
        units = unit_word()
        largest = ds.largest_sample_size()
        where = "the largest sample" if len(ds.sample_ids) > 1 else "the sample"
        hex_step.visible = ds.is_spatial
        data_hint.object = (
            "" if ds.is_spatial else
            f"<b>Single-cell data</b> (no spatial coordinates): the viewer opens on its embeddings - "
            f"{', '.join(k for k in ds.adata.obsm.keys()) or 'none in the file yet; PCA / UMAP / t-SNE can be computed'} - "
            "with the same clustering, cell typing and differential expression.")
        if holder["aggregated"]:
            unit_info.object = ""
        else:
            unit_info.object = (
                f"{where.capitalize()} has {largest:,} cells (at most {hexbin.BINNING_THRESHOLD:,}): they're "
                "analysed one by one, no hexagons needed.")
        hex_box.visible = holder["aggregated"]
        scale_box.visible = ds.is_spatial
        update_scale_hint()
        hex_width_note.object = hexbin.width_note(holder["extent"], holder["spacing"], chosen_factor(),
                                                  holder["width_subject"])
        if holder["raw"]:
            normalize_checkbox.visible = True
            normalize_checkbox.name = f"Normalize each {unit_word(False)}'s total counts (normalize_total)"
            normalize_hint.object = ""
            normalize_tip.value = (
                f"Scales every {unit_word(False)} to the same total. Unticked, {units} with more counts look "
                "more expressed overall. log1p is applied either way."
                + (" Single spots stay raw counts." if holder["aggregated"] else ""))
        else:
            normalize_checkbox.visible = False
            normalize_hint.object = ("<code>.X</code> doesn't look like raw counts (it has fractional or negative "
                                     "values) - it's probably normalized already, so it's used as-is.")
        leiden_checkbox.name = f"Cluster the {units} with Leiden"
        typing_checkbox.name = ("Suggest a cell type for each cluster" if leiden_checkbox.value
                                else f"Suggest a cell type for each {unit_word(False)}")
        typing_tip.value = (
            "Scores a marker database's genes (with decoupler) and names the best match, or Unknown. "
            + ("Each cluster is compared with all the others. " if leiden_checkbox.value
               else f"Without a clustering, each {unit_word(False)} gets the type it scores highest for. ")
            + "A rough first guess - check it against known markers.")

    async def update_hex_filter_info(*events):
        """Previews the hexagon filter on the largest sample, while pooling into hexagons."""
        ds = holder["dataset"]
        factor = chosen_factor()
        if ds is None or factor is None:
            return
        largest = ds.largest_sample()
        # .X still holds the counts hexagons will sum, when opening.
        counts = ds.adata.X if holder["raw"] else None

        def prepare():
            ds.hex_binning(largest, factor)  # the slow part, the first time
            return ds.cell_totals(counts)

        if ds.has_hex_binning(largest, factor):
            totals = await asyncio.to_thread(prepare)
        else:
            async with busy.show("Sorting the spots into hexagons...", f"{len(ds.sample_indices(largest)):,} spots"):
                totals = await asyncio.to_thread(prepare)
        state.hex_filter.show(ds, largest, factor, totals)

    async def on_samples_change(*events):
        """Splits the samples as chosen, decides whether they're pooled into hexagons, and
        fills in the hexagon edge length giving about DEFAULT_HEXAGONS over the largest one."""
        ds = holder["dataset"]
        if ds is None:
            return

        def measure():
            # Calls can overlap (loading also restores the sample column, which lands here
            # too): one at a time, each with the column chosen by the time its turn comes.
            with ds.split_lock:
                col = None if sample_col_select.value == NO_SPLIT else sample_col_select.value
                ds.set_sample_column(col)
                if not ds.is_spatial:  # no positions to measure: never pooled into hexagons
                    return 0, (0.0, 0.0), 1.0
                largest = ds.largest_sample()
                return ds.largest_sample_size(), ds.sample_extent(largest), ds.sample_lattice(largest).spacing

        size, holder["extent"], holder["spacing"] = await asyncio.to_thread(measure)
        holder["aggregated"] = size > hexbin.BINNING_THRESHOLD
        holder["width_subject"] = "The largest sample" if len(ds.sample_ids) > 1 else "The sample"
        set_edge_input(hexbin.default_width_factor(holder["extent"], holder["spacing"]))
        update_texts()
        await update_hex_filter_info()

    async def on_leiden_toggle(event):
        leiden_resolution.visible = event.new
        update_visibility()

    async def on_typing_toggle(event):
        update_visibility()
        if event.new:
            try:  # fetch the marker database now (first time only) so the tissue list is filled in
                await typing.ensure_markers()
            except Exception as exc:
                open_status.object = f"**Cell typing unavailable:** {exc}"

    def update_visibility():
        typing_options.visible = typing_checkbox.value
        gene_filter_card.visible = leiden_checkbox.value or typing_checkbox.value
        update_texts()

    sample_col_select.param.watch(on_samples_change, "value")
    scale_input.param.watch(on_scale_change, "value")
    scale_unknown.param.watch(on_scale_change, "value")
    hex_width.param.watch(lambda e: update_texts(), "value")
    hex_width.param.watch(update_hex_filter_info, "value")
    leiden_checkbox.param.watch(on_leiden_toggle, "value")
    typing_checkbox.param.watch(on_typing_toggle, "value")

    async def on_load(event):
        entries = file_list.entries()
        if not entries:
            status.object = "_Please enter a file path._"
            return
        parts = []
        for path, name in entries:
            if not os.path.exists(path):
                status.object = f"**File not found:** `{path}`"
                return
            if xenium.is_xenium(path):  # the folder, also when its experiment.xenium was picked
                path = xenium.xenium_dir(path)
            elif os.path.isdir(path):
                status.object = (f"**Not a Xenium output folder:** `{path}` has no `{xenium.EXPERIMENT_FILE}`. "
                                 "Other data is opened as a file.")
                return
            parts.append((path, name))
        names = [n for _, n in parts]
        if len(parts) > 1 and len(set(names)) < len(names):
            dup = next(n for n in names if names.count(n) > 1)
            status.object = f"**Two files are both named “{dup}”:** give each sample its own name."
            return
        if len({os.path.abspath(p) for p, _ in parts}) < len(parts):
            status.object = "**The same file is listed twice.**"
            return
        steps.visible = pool_step.visible = False
        holder.update(header=None, spatial_key=None, layer=None, file_spatial=None, adata=None, key_chosen=False,
                      rds_X=None, parts=parts, lead=0, multi=None, hex_ids={}, sources=None)
        coords_select.disabled = layer_select.disabled = False
        status.object = ""
        title = "Loading file..." if len(parts) == 1 else f"Loading {len(parts)} files..."
        async with busy.show(title, parts[0][0] if len(parts) == 1 else ", ".join(names)):
            if len(parts) > 1:  # the first huge file leads: whether and how to pool is asked about it
                busy.step("Counting each file's spots")
                counts = [await asyncio.to_thread(_count_spots, p) for p, _ in parts]
                holder["lead"] = next((i for i, n in enumerate(counts)
                                       if n is not None and n > prepool.PREPOOL_THRESHOLD), 0)
            await _load(parts[holder["lead"]][0])

    async def _load(path: str):
        session_log.action(f"load: {path}")
        try:
            if xenium.is_xenium(path):
                busy.step("Reading the Xenium output folder")
                adata = await asyncio.to_thread(xenium.read_xenium, path, busy.step)
                raw = await asyncio.to_thread(clustering.looks_like_raw_counts, adata)
                await open_loaded(path, adata, raw)
                return
            n_spots = prepool.count_spots(path)
            if n_spots is not None and n_spots > prepool.PREPOOL_THRESHOLD:
                busy.step(f"Reading everything but the expression of the {n_spots:,} spots")
                header = await asyncio.to_thread(prepool.read_header, path)
                if coordinate_keys(header.adata):
                    await offer_pooling(header)
                    return
                # No positions to pool by: single-cell data, read whole.
                busy.step("Reading the .h5ad file")
                adata = await asyncio.to_thread(read_viewer_file, path)
                raw = await asyncio.to_thread(clustering.looks_like_raw_counts, adata)
                await open_loaded(path, adata, raw)
                return
            busy.step("Reading the Seurat .rds file" if is_rds(path) else "Reading the .h5ad file")
            adata = await asyncio.to_thread(read_viewer_file, path)
            raw = await asyncio.to_thread(clustering.looks_like_raw_counts, adata)
            if adata.n_obs > prepool.PREPOOL_THRESHOLD and coordinate_keys(adata):  # couldn't be told before reading it all
                await offer_pooling(prepool.FileHeader(path, adata, raw, whole=True))
                return
            await open_loaded(path, adata, raw)
        except Exception as exc:  # surface the error in the UI rather than crashing the app
            print_exception()
            status.object = f"**Failed to load:** {exc}"

    async def offer_pooling(header: prepool.FileHeader):
        """Shows the pooling step for a file of more than PREPOOL_THRESHOLD spots."""
        light = header.adata
        busy.step(f"Inspecting the {len(light.obs.columns)} obs columns")

        def categorical_columns():
            ds = Dataset(light)
            return [c for c in ds.field_options() if ds.classify(c).kind == "categorical"]

        cat_options = await asyncio.to_thread(categorical_columns)
        cached = ColorCache(header.path).get_sample_column()
        keys = coordinate_keys(light)
        layers = h5ad_layers(header.path)
        with pn.io.hold():
            pool_sample_select.options = [NO_SPLIT] + cat_options
            pool_sample_select.value = cached if cached in cat_options else NO_SPLIT
            pool_coords_select.options = keys
            pool_coords_select.value = guess_spatial_key(keys) or keys[0]
            pool_layer_select.options = [X_LAYER] + layers
            pool_layer_select.value = X_LAYER
            pool_layer_select.visible = bool(layers)
        holder["header"] = header
        update_pool_hint()
        others = len(holder["parts"]) - 1
        status.object = (f"**{light.n_obs:,} spots x {light.n_vars:,} genes** in `{header.path}` - "
                         + ("read whole, as this file can't be read piece by piece." if header.whole
                            else "too many to hold in memory, so the expression isn't read yet.")
                         + (f" The other {others} file(s) will be read the same way, with the choices below."
                            if others else ""))
        pool_step.visible = True

    def update_pool_hint(*events):
        header = holder["header"]
        if header is None:
            return
        col = None if pool_sample_select.value == NO_SPLIT else pool_sample_select.value
        obs = header.adata.obs
        largest = int(obs[col].value_counts().max()) if col is not None else header.adata.n_obs
        huge = largest > prepool.PREPOOL_THRESHOLD
        pool_checkbox.visible = huge
        where = "The largest sample" if col is not None else "The sample"
        pool_hint.object = (
            f"{where} has <b>{largest:,} spots</b> (over {prepool.PREPOOL_THRESHOLD:,}), too many for the "
            f"viewer. Pooling sums each hexagon's spots' counts as the file is read, and the hexagons then "
            f"stand in for the spots everywhere - the spots themselves aren't kept."
            if huge else
            f"{where} has {largest:,} spots (at most {prepool.PREPOOL_THRESHOLD:,}): no pooling needed, "
            f"the whole file will be read.")

    async def on_pool_continue(event):
        header = holder["header"]
        if header is None:
            return
        col = None if pool_sample_select.value == NO_SPLIT else pool_sample_select.value
        path, n_spots, pooled_from = header.path, header.adata.n_obs, None
        key = pool_coords_select.value
        layer = None if pool_layer_select.value == X_LAYER else pool_layer_select.value
        try:
            async with busy.show("Preparing the data...", path):
                if key != "spatial":  # the chosen positions are what's pooled (and shown)
                    header.adata.obsm["spatial"] = np.asarray(header.adata.obsm[key])[:, :2].astype(float)
                if layer != header.layer:
                    busy.step(f"Reading the layer '{layer}'" if layer else "Reading .X")
                    header.layer = layer
                    if header.whole:
                        header.adata.X = await asyncio.to_thread(read_h5ad_matrix, path, layer)
                        header.raw = await asyncio.to_thread(clustering.looks_like_raw_counts, header.adata)
                    else:
                        header.raw = await asyncio.to_thread(prepool.matrix_looks_raw, path, layer)
                holder["layer"] = layer
                if pool_checkbox.visible and pool_checkbox.value:
                    adata = await asyncio.to_thread(prepool.pool, header, col, report=busy.step)
                    holder["hex_ids"][path] = header.hex_id.astype(np.int32)
                    pooled_from = n_spots
                elif header.whole:
                    adata = header.adata
                else:
                    busy.step("Reading the .h5ad file")
                    adata = await asyncio.to_thread(read_viewer_file, path, layer)
                    if key != "spatial":
                        adata.obsm["spatial"] = np.asarray(adata.obsm[key])[:, :2].astype(float)
                holder.update(spatial_key="spatial", key_chosen=True)  # already moved to obsm['spatial']
                holder["header"] = None
                pool_step.visible = False
                pooling = pool_checkbox.visible and pool_checkbox.value

                def read_other(p):
                    """Another file, read as this one was: (AnnData, raw, spots pooled or None)."""
                    other = prepool.read_header(p)
                    if key not in other.adata.obsm:
                        raise ValueError(f"{os.path.basename(p)} has no adata.obsm['{key}'] (the coordinates chosen).")
                    if key != "spatial":
                        other.adata.obsm["spatial"] = np.asarray(other.adata.obsm[key])[:, :2].astype(float)
                    if layer is not None:
                        other.layer = layer
                        if other.whole:
                            other.adata.X = read_h5ad_matrix(p, layer)
                            other.raw = clustering.looks_like_raw_counts(other.adata)
                        else:
                            other.raw = prepool.matrix_looks_raw(p, layer)
                    n = other.adata.n_obs
                    if pooling:
                        within = col if col is not None and col in other.adata.obs else None
                        pooled = prepool.pool(other, within, report=busy.step)
                        holder["hex_ids"][p] = other.hex_id.astype(np.int32)
                        return pooled, other.raw, n
                    if other.whole:
                        return other.adata, other.raw, None
                    a = read_viewer_file(p, layer)
                    if key != "spatial":
                        a.obsm["spatial"] = np.asarray(a.obsm[key])[:, :2].astype(float)
                    return a, other.raw, None

                await open_loaded(path, adata, header.raw, sample_col=col, pooled_from=pooled_from,
                                  read_other=read_other)
        except Exception as exc:
            print_exception()
            status.object = f"**Failed to load:** {exc}"

    async def open_loaded(path: str, adata, raw: bool, sample_col: str | None = None,
                          pooled_from: int | None = None, read_other=None):
        """open_data on the file read - or, loading several, on all of them put together:
        the others read by `read_other` (path -> (AnnData, raw, spots pooled or None);
        by default read whole), each one sample named as given."""
        parts = holder["parts"]
        if len(parts) <= 1:
            holder["multi"] = None
            holder["sources"] = [LayerSource(path, adata.n_obs, adata.var_names.copy(), holder["hex_ids"].get(path))]
            await open_data(path, adata, raw, sample_col=sample_col, pooled_from=pooled_from)
            return

        def read_whole(p):
            a = read_viewer_file(p)
            return a, clustering.looks_like_raw_counts(a), None

        read_other = read_other or read_whole
        loaded, spots = [], pooled_from
        for i, (p, name) in enumerate(parts):
            if i == holder["lead"]:
                loaded.append((name, adata))
                continue
            busy.step(f"Reading {name} ({i + 1} of {len(parts)}): {p}")
            other, other_raw, n_pooled = await asyncio.to_thread(read_other, p)
            if other_raw != raw:
                have, want = ("raw counts", "normalized values") if other_raw else ("normalized values", "raw counts")
                raise ValueError(f"{name} holds {have}, but {parts[holder['lead']][1]} holds {want}: they "
                                 "can't be analysed together.")
            if n_pooled is not None:
                spots = (spots or 0) + n_pooled
            loaded.append((name, other))
        combined, col = await asyncio.to_thread(add_samples.concat_files, loaded, sample_col, busy.step)
        holder["multi"] = [(p, a.var_names.copy()) for (p, _), (_, a) in zip(parts, loaded)]
        holder["sources"] = [LayerSource(p, a.n_obs, a.var_names.copy(), holder["hex_ids"].get(p))
                             for (p, _), (_, a) in zip(parts, loaded)]
        del loaded, adata
        holder["adata"] = None  # a new AnnData: open_data takes it in
        await open_data(_multi_key(parts), combined, raw, sample_col=col, pooled_from=spots)

    async def open_data(path: str, adata, raw: bool, sample_col: str | None = None, pooled_from: int | None = None):
        """Sets up the steps for the loaded data (`sample_col`: the sample column already
        chosen on the pooling step, else the one remembered for the file; `pooled_from`: how
        many spots its hexagons were pooled from, if they were)."""
        if holder["adata"] is not adata:  # a newly read file (not the same one opened again)
            holder.update(path=path, adata=adata, file_spatial=adata.obsm.get("spatial"))
        holder["pooled_from"] = pooled_from
        # Where the positions come from (or none), and which matrix .X is.
        # obsm['spatial'] may be a copy of another key made here: only the file's own is offered.
        keys = [k for k in coordinate_keys(adata) if k != "spatial"]
        if holder["file_spatial"] is not None:
            keys.insert(0, "spatial")
        key = holder["spatial_key"]
        if not holder["key_chosen"] or (key is not None and key not in keys):
            holder["spatial_key"] = guess_spatial_key(keys)
            holder["key_chosen"] = True
        _use_coordinates(adata, holder["spatial_key"], holder["file_spatial"])
        multi = holder["multi"]
        if pooled_from:
            layers = []
        elif multi:  # layers every file has (none for .rds or Xenium)
            layers = [layer for layer in h5ad_layers(multi[0][0]) if all(layer in h5ad_layers(p) for p, _ in multi[1:])]
        else:
            layers = list(adata.layers.keys()) if is_rds(path) else h5ad_layers(path)
        holder["syncing"] = True
        try:
            with pn.io.hold():
                coords_select.options = keys + [NOT_SPATIAL]
                coords_select.value = holder["spatial_key"] or NOT_SPATIAL
                # Pooled hexagons summed one matrix already: no other to read.
                coords_select.disabled = coords_select.disabled or bool(pooled_from)
                layer_select.options = [X_LAYER] + layers
                layer_select.value = holder["layer"] or X_LAYER
                layer_select.visible = bool(layers)
        finally:
            holder["syncing"] = False

        ds = Dataset(adata, name=f"{len(multi)} files" if multi else os.path.basename(path))
        ds.color_cache = ColorCache(path)  # several files: their own cache, for that set of files
        ds.pooled_from = pooled_from
        ds.layer_sources = holder["sources"]
        normalize_checkbox.disabled = False
        typing.guess_species(adata.var_names)
        state.gene_filter.set_genes(adata.var_names)
        remember_folder_of(multi[0][0] if multi else path)
        holder["dataset"], holder["raw"] = ds, raw
        # The coordinates' scale: the user's earlier choice for this file and key, else the file's own.
        saved, um = ds.color_cache.get_scale(holder["spatial_key"])
        if saved:
            show_scale(um, "your earlier choice for this file" if um else "")
        else:
            show_scale(*scale_mod.detect(adata, holder["spatial_key"]))

        busy.step(f"Inspecting the {len(adata.obs.columns)} obs columns")

        def _classify_all_columns():
            for c in adata.obs.columns:
                ds.classify(c)  # warms the cache so field_options()/is-categorical checks below are cheap
            return ds.field_options()

        all_field_options = await asyncio.to_thread(_classify_all_columns)
        cat_options = [c for c in all_field_options if ds.classify(c).kind == "categorical"]
        with pn.io.hold():
            sample_col_select.options = [NO_SPLIT] + cat_options
            chosen = sample_col if sample_col is not None else ds.color_cache.get_sample_column()
            sample_col_select.value = chosen if chosen in cat_options else NO_SPLIT

        busy.step("Measuring the samples' spot spacing (for the suggested hexagon width)")
        await on_samples_change()

        source = f"{len(multi)} files ({', '.join(f'`{p}`' for p, _ in multi)})" if multi else f"`{path}`"
        status.object = (f"Loaded **{adata.n_obs:,} cells x {adata.n_vars:,} genes** from {source}"
                         + (f" (genes from the layer '{holder['layer']}')" if holder["layer"] else "")
                         + (f" - hexagons pooled from {pooled_from:,} spots." if pooled_from else ".")
                         + ("" if ds.is_spatial else " No spatial coordinates chosen: it opens as single-cell data."))
        steps.visible = True

    async def reopen(raw: bool | None = None):
        """Sets the steps up again on the same data, e.g. after another coordinates key or layer
        was chosen (keeping the sample column chosen)."""
        ds = holder["dataset"]
        if ds is None:
            return
        col = None if sample_col_select.value == NO_SPLIT else sample_col_select.value
        await open_data(holder["path"], holder["adata"], holder["raw"] if raw is None else raw,
                        sample_col=col, pooled_from=holder["pooled_from"])

    async def on_coords_change(event):
        key = None if event.new == NOT_SPATIAL else event.new
        # Async watchers run after the change that fired them - filling the picker in (syncing)
        # included - so a value already in use is no change.
        if holder["syncing"] or holder["adata"] is None or key == holder["spatial_key"]:
            return
        holder["spatial_key"] = key
        detail = "single-cell data, no positions" if event.new == NOT_SPATIAL else f"obsm['{event.new}']"
        async with busy.show("Using other coordinates...", detail):
            await reopen()

    async def on_layer_change(event):
        layer = None if event.new == X_LAYER else event.new
        if holder["syncing"] or holder["adata"] is None or layer == holder["layer"]:  # (see on_coords_change)
            return
        path, adata = holder["path"], holder["adata"]
        try:
            async with busy.show("Reading the gene expression...", f"layer '{layer}'" if layer else ".X"):
                if holder["multi"]:  # every file's layer, lined up with all the files' genes
                    multi = holder["multi"]

                    def read_all():
                        mats = []
                        for p, genes in multi:
                            busy.step(f"Reading {f'the layer {layer!r}' if layer else '.X'} of {p}")
                            mats.append(add_samples.lined_up_matrix(read_h5ad_matrix(p, layer), genes, adata.var_names))
                        if any(sp.issparse(m) for m in mats):
                            return sp.vstack([sp.csr_matrix(m) for m in mats], format="csr")
                        return np.vstack([np.asarray(m) for m in mats])

                    adata.X = await asyncio.to_thread(read_all)
                elif is_rds(path):
                    if holder.get("rds_X") is None:
                        holder["rds_X"] = adata.X
                    adata.X = adata.layers[layer] if layer else holder["rds_X"]
                else:
                    adata.X = await asyncio.to_thread(read_h5ad_matrix, path, layer)
                holder["layer"] = layer
                busy.step("Checking whether it holds raw counts")
                raw = await asyncio.to_thread(clustering.looks_like_raw_counts, adata)
                await reopen(raw)
        except Exception as exc:
            print_exception()
            status.object = f"**Couldn't read that layer:** {exc}"

    async def on_open(event):
        ds = holder["dataset"]
        if ds is None:
            return
        open_status.object = ""
        # Set first: normalizing and the hexagons both depend on the samples.
        sample_col = None if sample_col_select.value == NO_SPLIT else sample_col_select.value
        ds.set_sample_column(sample_col)
        ds.analysis_width = chosen_factor()
        ds.um_per_unit = holder["scale"] if ds.is_spatial else None
        if ds.color_cache is not None and ds.is_spatial:
            ds.color_cache.set_scale(holder["spatial_key"], holder["scale"])
        state.hex_filter.normalize = holder["raw"] and normalize_checkbox.value
        ds.hex_filter = state.hex_filter.value
        # Before anything reads the expression; only once, should opening be retried.
        if holder["raw"] and ds.counts is None:
            if ds.analysis_width is not None:
                # Spots this many are too sparse to normalize one by one: they stay raw
                # counts, and hexagons sum them before normalizing.
                ds.counts = ds.adata.X
            else:
                what = "normalize_total + log1p" if ds.hex_filter.normalize else "log1p"
                async with busy.show("Normalizing...", f"{ds.adata.n_obs:,} cells, {what}"):
                    ds.counts = await asyncio.to_thread(clustering.normalize_keeping_counts, ds.adata,
                                                        ds.hex_filter.normalize)
                ds.normalized_spots = True
        normalize_checkbox.disabled = ds.counts is not None
        # .X may now be normalized in place: reading another layer or re-measuring would start from that.
        coords_select.disabled = layer_select.disabled = ds.counts is not None
        gene_filter = state.gene_filter.value
        if "PC1" not in ds.signed_fields:  # once, should opening be retried
            units = "hexagons" if ds.analysis_width is not None else f"{ds.adata.n_obs:,} cells"
            try:
                async with busy.show("Computing principal components...", f"on the {units}, {gene_filter.describe()}"):
                    pcs = await asyncio.to_thread(clustering.add_principal_components, ds, report=busy.step,
                                                  gene_filter=gene_filter)
                for col in pcs:
                    ds.add_field(col)
            except Exception:  # nice to have: the viewer still opens without them
                print_exception()
        cc_cols = (cell_cycle.S_SCORE, cell_cycle.G2M_SCORE, cell_cycle.PHASE)
        if not any(c in ds.adata.obs.columns for c in cc_cols):  # the file's own scores are kept
            units = "hexagons" if ds.analysis_width is not None else f"{ds.adata.n_obs:,} cells"
            try:
                async with busy.show("Scoring the cell cycle...", f"on the {units} (S and G2M marker genes)"):
                    for col in await asyncio.to_thread(cell_cycle.score_cell_cycle, ds, report=busy.step):
                        ds.add_field(col)
            except ValueError as exc:  # e.g. a gene panel without the markers
                print(f"Cell-cycle scores skipped: {exc}")
            except Exception:  # nice to have: the viewer still opens without them
                print_exception()
        cluster_col = None
        if leiden_checkbox.value:
            hexes = ds.analysis_width is not None
            detail = ((f"on hexagons with {hex_width.value:g} {scale_mod.length_label(holder['scale'])} edges over the "
                       if hexes else "on all ")
                      + f"{ds.adata.n_obs:,} cells, " + gene_filter.describe())
            try:
                async with busy.show("Running Leiden clustering...", detail):
                    if hexes:
                        cluster_col, _ = await asyncio.to_thread(
                            clustering.run_leiden_on_hexbins, ds, ds.analysis_width,
                            leiden_resolution.value, report=busy.step, gene_filter=gene_filter,
                        )
                    else:
                        cluster_col = await asyncio.to_thread(
                            clustering.run_leiden, ds, leiden_resolution.value, report=busy.step,
                            gene_filter=gene_filter,
                        )
            except Exception as exc:
                print_exception()
                open_status.object = f"**Leiden clustering failed:** {exc}"
                return
            ds.add_field(cluster_col)
        if typing_checkbox.value:
            try:
                result = (await typing.annotate(ds, cluster_col, gene_filter) if cluster_col is not None
                          else await typing.annotate_units(ds, ds.analysis_width, gene_filter))
                ds.add_field(result.column)
                ds.add_field(result.confidence_column)
            except Exception as exc:
                print_exception()
                open_status.object = f"**Cell typing failed:** {exc}"
                return
        if not ds.is_spatial and embeddings.pca_key(ds.adata) is None:
            # Single-cell data opens on a PCA: made now if the file has none.
            try:
                async with busy.show("Computing a PCA...", f"{ds.adata.n_obs:,} cells, {gene_filter.describe()}"):
                    await asyncio.to_thread(embeddings.compute_pca, ds, report=busy.step,
                                            gene_filter=gene_filter)
            except Exception:  # nice to have: other embeddings can still be shown or computed
                print_exception()
        if ds.color_cache is not None:
            ds.color_cache.set_sample_column(sample_col)
        state.spatial = ds
        state.pathways_path = DEFAULT_PATHWAYS_PATH if os.path.exists(DEFAULT_PATHWAYS_PATH) else ""
        state.pathways = pathways_mod.load_pathways(state.pathways_path)
        async with busy.show("Opening the viewer...", f"{ds.adata.n_obs:,} cells in {len(ds.sample_ids)} sample(s)"):
            await busy.step_now("Measuring each sample's cell layout and drawing the first sample" if ds.is_spatial
                                else "Drawing the cells on their embedding")
            on_ready()

    load_btn.on_click(on_load)
    coords_select.param.watch(on_coords_change, "value")
    layer_select.param.watch(on_layer_change, "value")
    pool_sample_select.param.watch(update_pool_hint, "value")
    pool_btn.on_click(on_pool_continue)
    open_btn.on_click(on_open)

    window_btn, window_status = windows.new_window_controls(margin=(18, 5, 5, 5))
    return pn.Column(
        pn.Row(pn.pane.Markdown("# Spatial Transcriptomics Visualizer", margin=(0, 10)), window_btn,
               state.settings_dialog.button(margin=(18, 5, 5, 5)), margin=0),
        window_status,
        pn.Column(file_list.layout, pn.Row(load_btn, margin=(0, 10)), status, width=780, margin=0),
        pool_step,
        steps,
    )


def _count_spots(path: str) -> int | None:
    """How many spots a file has, if that can be told without reading it (prepool.count_spots)."""
    try:
        return None if xenium.is_xenium(path) else prepool.count_spots(path)
    except Exception:
        return None


def _multi_key(parts: list[tuple[str, str]]) -> str:
    """What several files loaded together are remembered under (ColorCache), whatever their order."""
    return "\n".join(sorted(os.path.abspath(p) for p, _ in parts))


def _use_coordinates(adata, key: str | None, file_spatial):
    """Puts the positions in obsm[`key`] (None: none - single-cell data) in obsm['spatial'],
    where the whole viewer reads them; the file's own obsm['spatial'] (`file_spatial`) is put
    back when that key is chosen again."""
    if key is None:
        adata.obsm.pop("spatial", None)
    elif key == "spatial":
        if file_spatial is not None:
            adata.obsm["spatial"] = file_spatial
    else:
        adata.obsm["spatial"] = np.asarray(adata.obsm[key])[:, :2].astype(float)
