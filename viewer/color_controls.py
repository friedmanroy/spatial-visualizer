"""Shared 'Field' / 'Gene & pathway & LR' coloring controls, used by the Spatial page.

The Gene & pathway & LR section mirrors the TNBC viewer's layout closely: one shared
Gene/Pathway mode for all three channels, each channel's controls stacked vertically
(not side by side) so they stay within the sidebar's width, with a per-channel Clear
button and a small local-vs-whole-dataset histogram under each channel's name.
"""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import panel as pn
from bokeh.models import PrintfTickFormatter

from . import background
from . import cellcomm
from . import colors as colors_mod
from . import fields as fields_mod
from . import histogram as histogram_mod
from . import hover
from . import lr_db
from . import pathways as pathways_mod
from . import themes
from .state import ALL_SAMPLES
from .tooltips import with_tooltip

GRAY = colors_mod.GRAY

_CHANNEL_LABEL_COLOR = {"R": "#ff4444", "G": "#44cc44", "B": "#4488ff"}
_CHANNEL_NAME = {"R": "Red", "G": "Green", "B": "Blue"}
#: width (px) of the colored "● Red" / "● Green" / "● Blue" label in front of each channel
_CHANNEL_LABEL_WIDTH = 62
#: small gray explanatory text used under headers and for summaries
HINT_STYLE = {"font-size": "12px", "color": "var(--sv-text-muted)", "line-height": "1.35"}
#: continuous fields are offered among the genes as "<name> (field)" - a suffix, so
#: typing the field's name in the search box finds it
_FIELD_SUFFIX = " (field)"
_PATHWAY_PROMPT = "Choose a pathway…"
_CELLCOMM_PROMPT = "or pick a pathway (all its pairs)"
#: the Gene & pathway & LR section's modes, by the key code uses for them
#: the name of the gene / pathway / ligand-receptor coloring mode, next to "Field"
EXPRESSION_MODE = "Gene & pathway & LR"
#: Cell-Cell neighborhoods: the toggle's labels -> cellcomm.Neighborhood kinds
_NBHD_KINDS = {"k nearest": "knn", "Radius (µm)": "radius"}
_DEFAULT_RADIUS_UM = 100.0
_EXPR_KINDS = {"Gene": "gene", "Pathway": "pathway", "Cell-Cell": "cellcomm"}
#: the four coloring choices shown, each with the expr_mode it stands for (Field: none)
_KINDS = {"Field": None, "Gene": "Gene", "Pathway": "Pathway", "LR": "Cell-Cell"}
#: how many of the most highly variable genes the gene dropdown offers
_N_DROPDOWN_GENES = 200
_DROPDOWN_PROMPT = f"or pick a continuous field / top-{_N_DROPDOWN_GENES} variable gene"
#: left inset shared by every top-level row in the sidebar, so fields/buttons/
#: checkboxes all start flush against the same edge instead of drifting per widget.
_INSET = 1
#: how many hexagon value arrays of other samples (for the histograms) are kept
_BIN_VALUES_CACHE_SIZE = 128
#: Side length (px) of each category's color swatch button, and the vertical space
#: (px) left between neighbouring swatches in the category list.
_SWATCH_SIZE = 18
_SWATCH_GAP = 8
#: Strips the browser's default frame/padding around a native <input type="color"> so
#: the chosen color fills the whole swatch button instead of a small inner rectangle.
#: The explicit size overrides Bokeh's own min-height for inputs, which otherwise keeps
#: the swatch tall regardless of the widget's `height`.
_SWATCH_CSS = f"""
:host {{ height: {_SWATCH_SIZE}px !important; min-height: 0 !important; }}
input[type="color"] {{
  padding: 0; border: 1px solid var(--sv-swatch-border); border-radius: 4px;
  width: {_SWATCH_SIZE}px !important; height: {_SWATCH_SIZE}px !important;
  min-height: 0 !important; cursor: pointer; background: none;
}}
input[type="color"]::-webkit-color-swatch-wrapper {{ padding: 0; }}
input[type="color"]::-webkit-color-swatch {{ border: none; border-radius: 3px; }}
input[type="color"]::-moz-color-swatch {{ border: none; border-radius: 3px; }}
"""


#: the color range slider is placed so its track spans the histogram's value axis
#: (Bokeh's slider track is inset by about this much (px) from the widget's edges)
_SLIDER_TRACK_INSET = 1
#: the histogram and the slider stretch to the right edge of the dropdown above them, which is
#: this far (px) from the sidebar's right edge: the gene dropdown, or the pathway one (which
#: has the clear button after it, and the description's (?) when there is one)
_RIGHT_EDGE_MARGIN = {"Gene": 2, "Pathway": 39, "Pathway with tooltip": 58}
_SLIDER_LEFT = _INSET + int(histogram_mod.AXIS_INSET_PX) - _SLIDER_TRACK_INSET
_SLIDER_INSET = int(histogram_mod.AXIS_INSET_PX) - _SLIDER_TRACK_INSET



def section_label(text: str) -> pn.pane.HTML:
    """Small bold heading above a group of controls (e.g. a toggle), so each group
    says what it's for."""
    return pn.pane.HTML(f"<b>{text}</b>", margin=(8, 5, 0, _INSET + 3), styles={"font-size": "13px"})


def keep_filled(*widgets):
    """Number inputs can be emptied (value None), which the code reading them doesn't
    expect: an emptied box gets its previous value back. Call right after creating the
    widgets, so this watcher runs before any other."""
    def restore(event):
        if event.new is None and event.old is not None:
            widget = event.obj
            widget.value = event.old
            # Panel doesn't echo a value back to the browser while it's handling that same
            # change from it, so the box would still look empty: re-send it on the next tick.
            doc = pn.state.curdoc
            if doc is not None and doc.session_context is not None:
                doc.add_next_tick_callback(lambda: widget.param.trigger("value"))

    for w in widgets:
        w.param.watch(restore, "value")


def _pathway_options(names: list[str]) -> dict[str, str]:
    return {_PATHWAY_PROMPT: "", **{n: n for n in names}}


class ColorControls:
    def __init__(self, get_dataset, get_pathways, on_change, get_active_indices=None, get_hex_width=None,
                 busy=None):
        self.get_dataset = get_dataset  # () -> Dataset | None
        # The app's BusyOverlay, put up while Cell-Cell scores are computed (if given).
        self.busy = busy
        self.get_pathways = get_pathways  # () -> dict
        self.on_change = on_change  # () -> None
        # () -> np.ndarray | None - positional indices, into the full dataset, of the
        # cells currently on screen (e.g. the active sample). None means "no subset,
        # everything shown" - skips the local-vs-global histogram overlay.
        self.get_active_indices = get_active_indices or (lambda: None)
        # () -> width (in cell spacings) of the hexagons drawn, or None: with hexagons
        # drawn, the histograms show the hexagons' values, as colored.
        self.get_hex_width = get_hex_width or (lambda: None)

        # Outline style: the active choice is filled, the others white - so which mode
        # is on can be read at a glance (two shades of blue were hard to tell apart).
        self.mode = pn.widgets.RadioButtonGroup(
            options=["Field", EXPRESSION_MODE], value="Field", button_type="primary",
            button_style="outline", sizing_mode="stretch_width", margin=(5, 5, 5, _INSET),
        )
        # What's shown: the one choice the user sees. `mode` and `expr_mode` above are kept
        # (hidden) as the state the rest of the code reads, and follow it.
        self._kind_setting = False
        self.kind = pn.widgets.RadioButtonGroup(
            options=list(_KINDS), value="Field", button_type="primary",
            button_style="outline", sizing_mode="stretch_width", margin=(5, 5, 5, _INSET),
        )
        self.field_select = pn.widgets.Select(
            name="Field", options=[], sizing_mode="stretch_width", margin=(5, 5, 0, _INSET),
        )
        self.select_all_btn = pn.widgets.Button(
            name="Select all", button_type="light", width=90, height=28, margin=(2, 2, 2, _INSET),
        )
        self.deselect_all_btn = pn.widgets.Button(
            name="Select none", button_type="light", width=90, height=28, margin=2,
        )
        self.field_header = pn.Column(
            pn.Row(self.select_all_btn, self.deselect_all_btn, margin=0), margin=0, sizing_mode="stretch_width",
        )
        # The category list is the one part of the sidebar that grows to fill the
        # remaining height, and it scrolls on its own (no nested scrollbars).
        self.value_picker_box = pn.Column(sizing_mode="stretch_both", margin=0)
        self._value_checkboxes: dict[str, pn.widgets.Checkbox] = {}
        self._value_rows: dict[str, pn.Row] = {}  # category -> its swatch + checkbox row
        # Fields with more than fields.CHECKBOX_MAX categories get this searchable
        # multi-select instead (empty = every category shown).
        self._multi: pn.widgets.MultiChoice | None = None
        # A continuous field's controls (one set, shown for whichever continuous field is chosen):
        # its palette, histogram, color range and whether values outside it are grayed out.
        self.palette_select = pn.widgets.Select(
            name="Palette", options=list(colors_mod.PALETTES), value=colors_mod.DEFAULT_PALETTE,
            sizing_mode="stretch_width", margin=(5, 5, 0, _INSET),
            description="The colors the field's values run through, low to high. Diverging palettes "
                        "are centered on 0 while the range is automatic. Remembered per field.",
        )
        self.palette_reverse = pn.widgets.Checkbox(name="Reverse", value=False, width=80, margin=(28, 5, 0, 8))
        self.palette_bar = pn.pane.HTML("", sizing_mode="stretch_width", height=12,
                                        margin=(6, _RIGHT_EDGE_MARGIN["Gene"], 2, _INSET))
        self.field_hist = pn.pane.HTML("", sizing_mode="stretch_width",
                                       margin=(0, _RIGHT_EDGE_MARGIN["Gene"], 0, _INSET))
        self.field_range = pn.widgets.RangeSlider(
            name="", show_value=False, start=0.0, end=1.0, value=(0.0, 1.0), step=0.01,
            format=PrintfTickFormatter(format="%.3g"), bar_color=themes.color("text-muted"), sizing_mode="stretch_width",
            margin=(0, _RIGHT_EDGE_MARGIN["Gene"] + _SLIDER_INSET, 4, _SLIDER_LEFT),
        )
        self.field_range_labels = pn.pane.HTML("", sizing_mode="stretch_width", height=16,
                                               margin=(0, _RIGHT_EDGE_MARGIN["Gene"] + _SLIDER_INSET, 0, _SLIDER_LEFT))
        self.field_range_reset = pn.widgets.Button(
            name="Automatic range", button_type="light", width=130, height=28, margin=(2, 5, 2, _INSET),
            description="Back to the automatic color range: the shown cells' 1st to 99th percentile",
        )
        self.only_in_range = pn.widgets.Checkbox(name="Only color values in this range", value=False,
                                                 margin=(8, 0, 0, _INSET + 3))
        only_row, _ = with_tooltip(self.only_in_range,
                                   "Cells outside the range are gray, and Gene & pathway & LR coloring is "
                                   "narrowed to the cells inside it too.")
        self.continuous_box = pn.Column(
            pn.Row(self.palette_select, self.palette_reverse, margin=0, sizing_mode="stretch_width"),
            self.palette_bar, self.field_hist, self.field_range_labels, self.field_range,
            self.field_range_reset, only_row, sizing_mode="stretch_width", margin=0,
        )
        # field -> {"range": (low, high) the user set or None (automatic)}
        self._continuous_state: dict[str, dict] = {}
        self._syncing_palette = False  # set while the palette widgets are filled in for a field
        # Other samples' hexagon values for the histograms: key -> (cell values used, bin values).
        self._bin_values_cache: dict = {}
        # bumped on every histogram update, so a background overlay for an older one is dropped
        self._hist_generation = 0
        # Rebuilding N checkbox/color-picker widgets from scratch is the expensive part
        # of switching fields (each one is its own Bokeh model that has to be created
        # and shipped to the browser) - caching the built picker per field means
        # switching back to an already-visited field is instant.
        self._value_picker_cache: dict[str, tuple] = {}

        self.expr_mode = pn.widgets.RadioButtonGroup(
            options=list(_EXPR_KINDS), value="Gene", button_type="primary", button_style="outline",
            sizing_mode="stretch_width", margin=(5, 5, 5, _INSET), visible=False,  # (follows `kind`)
        )
        self._build_cellcomm_controls()
        self.filter_note = pn.pane.HTML(
            "", visible=False, sizing_mode="stretch_width", margin=(0, 5, 6, _INSET),
            styles={**HINT_STYLE, "color": "var(--sv-note-text)", "background": "var(--sv-note-bg)",
                    "padding": "4px 6px", "border-radius": "4px"},
        )

        self.channel_widgets: dict[str, dict] = {}
        self._hold_fire = False  # set while several channels change at once (set_genes)
        channel_blocks = [self.expr_mode, self.filter_note, self.cellcomm_box]
        for label in ("R", "G", "B"):
            gene_input = pn.widgets.AutocompleteInput(
                name="", placeholder="Search any gene, e.g. Col1a1", sizing_mode="stretch_width",
                options=[], min_characters=2, restrict=True, case_sensitive=False, margin=(2, 2, 2, 2),
            )
            pathway_select = pn.widgets.Select(
                name="", options={_PATHWAY_PROMPT: ""}, value="", visible=False,
                sizing_mode="stretch_width", margin=(2, 2, 2, 2),
            )
            # Cell-Cell: a pair or pathway found by any of its genes or names, or a pathway
            # picked in the dropdown under it. The channel's value (a pair's name, or a
            # pathway) is kept in `cellcomm_value` - never drawn - which both mirror.
            cellcomm_value = pn.widgets.TextInput(value="")
            cellcomm_search = pn.widgets.AutocompleteInput(
                name="", placeholder="Search a gene, pair or pathway, e.g. Cxcr4", options=[], visible=False,
                min_characters=2, restrict=True, case_sensitive=False, search_strategy="includes",
                sizing_mode="stretch_width", margin=(2, 2, 2, 2),
            )
            cellcomm_select = pn.widgets.Select(
                name="", options={_CELLCOMM_PROMPT: ""}, value="", visible=False,
                sizing_mode="stretch_width", margin=(0, 2, 2, _CHANNEL_LABEL_WIDTH + _INSET + 2),
            )
            # Browsable alternative to searching: the most highly variable genes, most variable first.
            gene_dropdown = pn.widgets.Select(
                name="", options={_DROPDOWN_PROMPT: ""}, value="",
                sizing_mode="stretch_width", margin=(0, 2, 2, _CHANNEL_LABEL_WIDTH + _INSET + 2),
            )
            clear_btn = pn.widgets.Button(
                name="✕", button_type="light", width=32, height=32, margin=(2, 5, 2, 0),
                description=f"Clear the {_CHANNEL_NAME[label].lower()} channel",
            )
            info_pane = pn.pane.HTML("", visible=False, sizing_mode="stretch_width", margin=(0, 5, 0, _INSET))
            # (Fixed width: the color range slider under it lines up with its value axis.)
            hist_pane = pn.pane.HTML("", visible=False, sizing_mode="stretch_width",
                                     margin=(0, _RIGHT_EDGE_MARGIN["Gene"], 0, _INSET))
            # The values the channel's colors run between, on the histogram's axis: a lower
            # top for genes / pathways whose few high values would leave everything else
            # dim, or a bottom of 0 for pathway scores' values above it alone.
            range_slider = pn.widgets.RangeSlider(
                name="", show_value=False, start=0.0, end=1.0, value=(0.0, 1.0), step=0.01, visible=False,
                format=PrintfTickFormatter(format="%.3g"), bar_color=_CHANNEL_LABEL_COLOR[label],
                sizing_mode="stretch_width", margin=(0, _RIGHT_EDGE_MARGIN["Gene"] + _SLIDER_INSET, 4, _SLIDER_LEFT),
            )
            # The values the colors are clipped at, each above its handle.
            range_labels = pn.pane.HTML("", visible=False, sizing_mode="stretch_width", height=16,
                                        margin=(0, _RIGHT_EDGE_MARGIN["Gene"] + _SLIDER_INSET, 0, _SLIDER_LEFT))
            pathway_tip = pn.widgets.TooltipIcon(value=" ", visible=False, margin=(12, 0, 0, -2))
            self.channel_widgets[label] = dict(
                gene=gene_input, gene_dropdown=gene_dropdown, pathway=pathway_select, cellcomm=cellcomm_value, cellcomm_browse=cellcomm_select,
                cellcomm_search=cellcomm_search,
                info=info_pane, hist=hist_pane,
                range=range_slider, range_labels=range_labels, pathway_tip=pathway_tip,
                chosen_range=None,  # (low, high) the user set, else None: automatic
            )
            color = _CHANNEL_LABEL_COLOR[label]
            channel_label = pn.pane.HTML(
                f'<div style="color:{color};font-weight:bold;font-size:13px">'
                f'● {_CHANNEL_NAME[label]}</div>',
                width=_CHANNEL_LABEL_WIDTH, margin=(10, 0, 0, _INSET),
            )
            channel_blocks.append(
                pn.Column(
                    pn.Row(channel_label, gene_input, pathway_select, cellcomm_search, pathway_tip, clear_btn, margin=0,
                           sizing_mode="stretch_width"),
                    gene_dropdown,
                    cellcomm_select,
                    hist_pane,
                    range_labels,
                    range_slider,
                    info_pane,
                    margin=(0, 0, 6, 0),
                    sizing_mode="stretch_width",
                )
            )
            clear_btn.on_click(lambda e, lbl=label: self._clear_channel(lbl))
        self.gene_pathway_section = pn.Column(
            *channel_blocks, visible=False, scroll=True, sizing_mode="stretch_both", margin=0,
        )

        self.field_select.param.watch(self._on_field_change, "value")
        self.mode.param.watch(self._on_mode_change, "value")
        self.expr_mode.param.watch(self._on_expr_mode_change, "value")
        self.kind.param.watch(self._on_kind_change, "value")
        self.mode.param.watch(self._sync_kind, "value")
        self.expr_mode.param.watch(self._sync_kind, "value")
        self.palette_select.param.watch(self._on_palette_change, "value")
        self.palette_reverse.param.watch(self._on_palette_change, "value")
        self.field_range.param.watch(self._on_field_range_pick, "value_throttled")
        self.field_range.param.watch(lambda *e: self._update_field_range_labels(), ["value", "start", "end"])
        self.field_range_reset.on_click(self._on_field_range_reset)
        self.only_in_range.param.watch(self._fire, "value")
        self.select_all_btn.on_click(lambda e: self._set_all(True))
        self.deselect_all_btn.on_click(lambda e: self._set_all(False))
        for w in self.channel_widgets.values():
            # A new gene / pathway starts at its own full range (watched first: before recoloring).
            w["gene"].param.watch(lambda e, w=w: self._reset_range(w), "value")
            w["pathway"].param.watch(lambda e, w=w: self._reset_range(w), "value")
            w["gene"].param.watch(self._fire, "value")
            w["gene"].param.watch(lambda e, w=w: self._sync_dropdown(w), "value")
            w["gene_dropdown"].param.watch(lambda e, w=w: self._on_dropdown_pick(w, e.new), "value")
            w["pathway"].param.watch(self._fire, "value")
            w["cellcomm"].param.watch(lambda e, w=w: self._reset_range(w), "value")
            w["cellcomm"].param.watch(self._fire, "value")
            w["cellcomm"].param.watch(lambda e, w=w: self._sync_cellcomm_search(w), "value")
            w["cellcomm_browse"].param.watch(lambda e, w=w: self._on_cellcomm_browse(w, e.new), "value")
            w["cellcomm_search"].param.watch(lambda e, w=w: self._on_cellcomm_search(w, e.new), "value")
            w["range"].param.watch(lambda e, w=w: self._on_range_pick(w, e.new), "value_throttled")
            w["range"].param.watch(lambda *events, w=w: self._update_range_labels(w), ["value", "start", "end", "visible"])

        self.layout = pn.Column(
            section_label("Color cells by"),
            self.kind,
            self.field_select,
            self.field_header,
            self.value_picker_box,
            self.gene_pathway_section,
            sizing_mode="stretch_both",
            margin=0,
        )

    # -- Cell-Cell (ligand-receptor) coloring -------------------------------------------
    def _build_cellcomm_controls(self):
        """The Cell-Cell mode's shared controls (self.cellcomm_box): how pairs are scored
        and over which neighbors, and which species' pairs are offered."""
        self._lr_pairs: list[dict] = []  # the pairs available in the dataset's genes
        self._lr_species: str | None = None  # the species they're of
        self._lr_downloading: set[str] = set()
        # The search boxes' entries -> the channel values they stand for, and back.
        self._cc_by_label: dict[str, str] = {}
        self._cc_label_of: dict[str, str] = {}
        nbhd = cellcomm.Neighborhood()
        self.cc_method = pn.widgets.Select(
            name="Score", options=cellcomm.SCORES, value="geo_mean",
            sizing_mode="stretch_width", margin=(2, 5, 2, _INSET))
        self.cc_direction = pn.widgets.RadioButtonGroup(
            options=["Receiving", "Sending"], value="Receiving", button_type="primary", button_style="outline",
            sizing_mode="stretch_width", margin=(5, 5, 5, _INSET))
        self.cc_k = pn.widgets.IntInput(name="Neighbors (k)", value=nbhd.k, start=1, end=1000, step=1,
                                        width=110, margin=(2, 5, 2, _INSET))
        keep_filled(self.cc_k)
        # A radius in µm instead of k, offered when the coordinates' scale is known (and then the default).
        self.cc_nbhd = pn.widgets.RadioButtonGroup(
            options=list(_NBHD_KINDS), value="k nearest", button_type="primary", button_style="outline",
            visible=False, sizing_mode="stretch_width", margin=(5, 5, 5, _INSET))
        self.cc_radius = pn.widgets.FloatInput(name="Radius (µm)", value=_DEFAULT_RADIUS_UM, start=0.1, end=10000,
                                               step=5, width=110, visible=False, margin=(2, 5, 2, _INSET))
        keep_filled(self.cc_radius)
        self.cc_species = pn.widgets.Select(name="Species", options=list(cellcomm.SPECIES), value="Mouse",
                                            width=110, margin=(2, 5, 2, _INSET))
        self.cc_self = pn.widgets.Checkbox(name="Include the cell itself", value=nbhd.include_self,
                                           margin=(8, 5, 2, _INSET))
        self.cc_own = pn.widgets.IntInput(name="Own side: nearest", value=cellcomm.Settings().own_k, start=1,
                                          end=200, step=1, width=110, margin=(2, 5, 2, _INSET))
        keep_filled(self.cc_own)
        self.cc_status = pn.pane.HTML("", sizing_mode="stretch_width", margin=(0, 5, 6, _INSET), styles=HINT_STYLE)
        method_row, _ = with_tooltip(self.cc_method, cellcomm.SCORE_HELP, icon_top=30, sizing_mode="stretch_width")
        direction_row, _ = with_tooltip(
            self.cc_direction,
            "Receiving: a cell's own receptor, against the ligand of its neighbors. Sending: its own "
            "ligand, against the receptor of its neighbors.", sizing_mode="stretch_width")
        k_row, _ = with_tooltip(
            self.cc_k,
            "How many nearest cells - or, with hexagons drawn, nearest hexagons - make up each one's "
            "neighborhood. k hexagons cover more tissue than k cells. Each sample's cells only have "
            "neighbors in the same sample.", icon_top=30)
        nbhd_row, _ = with_tooltip(
            self.cc_nbhd,
            "Which cells (or hexagons) are a cell's neighbors: its k nearest, or every one whose center is "
            "within a distance in µm - the same reach whatever the density, for cells and hexagons alike.",
            sizing_mode="stretch_width")
        radius_row, _ = with_tooltip(
            self.cc_radius,
            f"Neighbors are the cells - or, with hexagons drawn, hexagon centers - this near. About "
            f"{_DEFAULT_RADIUS_UM:g} µm suits secreted signals; a cell diameter or two (10-20 µm) contact-"
            "dependent ones. One with no neighbors this near scores 0. Each sample's cells only have neighbors "
            "in the same sample.", icon_top=30)
        species_row, _ = with_tooltip(
            self.cc_species,
            "Which CellChatDB ligand-receptor pairs are offered, guessed from how the dataset's genes are "
            f"written. Each species' pairs are downloaded the first time they're needed ({lr_db.SOURCE_NOTE}) "
            "and kept in the cache folder.", icon_top=30)
        self_row, _ = with_tooltip(
            self.cc_self, "Counts each cell (or hexagon) among its own neighbors, so a cell expressing both "
            "the ligand and the receptor scores too (autocrine signaling).")
        own_row, _ = with_tooltip(
            self.cc_own,
            "How many of a cell's nearest cells (or hexagons), itself included, its own receptor - or, "
            "sending, ligand - is averaged over, subunit by subunit, before a complex's subunits are "
            "combined. 1: the cell alone, so a complex needs all its subunits detected in that cell - "
            "sparse in low-count data. Higher values fill that in, at the cost of single-cell detail.",
            icon_top=30)
        self.cellcomm_box = pn.Column(
            method_row, direction_row, nbhd_row, pn.Row(k_row, radius_row, species_row, margin=0),
            pn.Row(own_row, margin=0), self_row,
            self.cc_status,
            visible=False, sizing_mode="stretch_width", margin=0)
        for widget in (self.cc_method, self.cc_direction, self.cc_k, self.cc_self, self.cc_nbhd, self.cc_radius,
                       self.cc_own):
            widget.param.watch(self._on_cc_settings_change, "value")
        # (Only while Cell-Cell is shown: a pick elsewhere, e.g. a new dataset's guess, waits.)
        self.cc_species.param.watch(lambda e: self._expr_kind() == "cellcomm" and self._load_lr_pairs(), "value")

    def _expr_kind(self) -> str:
        """"gene", "pathway" or "cellcomm": what the channels show."""
        return _EXPR_KINDS[self.expr_mode.value]

    def _cc_by_radius(self) -> bool:
        """Whether neighborhoods are a radius in µm (only offered with a known scale)."""
        return self.cc_nbhd.visible and _NBHD_KINDS[self.cc_nbhd.value] == "radius"

    def _cc_settings(self) -> cellcomm.Settings:
        by_radius = self._cc_by_radius()
        return cellcomm.Settings(
            method=self.cc_method.value,
            direction="sending" if self.cc_direction.value == "Sending" else "receiving",
            neighborhood=cellcomm.Neighborhood(
                kind="radius" if by_radius else "knn", k=int(self.cc_k.value),
                radius_um=float(self.cc_radius.value) if by_radius else None,
                include_self=bool(self.cc_self.value)),
            own_k=int(self.cc_own.value))

    def _cc_neighborhood_text(self) -> str:
        return f"within {self.cc_radius.value:g} µm" if self._cc_by_radius() else f"{self.cc_k.value} neighbors"

    def _sync_cc_neighborhood(self):
        by_radius = self._cc_by_radius()
        self.cc_k.visible = not by_radius
        self.cc_radius.visible = by_radius

    def _on_cc_settings_change(self, event):
        with pn.io.hold():
            self.cc_direction.visible = self.cc_method.value != "niche"  # no direction to it
            self.cc_own.visible = self.cc_method.value != "niche"  # nor an own side
            self._sync_cc_neighborhood()
            for w in self.channel_widgets.values():
                self._reset_range(w)  # another score has its own range
            if self._expr_kind() == "cellcomm":
                self._fire()

    def _load_lr_pairs(self):
        """Offers the pairs of the chosen species found in the dataset's genes - downloading
        the species' CellChatDB in the background the first time."""
        dataset = self.get_dataset()
        species = self.cc_species.value
        if dataset is None or species == self._lr_species:
            return
        if lr_db.is_downloaded(species):
            self._set_lr_pairs(cellcomm.available_pairs(dataset, lr_db.load(species)), species)
            return
        self.cc_status.object = f"Downloading the {species.lower()} ligand–receptor pairs ({lr_db.SOURCE_NOTE})…"
        if species in self._lr_downloading:
            return
        self._lr_downloading.add(species)

        def done(pairs):
            self._lr_downloading.discard(species)
            if pairs is None:
                if self.cc_species.value == species:
                    self.cc_status.object = (
                        f"Couldn't download the {species.lower()} ligand–receptor pairs. Check the internet "
                        "connection, then pick the species again to retry.")
                return
            if self.cc_species.value == species:
                self._load_lr_pairs()

        background.run_later(lambda: lr_db.download(species), done)

    def _set_lr_pairs(self, pairs: list[dict], species: str):
        """Fills each channel's choices with `pairs`: the dropdown with their pathways (each
        all its pairs, summed), the search with those and every pair."""
        dataset = self.get_dataset()
        if species != self._lr_species and dataset is not None:
            # Pair names are the same in both species' databases, their genes aren't.
            dataset.cellcomm_cache.pop("cells", None)
            dataset.cellcomm_cache.pop("bins", None)
            self._bin_values_cache = {}
        self._lr_pairs, self._lr_species = pairs, species
        options = {_CELLCOMM_PROMPT: ""}
        by_pathway: dict[str, list[dict]] = {}
        for pair in pairs:
            by_pathway.setdefault(pair["pathway"], []).append(pair)
        for pathway, members in by_pathway.items():
            options[f"{pathway} ({len(members)} pair{'s' if len(members) > 1 else ''})"] = (
                cellcomm.PATHWAY_PREFIX + pathway)
        total = len(lr_db.load(species))
        self.cc_status.object = (
            f"{len(pairs)} of {total} {species.lower()} pairs ({len(by_pathway)} pathways) have all their "
            "genes in this dataset." if pairs else
            f"None of the {total} {species.lower()} pairs have all their genes in this dataset - "
            "is the species right?")
        # Search entries name the pathway with each pair, so typing a pathway lists its pairs
        # too, and typing a gene lists every pair it's in.
        self._cc_by_label = {}
        for pathway, members in by_pathway.items():
            self._cc_by_label[f"{pathway} pathway (all {len(members)} pairs)"] = cellcomm.PATHWAY_PREFIX + pathway
            for pair in members:
                label = f"{cellcomm.pair_label(pair)}  ·  {pathway}"
                self._cc_by_label[label if label not in self._cc_by_label else f"{label} ({pair['name']})"] = pair["name"]
        self._cc_label_of = {v: k for k, v in self._cc_by_label.items()}
        with pn.io.hold():
            for w in self.channel_widgets.values():
                if w["cellcomm"].value not in self._cc_label_of:
                    w["cellcomm"].value = ""
                w["cellcomm_browse"].options = options
                w["cellcomm_search"].options = list(self._cc_by_label)
                self._sync_cellcomm_search(w)
            if self._expr_kind() == "cellcomm":
                self._fire()

    def _on_cellcomm_search(self, w: dict, label: str):
        """A search pick (or a cleared box) sets the channel; the dropdown's watcher recolors."""
        value = self._cc_by_label.get(label, "") if label else ""
        if (value or not label) and w["cellcomm"].value != value:
            w["cellcomm"].value = value

    def _on_cellcomm_browse(self, w: dict, value: str):
        """A pathway picked in the dropdown sets the channel (its prompt, picked back, doesn't
        clear it: that's the ✕ button's job)."""
        if value and w["cellcomm"].value != value:
            w["cellcomm"].value = value

    def _sync_cellcomm_search(self, w: dict):
        """Mirrors the channel's pair / pathway in its search box, and a pathway in its
        dropdown (a single pair isn't in it: the dropdown goes back to its prompt)."""
        value = w["cellcomm"].value
        label = self._cc_label_of.get(value, "")
        if w["cellcomm_search"].value != label:
            w["cellcomm_search"].value = label
        browse = value if value in w["cellcomm_browse"].values else ""
        if w["cellcomm_browse"].value != browse:
            w["cellcomm_browse"].value = browse

    def _display_name(self, kind: str, name: str) -> str:
        """A channel's name as shown in tooltips and figures."""
        if kind != "cellcomm" or not name:
            return name
        if name.startswith(cellcomm.PATHWAY_PREFIX):
            return f"{name[len(cellcomm.PATHWAY_PREFIX):]} pathway"
        return name

    def channel_names(self) -> list[str]:
        """Each channel's gene / pathway / pair name ('' if unused), as shown."""
        kind = self._expr_kind()
        return [self._display_name(kind, w[kind].value.strip()) for w in self.channel_widgets.values()]

    def _bin_values(self, kind: str, dataset, name: str, values, idx, binning, mask, pathways):
        """Per-bin values of a channel, whichever the mode: see _bin_channel_values,
        _bin_pathway_values and cellcomm.bin_scores (which, scoring neighborhoods over
        every cell, ignores `mask`: the deselected cells are grayed out afterwards)."""
        if kind == "gene":
            return self._bin_channel_values(dataset, name, values, idx, binning, mask)
        if kind == "pathway":
            return self._bin_pathway_values(dataset, name, values, idx, binning, mask, pathways)
        return cellcomm.bin_scores(dataset, name, self._lr_pairs, values[2], idx, binning)

    def _show_cellcomm_info(self, w: dict):
        """Under a Cell-Cell channel: its pairs' genes; in its (?), the pathway's category."""
        chosen = cellcomm.resolve(w["cellcomm"].value, self._lr_pairs)
        categories = sorted({p["category"] for p in chosen if p.get("category")})
        w["pathway_tip"].value = (f"{chosen[0]['pathway']} - {', '.join(categories)}" if chosen and categories
                                  else " ")
        w["pathway_tip"].visible = bool(chosen and categories)
        self._align_to_dropdown(w, True)  # (under the browse dropdown, as under the gene one)
        lines = [f"{html.escape(cellcomm.pair_label(p))}" for p in chosen]
        w["info"].object = (
            f"<details style='font-size:10px;color:var(--sv-text-muted);margin:0 0 6px 0'>"
            f"<summary style='cursor:pointer'>Ligand → receptor ({len(chosen)})</summary>"
            f"<div style='margin-top:4px;font-family:monospace;line-height:1.4;"
            f"word-break:break-word'>{'<br>'.join(lines)}</div></details>")
        w["info"].visible = bool(chosen)

    def refresh_for_dataset(self):
        dataset = self.get_dataset()
        if dataset is None:
            return
        # Changing .options can make Panel auto-correct .value, which synchronously
        # re-enters our own watchers (e.g. redrawing the Bokeh plot) while the widget's
        # own property change is still being patched into the document - if the pane is
        # already attached to a live session document, that reentrant patch raises a
        # Bokeh "document lock" error. `pn.io.hold()` batches all of this into one patch.
        with pn.io.hold():
            self._value_picker_cache = {}  # a new/changed dataset invalidates cached pickers
            self._bin_values_cache = {}
            options = dataset.field_options()
            self.field_select.options = options
            if options and self.field_select.value not in options:
                self.field_select.value = options[0]
            else:
                self._rebuild_value_picker()
            pathway_names = sorted(self.get_pathways().keys())
            for w in self.channel_widgets.values():
                w["pathway"].options = _pathway_options(pathway_names)
            self.refresh_gene_suggestions()
            # A new dataset: its own genes decide which pairs are offered, and its gene
            # names which species is guessed.
            self._lr_species = None
            self.cc_species.value = cellcomm.guess_species(dataset.adata.var_names)
            # Neighborhoods by a radius in µm when the coordinates' scale is known.
            known = getattr(dataset, "um_per_unit", None) is not None
            self.cc_nbhd.visible = known
            self.cc_nbhd.value = "Radius (µm)" if known else "k nearest"
            self._sync_cc_neighborhood()
            if self._expr_kind() == "cellcomm":
                self._load_lr_pairs()

    def refresh_gene_suggestions(self):
        """Re-fills each channel's gene search options and dropdown (continuous fields,
        then the most variable genes) - e.g. after the background-gene filter
        (Dataset.gene_filter) changed, or a field was added."""
        dataset = self.get_dataset()
        if dataset is None:
            return
        fields = list(self._field_channels(dataset))
        search_options = list(dataset.adata.var_names) + fields
        dropdown_options = {_DROPDOWN_PROMPT: ""}
        dropdown_options.update({f: f for f in fields})
        dropdown_options.update({g: g for g in dataset.top_variable_genes(_N_DROPDOWN_GENES)})
        with pn.io.hold():
            for w in self.channel_widgets.values():
                w["gene"].options = search_options
                w["gene_dropdown"].options = dropdown_options
                self._sync_dropdown(w)

    # -- continuous fields shown like genes ----------------------------------------
    @staticmethod
    def _field_channels(dataset) -> dict[str, str]:
        """{"<name> (field)": obs column} for the continuous fields offered for coloring."""
        return {f"{c}{_FIELD_SUFFIX}": c for c in dataset.field_options()
                if dataset.classify(c).kind == "continuous"}

    @staticmethod
    def _field_column(dataset, name: str) -> str | None:
        """The obs column behind a "<name> (field)" channel entry, else None (a gene)."""
        if not name.endswith(_FIELD_SUFFIX):
            return None
        col = name[:-len(_FIELD_SUFFIX)]
        if col in dataset.adata.obs.columns and dataset.classify(col).kind == "continuous":
            return col
        return None

    def _channel_values(self, dataset, name: str) -> np.ndarray | None:
        """Per-cell values of a gene channel entry: a gene's expression, or a continuous
        field's values (NaN where missing)."""
        col = self._field_column(dataset, name)
        if col is None:
            return dataset.gene_values(name)
        return pd.to_numeric(dataset.adata.obs[col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)

    def _bin_channel_values(self, dataset, name: str, values: np.ndarray, idx: np.ndarray, binning, mask=None):
        """Per-bin values of a gene channel entry: a gene as Dataset.bin_gene_values makes
        it, a field as its cells' mean (over cells with a value, and in `mask` if given)."""
        if self._field_column(dataset, name) is None:
            return dataset.bin_gene_values(name, idx, binning, mask)
        has_value = np.isfinite(values[idx])
        return binning.mean(values[idx], has_value if mask is None else mask & has_value)

    @staticmethod
    def _pathway_values(dataset, name: str, pathways, binning):
        """What a pathway channel needs before binning: per-cell scores - or, for hexagons
        scored from their pooled counts (Dataset.pools_hexagons), just the pathway's genes,
        since the hexagons are scored themselves. None if too few genes match."""
        if binning is not None and dataset.pools_hexagons:
            return pathways_mod.pathway_genes(dataset, name, pathways)
        return pathways_mod.score_pathway(dataset, name, pathways)

    @staticmethod
    def _bin_pathway_values(dataset, name: str, values, idx, binning, mask, pathways):
        """Per-bin values of a pathway channel (see _pathway_values): each hexagon's score
        on its pooled profile, or its cells' mean score. A coarser display level's hexagons
        get their analysis hexagons' scores averaged (over their cells), rather than being
        pooled and scored again."""
        if isinstance(values, tuple):
            base = binning.base
            scores = pathways_mod.score_pathway_bins(dataset, name, pathways, idx, base or binning, mask)
            if base is None or scores is None:
                return scores
            per_cell = scores[base.cell_bin]
            scored = np.isfinite(per_cell)
            return binning.mean(per_cell, scored if mask is None else scored & mask)
        return binning.mean(values[idx], mask)

    def refresh_field_options(self, changed_field: str, select: bool = False):
        """Re-reads the field list after an obs column was added/recomputed (e.g. Leiden),
        optionally switching to Field mode and coloring by that column."""
        dataset = self.get_dataset()
        if dataset is None:
            return
        with pn.io.hold():
            self._value_picker_cache.pop(changed_field, None)  # its categories may have changed
            self.field_select.options = dataset.field_options()
            self.refresh_gene_suggestions()  # a continuous field can go in a gene channel too
            if select:
                self.mode.value = "Field"
            if select and self.field_select.value != changed_field:
                self.field_select.value = changed_field  # its watcher rebuilds + recolors
            elif self.field_select.value == changed_field:
                self._rebuild_value_picker()
                self._fire()

    def refresh_pathway_options(self, changed_name: str | None = None):
        """Re-reads the pathway list after the Pathways tab added/changed/removed one,
        recoloring if a channel is showing the pathway that changed."""
        pathway_names = sorted(self.get_pathways().keys())
        with pn.io.hold():
            for w in self.channel_widgets.values():
                if w["pathway"].value not in pathway_names:
                    w["pathway"].value = ""
                w["pathway"].options = _pathway_options(pathway_names)
            if changed_name and any(w["pathway"].value == changed_name for w in self.channel_widgets.values()):
                self._fire()

    def _on_mode_change(self, event):
        # Several widget properties change here, each of which can synchronously
        # re-enter our own watchers (rebuilding the value picker, redrawing the plot).
        # Once this pane is attached to a live session document, an unheld nested
        # document patch like that raises a Bokeh document-lock error - pn.io.hold()
        # batches everything below into a single patch instead.
        with pn.io.hold():
            field_mode = event.new == "Field"
            self.field_select.visible = field_mode
            self.field_header.visible = field_mode and not self._is_continuous()
            self.value_picker_box.visible = field_mode
            self.gene_pathway_section.visible = not field_mode
            self._fire()

    def _on_kind_change(self, event):
        """The four-way choice: sets `expr_mode` then `mode`, recoloring once."""
        self._kind_setting = True  # (so _sync_kind doesn't answer the half-way state)
        try:
            if event.new == "Field":
                self.mode.value = "Field"
                return
            expr = _KINDS[event.new]
            with pn.io.hold():
                if self.mode.value == "Field":  # both change: recolor only after the second
                    self._hold_fire = True
                    try:
                        self.expr_mode.value = expr
                    finally:
                        self._hold_fire = False
                    self.mode.value = EXPRESSION_MODE
                else:
                    self.expr_mode.value = expr
        finally:
            self._kind_setting = False

    def _sync_kind(self, *events):
        """`mode` / `expr_mode` set by code (e.g. coloring by a region's top genes): the
        four-way choice shows it."""
        if self._kind_setting:
            return
        kind = "Field" if self.mode.value == "Field" else next(
            k for k, v in _KINDS.items() if v == self.expr_mode.value)
        if self.kind.value != kind:
            self.kind.value = kind

    def _on_expr_mode_change(self, event):
        with pn.io.hold():
            kind = _EXPR_KINDS[event.new]
            is_gene = kind == "gene"
            for w in self.channel_widgets.values():
                w["gene"].visible = is_gene
                w["gene_dropdown"].visible = is_gene
                w["pathway"].visible = kind == "pathway"
                w["cellcomm_browse"].visible = kind == "cellcomm"
                w["cellcomm_search"].visible = kind == "cellcomm"
            self.cellcomm_box.visible = kind == "cellcomm"
            if kind == "cellcomm":
                self._load_lr_pairs()
            for w in self.channel_widgets.values():
                w["pathway_tip"].visible = kind == "pathway" and bool(w["pathway"].value)
                self._align_to_dropdown(w, kind != "pathway")
            self._fire()

    def _on_dropdown_pick(self, w: dict, gene: str):
        # Only push a real pick into the search box; the gene box's own watcher
        # does the recoloring, so the dropdown never fires on its own.
        if gene and w["gene"].value != gene:
            w["gene"].value = gene

    def _sync_dropdown(self, w: dict):
        """Mirrors the searched gene in the dropdown (or resets it to the prompt)."""
        dataset = self.get_dataset()
        gene = w["gene"].value.strip()
        matched = None
        if dataset is not None and gene:
            matched = gene if self._field_column(dataset, gene) is not None else dataset.match_gene(gene)
        w["gene_dropdown"].value = matched if matched in w["gene_dropdown"].values else ""

    def _reset_range(self, w: dict):
        """Back to the automatic color range (a new gene / pathway has its own values)."""
        w["chosen_range"] = None

    def _on_range_pick(self, w: dict, value):
        # A handle dropped next to 0 is put on it: 0 is where pathway scores change color,
        # and hard to hit exactly by dragging.
        near = 2 * w["range"].step
        low, high = (0.0 if abs(v) <= near else float(v) for v in value)
        w["chosen_range"] = (low, high)
        if (low, high) != tuple(value):
            w["range"].value = (low, high)
        self._fire()

    @staticmethod
    def _align_to_dropdown(w: dict, is_gene: bool):
        """Ends the channel's histogram and slider where the dropdown above them ends."""
        right = _RIGHT_EDGE_MARGIN["Gene" if is_gene else
                                   "Pathway with tooltip" if w["pathway_tip"].visible else "Pathway"]
        w["hist"].margin = (0, right, 0, _INSET)
        w["range"].margin = (0, right + _SLIDER_INSET, 4, _SLIDER_LEFT)
        w["range_labels"].margin = (0, right + _SLIDER_INSET, 0, _SLIDER_LEFT)

    @staticmethod
    def _update_range_labels(w: dict):
        """Puts the slider's two values above its handles."""
        slider, labels = w["range"], w["range_labels"]
        labels.visible = slider.visible
        if not slider.visible:
            return
        span = (slider.end - slider.start) or 1.0
        # (This pane has the slider's width and margins, so a fraction of its width is
        # where a handle sits.)
        spans = []
        for v in slider.value:
            x = 100 * min(max((v - slider.start) / span, 0.0), 1.0)
            spans.append(f'<span style="position:absolute;left:{x:.2f}%;transform:translateX(-50%);'
                         f'font-size:11px;color:var(--sv-text);white-space:nowrap">{v:.3g}</span>')
        labels.object = f'<div style="position:relative;height:16px">{"".join(spans)}</div>'

    def _chosen_ranges(self) -> dict:
        return {label: w["chosen_range"] for label, w in self.channel_widgets.items()}

    @staticmethod
    def _set_slider(slider, start: float, end: float, value, chosen: bool):
        """The slider's bounds and handles at once: a range the user `chosen` widens the
        bounds to fit, any other is cut to them. Setting them doesn't recolor: only
        dragging does (value_throttled)."""
        if end <= start:
            end = start + 1.0
        low, high = value
        if chosen:
            start, end = min(start, low), max(end, high)
        else:
            low, high = min(max(low, start), end), min(max(high, start), end)
        slider.param.update(start=start, end=end, step=(end - start) / 200, value=(low, high))

    def _show_ranges(self, used: dict):
        """Each channel's slider handles at the range it's colored over (the automatic one
        unless the user picked one)."""
        for label, w in self.channel_widgets.items():
            if label in used:
                slider = w["range"]
                self._set_slider(slider, slider.start, slider.end, used[label], w["chosen_range"] is not None)

    def _clear_channel(self, label: str):
        with pn.io.hold():
            w = self.channel_widgets[label]
            w["gene"].value = ""
            w["pathway"].value = ""
            w["cellcomm"].value = ""

    def _on_field_change(self, event):
        with pn.io.hold():
            self._rebuild_value_picker()
            self._fire()

    def _rebuild_value_picker(self):
        dataset = self.get_dataset()
        field = self.field_select.value
        if dataset is None or not field:
            self._value_checkboxes = {}
            self._multi = None
            self.value_picker_box[:] = []
            return

        cached = self._value_picker_cache.get(field)
        if cached is not None and dataset.classify(field).kind != "continuous":
            widget, checkboxes, rows, multi = cached
            self._value_checkboxes = checkboxes
            self._value_rows = rows
            self._multi = multi
            self._show_select_buttons()
            self.value_picker_box[:] = [widget]
            self.update_category_counts()
            return

        spec = dataset.classify(field)
        self._value_checkboxes = {}
        rows = {}
        if spec.kind == "continuous":
            self._multi = None
            self._value_rows = {}
            self._show_continuous(dataset, field)
            return
        if len(spec.categories) > fields_mod.CHECKBOX_MAX:
            # A checkbox + color swatch each would be thousands of widgets: a searchable
            # multi-select of the categories to show instead (their colors stay the defaults).
            self._multi = pn.widgets.MultiChoice(
                name="Show only these (type to search; empty = all)", options=list(spec.categories),
                value=[], sizing_mode="stretch_width", margin=(5, 5, 5, _INSET),
            )
            self._multi.param.watch(self._fire, "value")
            widget = pn.Column(self._multi, sizing_mode="stretch_width", margin=0)
            self._value_rows = rows
            self._value_picker_cache[field] = (widget, self._value_checkboxes, rows, self._multi)
            self._show_select_buttons()
            self.value_picker_box[:] = [widget]
            self.update_category_counts()
            return
        self._multi = None
        self._show_select_buttons()
        for cat in spec.categories:
            color = spec.colors.get(cat, GRAY)
            # The swatch itself *is* the color control - clicking it opens the
            # browser's native color wheel, no separate widget needed.
            picker = pn.widgets.ColorPicker(
                value=color, name="", width=_SWATCH_SIZE, height=_SWATCH_SIZE,
                margin=(_SWATCH_GAP // 2, 8, _SWATCH_GAP // 2, _INSET + 3),
                stylesheets=[_SWATCH_CSS],
            )
            picker.param.watch(lambda e, s=spec, f=field, c=cat: self._on_color_change(s, f, c, e.new), "value")
            cb = pn.widgets.Checkbox(
                name=cat, value=True, margin=(_SWATCH_GAP // 2, 5, _SWATCH_GAP // 2, 0),
            )
            cb.param.watch(self._fire, "value")
            rows[cat] = pn.Row(picker, cb, margin=0)
            self._value_checkboxes[cat] = cb
        self._value_rows = rows
        widget = pn.Column(*rows.values(), scroll=True, sizing_mode="stretch_both", margin=0)

        self._value_picker_cache[field] = (widget, self._value_checkboxes, rows, None)
        self.value_picker_box[:] = [widget]
        self.update_category_counts()

    def _show_select_buttons(self):
        """Select all / none only apply to the checkbox list (empty already means all)."""
        self.select_all_btn.visible = self.deselect_all_btn.visible = self._multi is None
        self.field_header.visible = self.mode.value == "Field"

    # -- continuous fields ---------------------------------------------------------------
    def _is_continuous(self, dataset=None) -> bool:
        dataset = dataset or self.get_dataset()
        field = self.field_select.value
        return bool(dataset is not None and field and dataset.classify(field).kind == "continuous")

    def _show_continuous(self, dataset, field: str):
        """Shows the continuous field controls, filled in for `field`."""
        saved = dataset.color_cache.get_palette(field) if dataset.color_cache is not None else None
        name, reverse = saved or (colors_mod.DEFAULT_PALETTE, False)
        self._syncing_palette = True
        try:
            self.palette_select.value = name if name in colors_mod.PALETTES else colors_mod.DEFAULT_PALETTE
            self.palette_reverse.value = reverse
        finally:
            self._syncing_palette = False
        self._continuous_state.setdefault(field, {"range": None})
        self._update_palette_bar()
        self.select_all_btn.visible = self.deselect_all_btn.visible = False
        self.field_header.visible = False
        self.value_picker_box[:] = [self.continuous_box]

    def _palette(self) -> tuple[str, bool]:
        return self.palette_select.value, self.palette_reverse.value

    def _update_palette_bar(self):
        stops = colors_mod.palette_hex(*self._palette())[::16]
        self.palette_bar.object = (f'<div style="height:10px;border-radius:2px;'
                                   f'background:linear-gradient(to right,{",".join(stops)})"></div>')

    def _on_palette_change(self, event):
        if self._syncing_palette:
            return
        dataset, field = self.get_dataset(), self.field_select.value
        if dataset is not None and field and dataset.color_cache is not None:
            dataset.color_cache.set_palette(field, *self._palette())
        self._update_palette_bar()
        self._fire()

    def _on_field_range_pick(self, event):
        state = self._continuous_state.get(self.field_select.value)
        if state is not None:
            state["range"] = tuple(float(v) for v in event.new)
            self._fire()

    def _on_field_range_reset(self, event):
        state = self._continuous_state.get(self.field_select.value)
        if state is not None and state["range"] is not None:
            state["range"] = None
            self._fire()

    def _update_field_range_labels(self):
        self._update_range_labels({"range": self.field_range, "range_labels": self.field_range_labels})

    def continuous_range(self, dataset, spec) -> tuple[float, float]:
        """The current continuous field's color range: the one set, else the automatic one
        over the cells shown (colors.continuous_range)."""
        chosen = self._continuous_state.get(spec.name, {}).get("range")
        if chosen is not None:
            return chosen
        idx = self.get_active_indices()
        values = spec.values if idx is None else spec.values[idx]
        return colors_mod.continuous_range(values, self.palette_select.value in colors_mod.DIVERGING)

    def _continuous_filter(self) -> tuple[str, float, float] | None:
        """(field, low, high) when only a continuous field's values in its range are colored."""
        dataset = self.get_dataset()
        if not self.only_in_range.value or not self._is_continuous(dataset):
            return None
        spec = dataset.classify(self.field_select.value)
        return (spec.name, *self.continuous_range(dataset, spec))

    def _continuous_values(self, dataset, spec, idx, binning) -> np.ndarray:
        """What's colored for a continuous field: each drawn cell's value, or each bin's mean
        over its cells with a value (only those in the range, if just those are colored)."""
        values = spec.values if idx is None else spec.values[idx]
        if binning is None:
            return values
        use = np.isfinite(values)
        f = self._continuous_filter()
        if f is not None:
            use &= (values >= f[1]) & (values <= f[2])
        return binning.mean(values, use)

    def _continuous_colors(self, dataset, spec, idx, binning, histograms: bool = True) -> np.ndarray:
        drawn = self._continuous_values(dataset, spec, idx, binning)
        low, high = self.continuous_range(dataset, spec)
        shown = None
        if self.only_in_range.value:
            shown = (drawn >= low) & (drawn <= high)
        if binning is not None:
            shown = dataset.kept_bins(idx, binning) if shown is None else shown & dataset.kept_bins(idx, binning)
        if histograms:  # (the main drawing, not the zoomed-in layer)
            self._show_field_histogram(dataset, spec, drawn, binning is not None, (low, high))
        return colors_mod.continuous_colors(drawn, low, high, colors_mod.palette_lut(*self._palette()), shown)

    def _show_field_histogram(self, dataset, spec, drawn, binned: bool, used: tuple[float, float]):
        """The continuous field's histogram (the drawn cells or bins, over all cells when one
        sample's cells are drawn) and its range slider's handles at `used`."""
        local = drawn[np.isfinite(drawn)]
        active = self.get_active_indices()
        overall = None
        if not binned and active is not None:
            overall = spec.values[np.isfinite(spec.values)]
        if not local.size:
            self.field_hist.object = ""
            return
        start, end = histogram_mod.value_bounds(local, overall)
        chosen = self._continuous_state.get(spec.name, {}).get("range") is not None
        self._set_slider(self.field_range, start, end, used, chosen)
        what = "hexagons (mean of their cells)" if binned else ("this sample" if active is not None else "all cells")
        ink = themes.color("text-muted")
        caption = (f'<span style="color:{ink}">■</span> {what} &nbsp; <span style="color:#9e9e9e">■</span> all cells'
                   if overall is not None else f"distribution across {what}")
        self.field_hist.object = (histogram_mod.render_histogram(local, overall, ink)
                                  + f'<div style="font-size:11px;color:var(--sv-text-muted);margin:-2px 0 2px 0">{caption}</div>')

    def update_category_counts(self):
        """Puts each category's cell count - among the cells currently shown (e.g. the
        active sample) - next to its name."""
        dataset = self.get_dataset()
        field = self.field_select.value
        if dataset is None or not field or (not self._value_checkboxes and self._multi is None):
            return
        spec = dataset.classify(field)
        active_idx = self.get_active_indices()
        codes = spec.codes if active_idx is None else spec.codes[active_idx]
        counts = np.bincount(codes[codes >= 0], minlength=len(spec.categories))
        with pn.io.hold():
            for cat, count in zip(spec.categories, counts):
                if cat in self._value_checkboxes:
                    self._value_checkboxes[cat].name = f"{cat}  ({count:,})"
            # Categories: biggest first (stable, so ties keep their natural order).
            # Value ranges of a continuous field keep their natural low-to-high order.
            if spec.kind == "categorical" and self._multi is None:
                order = np.argsort(-counts, kind="stable")
                rows = [self._value_rows[spec.categories[i]] for i in order]
                if self.value_picker_box.objects:
                    self.value_picker_box[0].objects = rows

    def _on_color_change(self, spec, field: str, category: str, new_color: str):
        spec.colors[category] = new_color
        dataset = self.get_dataset()
        if dataset is not None and dataset.color_cache is not None:
            dataset.color_cache.set_color(field, category, new_color)
        self._fire()

    def _set_all(self, value: bool):
        with pn.io.hold():
            if self._multi is not None:
                self._multi.value = []  # empty = all shown
            for cb in self._value_checkboxes.values():
                cb.value = value

    def active_labels(self) -> set:
        """The current field's selected categories (value ranges)."""
        return self._active_labels()

    def _active_labels(self) -> set:
        if self._multi is not None:
            return set(self._multi.value) or set(self._multi.options)
        return {cat for cat, cb in self._value_checkboxes.items() if cb.value}

    def _n_categories(self) -> int:
        return len(self._multi.options) if self._multi is not None else len(self._value_checkboxes)

    def in_gene_view(self) -> bool:
        return self.mode.value == EXPRESSION_MODE and self.expr_mode.value == "Gene"

    def set_genes(self, genes: list[str]):
        """Puts `genes` in the red, green and blue channels (in that order), recoloring once.
        Channels beyond the given genes are cleared, so no earlier gene lingers."""
        self._hold_fire = True
        try:
            for i, w in enumerate(self.channel_widgets.values()):
                w["gene"].value = genes[i] if i < len(genes) else ""
        finally:
            self._hold_fire = False
        self._fire()

    def _fire(self, *events):
        if self._hold_fire:
            return
        pending = self._cellcomm_pending()
        doc = pn.state.curdoc
        if pending and self.busy is not None and doc is not None and doc.session_context is not None:
            # Scoring neighborhoods can take a while: the overlay goes up first, then the
            # recolor computes them (on the event loop, like any recolor).
            async def recolor_busy():
                async with self.busy.show("Scoring ligand–receptor neighborhoods...",
                                          f"{', '.join(pending)} · {self._cc_neighborhood_text()}"):
                    with pn.io.hold():
                        self.on_change()

            doc.add_next_tick_callback(recolor_busy)
            return
        with pn.io.hold():
            self.on_change()

    def _cellcomm_pending(self) -> list[str]:
        """The Cell-Cell channels (as shown) whose scores aren't computed yet - roughly, for
        hexagons: any sample's hexagons of the same settings count as computed."""
        dataset = self.get_dataset()
        if dataset is None or self.mode.value == "Field" or self._expr_kind() != "cellcomm":
            return []
        settings, binned = self._cc_settings(), self.get_hex_width() is not None
        return [self._display_name("cellcomm", w["cellcomm"].value) for w in self.channel_widgets.values()
                if w["cellcomm"].value
                and not cellcomm.is_cached(dataset, w["cellcomm"].value, settings, binned)]

    def compute_colors(self, idx: np.ndarray | None = None, binning=None, histograms: bool = True) -> np.ndarray:
        """Packed colors (see colors.pack_rgb) for every cell, or just the cells `idx`
        (e.g. a sample's) - or, given those cells' hexbin.HexBinning, for every bin: the
        bin's gene/pathway value, or its most common category among the selected ones.
        Gene / pathway colors are scaled over what is colored (those cells, or bins).
        `histograms`: also redraw the channels' histograms (from what's colored)."""
        dataset = self.get_dataset()
        if dataset is None:
            return np.array([], dtype=np.uint32)
        if self.mode.value == "Field":
            return self._field_colors(dataset, idx, binning, histograms)
        return self._expression_colors(dataset, idx, binning, self._expression(dataset, idx, binning), histograms)

    def render(self, idx: np.ndarray | None = None, binning=None, with_counts: bool = False,
               histograms: bool = True):
        """(compute_colors(idx, binning, histograms), *hover_data(idx, binning), has_counts(idx,
        binning) if `with_counts` else None) - with the gene / pathway channels computed once for all."""
        dataset = self.get_dataset()
        if dataset is None:
            return self.compute_colors(idx, binning), *self.hover_data(idx, binning), None
        if self.mode.value == "Field":
            return (self.compute_colors(idx, binning, histograms), *self.hover_data(idx, binning),
                    self.has_counts(idx, binning) if with_counts else None)
        ex = self._expression(dataset, idx, binning)
        return (self._expression_colors(dataset, idx, binning, ex, histograms),
                *self._expression_hover(binning, ex),
                self.has_counts(idx, binning, ex) if with_counts else None)

    def has_counts(self, idx: np.ndarray | None = None, binning=None, ex: dict | None = None) -> np.ndarray:
        """Per drawn cell (of `idx`, or all) or bin of `binning`: does it have counts for
        what's shown? In the Gene view, a nonzero value for at least one gene shown
        (continuous fields in a channel aren't counts, so they don't decide); otherwise - the
        Field or Pathway view, or only fields in the channels - any counts at all. A NaN
        value (a bin without a cell of the selected categories) counts as having some, so
        such bins stay drawn, gray."""
        dataset = self.get_dataset()
        if self.mode.value != "Field" and self.expr_mode.value == "Gene":
            if ex is None:
                ex = self._expression(dataset, idx, binning)
            genes = [ex["drawn"][label] for label in self.channel_widgets
                     if ex["drawn"][label] is not None and self._field_column(dataset, ex["names"][label]) is None]
            if genes:
                out = np.zeros(len(genes[0]), dtype=bool)
                for values in genes:
                    out |= np.asarray(values) != 0  # NaN != 0
                return out
        totals = dataset.spot_totals()
        if binning is not None:
            return binning.sum(totals[idx]) != 0
        return (totals if idx is None else totals[idx]) != 0

    @staticmethod
    def _n_drawn(dataset, idx, binning) -> int:
        if binning is not None:
            return binning.n_bins
        return dataset.adata.n_obs if idx is None else len(idx)

    def _field_colors(self, dataset, idx, binning, histograms: bool = True) -> np.ndarray:
        if not self.field_select.value:
            return np.full(self._n_drawn(dataset, idx, binning), colors_mod.GRAY_RGBA, dtype=np.uint32)
        spec = dataset.classify(self.field_select.value)
        if spec.kind == "continuous":
            return self._continuous_colors(dataset, spec, idx, binning, histograms)
        active = self._active_labels()
        if binning is None:
            return colors_mod.field_fill_colors(spec, active, None if idx is None else spec.codes[idx])
        active_codes = np.array([c in active for c in spec.categories] + [False])
        codes = spec.codes[idx]
        codes = np.where(active_codes[codes], codes, -1)  # code -1 hits the trailing False
        return colors_mod.field_fill_colors(spec, active, binning.majority(codes))

    def _expression(self, dataset, idx, binning) -> dict:
        """The Gene & pathway & LR channels as drawn - what both the colors and the tooltip are
        made from, so one recolor computes them once. Per channel label: `names` (gene /
        pathway, '' if unused), `raw` (per-cell values, or a pathway's genes when hexagons
        are scored themselves; None if unused / unknown), `bipolar` and `drawn` (one value
        per drawn cell or bin; for bins, only over `cell_mask`'s cells, as colored)."""
        kind = self._expr_kind()
        is_gene = kind == "gene"
        settings = self._cc_settings() if kind == "cellcomm" else None
        # Categories deselected under Field stay gray here too, so an expression pattern
        # can be narrowed down to specific cell groups.
        mask = self.category_filter_mask()
        cell_mask = None if mask is None else (mask if idx is None else mask[idx])
        pathways = self.get_pathways()
        names, raw, bipolar, drawn = {}, {}, {}, {}
        for label, w in self.channel_widgets.items():
            if is_gene:
                name = w["gene"].value.strip()
                values = self._channel_values(dataset, name) if name else None
                # Principal components are centered on 0: + and - get opposite colors.
                bipolar[label] = self._field_column(dataset, name) in dataset.signed_fields
            elif kind == "pathway":
                name = w["pathway"].value
                values = self._pathway_values(dataset, name, pathways, binning) if name else None
                bipolar[label] = True
            else:
                # Hexagons are scored on their own neighborhoods (cellcomm.bin_scores), so
                # their "values" are what they're scored with; cells get their scores.
                name = w["cellcomm"].value
                values = None if not name else (("cellcomm", name, settings) if binning is not None else
                                                cellcomm.cell_scores(dataset, name, self._lr_pairs, settings))
                bipolar[label] = settings.bipolar
            names[label], raw[label] = name, values
            if values is None:
                drawn[label] = None
            elif binning is not None:
                drawn[label] = self._bin_values(kind, dataset, name, values, idx, binning, cell_mask, pathways)
            else:
                drawn[label] = values if idx is None else values[idx]
        return {"kind": kind, "is_gene": is_gene, "names": names, "raw": raw, "bipolar": bipolar, "drawn": drawn,
                "mask": mask, "cell_mask": cell_mask, "pathways": pathways}

    def _expression_colors(self, dataset, idx, binning, ex: dict, histograms: bool) -> np.ndarray:
        n = self._n_drawn(dataset, idx, binning)
        mask, cell_mask = ex["mask"], ex["cell_mask"]
        self._update_filter_note()
        self._update_pathway_info(ex["pathways"], ex["kind"])
        channels = {label: (ex["drawn"][label], ex["bipolar"][label]) for label in self.channel_widgets}
        if binning is not None:
            # Bins without any cell of a selected category have no mean (NaN).
            shown = None if cell_mask is None else np.bincount(
                binning.cell_bin, weights=cell_mask, minlength=binning.n_bins) > 0
            # Bins the hexagon filter leaves out stay gray, whatever is colored.
            kept = dataset.kept_bins(idx, binning)
            if not kept.all():
                shown = kept if shown is None else shown & kept
                channels = {label: (None if values is None else np.where(kept, values, np.nan), bipolar)
                            for label, (values, bipolar) in channels.items()}
            if histograms:
                self._update_bin_histograms(ex["raw"], channels, ex["names"], ex["kind"], binning, mask)
        else:
            if histograms:
                self._update_histograms(ex["raw"], mask)
            shown = cell_mask
        ranges, used = self._chosen_ranges(), {}
        if shown is None:
            colors = colors_mod.compute_rgb_colors(n, channels, ranges, used)
        else:
            # Scale colors over the shown cells/bins only, so the contrast reflects them.
            colors = np.full(n, colors_mod.GRAY_RGBA, dtype=np.uint32)
            if shown.any():
                colors[shown] = colors_mod.compute_rgb_colors(int(shown.sum()), {
                    label: (None if values is None else values[shown], bipolar)
                    for label, (values, bipolar) in channels.items()
                }, ranges, used)
        if histograms:  # (the main drawing, not the zoomed-in layer)
            self._show_ranges(used)
        return colors

    def hover_data(self, idx: np.ndarray | None = None, binning=None) -> tuple[dict, dict]:
        """(hover columns to put in the plot's data source, meta for the tooltip's JS) -
        one value per drawn point: every cell, the cells `idx`, or `binning`'s bins.
        Only the columns the current mode uses are returned. See viewer/hover.py.
        In Gene & pathway & LR mode the meta's "top" is None: the most expressed genes are
        slow to compute, so the caller fills them in (hover.top_gene_columns)."""
        dataset = self.get_dataset()
        if dataset is None:
            return {}, {"kind": "none"}
        if self.mode.value != "Field":
            return self._expression_hover(binning, self._expression(dataset, idx, binning))
        binned = binning is not None
        cols = {"hv_n": binning.counts.astype(np.int32)} if binned else {}
        take = (lambda a: a) if idx is None else (lambda a: a[idx])
        field = self.field_select.value
        if not field:
            return cols, {"kind": "none"}
        spec = dataset.classify(field)
        if spec.kind == "continuous":
            values = self._continuous_values(dataset, spec, idx, binning)
            cols["hv_mean"] = np.asarray(values, dtype=np.float32)
            cols["hv_code"] = np.where(np.isfinite(values), 0, -1).astype(np.int32)
            return cols, {"kind": "field", "field": field, "labels": [], "has_conf": False,
                          "binned": binned, "continuous": True}
        codes = take(spec.codes)
        conf_col = f"{field}_confidence"
        has_conf = conf_col in dataset.adata.obs.columns
        conf = take(dataset.adata.obs[conf_col].to_numpy(dtype=np.float32)) if has_conf else None
        if binned:  # as drawn: the most common *selected* category of each bin
            active = self._active_labels()
            active_codes = np.array([c in active for c in spec.categories] + [False])
            codes = np.where(active_codes[codes], codes, -1)
            maj, share = binning.majority_share(codes)
            cols["hv_share"] = share.astype(np.float32)
            if has_conf:  # mean confidence of the bin's cells that have its type
                agree = (codes == maj[binning.cell_bin]) & ~np.isnan(conf)
                n = np.bincount(binning.cell_bin, weights=agree, minlength=binning.n_bins)
                tot = np.bincount(binning.cell_bin, weights=np.where(agree, conf, 0), minlength=binning.n_bins)
                with np.errstate(invalid="ignore", divide="ignore"):
                    conf = np.where(n > 0, tot / n, np.nan)
            codes = maj
        cols["hv_code"] = codes.astype(np.int32)
        if has_conf:
            cols["hv_conf"] = np.asarray(conf, dtype=np.float32)
        meta = {"kind": "field", "field": field, "labels": list(spec.categories),
                "has_conf": has_conf, "binned": binned, "continuous": False}
        return cols, meta

    def _expression_hover(self, binning, ex: dict) -> tuple[dict, dict]:
        binned = binning is not None
        cols = {"hv_n": binning.counts.astype(np.int32)} if binned else {}
        channels = []
        for label in self.channel_widgets:
            values = ex["drawn"][label]
            if values is None:
                continue
            if not binned and ex["cell_mask"] is not None:
                values = np.where(ex["cell_mask"], values, np.nan)
            cols[f"hv_{label.lower()}"] = np.asarray(values, dtype=np.float32)
            channels.append([label, self._display_name(ex["kind"], ex["names"][label])])
        return cols, {"kind": "channels" if channels else "none", "channels": channels, "binned": binned,
                      "top": None}

    def category_filter(self) -> tuple[str, int, int] | None:
        """(field, number of selected categories, number of categories) when some
        categories of the current field are deselected, else None (nothing filtered)."""
        field = self.field_select.value
        n_selected = len(self._active_labels())
        if not field or self._is_continuous() or n_selected == self._n_categories():
            return None
        return field, n_selected, self._n_categories()

    def category_filter_mask(self) -> np.ndarray | None:
        """Per-cell: is it in a selected category of the current field (for a continuous
        field: its value in the range, when only those are colored)? None if nothing is
        filtered out."""
        f = self._continuous_filter()
        if f is not None:
            values = self.get_dataset().classify(f[0]).values
            with np.errstate(invalid="ignore"):
                return (values >= f[1]) & (values <= f[2])
        if self.category_filter() is None:
            return None
        spec = self.get_dataset().classify(self.field_select.value)
        active = self._active_labels()
        active_codes = np.array([c in active for c in spec.categories] + [False])
        return active_codes[spec.codes]  # code -1 (missing) hits the trailing False

    def _filter_key(self):
        """What the current filter keeps (for caches of values made with it)."""
        f = self._continuous_filter()
        return f if f is not None else (self.field_select.value, frozenset(self._active_labels()))

    def _update_filter_note(self):
        cf = self._continuous_filter()
        if cf is not None:
            field, low, high = cf
            self.filter_note.object = (
                f"Only cells with <b>{html.escape(field)}</b> between <b>{low:.3g}</b> and <b>{high:.3g}</b> "
                "are colored; the rest are gray. Change it under <b>Field</b>.")
            self.filter_note.visible = True
            return
        f = self.category_filter()
        if f is None:
            self.filter_note.visible = False
            return
        field, n_selected, n_total = f
        self.filter_note.object = (
            f"Only cells in the <b>{n_selected} of {n_total}</b> selected "
            f"<b>{html.escape(field)}</b> categories are colored; the rest are gray. "
            "Change the selection under <b>Field</b>."
        )
        self.filter_note.visible = True

    def _update_histograms(self, channel_values: dict[str, np.ndarray | None], mask=None):
        self._hist_generation += 1
        active_idx = self.get_active_indices()
        if mask is not None:  # only the cells actually colored count as "shown"
            active_idx = np.flatnonzero(mask) if active_idx is None else active_idx[mask[active_idx]]
        for label, values in channel_values.items():
            if values is None:
                self._show_histogram(label, None, None, "")
                continue
            local_values = values[active_idx] if active_idx is not None else values
            # Says what the two overlaid distributions are, right under the plot.
            if active_idx is not None:
                shown = "colored cells" if mask is not None else "this sample"
                self._show_histogram(label, local_values, values, shown, "all cells")
            else:
                self._show_histogram(label, local_values, values, "distribution across all cells")

    def _update_bin_histograms(self, channel_values, bin_channels, names, kind, binning, mask=None):
        """Histograms of the hexagons' values, as colored: this sample's drawn bins over
        every sample's bins of the same width (each made like the drawn ones). Other
        samples' bins not made yet are made in the background (the first time a gene is
        shown, that can mean binning every sample): until then, this sample's alone."""
        self._hist_generation += 1
        generation = self._hist_generation
        dataset = self.get_dataset()
        width = self.get_hex_width()
        # (The drawn sample's binning is made already; the others' aren't built here.) The
        # samples side by side are every sample already.
        all_drawn = (width is not None and dataset.has_hex_binning(ALL_SAMPLES, width)
                     and dataset.hex_binning(ALL_SAMPLES, width) is binning)
        others = [] if all_drawn else [sid for sid in dataset.sample_ids if width is not None and not (
            dataset.has_hex_binning(sid, width) and dataset.hex_binning(sid, width) is binning)]
        # Other samples' bins only change with the gene / pathway, width and selected
        # categories, so they're cached rather than rebuilt on every recolor.
        mask_key = None if mask is None else self._filter_key()
        pathways = self.get_pathways()
        missing = {}  # cache key -> (label's raw values, sample, name) still to compute
        pending = {}  # label -> (local values, cache keys of the other samples' parts)
        for label, values in channel_values.items():
            bin_values = bin_channels[label][0]
            if values is None or bin_values is None:
                self._show_histogram(label, None, None, "")
                continue
            local = bin_values[np.isfinite(bin_values)]  # NaN: no cell of a selected category
            if not others:
                what = "colored hexagons" if mask is not None else "hexagons"
                self._show_histogram(label, local, None, f"distribution across {what}")
                continue
            keys = []
            for sid in others:
                key = (kind, names[label], width, sid, mask_key, dataset.hex_filter)
                cached = self._bin_values_cache.get(key)
                # Stale after e.g. a recomputed pathway score, or an edited pathway's genes.
                if cached is None or not (cached[0] is values or isinstance(values, tuple) and cached[0] == values):
                    missing[key] = (values, sid, names[label])
                keys.append(key)
            pending[label] = (local, keys)
        shown = "colored hexagons" if mask is not None else "this sample's hexagons"

        def show_all():
            for label, (local, keys) in pending.items():
                everything = np.concatenate([local] + [self._bin_values_cache[key][1] for key in keys])
                self._show_histogram(label, local, everything[np.isfinite(everything)], shown,
                                     "all samples' hexagons")

        if not missing:
            show_all()
            return
        for label, (local, _) in pending.items():
            self._show_histogram(label, local, None, shown)

        def compute():
            results = {}
            for key, (values, sid, name) in missing.items():
                idx = dataset.sample_indices(sid)
                b = dataset.hex_binning(sid, width)
                cell_mask = None if mask is None else mask[idx]
                result = self._bin_values(kind, dataset, name, values, idx, b, cell_mask, pathways)
                results[key] = (values, np.where(dataset.kept_bins(idx, b), result, np.nan))
            return results

        def apply(results):
            if results is None or generation != self._hist_generation:  # failed, or recolored since
                return
            for key, value in results.items():
                self._bin_values_cache.pop(key, None)
                if len(self._bin_values_cache) >= _BIN_VALUES_CACHE_SIZE:
                    self._bin_values_cache.pop(next(iter(self._bin_values_cache)))
                self._bin_values_cache[key] = value
            if all(key in self._bin_values_cache for _, keys in pending.values() for key in keys):
                show_all()

        background.run_later(compute, apply)

    def _show_histogram(self, label: str, local_values, global_values, shown: str, overall: str | None = None):
        """Draws a channel's histogram (hidden if `local_values` is None), captioned with
        what `local_values` are and, when overlaid, what `global_values` are."""
        w = self.channel_widgets[label]
        hist_pane, slider = w["hist"], w["range"]
        if local_values is None:
            hist_pane.object = ""
            hist_pane.visible = slider.visible = False
            return
        start, end = histogram_mod.value_bounds(local_values, global_values)
        chosen = w["chosen_range"]
        self._set_slider(slider, start, end, chosen or slider.value, chosen is not None)
        slider.visible = True
        color = _CHANNEL_LABEL_COLOR[label]
        caption = (shown if overall is None else
                   f'<span style="color:{color}">■</span> {shown} &nbsp; '
                   f'<span style="color:#9e9e9e">■</span> {overall}')
        hist_pane.object = (
            histogram_mod.render_histogram(local_values, global_values, color)
            + f'<div style="font-size:11px;color:var(--sv-text-muted);margin:-2px 0 2px 0">{caption}</div>'
        )
        hist_pane.visible = True

    def _update_pathway_info(self, pathways, kind: str):
        is_gene = kind == "gene"
        for label, w in self.channel_widgets.items():
            pname = w["pathway"].value
            if kind == "cellcomm" and w["cellcomm"].value:
                self._show_cellcomm_info(w)
            elif kind == "pathway" and pname:
                info = pathways.get(pname, {})
                genes = [html.escape(str(g)) for g in info.get("genes", [])]
                about = " - ".join(str(info.get(k, "")).strip() for k in ("source", "description")
                                   if str(info.get(k, "")).strip())
                w["pathway_tip"].value = about or " "
                w["pathway_tip"].visible = bool(about)
                self._align_to_dropdown(w, is_gene)
                w["info"].object = (
                    f"<details style='font-size:10px;color:var(--sv-text-muted);margin:0 0 6px 0'>"
                    f"<summary style='cursor:pointer'>Genes ({len(genes)})</summary>"
                    f"<div style='margin-top:4px;font-family:monospace;line-height:1.4;"
                    f"word-break:break-word'>{', '.join(genes)}</div></details>"
                )
                w["info"].visible = True
            else:
                w["info"].object = ""
                w["info"].visible = False
                w["pathway_tip"].visible = False
                self._align_to_dropdown(w, kind != "pathway")
