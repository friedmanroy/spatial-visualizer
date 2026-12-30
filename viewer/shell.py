"""The editor-style frame around the canvas (plans/editor-layout.md, phase 1): a menu bar,
an options bar, the tool column left of the canvas, collapsible panels on the right, and a
status bar.

The menus open floating dialogs (dialog.Dialog) for what used to sit in the sidebar and for the
old Pathways, Cell types and Align image tabs (phase 2).

Two views share the canvas area (phase 1b): Spatial, and Single cell - the cells on an embedding
(embedding_page), built the first time it's shown. Both color through the one Color by panel; only
the view shown recolors, and the other catches up when it's switched to. Each has its own Regions
and Display panels and its own controls in the options bar; the sample picker filters both.
"""
from __future__ import annotations

import contextlib
import html
from types import SimpleNamespace

import panel as pn

from . import cache, themes, windows
from .collapsible import Collapsible
from .dialog import Dialog
from .state import ALL_SAMPLES
from .version import APP_NAME_AND_VERSION, print_exception

#: the right-hand column's width (px)
PANEL_WIDTH = 340
#: how much one press of the zoom buttons zooms
ZOOM_STEP = 1.5
#: the view box follows the view once it has stopped moving for this long (ms)
VIEW_BOX_DEBOUNCE_MS = 150

_BAR_STYLES = {"background": themes.var("surface"), "border-bottom": f"1px solid {themes.var('border')}",
               "align-items": "center"}
_STATUS_STYLES = {"background": themes.var("surface"), "border-top": f"1px solid {themes.var('border')}",
                  "font-size": "12px", "color": themes.var("text-muted"), "overflow": "hidden",
                  "white-space": "nowrap", "align-items": "center"}
_MENU_CSS = """
:host .bk-btn { border: none; background: transparent; font-size: 13px; padding: 4px 10px; }
:host .bk-btn:hover { background: var(--sv-surface-hover); }
.bk-Menu { width: 340px; }
"""
_CHECK = "✓  "
SPATIAL, SINGLE_CELL = "Spatial", "Single cell"


def _label(text: str, margin=(10, 4, 0, 8)) -> pn.pane.HTML:
    return pn.pane.HTML(f"<span style='font-size:12px;color:var(--sv-text-muted)'>{text}</span>", margin=margin)


class _Frame:
    """Builds the frame and connects its menus and bars to the views' pieces."""

    def __init__(self, parts, state, single_cell, tools: dict):
        self.parts, self.state = parts, state
        self.message = pn.pane.HTML("", margin=(0, 10))
        self.view = SPATIAL
        # The Single cell view: its builder (None: not offered), and its parts once built.
        self._build_sc, self.sc = single_cell, None
        self._spatial_stale = False
        self._color_listeners = []
        self._wire_colors()

        # -- right-hand panels (the Window menu shows and hides them). Color by is shared; the
        # others are each view's own, under the same names.
        parts.display_card.set_title("Display")
        self.color_panel = Collapsible(parts.color_by, title="Color by", collapsed=False)
        self.panels = {SPATIAL: {"Regions": parts.regions_card, "Display": parts.display_card}}
        if parts.hexes:
            self.panels[SPATIAL]["Hexagon filter"] = Collapsible(parts.hex_filter, title="Hexagon filter",
                                                                  collapsed=True)
        self.panels[SINGLE_CELL] = {}
        self.shown = {name: True for name in ["Color by", *self.panels[SPATIAL]]}
        self._restore_panels()
        self.view_panels = {SPATIAL: pn.Column(*self.panels[SPATIAL].values(), sizing_mode="stretch_width", margin=0),
                            SINGLE_CELL: pn.Column(sizing_mode="stretch_width", margin=0, visible=False)}
        panel_column = pn.Column(self.color_panel, *self.view_panels.values(), width=PANEL_WIDTH,
                                 sizing_mode="stretch_height", scroll=True, margin=0,
                                 styles={"border-left": f"1px solid {themes.var('border')}",
                                         "background": themes.var("app-bg")})

        # -- dialogs
        about = pn.pane.HTML(f"<p>{html.escape(APP_NAME_AND_VERSION)}</p>", sizing_mode="stretch_width")
        parts.group_de_card.collapsed = False
        self.sc_save = pn.Column(sizing_mode="stretch_width", margin=0, visible=False)
        # Comparing regions: the regions of the view shown (each view has its own).
        self.region_de_slot = pn.Column(parts.region_de, sizing_mode="stretch_width", margin=0)
        self.dialogs = {
            "add": Dialog("Add samples", parts.add_panel),
            "rename": Dialog("Rename samples", parts.rename_panel),
            "save image": Dialog("Save image", parts.save_controls, self.sc_save),
            "gene filter": Dialog("Gene filter", state.gene_filter.layout),
            # Cell types are suggested for Leiden's clusters, as they're found: one dialog for both.
            "leiden": Dialog("Leiden clustering & cell types", *parts.leiden_items, *parts.typing_items, width=520),
            "de": Dialog("Differential expression", self.region_de_slot, parts.group_de_card, width=520),
            "about": Dialog("About", about, width=380),
        }
        if single_cell is not None:
            self.dialogs["compute"] = Dialog("Compute embedding", width=420)
            self.dialogs["turntable"] = Dialog("Save turntable video", width=380)
        # The old tabs. Align image changes the coordinates everything is drawn in, so the
        # canvas waits behind it until it's closed.
        sizes = {"Pathways": dict(width=620, height=640), "Cell types": dict(width=1040, height=720),
                 "Align image": dict(width=1280, height=820, modal=True)}
        for name, content in tools.items():
            title = "Cell type genes" if name == "Cell types" else name
            # Put in the dialog when it first opens: drawn while hidden, its tables come out squeezed.
            self.dialogs[name] = Dialog(title, build=lambda content=content: content, **sizes[name])
        parts.hooks["close"] = lambda name: self.dialogs[name].hide()

        # -- the canvas: each view's plot, one shown at a time
        # The tool column: Bokeh's own toolbar, along the canvas's left edge for now (phase 4
        # replaces it with the app's tools).
        parts.fig.toolbar_location = "left"
        self.canvases = {SPATIAL: pn.Column(parts.bokeh_pane, sizing_mode="stretch_both", margin=0),
                         SINGLE_CELL: pn.Column(sizing_mode="stretch_both", margin=0, visible=False)}
        self.editor = pn.Row(*self.canvases.values(), panel_column, sizing_mode="stretch_both", margin=0)
        self.options = self._options_bar()
        parts.plot_header.margin = (0, 10)
        self.sc_header = pn.Column(sizing_mode="stretch_width", margin=0, visible=False)
        status = pn.Row(parts.plot_header, self.sc_header, self.message, parts.save_figure_status,
                        parts.save_h5ad_status, height=28, sizing_mode="stretch_width", margin=0,
                        styles=_STATUS_STYLES)
        self.layout = pn.Column(
            self._menu_bar(), self.options, self.editor, status, *(d.layout for d in self.dialogs.values()),
            sizing_mode="stretch_both", margin=0,
        )

    # ---------------------------------------------------------------- views
    def _wire_colors(self):
        """One Color by panel for both views: each change recolors the view shown."""
        parts = self.parts

        def on_color_change():
            if self.view == SPATIAL:
                parts.recolor()
            else:
                self._spatial_stale = True
            for listener in self._color_listeners:
                listener()

        parts.controls.on_change = on_color_change

    def _sample_cells(self):
        sample = self.parts.sample_select.value
        return None if sample == ALL_SAMPLES else self.parts.dataset.sample_indices(sample)

    def _ensure_single_cell(self):
        """Builds the Single cell view the first time it's needed."""
        if self.sc is not None:
            return self.sc
        parts = self.parts
        shared = SimpleNamespace(controls=parts.controls, color_listeners=self._color_listeners,
                                 sample_cells=self._sample_cells)
        sc = self.sc = self._build_sc(shared)
        sc.embed_select.param.update(name="", width=190, sizing_mode="fixed", margin=(4, 2))
        sc.dims.param.update(sizing_mode="fixed", width=86, margin=(4, 6))
        for w in sc.comps:
            w.param.update(name="", width=52, sizing_mode="fixed", margin=(4, 1))
        sc.drag_mode.param.update(sizing_mode="fixed", width=190, margin=(4, 6))
        sc.reset_btn.param.update(name="Reset view", sizing_mode="fixed", width=90, margin=(4, 4))
        sc.selections_card.set_title("Regions")
        self.panels[SINGLE_CELL] = {"Regions": sc.selections_card,
                                    "Display": Collapsible(*sc.display_items, title="Display", collapsed=True)}
        with pn.io.hold():
            self.sc_options[:] = [_label("Embedding"), sc.embed_select, sc.dims, *sc.comps, sc.drag_mode,
                                  sc.reset_btn]
            self.canvases[SINGLE_CELL][:] = [sc.bokeh_pane]
            self.view_panels[SINGLE_CELL][:] = list(self.panels[SINGLE_CELL].values())
            self.sc_header[:] = [sc.header]
            self.sc_save[:] = [sc.save_controls, sc.save_status]
            self.dialogs["compute"].body[:] = sc.compute_items
            self.dialogs["turntable"].body[:] = sc.turntable_items
            self._apply_shown()
        return sc

    def set_view(self, view: str):
        if view == self.view:
            return
        parts = self.parts
        sc = self._ensure_single_cell() if view == SINGLE_CELL else self.sc
        self.view = view
        spatial = view == SPATIAL
        with pn.io.hold():
            if self.view_switch is not None and self.view_switch.value != view:
                self.view_switch.value = view
            for name, box in self.canvases.items():
                box.visible = name == view
            for name, box in self.view_panels.items():
                box.visible = name == view
            self.spatial_options.visible = spatial
            self.sc_options.visible = not spatial
            parts.plot_header.visible = spatial
            self.sc_header.visible = not spatial
            parts.save_controls.visible = spatial
            self.sc_save.visible = not spatial
            sc.set_active(not spatial)
            self.region_de_slot[:] = [parts.region_de if spatial else sc.region_de]
            if spatial and self._spatial_stale:
                self._spatial_stale = False
                parts.recolor()
        self._refresh_window_menu()

    # ---------------------------------------------------------------- menus
    def _menus(self) -> dict[str, list]:
        """Each menu's items (None: a separator); only what applies to the loaded data."""
        d, sc = self.dialogs, self._build_sc is not None
        return {
            "File": ["Open file… (new window)", "Add samples…", "Rename samples…", None,
                     "Save image…", *(["Save turntable video… (3D)"] if sc else []), "Export HTML…",
                     "Export .h5ad…", None, "Settings…"],
            "Gene sets": [*(["Cell type genes…"] if "Cell types" in d else []),
                          *(["Pathways…"] if "Pathways" in d else []), "Ligand–receptor pairs…"],
            "Preprocessing": ["Hexagon size…", "Gene filter…",
                              *(["Cell / hexagon filter…"] if self.parts.hexes else [])],
            "Tools": [*(["Compute embedding (PCA / UMAP / t-SNE)…"] if sc else []),
                      "Leiden clustering…", *(["Align image…"] if "Align image" in d else [])],
            "Analysis": ["Cell typing…", "Differential expression…"],
            "Window": self._window_items(),
            "Help": ["About"],
        }

    def _window_items(self) -> list:
        names = ["Color by", *self.panels[self.view]]
        return [f"{_CHECK if self.shown.get(name, True) else ''}{name}" for name in names] + \
            [None, "Reset panel layout"]

    def _menu_bar(self) -> pn.Row:
        self.menu_buttons = {}
        for name, items in self._menus().items():
            button = pn.widgets.MenuButton(name=name, items=[(i, i) if i else None for i in items],
                                           margin=(2, 0), stylesheets=[_MENU_CSS])
            button.on_click(self._on_menu)
            self.menu_buttons[name] = button
        theme_btn = pn.widgets.Button(name=f"Theme: {themes.current().label}", button_type="light", width=130,
                                      margin=(2, 8), stylesheets=[_MENU_CSS],
                                      description="Opens Settings, where the theme is chosen")
        theme_btn.on_click(lambda e: self.state.settings_dialog.show())
        return pn.Row(*self.menu_buttons.values(), pn.Spacer(sizing_mode="stretch_width"), theme_btn,
                      height=34, sizing_mode="stretch_width", margin=0, styles=_BAR_STYLES)

    async def _on_menu(self, event):
        item, parts = event.new, self.parts
        self.message.object = ""
        if item == "Open file… (new window)":
            try:
                windows.open_new_window()
                self.message.object = "Opening another window - it starts in a new browser tab."
            except Exception as exc:
                print_exception()
                self.message.object = f"<b>Couldn't open another window:</b> {html.escape(str(exc))}"
        elif item == "Add samples…":
            parts.open_add()
            self.dialogs["add"].show()
        elif item == "Rename samples…":
            parts.open_rename()
            self.dialogs["rename"].show()
        elif item == "Save image…":
            self.dialogs["save image"].show()
        elif item == "Save turntable video… (3D)":
            self.set_view(SINGLE_CELL)
            self.dialogs["turntable"].show()
            if not self.sc.is3d():
                self.message.object = "A turntable video turns the cells in 3-D: switch the Single cell view to 3D."
        elif item == "Export HTML…":
            parts.export_html_button.clicks += 1
        elif item == "Export .h5ad…":
            parts.save_h5ad_button.clicks += 1
        elif item == "Settings…":
            self.state.settings_dialog.show()
        elif item == "Cell type genes…":
            self.dialogs["Cell types"].show()
        elif item == "Pathways…":
            self.dialogs["Pathways"].show()
        elif item == "Ligand–receptor pairs…":
            parts.controls.kind.value = "LR"
            self.open_panel("Color by")
        elif item == "Hexagon size…":
            self.set_view(SPATIAL)
            self.open_panel("Display")
        elif item == "Gene filter…":
            self.dialogs["gene filter"].show()
        elif item == "Cell / hexagon filter…":
            self.set_view(SPATIAL)
            self.open_panel("Hexagon filter")
        elif item == "Compute embedding (PCA / UMAP / t-SNE)…":
            # The new embedding is shown as it's made.
            self.set_view(SINGLE_CELL)
            self.dialogs["compute"].show()
        elif item in ("Leiden clustering…", "Cell typing…"):
            self.dialogs["leiden"].show()
            await parts.prepare_typing()
        elif item == "Align image…":
            self.set_view(SPATIAL)
            self.dialogs["Align image"].show()
        elif item == "Differential expression…":
            self.dialogs["de"].show()
        elif item == "Reset panel layout":
            with pn.io.hold():
                self.shown = {name: True for name in self.shown}
                self.color_panel.collapsed = False
                for panels in self.panels.values():
                    for panel in panels.values():
                        panel.collapsed = True
                self._apply_shown()
            self._refresh_window_menu()
        elif item.removeprefix(_CHECK) in ("Color by", *self.panels[self.view]):
            name = item.removeprefix(_CHECK)
            self.shown[name] = not self.shown.get(name, True)
            self._apply_shown()
            self._refresh_window_menu()
        elif item == "About":
            self.dialogs["about"].show()

    def _refresh_window_menu(self):
        self.menu_buttons["Window"].items = [(i, i) if i else None for i in self._window_items()]
        self._save_panels()

    def _apply_shown(self):
        """Shows the panels the Window menu has on (each view's panel of that name alike)."""
        self.color_panel.shown = self.shown.get("Color by", True)
        for panels in self.panels.values():
            for name, panel in panels.items():
                panel.shown = self.shown.setdefault(name, True)

    def _restore_panels(self):
        """Shows and opens the panels as they were last left (in any window)."""
        saved = cache.get_setting("panels") or {}
        for name, panel in [("Color by", self.color_panel), *self.panels[SPATIAL].items()]:
            if isinstance(saved.get(name), dict):
                self.shown[name] = bool(saved[name].get("shown", True))
                panel.collapsed = not saved[name].get("open", not panel.collapsed)
            panel.param.watch(lambda event: self._save_panels(), "collapsed")
        self._apply_shown()

    def _save_panels(self):
        saved = cache.get_setting("panels") or {}
        saved.update({name: {"shown": self.shown.get(name, True), "open": not panel.collapsed}
                      for name, panel in [("Color by", self.color_panel), *self.panels[SPATIAL].items()]})
        cache.set_setting("panels", saved)

    def open_panel(self, name: str):
        """Shows the panel of the view shown, opened."""
        panel = self.color_panel if name == "Color by" else self.panels[self.view].get(name)
        if panel is None:
            return
        with pn.io.hold():
            self.shown[name] = True
            self._apply_shown()
            panel.collapsed = False
        self._refresh_window_menu()

    # ---------------------------------------------------------- options bar
    def _options_bar(self) -> pn.Row:
        parts = self.parts
        for w in (parts.prev_btn, parts.next_btn):
            w.margin = (4, 2)
        parts.sample_select.param.update(name="", width=130, sizing_mode="fixed", margin=(4, 2))
        parts.show_all_btn.param.update(sizing_mode="fixed", width=100, margin=(4, 10, 4, 4))
        self.box = [pn.widgets.FloatInput(name="", value=None, placeholder=label, width=86, margin=(4, 2),
                                          description=tip)
                    for label, tip in (("x0", "The view's left edge"), ("x1", "The view's right edge"),
                                       ("y0", "The view's top edge"), ("y1", "The view's bottom edge"))]
        self.unit = _label("")
        zoom = [pn.widgets.Button(name=label, width=34, margin=(4, 1), description=tip)
                for label, tip in (("−", "Zoom out"), ("+", "Zoom in"), ("⤢", "Fit the sample in view"))]
        zoom[0].on_click(lambda e: self._zoom(ZOOM_STEP))
        zoom[1].on_click(lambda e: self._zoom(1 / ZOOM_STEP))
        zoom[2].on_click(lambda e: parts.fit_view(parts.sample_select.value))
        self._connect_view_box()
        self.view_switch = None
        switch = []
        if self._build_sc is not None:
            self.view_switch = pn.widgets.RadioButtonGroup(
                options=[SPATIAL, SINGLE_CELL], value=SPATIAL, button_type="primary", button_style="outline",
                width=170, margin=(4, 10, 4, 6),
                description="The cells where they are in the tissue, or on an embedding (UMAP, PCA, t-SNE)")
            self.view_switch.param.watch(lambda e: self.set_view(e.new), "value")
            switch = [self.view_switch]
        parts.sample_select.param.watch(lambda e: self.sc is not None and self.view == SINGLE_CELL
                                        and self.sc.show_sample(), "value")
        sample = ([_label("Sample"), parts.prev_btn, parts.sample_select, parts.next_btn, parts.sample_position,
                   parts.show_all_btn]
                  if parts.n_samples > 1 else [])
        self.spatial_options = pn.Row(_label("View"), *self.box, self.unit, pn.Spacer(width=8), *zoom, margin=0)
        self.sc_options = pn.Row(margin=0, visible=False)
        return pn.Row(*switch, *sample, self.spatial_options, self.sc_options,
                      height=42, sizing_mode="stretch_width", margin=0, styles=_BAR_STYLES)

    def _scale(self) -> float:
        """Display units (µm where the scale is known, else the file's points) per point."""
        return self.parts.dataset.sample_um_per_unit(self.parts.sample_select.value) or 1.0

    def _connect_view_box(self):
        parts, fig = self.parts, self.parts.fig
        sync = {"quiet": False, "timer": None}

        def show_unit(*_):
            um = parts.dataset.sample_um_per_unit(parts.sample_select.value)
            self.unit.object = _label("µm" if um else "pts").object

        def show_box():
            sync["timer"] = None
            box = parts.view_box()
            if box is None:
                return
            scale = self._scale()
            sync["quiet"] = True
            try:
                with pn.io.hold():
                    for widget, v in zip(self.box, box):
                        v *= scale
                        widget.value = round(v) if abs(v) >= 100 else round(v, 2)
            finally:
                sync["quiet"] = False

        def on_range(attr, old, new):
            doc = fig.document or pn.state.curdoc
            if doc is None:
                return
            if sync["timer"] is not None:
                with contextlib.suppress(ValueError):
                    doc.remove_timeout_callback(sync["timer"])
            sync["timer"] = doc.add_timeout_callback(show_box, VIEW_BOX_DEBOUNCE_MS)

        def on_entered(event):
            if sync["quiet"]:
                return
            values = [w.value for w in self.box]
            if any(v is None for v in values):
                return
            scale = self._scale()
            x0, x1 = sorted(values[:2])
            y0, y1 = sorted(values[2:])
            if x1 - x0 <= 0 or y1 - y0 <= 0:
                return
            # Grown to the canvas's shape, so the cells aren't stretched: the box is kept in view.
            w, h = (x1 - x0) / scale, (y1 - y0) / scale
            cx, cy = (x0 + x1) / 2 / scale, (y0 + y1) / 2 / scale
            if fig.inner_width and fig.inner_height:
                aspect = fig.inner_width / fig.inner_height
                w, h = max(w, h * aspect), max(h, w / aspect)
            fig.x_range.update(start=cx - w / 2, end=cx + w / 2)
            # The y axis points down: its range runs from the bottom up.
            fig.y_range.update(start=cy + h / 2, end=cy - h / 2)
            show_box()

        for rng in (fig.x_range, fig.y_range):
            rng.on_change("start", on_range)
            rng.on_change("end", on_range)
        for widget in self.box:
            widget.param.watch(on_entered, "value")
        parts.sample_select.param.watch(show_unit, "value")
        show_unit()

    def _zoom(self, factor: float):
        """Zooms around the view's middle: factor > 1 shows more."""
        fig = self.parts.fig
        for rng in (fig.x_range, fig.y_range):
            if rng.start is None or rng.end is None:
                continue
            mid = (rng.start + rng.end) / 2
            rng.update(start=mid + (rng.start - mid) * factor, end=mid + (rng.end - mid) * factor)


def build_shell(parts, state, single_cell, tools: dict) -> pn.Column:
    """The frame around the spatial view's pieces (spatial_page.build_spatial_page).
    `single_cell`: (shared) -> the Single cell view's parts (embedding_page.build_embedding_page),
    called the first time it's shown; None where it isn't offered.
    `tools`: the old tabs that open as dialogs ("Pathways", "Cell types", "Align image")."""
    return _Frame(parts, state, single_cell, tools).layout
