"""The editor-style frame around the canvas (plans/editor-layout.md, phase 1): a menu bar,
an options bar, the tool column left of the canvas, collapsible panels on the right, and a
status bar.

The menus open floating dialogs (dialog.Dialog) for what used to sit in the sidebar and for the
old Pathways, Cell types and Align image tabs (phase 2). Single cell still opens as a full page,
with a way back, until phase 1b makes it a view of the canvas.
"""
from __future__ import annotations

import contextlib
import html

import panel as pn

from . import cache, themes, windows
from .collapsible import Collapsible
from .dialog import Dialog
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


def _label(text: str, margin=(10, 4, 0, 8)) -> pn.pane.HTML:
    return pn.pane.HTML(f"<span style='font-size:12px;color:var(--sv-text-muted)'>{text}</span>", margin=margin)


class _Frame:
    """Builds the frame and connects its menus and bars to the spatial page's pieces."""

    def __init__(self, parts, state, pages: dict, tools: dict):
        self.parts, self.state = parts, state
        self.message = pn.pane.HTML("", margin=(0, 10))

        # -- right-hand panels (the Window menu shows and hides them)
        parts.display_card.set_title("Display")
        self.panels = {"Color by": Collapsible(parts.color_by, title="Color by", collapsed=False),
                       "Regions": parts.regions_card, "Display": parts.display_card}
        if parts.hexes:
            self.panels["Hexagon filter"] = Collapsible(parts.hex_filter, title="Hexagon filter", collapsed=True)
        self._restore_panels()
        panel_column = pn.Column(*self.panels.values(), width=PANEL_WIDTH, sizing_mode="stretch_height",
                                 scroll=True, margin=0,
                                 styles={"border-left": f"1px solid {themes.var('border')}",
                                         "background": themes.var("app-bg")})

        # -- dialogs
        about = pn.pane.HTML(f"<p>{html.escape(APP_NAME_AND_VERSION)}</p>", sizing_mode="stretch_width")
        parts.group_de_card.collapsed = False
        self.dialogs = {
            "add": Dialog("Add samples", parts.add_panel),
            "rename": Dialog("Rename samples", parts.rename_panel),
            "save image": Dialog("Save image", parts.save_controls),
            "gene filter": Dialog("Gene filter", state.gene_filter.layout),
            # Cell types are suggested for Leiden's clusters, as they're found: one dialog for both.
            "leiden": Dialog("Leiden clustering & cell types", *parts.leiden_items, *parts.typing_items, width=520),
            "de": Dialog("Differential expression", parts.region_de, parts.group_de_card, width=520),
            "about": Dialog("About", about, width=380),
        }
        # The old tabs. Align image changes the coordinates everything is drawn in, so the
        # canvas waits behind it until it's closed.
        sizes = {"Pathways": dict(width=620, height=640), "Cell types": dict(width=1040, height=720),
                 "Align image": dict(width=1280, height=820, modal=True)}
        for name, content in tools.items():
            title = "Cell type genes" if name == "Cell types" else name
            # Put in the dialog when it first opens: drawn while hidden, its tables come out squeezed.
            self.dialogs[name] = Dialog(title, build=lambda content=content: content, **sizes[name])
        parts.hooks["close"] = lambda name: self.dialogs[name].hide()

        # -- full pages (until phase 2): built the first time they're opened
        self.pages = {}
        for name, build in pages.items():
            holder = pn.Column(sizing_mode="stretch_both", margin=0)
            back = pn.widgets.Button(name="← Back to the canvas", button_type="light", width=180, margin=(4, 8))
            back.on_click(lambda event: self.show_page(None))
            bar = pn.Row(back, _label(name, margin=(10, 4, 0, 4)), height=40, sizing_mode="stretch_width",
                         margin=0, styles=_BAR_STYLES)
            self.pages[name] = (pn.Column(bar, holder, visible=False, sizing_mode="stretch_both", margin=0),
                                holder, build)

        canvas = pn.Column(parts.bokeh_pane, sizing_mode="stretch_both", margin=0)
        # The tool column: Bokeh's own toolbar, along the canvas's left edge for now (phase 4
        # replaces it with the app's tools).
        parts.fig.toolbar_location = "left"
        self.editor = pn.Row(canvas, panel_column, sizing_mode="stretch_both", margin=0)
        self.options = self._options_bar()
        parts.plot_header.margin = (0, 10)
        status = pn.Row(parts.plot_header, self.message, parts.save_figure_status, parts.save_h5ad_status,
                        height=28, sizing_mode="stretch_width", margin=0, styles=_STATUS_STYLES)
        self.layout = pn.Column(
            self._menu_bar(), self.options, self.editor, *(page for page, _, _ in self.pages.values()),
            status, *(d.layout for d in self.dialogs.values()),
            sizing_mode="stretch_both", margin=0,
        )

    # ---------------------------------------------------------------- menus
    def _menus(self) -> dict[str, list]:
        """Each menu's items (None: a separator); only what applies to the loaded data."""
        p, d = self.pages, self.dialogs
        return {
            "File": ["Open file… (new window)", "Add samples…", "Rename samples…", None,
                     "Save image…", "Export HTML…", "Export .h5ad…", None, "Settings…"],
            "Gene sets": [*(["Cell type genes…"] if "Cell types" in d else []),
                          *(["Pathways…"] if "Pathways" in d else []), "Ligand–receptor pairs…"],
            "Preprocessing": ["Hexagon size…", "Gene filter…",
                              *(["Cell / hexagon filter…"] if self.parts.hexes else [])],
            "Tools": [*(["Compute embedding (PCA / UMAP / t-SNE)…"] if "Single cell" in p else []),
                      "Leiden clustering…", *(["Align image…"] if "Align image" in d else [])],
            "Analysis": ["Cell typing…", "Differential expression…"],
            "Window": self._window_items(),
            "Help": ["About"],
        }

    def _window_items(self) -> list:
        return [f"{_CHECK if panel.shown else ''}{name}" for name, panel in self.panels.items()] + \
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
            self.open_panel("Display")
        elif item == "Gene filter…":
            self.dialogs["gene filter"].show()
        elif item == "Cell / hexagon filter…":
            self.open_panel("Hexagon filter")
        elif item == "Compute embedding (PCA / UMAP / t-SNE)…":
            self.show_page("Single cell")
        elif item in ("Leiden clustering…", "Cell typing…"):
            self.dialogs["leiden"].show()
            await parts.prepare_typing()
        elif item == "Align image…":
            self.dialogs["Align image"].show()
        elif item == "Differential expression…":
            self.dialogs["de"].show()
        elif item == "Reset panel layout":
            with pn.io.hold():
                for name, panel in self.panels.items():
                    panel.shown = True
                    panel.collapsed = name != "Color by"
            self._refresh_window_menu()
        elif item.removeprefix(_CHECK) in self.panels:
            panel = self.panels[item.removeprefix(_CHECK)]
            panel.shown = not panel.shown
            self._refresh_window_menu()
        elif item == "About":
            self.dialogs["about"].show()

    def _refresh_window_menu(self):
        self.menu_buttons["Window"].items = [(i, i) if i else None for i in self._window_items()]
        self._save_panels()

    def _restore_panels(self):
        """Shows and opens the panels as they were last left (in any window)."""
        saved = cache.get_setting("panels") or {}
        for name, panel in self.panels.items():
            if isinstance(saved.get(name), dict):
                panel.shown = bool(saved[name].get("shown", True))
                panel.collapsed = not saved[name].get("open", not panel.collapsed)
            panel.param.watch(lambda event: self._save_panels(), "collapsed")

    def _save_panels(self):
        saved = cache.get_setting("panels") or {}
        saved.update({name: {"shown": panel.shown, "open": not panel.collapsed}
                      for name, panel in self.panels.items()})
        cache.set_setting("panels", saved)

    def open_panel(self, name: str):
        """Shows the panel, opened, and goes back to the canvas if a page is open."""
        self.show_page(None)
        panel = self.panels[name]
        with pn.io.hold():
            panel.shown = True
            panel.collapsed = False
        self._refresh_window_menu()

    def show_page(self, name: str | None):
        """Shows one of the full pages instead of the canvas (None: the canvas again)."""
        with pn.io.hold():
            for page_name, (page, holder, build) in self.pages.items():
                if page_name == name and not len(holder):
                    holder[:] = [build() if callable(build) else build]
                page.visible = page_name == name
            self.options.visible = self.editor.visible = name is None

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
        sample = ([_label("Sample"), parts.prev_btn, parts.sample_select, parts.next_btn, parts.sample_position,
                   parts.show_all_btn]
                  if parts.n_samples > 1 else [])
        return pn.Row(*sample, _label("View"), *self.box, self.unit, pn.Spacer(width=8), *zoom,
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


def build_shell(parts, state, pages: dict, tools: dict) -> pn.Column:
    """The frame around the spatial view's pieces (spatial_page.build_spatial_page).
    `pages`: name -> the page, or a function that builds it the first time it's opened.
    `tools`: the old tabs that open as dialogs ("Pathways", "Cell types", "Align image")."""
    return _Frame(parts, state, pages, tools).layout
