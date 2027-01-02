"""Server entry point, shared by `python st_visualizer.py` (source checkout) and the
`spatial-visualizer` command that pip/uv installs (used by the double-click launchers).
"""
import os
import socket
import sys
import threading
from pathlib import Path

import panel as pn

from . import session_log
from .version import APP_NAME_AND_VERSION

#: the port the app is served on, unless it's taken (e.g. by an app already running)
DEFAULT_PORT = 5006
#: once the last browser tab is closed, the server waits this long (s) before exiting, so
#: a page reload (whose new session can start before or after the old one is dropped)
#: doesn't stop it
_SHUTDOWN_GRACE_S = 1
#: a session without a browser connection for this long (ms) is dropped - long enough for a
#: page that's still loading to connect; with the grace above and the check interval below,
#: the process exits about 3 s after the last tab closes
_UNUSED_SESSION_MS = 1500
_SESSION_CHECK_MS = 500

_lock = threading.Lock()
_live_sessions = 0
_shutdown_timer: threading.Timer | None = None


def _session_started():
    global _live_sessions, _shutdown_timer
    with _lock:
        _live_sessions += 1
        if _shutdown_timer is not None:
            _shutdown_timer.cancel()
            _shutdown_timer = None


def _session_destroyed(session_context):
    # This is a single-user local tool: once every browser tab connected to it is closed
    # (and stays closed for a little while), there's no reason to keep the server - and
    # thus the loaded dataset(s) - alive in the background.
    global _live_sessions, _shutdown_timer
    with _lock:
        _live_sessions = max(0, _live_sessions - 1)
        if _live_sessions == 0 and _shutdown_timer is None:
            _shutdown_timer = threading.Timer(_SHUTDOWN_GRACE_S, os._exit, args=(0,))
            _shutdown_timer.daemon = True
            _shutdown_timer.start()


def _build_session():
    from .app import build
    _session_started()
    return build()


def _free_port(preferred: int) -> int:
    """`preferred` if nothing listens on it, else any free port - so a second copy of the
    app starts on its own port instead of failing."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("localhost", preferred))
            return preferred
        except OSError:
            pass
    return _random_port()


def _random_port() -> int:
    """A free port the system picks."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


def export_html_main(argv: list[str]) -> int:
    """`spatial-visualizer export-html ...`: writes the standalone HTML without opening the viewer."""
    import argparse

    from . import html_export, loading
    from . import pathways as pathways_mod
    from .landing import DEFAULT_PATHWAYS_PATH

    parser = argparse.ArgumentParser(
        prog="spatial-visualizer export-html",
        description="Save data as one standalone .html file: coarse hexagons colored by any gene, "
                    "every field and every pathway, viewable in a browser with no server.")
    parser.add_argument("inputs", nargs="+", metavar="INPUT",
                        help=".h5ad / .rds files or Xenium output folders; several are each one sample")
    parser.add_argument("-o", "--output", help="the .html file to write (default: next to the first input)")
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument("--hexagons", type=int, default=None, metavar="N",
                       help=f"hexagons per sample at most (default {html_export.DEFAULT_MAX_HEXAGONS:,})")
    limit.add_argument("--max-size", type=float, default=None, metavar="MB",
                       help="instead of --hexagons: the finest hexagons that keep the file under this many MB")
    parser.add_argument("--names", help="comma-separated sample names, one per input (several inputs)")
    parser.add_argument("--sample-column", help="obs column separating samples (default: the one remembered "
                                                "for the file, else none)")
    parser.add_argument("--coords", help="obsm key with the coordinates (default: guessed, as the start page does)")
    parser.add_argument("--layer", help="layer to read genes from instead of .X")
    parser.add_argument("--hex-edge", type=float,
                        help="edge length of the analysis hexagons - in µm if the coordinates' scale is known "
                             "(Xenium, Visium, Open-ST puck variables, or chosen on the start page), else in "
                             "coordinate units - for samples of more "
                             "than 1,000,000 spots (default: the start page's suggestion)")
    parser.add_argument("--um-per-unit", "--um-per-pixel", dest="um_per_unit", metavar="UM",
                        help="how many µm one coordinate unit (pixel) is, overriding what the file says "
                             "(Xenium, Visium, Open-ST puck variables) or was chosen on the start page; "
                             "'none' for unknown. Sets the scale bar and makes --hex-edge µm")
    parser.add_argument("--normalize", action="store_true",
                        help="normalize each hexagon's total counts (normalize_total), as the start page's checkbox")
    parser.add_argument("--no-pool", action="store_true",
                        help="don't pool huge files into hexagons while reading them")
    parser.add_argument("--pathways", metavar="FILE",
                        help="pathways .json to use (default: the built-in one plus your custom pathways)")
    parser.add_argument("--pathway-names", help="comma-separated: only these pathways (default: all)")
    parser.add_argument("--fields", help="comma-separated: only these obs columns (default: all)")
    parser.add_argument("--samples", help="comma-separated: only these samples (default: all)")
    parser.add_argument("--drop-background-genes", action="store_true",
                        help="leave out mitochondrial genes, as the default gene filter does")
    args = parser.parse_args(argv)
    split = lambda s: None if s is None else [x.strip() for x in s.split(",") if x.strip()]
    um_per_unit = "auto"
    if args.um_per_unit is not None:
        if args.um_per_unit.strip().lower() in ("none", "unknown"):
            um_per_unit = None
        else:
            try:
                um_per_unit = float(args.um_per_unit)
            except ValueError:
                parser.error(f"--um-per-unit: '{args.um_per_unit}' isn't a number or 'none'")
            if not um_per_unit > 0:
                parser.error("--um-per-unit must be above 0 (or 'none')")

    print(f"{APP_NAME_AND_VERSION}: exporting HTML", flush=True)
    try:
        ds = loading.load_dataset(args.inputs, names=split(args.names), coords=args.coords, layer=args.layer,
                                  sample_col=args.sample_column, hex_edge=args.hex_edge, um_per_unit=um_per_unit,
                                  normalize=args.normalize, pool=not args.no_pool)
        pathways = (pathways_mod.load_pathways(args.pathways, include_custom=False) if args.pathways
                    else pathways_mod.load_pathways(DEFAULT_PATHWAYS_PATH))
        if args.pathways and not pathways:
            raise ValueError(f"No pathways found in {args.pathways}.")
        from . import regions as regions_mod
        from .regions import Regions
        regions = Regions(ds)  # regions drawn on this file in the viewer, if any
        options = html_export.ExportOptions(
            samples=split(args.samples),
            max_hexagons=args.hexagons or html_export.DEFAULT_MAX_HEXAGONS,
            max_megabytes=args.max_size,
            fields=split(args.fields), pathways=split(args.pathway_names),
            drop_background_genes=args.drop_background_genes,
            regions=[(r.name, r.color, r.sample, regions_mod.drawn_outlines(r)) for r in regions.items],
        )
        output = args.output or os.path.splitext(args.inputs[0].rstrip(os.sep))[0] + ".html"
        meta = html_export.export(ds, pathways, options, output, report=loading._print)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"\nSaved {output} ({meta['size'] / 1e6:.1f} MB): {meta['samples']} sample(s), "
          f"{meta['n_hexagons']:,} hexagons, {meta['n_genes']:,} genes, {meta['n_fields']} fields, "
          f"{meta['n_pathways']} pathways.")
    if meta["skipped_pathways"]:
        print(f"Skipped (fewer than 2 of their genes measured): {', '.join(meta['skipped_pathways'])}")
    return 0


def main():
    if sys.argv[1:2] == ["export-html"]:
        sys.exit(export_html_main(sys.argv[2:]))
    # A copy started by "Open another window" adds to the first window's log.
    session_log.start(new_run="--random-port" not in sys.argv[1:])
    print(f"{APP_NAME_AND_VERSION}\n", flush=True)
    pn.state.on_session_destroyed(_session_destroyed)
    # Serve a function (not an already-built app) so each connection gets its own
    # proper Bokeh session - that's what makes session-destroyed detection (and thus
    # the auto-shutdown above) actually fire when the browser tab is closed.
    pn.serve(
        _build_session,
        # --random-port: a copy started by "Open another window" (viewer.windows).
        port=_random_port() if "--random-port" in sys.argv[1:] else _free_port(DEFAULT_PORT),
        title="Spatial Transcriptomics Visualizer",
        static_dirs={"sv-static": str(Path(__file__).parent / "static")},
        show=True,
        unused_session_lifetime_milliseconds=_UNUSED_SESSION_MS,
        check_unused_sessions_milliseconds=_SESSION_CHECK_MS,
    )


if __name__ == "__main__":
    main()
