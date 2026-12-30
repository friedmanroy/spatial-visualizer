"""Persists per-dataset UI choices (custom category colors, which fields are offered,
which obs column splits samples/FOVs) to a small JSON file under cache/, keyed by the
source .h5ad path, so they carry over between sessions on the same file.

The cache/ folder lives in the app's own folder: the double-click launchers point it at
the folder they sit in; a source checkout uses the repo root; otherwise the current
directory.

Every file here is written atomically (write_json_atomic), so a crash mid-write never
leaves a truncated file that would silently reset the saved choices.
"""
from __future__ import annotations

import hashlib
import json
import os

_SOURCE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.environ.get("SPATIAL_VISUALIZER_CACHE_DIR"):
    CACHE_DIR = os.environ["SPATIAL_VISUALIZER_CACHE_DIR"]
elif os.path.exists(os.path.join(_SOURCE_ROOT, "pyproject.toml")):
    CACHE_DIR = os.path.join(_SOURCE_ROOT, "cache")
else:
    CACHE_DIR = "cache"


def write_json_atomic(path: str, data):
    """Writes `data` as JSON to `path` via a temporary file, so `path` is never left half-written."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _cache_path(source_path: str) -> str:
    key = hashlib.md5(os.path.abspath(source_path).encode()).hexdigest()
    return os.path.join(CACHE_DIR, f"{key}.json")


class ColorCache:
    """One instance per loaded dataset file. Read once at load time, written
    incrementally as the user changes colors or the set of offered fields."""

    def __init__(self, source_path: str):
        self.path = _cache_path(source_path)
        self.data: dict = {}
        if os.path.exists(self.path):
            try:
                with open(self.path) as f:
                    self.data = json.load(f)
            except (OSError, json.JSONDecodeError):
                self.data = {}
            if not isinstance(self.data, dict):
                self.data = {}

    def get_field_colors(self, field: str) -> dict[str, str]:
        return self.data.get("fields", {}).get(field, {})

    def set_color(self, field: str, category: str, color: str):
        self.data.setdefault("fields", {}).setdefault(field, {})[category] = color
        self._save()

    def get_palette(self, field: str) -> tuple[str, bool] | None:
        """(palette name, reversed) chosen for a continuous field, or None (the default)."""
        saved = self.data.get("palettes", {}).get(field)
        return (saved[0], bool(saved[1])) if isinstance(saved, list) and len(saved) == 2 else None

    def set_palette(self, field: str, name: str, reverse: bool):
        self.data.setdefault("palettes", {})[field] = [name, reverse]
        self._save()

    def get_sample_column(self) -> str | None:
        """The obs column last used to split samples/FOVs, or None (no split / never set)."""
        return self.data.get("sample_column")

    def set_sample_column(self, column: str | None):
        self.data["sample_column"] = column
        self._save()

    def get_scale(self, spatial_key: str | None) -> tuple[bool, float | None]:
        """(whether a scale was chosen for the coordinates in obsm[`spatial_key`], the µm per
        unit chosen - None for unknown)."""
        saved = self.data.get("scale")
        if isinstance(saved, dict) and saved.get("key") == spatial_key:
            value = saved.get("um_per_unit")
            return True, float(value) if isinstance(value, (int, float)) and value > 0 else None
        return False, None

    def set_scale(self, spatial_key: str | None, um_per_unit: float | None):
        self.data["scale"] = {"key": spatial_key, "um_per_unit": um_per_unit}
        self._save()

    def get_regions(self) -> list[dict]:
        """Regions drawn on the Spatial tab (see regions.Region.to_json), oldest first."""
        return self.data.get("regions", [])

    def set_regions(self, regions: list[dict]):
        self.data["regions"] = regions
        self._save()

    def get_alignments(self) -> dict:
        """Samples aligned to an image on the Align image tab (see alignment._set_records)."""
        return self.data.get("alignments", {})

    def set_alignments(self, alignments: dict):
        self.data["alignments"] = alignments
        self._save()

    def get_annotations(self) -> dict:
        """Texts, export areas and erased cells drawn on the canvas (canvas_tools), by kind."""
        return self.data.get("annotations", {})

    def set_annotations(self, annotations: dict):
        self.data["annotations"] = annotations
        self._save()

    def _save(self):
        write_json_atomic(self.path, self.data)


# ---- app-wide settings (not tied to one dataset) ------------------------------------

_SETTINGS_PATH = os.path.join(CACHE_DIR, "settings.json")


def _load_settings() -> dict:
    try:
        with open(_SETTINGS_PATH) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def get_setting(key: str, default=None):
    """An app-wide setting saved with set_setting (any session), or `default`."""
    return _load_settings().get(key, default)


def set_setting(key: str, value):
    settings = _load_settings()
    settings[key] = value
    write_json_atomic(_SETTINGS_PATH, settings)


def get_last_directory() -> str | None:
    """Folder the file picker last chose a file in (any session), if it still exists."""
    path = _load_settings().get("last_directory")
    return path if path and os.path.isdir(path) else None


def set_last_directory(path: str):
    set_setting("last_directory", path)
