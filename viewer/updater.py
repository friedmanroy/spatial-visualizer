"""Help → Check for updates: compares this copy's version with the latest GitHub release and,
if that's newer, installs the release's zip over the app's folder.

Only a copy unzipped from a release zip (the launchers' way of running the app) is updated:
a git checkout (it has a .git folder) or an installed package is left alone. The folder's
cache/ (saved choices), .venv/ (the environment the launcher made; it's re-synced from the
new uv.lock on the next start) and data/ are never touched.

How the files are swapped (`install`):
1. The zip is checked (one top folder, no paths leaving it, the version it says it is) and
   unzipped into `.update-staging/` inside the app's folder (the same disk, so files move
   rather than copy).
2. For each top-level file or folder in the release, every old file under it is moved into
   `.update-backup/<old version>/` and the new one moved into its place. Moving files one
   by one (not whole folders) also works on Windows for the uv.exe the launcher is running:
   a running program's file can be renamed there, not overwritten.
3. If anything fails, the moves are undone. The backup is kept after a successful update.

The running app still has the old code loaded, so it has to be restarted to finish.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import ssl
import stat
import sys
import time
import tomllib
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .version import __version__

#: the GitHub repository whose releases are checked
REPO = "friedmanroy/spatial-visualizer"
#: the latest release, as GitHub's API describes it. SPATIAL_VISUALIZER_UPDATE_URL replaces
#: it (for testing against a local copy of that answer).
LATEST_URL = os.environ.get("SPATIAL_VISUALIZER_UPDATE_URL",
                            f"https://api.github.com/repos/{REPO}/releases/latest")
#: the app's folder: the one holding pyproject.toml, the launchers and viewer/
APP_DIR = Path(__file__).resolve().parent.parent
#: never touched by an update, even if a release had them
PROTECTED = {"cache", ".venv", "data", ".git", ".update-staging", ".update-backup", ".update-download"}
#: files that must stay runnable on macOS and Linux (zips can lose the flag)
_EXECUTABLES = ("Start Spatial Visualizer (Mac).command", "install_vis.bash", "uv/mac-arm64/uv",
                "uv/mac-x64/uv", "Start Spatial Visualizer (Linux).sh",
                "Start Spatial Visualizer (Linux).desktop", "uv/linux-x64/uv", "uv/linux-arm64/uv")
_TIMEOUT_S = 30
_USER_AGENT = "spatial-visualizer-updater"


class UpdateError(Exception):
    """Something the user should be told, in words."""


@dataclass
class Release:
    version: str   # e.g. "0.9.0"
    tag: str       # e.g. "v0.9.0"
    url: str       # the release's page
    zip_name: str  # this system's zip
    zip_url: str


# ---------------------------------------------------------------- checking
def parse_version(text: str) -> tuple[int, ...]:
    """(0, 9, 0) for "v0.9.0" / "0.9.0"; anything after the numbers ("-rc1") is ignored."""
    m = re.match(r"v?(\d+(?:\.\d+)*)", text.strip())
    if not m:
        raise UpdateError(f"Can't read the version {text!r}.")
    return tuple(int(p) for p in m.group(1).split("."))


def is_newer(latest: str, current: str) -> bool:
    a, b = parse_version(latest), parse_version(current)
    width = max(len(a), len(b))
    return a + (0,) * (width - len(a)) > b + (0,) * (width - len(b))


def zip_suffix() -> str | None:
    """The end of this system's release zip's name, or None if there's no zip for it."""
    if sys.platform == "darwin":
        return "-mac.zip"
    if sys.platform == "win32":
        return "-windows.zip"
    if sys.platform.startswith("linux"):
        return "-linux.zip"
    return None


def why_not_updatable(app_dir: Path = APP_DIR) -> str | None:
    """Why this copy can't update itself (None: it can)."""
    if (app_dir / ".git").exists():
        return ("This copy is a git checkout: update it with <code>git pull</code> (and "
                "<code>uv sync</code> if the dependencies changed).")
    pyproject = app_dir / "pyproject.toml"
    if not pyproject.is_file() or not (app_dir / "viewer" / "__init__.py").is_file():
        return ("This copy was installed as a package, not unzipped from a release: update it "
                "the way it was installed (e.g. <code>pip install --upgrade</code>).")
    if zip_suffix() is None:
        return ("There's no release zip for this system: download the new version from the "
                f"<a href='https://github.com/{REPO}/releases' target='_blank'>Releases page</a>.")
    if not os.access(app_dir, os.W_OK):
        return f"The app's folder ({app_dir}) can't be written to."
    return None


def _open(url: str, accept: str):
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, "Accept": accept})
    context = None
    if url.startswith("https://"):
        try:  # the Python the launchers install may not see the system's certificates
            import certifi
            context = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            context = ssl.create_default_context()
    return urllib.request.urlopen(request, timeout=_TIMEOUT_S, context=context)


def latest_release() -> Release:
    """The latest release and this system's zip in it (asks GitHub; needs the internet)."""
    try:
        with _open(LATEST_URL, "application/vnd.github+json") as resp:
            info = json.load(resp)
    except Exception as exc:
        raise UpdateError(f"Couldn't reach GitHub to look for a new version ({exc}).") from exc
    tag = str(info.get("tag_name", ""))
    suffix = zip_suffix()
    if suffix is None:
        raise UpdateError("There's no release zip for this system.")
    assets = [a for a in info.get("assets", []) if str(a.get("name", "")).endswith(suffix)]
    if not tag or not assets:
        raise UpdateError(f"The latest release ({tag or 'unnamed'}) has no zip for this system.")
    return Release(version=".".join(map(str, parse_version(tag))), tag=tag,
                   url=str(info.get("html_url", f"https://github.com/{REPO}/releases")),
                   zip_name=str(assets[0]["name"]), zip_url=str(assets[0]["browser_download_url"]))


def current_version() -> str:
    return __version__


# ---------------------------------------------------------------- downloading
def download(release: Release, dest: Path, report: Callable[[str], None] = lambda s: None) -> Path:
    """Downloads the release's zip into the folder `dest`; its path."""
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / release.zip_name
    try:
        with _open(release.zip_url, "application/octet-stream") as resp, open(path, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            done, last = 0, 0.0
            while chunk := resp.read(1 << 20):
                out.write(chunk)
                done += len(chunk)
                if time.monotonic() - last > 0.5:
                    last = time.monotonic()
                    report(f"Downloading {release.zip_name}: {done / 1e6:.0f}"
                           + (f" of {total / 1e6:.0f} MB" if total else " MB"))
    except Exception as exc:
        raise UpdateError(f"The download failed ({exc}).") from exc
    return path


# ---------------------------------------------------------------- installing
def _unzip(zip_path: Path, staging: Path, version: str) -> Path:
    """Unzips the release into `staging` after checking it; its top folder."""
    try:
        zf = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile as exc:
        raise UpdateError("The downloaded file isn't a zip.") from exc
    with zf:
        names = [i.filename for i in zf.infolist()]
        tops = {n.split("/", 1)[0] for n in names if n.strip("/")}
        if len(tops) != 1:
            raise UpdateError("The zip isn't laid out like a release (one folder at the top).")
        for n in names:
            parts = Path(n).parts
            if n.startswith(("/", "\\")) or ".." in parts or ":" in n:
                raise UpdateError(f"The zip has a path that leaves its folder: {n!r}.")
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        for info in zf.infolist():
            target = staging / info.filename
            zf.extract(info, staging)
            mode = (info.external_attr >> 16) & 0o777
            if mode and not info.is_dir():
                os.chmod(target, mode)
    root = staging / tops.pop()
    try:
        with open(root / "pyproject.toml", "rb") as f:
            found = tomllib.load(f)["project"]["version"]
    except (OSError, KeyError, ValueError) as exc:
        raise UpdateError("The zip has no readable pyproject.toml.") from exc
    if parse_version(found) != parse_version(version):
        raise UpdateError(f"The zip holds version {found}, not {version}.")
    if not (root / "viewer" / "__init__.py").is_file():
        raise UpdateError("The zip has no viewer/ package.")
    return root


def _files(path: Path) -> list[Path]:
    """The files under `path` (itself if it's a file), deepest last."""
    if path.is_file() or path.is_symlink():
        return [path]
    return sorted(p for p in path.rglob("*") if p.is_file() or p.is_symlink())


def install(zip_path: Path, version: str, app_dir: Path = APP_DIR,
            report: Callable[[str], None] = lambda s: None) -> Path:
    """Installs the release zip at `zip_path` (of `version`) over `app_dir`; the folder the
    replaced files were moved to. Undoes everything it moved if it fails."""
    staging = app_dir / ".update-staging"
    backup = app_dir / ".update-backup" / f"v{current_version()}-{time.strftime('%Y%m%d-%H%M%S')}"
    report("Checking and unzipping the new version")
    try:
        new_root = _unzip(zip_path, staging, version)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    moved: list[tuple[Path, Path]] = []  # (from, to), to undo in reverse

    def move(src: Path, dst: Path):
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.replace(src, dst)
        moved.append((src, dst))

    report("Replacing the app's files")
    try:
        for entry in sorted(new_root.iterdir()):
            if entry.name in PROTECTED:
                continue
            old = app_dir / entry.name
            if old.exists() or old.is_symlink():
                for f in _files(old):
                    move(f, backup / f.relative_to(app_dir))
            for f in _files(entry):
                move(f, app_dir / f.relative_to(new_root))
            if old.is_dir():  # folders the old version had and the new one doesn't
                for d in sorted((p for p in old.rglob("*") if p.is_dir()), reverse=True):
                    if not any(d.iterdir()):
                        d.rmdir()
    except Exception as exc:
        for src, dst in reversed(moved):
            try:
                src.parent.mkdir(parents=True, exist_ok=True)
                os.replace(dst, src)
            except OSError:
                pass
        raise UpdateError(f"Replacing the files failed, and the old ones were put back ({exc}).") from exc
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    for rel in _EXECUTABLES:
        p = app_dir / rel
        if p.is_file():
            p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return backup
