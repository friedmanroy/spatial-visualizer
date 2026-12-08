"""Reading pieces of tiled, pyramidal (OME-)TIFF images - such as Xenium's morphology images -
without loading them whole and without extra dependencies.

A pyramid is one full-resolution image (a TIFF page) plus smaller copies of it, each half
(or so) the size of the one before: stored as the page's SubIFDs (OME-TIFF) or as the pages
following it marked as reduced-resolution (NewSubfileType bit 0). read_region reads just the
tiles covering a rectangle of one level. Tiles are decoded with Pillow (JPEG 2000, JPEG) or
zlib (Deflate); uncompressed tiles are read as they are. LZW-compressed images aren't supported.
"""
from __future__ import annotations

import io
import os
import struct
import threading
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

#: TIFF field types -> (struct code, size in bytes)
_TYPES = {1: ("B", 1), 2: ("s", 1), 3: ("H", 2), 4: ("I", 4), 5: ("II", 8), 6: ("b", 1), 7: ("B", 1),
          8: ("h", 2), 9: ("i", 4), 10: ("ii", 8), 11: ("f", 4), 12: ("d", 8), 13: ("I", 4),
          16: ("Q", 8), 17: ("q", 8), 18: ("Q", 8)}
_JPEG2000 = (33003, 33004, 33005, 34712)
#: how many decoded tiles are kept (per TiffPyramid) for panning back over them
_TILE_CACHE = 96


@dataclass
class Level:
    """One resolution of a pyramid: its size, tile layout and where its tiles are."""
    width: int
    height: int
    tile_w: int  # tiles: tile_w x tile_h; strips: width x rows per strip
    tile_h: int
    offsets: np.ndarray
    counts: np.ndarray
    compression: int
    dtype: np.dtype
    samples: int
    predictor: int = 1
    jpeg_tables: bytes | None = None
    downsample: float = 1.0  # full-resolution px per px of this level

    @property
    def tiles_across(self) -> int:
        return -(-self.width // self.tile_w)


@dataclass
class TiffPyramid:
    path: str
    levels: list[Level]  # full resolution first
    description: str = ""
    _cache: OrderedDict = field(default_factory=OrderedDict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def width(self) -> int:
        return self.levels[0].width

    @property
    def height(self) -> int:
        return self.levels[0].height

    @property
    def samples(self) -> int:
        return self.levels[0].samples

    def level_for_side(self, max_side: int) -> int:
        """The finest level whose longest side is at most `max_side` (the coarsest if none is)."""
        for k, lv in enumerate(self.levels):
            if max(lv.width, lv.height) <= max_side:
                return k
        return len(self.levels) - 1

    def read_region(self, k: int, x0: int, x1: int, y0: int, y1: int) -> np.ndarray:
        """Pixels [y0:y1, x0:x1] of level `k` ((h, w) or (h, w, samples))."""
        lv = self.levels[k]
        x0, x1 = max(0, x0), min(lv.width, x1)
        y0, y1 = max(0, y0), min(lv.height, y1)
        shape = (max(0, y1 - y0), max(0, x1 - x0)) + ((lv.samples,) if lv.samples > 1 else ())
        out = np.zeros(shape, dtype=lv.dtype)
        if out.size == 0:
            return out
        for ty in range(y0 // lv.tile_h, (y1 - 1) // lv.tile_h + 1):
            for tx in range(x0 // lv.tile_w, (x1 - 1) // lv.tile_w + 1):
                tile = self._tile(k, ty * lv.tiles_across + tx)
                if tile is None:
                    continue
                ox, oy = tx * lv.tile_w, ty * lv.tile_h
                sx0, sy0 = max(x0, ox), max(y0, oy)
                sx1, sy1 = min(x1, ox + tile.shape[1]), min(y1, oy + tile.shape[0])
                if sx1 > sx0 and sy1 > sy0:
                    out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = tile[sy0 - oy:sy1 - oy, sx0 - ox:sx1 - ox]
        return out

    def read_level(self, k: int) -> np.ndarray:
        lv = self.levels[k]
        return self.read_region(k, 0, lv.width, 0, lv.height)

    def _tile(self, k: int, i: int) -> np.ndarray | None:
        key = (k, i)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        lv = self.levels[k]
        if i >= len(lv.offsets) or lv.counts[i] == 0:
            return None
        fd = os.open(self.path, os.O_RDONLY)
        try:
            raw = os.pread(fd, int(lv.counts[i]), int(lv.offsets[i]))
        finally:
            os.close(fd)
        tile = _decode(raw, lv)
        with self._lock:
            self._cache[key] = tile
            while len(self._cache) > _TILE_CACHE:
                self._cache.popitem(last=False)
        return tile


def _decode(raw: bytes, lv: Level) -> np.ndarray:
    c = lv.compression
    if c in _JPEG2000 or c == 7:
        from PIL import Image

        if c == 7 and lv.jpeg_tables:  # abbreviated JPEG: the tables are stored once, in the page
            raw = lv.jpeg_tables[:-2] + raw[2:]
        with Image.open(io.BytesIO(raw)) as im:
            arr = np.asarray(im)
        if arr.dtype != lv.dtype and arr.dtype.kind in "iu" and lv.dtype.kind in "iu":
            arr = arr.astype(lv.dtype)
        return arr
    if c == 1:
        data = raw
    elif c in (8, 32946):
        data = zlib.decompress(raw)
    else:
        raise ValueError(f"TIFF compression {c} isn't supported")
    per_row = lv.tile_w * lv.samples
    n_rows = len(data) // (per_row * lv.dtype.itemsize)
    arr = np.frombuffer(data, dtype=lv.dtype, count=n_rows * per_row).reshape(n_rows, lv.tile_w, lv.samples)
    if lv.predictor == 2:
        arr = np.cumsum(arr, axis=1, dtype=lv.dtype)
    return arr[..., 0] if lv.samples == 1 else arr


class _Reader:
    def __init__(self, path: str):
        self.f = open(path, "rb")
        head = self.f.read(16)
        self.e = "<" if head[:2] == b"II" else ">"
        if head[:2] not in (b"II", b"MM"):
            raise ValueError(f"{path} isn't a TIFF file")
        magic = struct.unpack(self.e + "H", head[2:4])[0]
        self.big = magic == 43
        if magic not in (42, 43):
            raise ValueError(f"{path} isn't a TIFF file")
        self.first = (struct.unpack(self.e + "Q", head[8:16])[0] if self.big
                      else struct.unpack(self.e + "I", head[4:8])[0])

    def ifd(self, offset: int) -> tuple[dict, int]:
        e, big = self.e, self.big
        self.f.seek(offset)
        n = struct.unpack(e + ("Q" if big else "H"), self.f.read(8 if big else 2))[0]
        size = 20 if big else 12
        block = self.f.read(n * size + (8 if big else 4))
        tags = {}
        for j in range(n):
            entry = block[j * size:(j + 1) * size]
            if big:
                tag, typ, count = struct.unpack(e + "HHQ", entry[:12])
                value = entry[12:20]
            else:
                tag, typ, count = struct.unpack(e + "HHI", entry[:8])
                value = entry[8:12]
            tags[tag] = (typ, count, value)
        nxt = struct.unpack(e + ("Q" if big else "I"), block[n * size:])[0]
        return tags, nxt

    def value(self, entry):
        typ, count, value = entry
        code, size = _TYPES.get(typ, ("B", 1))
        total = size * count
        if total > len(value):
            pos = struct.unpack(self.e + ("Q" if self.big else "I"), value[:8 if self.big else 4])[0]
            self.f.seek(pos)
            value = self.f.read(total)
        if typ == 2:
            return value[:count].rstrip(b"\0").decode("utf-8", "replace")
        if typ == 7:
            return bytes(value[:total])
        return np.array(struct.unpack(self.e + code * count, value[:total]))


def _level(r: _Reader, tags: dict) -> Level:
    def get(tag, default=None):
        return r.value(tags[tag]) if tag in tags else default

    width, height = int(get(256)[0]), int(get(257)[0])
    bits = int(get(258, np.array([8]))[0])
    fmt = int(get(339, np.array([1]))[0])
    kind = {1: "u", 2: "i", 3: "f"}.get(fmt, "u")
    dtype = np.dtype(f"{r.e}{kind}{bits // 8}")
    if 322 in tags:
        tw, th = int(get(322)[0]), int(get(323)[0])
        offsets, counts = get(324), get(325)
    else:
        tw, th = width, int(get(278, np.array([height]))[0])
        offsets, counts = get(273), get(279)
    tables = get(347)
    return Level(width, height, tw, th, np.asarray(offsets, dtype=np.int64), np.asarray(counts, dtype=np.int64),
                 int(get(259, np.array([1]))[0]), dtype, int(get(277, np.array([1]))[0]),
                 int(get(317, np.array([1]))[0]),
                 bytes(tables) if isinstance(tables, (bytes, np.ndarray)) and len(tables) else None)


def open_pyramids(path: str) -> list[TiffPyramid]:
    """Each full-resolution image in the TIFF (e.g. each channel) with its smaller copies."""
    r = _Reader(path)
    try:
        pyramids: list[TiffPyramid] = []
        offset, seen = r.first, set()
        description = ""
        while offset and offset not in seen:
            seen.add(offset)
            tags, nxt = r.ifd(offset)
            if not description and 270 in tags:
                description = r.value(tags[270])
            subfile = int(r.value(tags[254])[0]) if 254 in tags else 0
            level = _level(r, tags)
            if subfile & 1 and pyramids:  # a reduced copy of the page before it
                pyramids[-1].levels.append(level)
            else:
                levels = [level]
                if 330 in tags:
                    for sub in np.atleast_1d(r.value(tags[330])):
                        levels.append(_level(r, r.ifd(int(sub))[0]))
                pyramids.append(TiffPyramid(path, levels))
            offset = nxt
        for p in pyramids:
            p.description = description
            p.levels.sort(key=lambda lv: -lv.width)
            for lv in p.levels:
                lv.downsample = p.levels[0].width / lv.width
        return pyramids
    finally:
        r.f.close()
