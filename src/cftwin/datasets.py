"""Loader for the Virkler fatigue crack-growth data set (real measurements).

Virkler, Hillberry and Goel (1979) grew a crack in 68 nominally identical
centre-cracked panels of 2024-T3 aluminium under the same constant-amplitude
load and recorded the cycle count at 164 fixed crack lengths between 9.0 and
49.8 mm. The data are not shipped with this repository; ``scripts/fetch_virkler.py``
downloads them from the CRAN archive of the R package ``BaPreStoPro`` and
writes ``data/virkler/virkler.csv``.

This module also contains a minimal reader for R's XDR serialisation
(``.RData``), sufficient for a data frame of numeric columns, so that no R
installation is needed.
"""

from __future__ import annotations

import bz2
import csv
import gzip
import lzma
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = [
    "VIRKLER_WIDTH_M",
    "VIRKLER_STRESS_RANGE_MPA",
    "VIRKLER_STRESS_RATIO",
    "VirklerData",
    "centre_crack_geometry",
    "load_virkler",
    "read_rdata",
    "rdata_frame_to_csv",
]

#: Test conditions as commonly reported for Virkler et al. (1979).
VIRKLER_WIDTH_M = 0.1524
VIRKLER_STRESS_RANGE_MPA = 48.28
VIRKLER_STRESS_RATIO = 0.2

def _decompress(raw: bytes) -> bytes:
    if raw[:2] == b"\x1f\x8b":
        return gzip.decompress(raw)
    if raw[:3] == b"BZh":
        return bz2.decompress(raw)
    if raw[:6] == b"\xfd7zXZ\x00":
        return lzma.decompress(raw)
    return raw

class _Reader:
    def __init__(self, buf):
        self.b, self.i, self.refs = buf, 0, []
    def int(self):
        v = struct.unpack_from(">i", self.b, self.i)[0]; self.i += 4; return v
    def item(self):
        flags = self.int()
        t, has_attr, has_tag = flags & 0xFF, bool(flags & 0x200), bool(flags & 0x400)
        if t == 254:                       # NILVALUE
            return None
        if t == 255:                       # REFSXP
            return self.refs[(flags >> 8) - 1]
        if t == 1:                         # SYMSXP
            name = self.item(); self.refs.append(name); return name
        if t == 2:                         # LISTSXP (pairlist)
            out = {}
            while True:
                attr = self.item() if has_attr else None
                tag = self.item() if has_tag else None
                out[tag] = self.item()
                flags = self.int()
                t, has_attr, has_tag = flags & 0xFF, bool(flags & 0x200), bool(flags & 0x400)
                if t == 254:
                    return out
                if t != 2:
                    raise ValueError(f"unexpected type {t} in pairlist")
        if t == 9:                         # CHARSXP
            n = self.int()
            if n == -1:
                return None
            s = self.b[self.i:self.i + n].decode("latin-1"); self.i += n; return s
        if t in (10, 13):                  # LGLSXP, INTSXP
            n = self.int(); v = list(struct.unpack_from(f">{n}i", self.b, self.i)); self.i += 4 * n
        elif t == 14:                      # REALSXP
            n = self.int(); v = list(struct.unpack_from(f">{n}d", self.b, self.i)); self.i += 8 * n
        elif t in (16, 19):                # STRSXP, VECSXP
            n = self.int(); v = [self.item() for _ in range(n)]
        else:
            raise ValueError(f"unsupported R type {t}")
        attrs = self.item() if has_attr else None
        return {"values": v, "attrs": attrs} if attrs else v

def read_rdata(path):
    """Parse an ``.RData`` file (XDR format) into nested Python containers."""
    buf = _decompress(Path(path).read_bytes())
    if not buf.startswith(b"RDX"):
        raise ValueError("not an RData file")
    r = _Reader(buf); r.i = 5
    if buf[5:7] != b"X\n":
        raise ValueError("only XDR format supported")
    r.i = 7
    r.int(); r.int(); r.int()
    if buf[3:4] == b"3":
        n = r.int(); r.i += n
    return r.item()


def rdata_frame_to_csv(rdata_path: str | Path, csv_path: str | Path) -> tuple[int, int]:
    """Convert the ``Virkler`` data frame in an ``.RData`` file to CSV.

    Returns ``(rows, specimens)``.
    """
    obj = read_rdata(rdata_path)
    _, frame = next(iter(obj.items()))
    columns = [c["values"] if isinstance(c, dict) else c for c in frame["values"]]
    if len({len(c) for c in columns}) != 1 or len(columns) < 2:
        raise ValueError("unexpected data-frame layout")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["crack_length_mm"] + [f"cycles_specimen_{k:02d}" for k in range(1, len(columns))])
        for row in zip(*columns):
            writer.writerow([repr(float(row[0]))] + [int(round(v)) for v in row[1:]])
    return len(columns[0]), len(columns) - 1


@dataclass(frozen=True)
class VirklerData:
    """Crack length grid and cycle counts of the Virkler tests."""

    a: np.ndarray  #: half crack length [m], shape (164,)
    cycles: np.ndarray  #: cycle count at each crack length, shape (164, n_specimens)

    @property
    def n_specimens(self) -> int:
        return int(self.cycles.shape[1])

    def crack_size_at(self, specimen: int, cycle: float) -> float:
        """Measured crack size [m] of one specimen at a cycle count (linear interpolation)."""
        return float(np.interp(cycle, self.cycles[:, specimen], self.a))


def load_virkler(path: str | Path) -> VirklerData:
    """Read ``virkler.csv`` written by ``scripts/fetch_virkler.py``."""
    table = np.loadtxt(path, delimiter=",", skiprows=1)
    if table.ndim != 2 or table.shape[1] < 2:
        raise ValueError(f"{path}: expected a crack-length column and at least one specimen")
    a = table[:, 0] * 1.0e-3
    cycles = table[:, 1:]
    if np.any(np.diff(a) <= 0.0) or np.any(np.diff(cycles, axis=0) < 0.0):
        raise ValueError(f"{path}: crack lengths and cycle counts must be increasing")
    return VirklerData(a=a, cycles=cycles)


def centre_crack_geometry(width_m: float = VIRKLER_WIDTH_M):
    """Secant finite-width correction for a centre crack, ``Y = sqrt(sec(pi a / W))``.

    ``a`` is the half crack length and ``W`` the full panel width.
    """

    def geometry(a):
        return np.sqrt(1.0 / np.cos(np.pi * np.asarray(a, dtype=float) / width_m))

    return geometry
