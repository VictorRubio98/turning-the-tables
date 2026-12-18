"""Utility measures: Jensen-Shannon divergence (nats) between the distributions of generated and real trips."""
import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import entropy

METRICS = ["jump", "visits", "duration", "displacement", "detour"]


@dataclass
class GridInfo:
    nx: int
    ny: int
    cell_m: float
    K: int                                               # largest offset per step, in cells
    max_len: int

    @classmethod
    def from_cfg(cls, cfg):
        g = cfg["grid"]
        return cls(nx=g["nx"], ny=g["ny"], cell_m=float(g["cell_m"]), K=cfg["max_offset"], max_len=cfg["max_len"])


def jsd(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    p, q = p / max(p.sum(), 1e-300), q / max(q.sum(), 1e-300)
    m = (p + q) / 2
    return float(0.5 * entropy(p, m) + 0.5 * entropy(q, m))


def xy(cells, g):
    """Cell centres in metres from the south-west corner."""
    return (cells % g.nx + 0.5) * g.cell_m, (cells // g.nx + 0.5) * g.cell_m


def trip_stats(cells, length, g):
    """Statistics of padded trips (n, T), -1 padding."""
    cells, length = np.asarray(cells), np.asarray(length)
    n, T = cells.shape
    valid = np.arange(T)[None] < length[:, None]
    x, y = xy(np.where(valid, cells, 0), g)
    step = np.hypot(np.diff(x, axis=1), np.diff(y, axis=1))
    rows, last = np.arange(n), length - 1
    return dict(steps=step[valid[:, 1:]], visits=cells[valid], length=length, path=(step * valid[:, 1:]).sum(1),
                disp=np.hypot(x[rows, last] - x[:, 0], y[rows, last] - y[:, 0]))


def detour(st, g):
    """Path length / displacement, for the trips that end at least one cell away from their origin."""
    ok = st["disp"] >= g.cell_m
    return st["path"][ok] / st["disp"][ok]


def histograms(st, g):
    jump_max, dmax = g.K * math.sqrt(2) * g.cell_m, math.hypot(g.nx, g.ny) * g.cell_m
    return {
        "jump": np.histogram(np.minimum(st["steps"], jump_max), bins=np.arange(0, jump_max + 100, 50))[0],          # 50 m
        "visits": np.bincount(st["visits"], minlength=g.nx * g.ny),                                                # cells
        "duration": np.histogram(st["length"], bins=np.arange(1, g.max_len + 7, 5))[0],                             # 5 steps
        "displacement": np.histogram(np.minimum(st["disp"], dmax - 1), bins=np.arange(0, dmax + 250, 250))[0],      # 250 m
        "detour": np.histogram(np.minimum(detour(st, g), 19.99), bins=np.geomspace(1, 20, 41))[0],                  # 40 log bins
    }


def compare(gen, real, g):
    """gen, real: (cells, length) -> the JSD of each measure, and the median displacement (m) and detour."""
    sg, sr = trip_stats(*gen, g), trip_stats(*real, g)
    hg, hr = histograms(sg, g), histograms(sr, g)
    out = {k: jsd(hg[k], hr[k]) for k in METRICS}
    for name, s in (("gen", sg), ("real", sr)):
        out[f"{name}_med_disp_m"], out[f"{name}_med_detour"] = float(np.median(s["disp"])), float(np.median(detour(s, g)))
    return out
