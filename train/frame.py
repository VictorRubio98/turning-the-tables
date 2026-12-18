"""Grids with larger cells: a frame with cell factor f merges f x f cells of the original grid into one.

Pure geometry, no files are read. Cell ids are row-major: id = row * nx + col, with row 0 in the south.
"""
import copy

import numpy as np


def frame_of(cfg):
    """Cell factor of a config; 1 (the original grid) without a "frame" block."""
    return int((cfg.get("frame") or {}).get("cell_factor", 1))


def native_cfg(cfg):
    """The config of the original grid behind a config with larger cells (a copy of cfg if it has no frame)."""
    out = copy.deepcopy(cfg)
    fr = out.pop("frame", None)
    if fr:
        nat = fr["native"]
        out["grid"].update(nx=nat["nx"], ny=nat["ny"], cell_m=nat["cell_m"])
        for k in ("max_offset", "step_s", "max_len", "n_bins", "bin_hours"):
            out[k] = nat[k]
    return out


def frame_grid(nx, ny, cell_m, K, f):
    """Grid and largest offset after merging f x f cells: every size is divided by f and rounded up."""
    nx_f, ny_f = -(-int(nx) // f), -(-int(ny) // f)
    return dict(nx_f=nx_f, ny_f=ny_f, n_cells_f=nx_f * ny_f, cell_m_f=cell_m if f == 1 else f * cell_m, K_f=-(-int(K) // f))


def coarsen_cells(cells, f, nx):
    """Cell ids on the original grid (nx columns) -> ids of their f x f blocks. Padding (-1) stays -1."""
    cells = np.asarray(cells)
    if f == 1:
        return cells
    c = cells.astype(np.int64)
    out = ((c // nx) // f) * -(-int(nx) // f) + (c % nx) // f
    return np.where(c >= 0, out, -1).astype(cells.dtype)
