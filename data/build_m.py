"""Build the released tables MOVE, START, END and DUR of a config from the gridded trips of the release part.

    python data/build_m.py --config configs/porto_v1_m.json          # original cells, six time bins, all counts
    python data/build_m.py --config configs/porto_v1_f2s1_k5.json    # larger cells, one time bin, counts below 5 removed

Reads <artifacts>/seq_train.npz (format in the README) and writes <artifacts>/<release.file> (format in
train/release_m.py). A trip x_0 ... x_{n-1} gives, with b(t) the time bin of step t:
  START (b(0), x_0)    MOVE (b(t), x_t, offset of x_{t+1}) for t < n-1    END (b(n-1), x_{n-1})    DUR (b(0), n)
A trip cut at the maximum length also counts in END, at its last cell. With k > 0, the entries of every table with a
count below k are removed. The entries and records removed are printed; the release file says k but not these numbers.
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from train.common import aggregates_path, load_config  # noqa: E402
from train.frame import coarsen_cells, frame_grid, frame_of, native_cfg  # noqa: E402
from train.release_m import FORMAT, FORMAT_VERSION, PARTS, part_cols, read_tables, write_release_m  # noqa: E402


def load_release_seq(cfg, root):
    """Trips of the release part on the cells of cfg -> dict(cells, length, dep_min). Checks the input file."""
    z = np.load(os.path.join(root, cfg["artifacts"], f"seq_{cfg['release']['source_split']}.npz"))
    m = z["capped"].astype(bool)
    cells, length = z["cells"][m].astype(np.int64), z["length"][m].astype(np.int64)
    nat, f = native_cfg(cfg), frame_of(cfg)
    nx, ny, K = nat["grid"]["nx"], nat["grid"]["ny"], nat["max_offset"]
    valid = np.arange(cells.shape[1])[None] < length[:, None]
    if length.min() < 1 or length.max() > nat["max_len"]:
        raise ValueError(f"trip lengths must be in [1, {nat['max_len']}]")
    if (cells[~valid] != -1).any() or (cells[valid] < 0).any() or (cells[valid] >= nx * ny).any():
        raise ValueError(f"cells must be in [0, {nx * ny}), and -1 after the end of the trip")
    mv, a, b = valid[:, 1:], cells[:, :-1], cells[:, 1:]
    if max(np.abs(b // nx - a // nx)[mv].max(), np.abs(b % nx - a % nx)[mv].max()) > K:
        raise ValueError(f"a step is longer than max_offset = {K} cells")
    g = frame_grid(nx, ny, nat["grid"]["cell_m"], K, f)
    if (g["nx_f"], g["ny_f"], g["K_f"]) != (cfg["grid"]["nx"], cfg["grid"]["ny"], cfg["max_offset"]):
        raise ValueError(f"the config does not match its cell factor {f}: expected {g}")
    return dict(cells=coarsen_cells(cells, f, nx), length=length, dep_min=z["dep_min"][m])


def step_bins(dep_min, T, cfg):
    minutes = dep_min.astype(np.float32)[:, None] + np.arange(T, dtype=np.float32)[None] * np.float32(cfg["step_s"] / 60.0)
    return np.floor(np.mod(minutes, np.float32(1440)) / np.float32(cfg["bin_hours"] * 60)).astype(np.int64) % cfg["n_bins"]


def count(part, *cols):
    """Distinct rows of the key columns and how often each appears."""
    key, value = np.unique(np.stack(cols, 1), axis=0, return_counts=True)
    g = dict(zip(part_cols(part)[1:], key.T))
    return dict(g, level=np.zeros(len(value), np.int64), value=value)


def build(cfg, root):
    """-> (parts, D, meta) with all the counts."""
    seq = load_release_seq(cfg, root)
    cells, length = seq["cells"], seq["length"]
    n, T = cells.shape
    nx, K = cfg["grid"]["nx"], cfg["max_offset"]
    bins = step_bins(seq["dep_min"], T, cfg)
    mv = np.arange(1, T)[None] < length[:, None]
    a, b = cells[:, :-1][mv], cells[:, 1:][mv]
    off = (b // nx - a // nx + K) * (2 * K + 1) + (b % nx - a % nx + K)
    i, last = np.arange(n), length - 1
    parts = {"MOVE": count("MOVE", bins[:, :-1][mv], a, off), "END": count("END", bins[i, last], cells[i, last]),
             "START": count("START", bins[:, 0], cells[:, 0])}
    meta = dict(format=FORMAT, format_version=FORMAT_VERSION, role="release", parts=PARTS, dataset=cfg["dataset"],
                grid=cfg["grid"], frame=dict(cell_factor=frame_of(cfg)), trips=n, k=cfg["release"].get("k"),
                **{x: cfg[x] for x in ("step_s", "max_len", "n_bins", "bin_hours", "max_offset", "tz_offset_h", "bbox")})
    return parts, count("D", bins[:, 0], length), meta


def suppress(table, k):
    """Remove the entries with a count below k."""
    keep = table["value"] >= k
    return {c: v[keep] for c, v in table.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    parts, D, meta = build(cfg, ROOT)
    full, k = dict(parts, D=D), int(meta["k"] or 0)
    out = {p: suppress(t, k) for p, t in full.items()}
    if k:
        del meta["trips"]                                # the total before the suppression is not released
    path = aggregates_path(cfg, ROOT)
    write_release_m(path, out, out["D"], meta)
    read_tables(path)                                    # checks the written file
    print("wrote", os.path.relpath(path, ROOT))
    for p, t in full.items():
        e, r = len(t["value"]), int(t["value"].sum())
        de, dr = e - len(out[p]["value"]), r - int(out[p]["value"].sum())
        print(f"  {'DUR' if p == 'D' else p:5s} {e:7d} entries {r:8d} records"
              + (f" | removed {de} entries ({de / e:.1%}), {dr} records ({dr / r:.2%})" if k else ""))


if __name__ == "__main__":
    main()
