"""Reader and writer of the release file release_M*.npz, which holds the tables MOVE, START, END and DUR.

Only non-zero entries are stored, as one array per column:
  MOVE_{level,bin,cell,off,value}   moves and stays: time bin, origin cell, offset in the W x W window, count
  START_{level,bin,cell,value}      first cell of the trips
  END_{level,bin,cell,value}        last cell of the trips
  D_{level,bin,len,value}           DUR: departure bin, number of steps, count
  meta (json)                       grid, time bins, largest offset, k
"level" is always 0. In an offset, off = (dr + K) * W + (dc + K) with W = 2K + 1.

This module reads only release files, never trips. data/build_m.py writes them.
"""
import json
import os
import re

import numpy as np

FORMAT = "release_M"
FORMAT_VERSION = 1
PARTS = ["MOVE", "END", "START"]
DTYPES = dict(level=np.int8, bin=np.int16, cell=np.int32, off=np.int16, len=np.int16, value=np.int32)


def part_cols(part):
    """Key columns of a table, in sort order (without value)."""
    if part == "D":
        return ["level", "bin", "len"]
    return ["level", "bin", "cell"] + (["off"] if part == "MOVE" else [])


def validate(z, meta):
    """Raise ValueError unless z (npz file or dict) is a well-formed release file: only the expected keys, positive counts,
    unique and sorted entries, and no count below k."""
    if (meta.get("format"), meta.get("format_version"), meta.get("role")) != (FORMAT, FORMAT_VERSION, "release"):
        raise ValueError(f"not a {FORMAT} v{FORMAT_VERSION} release file")
    expected = {f"{p}_{c}" for p in PARTS + ["D"] for c in part_cols(p) + ["value"]} | {"meta"}
    if meta.get("parts") != PARTS or set(z.keys()) != expected:
        raise ValueError(f"unexpected tables or columns: {sorted(set(z.keys()) ^ expected)}")
    for p in PARTS + ["D"]:
        arrs = {c: z[f"{p}_{c}"] for c in part_cols(p) + ["value"]}
        if len({a.shape for a in arrs.values()}) != 1 or any(a.dtype != DTYPES[c] for c, a in arrs.items()):
            raise ValueError(f"{p}: wrong shapes or types")
        if arrs["level"].any() or (arrs["value"] < max(1, int(meta.get("k") or 0))).any():
            raise ValueError(f"{p}: non-zero level, or a count below max(1, k)")
        d = np.diff(np.stack([arrs[c].astype(np.int64) for c in part_cols(p)], 1), axis=0)
        first = np.where((d != 0).any(1), d[np.arange(len(d)), (d != 0).argmax(1)], 0)
        if not (first > 0).all():
            raise ValueError(f"{p}: entries are not unique and sorted")


def write_release_m(path, parts, D, meta):
    """Sort, validate and save."""
    arr = {}
    for p, g in [(p, parts[p]) for p in PARTS] + [("D", D)]:
        cols = part_cols(p)
        g = {c: np.asarray(g[c]).astype(DTYPES[c]) for c in cols + ["value"]}
        order = np.lexsort([g[c].astype(np.int64) for c in reversed(cols)])
        arr.update({f"{p}_{c}": v[order] for c, v in g.items()})
    arr["meta"] = np.array(json.dumps(meta))
    validate(arr, meta)
    if not re.fullmatch(r"release_M[^/\\]*\.npz", os.path.basename(path)):
        raise ValueError(f"release file name must match release_M*.npz, got {path!r}")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, **arr)


def read_tables(path):
    """-> (tables, meta). tables are dense float32 arrays over the B time bins and L cells:
    C (B, L, W*W) moves, S (B, L) ends, O (B, L) starts, D (B, max_len + 1) durations, and N (B, L) = sum of C over the
    offsets + S, the number of steps spent in each cell."""
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    validate(z, meta)
    B, nx, ny = int(meta["n_bins"]), int(meta["grid"]["nx"]), int(meta["grid"]["ny"])
    L, K = nx * ny, int(meta["max_offset"])
    W = 2 * K + 1

    def dense(p, shape):
        out = np.zeros(shape, np.int64)
        key = tuple(z[f"{p}_{c}"].astype(np.int64) for c in part_cols(p)[1:])
        if any(len(a) and (a.min() < 0 or a.max() >= n) for a, n in zip(key, shape)):
            raise ValueError(f"{p}: an entry is out of range")
        np.add.at(out, key, z[f"{p}_value"].astype(np.int64))
        return out

    C, S, O = dense("MOVE", (B, L, W * W)), dense("END", (B, L)), dense("START", (B, L))
    D = dense("D", (B, int(meta["max_len"]) + 1))
    c, k = z["MOVE_cell"].astype(np.int64), z["MOVE_off"].astype(np.int64)
    r2, c2 = c // nx + k // W - K, c % nx + k % W - K
    if ((r2 < 0) | (r2 >= ny) | (c2 < 0) | (c2 >= nx)).any():
        raise ValueError("MOVE has moves that leave the grid")
    if not meta.get("k") and not (O.sum() == S.sum() == D.sum() == meta["trips"] and np.array_equal(D.sum(1), O.sum(1))):
        raise ValueError("the totals of START, END, DUR and the number of trips differ")
    N = C.sum(-1) + S
    if max(C.max(), N.max()) >= 2 ** 24:
        raise ValueError("counts exceed the exact range of float32")
    return {k: v.astype(np.float32) for k, v in dict(C=C, S=S, O=O, N=N, D=D).items()}, meta
