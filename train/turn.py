"""The TURN table: how often a move with offset j follows a move with offset i, pooled over the city and the day.

A move is a step t -> t+1 of a trip in which the cell changes. Its previous move is the last earlier move of the same
trip (steps without movement are skipped). The n_m = W*W - 1 offsets of the window W = 2K + 1, without the stay offset,
are numbered in order ("slots"). TURN[i, j] = number of moves with slot j whose previous move has slot i.

Release file release_turn[_f<f>s1][_k<k>].npz: counts int64 (n_m, n_m) and meta (json). This module reads only release files.
"""
import json
import os
import re

import numpy as np

FORMAT = "release_turn"
FORMAT_VERSION = 1
NAME_RE = re.compile(r"release_turn(_f[0-9]+s1)?(_k[0-9]+)?\.npz")


def move_slots(K):
    """-> (slot_of_off (W*W,) with -1 at the stay offset, off_of_slot (n_m,)), int64."""
    W = 2 * int(K) + 1
    stay = int(K) * W + int(K)
    off_of_slot = np.array([k for k in range(W * W) if k != stay], np.int64)
    slot_of_off = np.full(W * W, -1, np.int64)
    slot_of_off[off_of_slot] = np.arange(len(off_of_slot))
    return slot_of_off, off_of_slot


def reverse_slot(K):
    """(n_m,) slot of the opposite offset of each slot."""
    W = 2 * int(K) + 1
    slot_of_off, off_of_slot = move_slots(K)
    dr, dc = off_of_slot // W - K, off_of_slot % W - K
    return slot_of_off[(-dr + K) * W + (-dc + K)]


def turn_counts(cells, length, nx, K):
    """Padded trips (n, T), -1 padding -> TURN (n_m, n_m) int64. Raises on a move longer than K cells."""
    cells, length = np.asarray(cells, np.int64), np.asarray(length, np.int64)
    W = 2 * int(K) + 1
    n_m = W * W - 1
    inside = np.arange(1, cells.shape[1])[None, :] < length[:, None]
    a, b = cells[:, :-1], cells[:, 1:]
    trip, t = np.nonzero(inside & (a != b))              # by trip, then by time
    c0, c1 = a[trip, t], b[trip, t]
    dr, dc = c1 // nx - c0 // nx, c1 % nx - c0 % nx
    if not ((np.abs(dr) <= K) & (np.abs(dc) <= K)).all():
        raise ValueError(f"a move is outside the window K = {K}")
    slot = move_slots(K)[0][(dr + K) * W + (dc + K)]
    i = np.nonzero(trip[1:] == trip[:-1])[0] + 1         # moves that have a previous move
    return np.bincount(slot[i - 1] * n_m + slot[i], minlength=n_m * n_m).reshape(n_m, n_m).astype(np.int64)


def direction_from_counts(counts, K):
    """Share of moves that repeat, and that reverse, the previous move."""
    counts = np.asarray(counts, np.float64)
    tot = counts.sum()
    if tot == 0:
        return float("nan"), float("nan")
    idx = np.arange(len(counts))
    return float(counts[idx, idx].sum() / tot), float(counts[idx, reverse_slot(K)].sum() / tot)


def turn_law(counts, lam=1.0):
    """Smoothed P(j | i) (n_m, n_m) and its marginal P(j) (n_m,), float64."""
    T = np.asarray(counts, np.float64) + float(lam)
    return T / T.sum(1, keepdims=True), T.sum(0) / T.sum()


def turn_log_ratio(counts, lam=1.0):
    """log(P(j | i) / P(j)): the term that the turn table adds to the move logits."""
    P, p = turn_law(counts, lam)
    return np.log(P) - np.log(p)[None, :]


def jsd(p, q):
    """Jensen-Shannon divergence (nats) of two non-negative arrays, normalised here."""
    p = np.asarray(p, np.float64).ravel()
    q = np.asarray(q, np.float64).ravel()
    p, q = p / max(p.sum(), 1e-300), q / max(q.sum(), 1e-300)
    m = (p + q) / 2

    def kl(a):
        nz = a > 0
        return float((a[nz] * np.log(a[nz] / m[nz])).sum())
    return 0.5 * kl(p) + 0.5 * kl(q)


# ---------------------------------------------------------------- release file
def _check(meta, counts):
    if (meta.get("format"), meta.get("format_version"), meta.get("role")) != (FORMAT, FORMAT_VERSION, "release"):
        raise ValueError(f"not a {FORMAT} v{FORMAT_VERSION} release file")
    n_m = (2 * int(meta["max_offset"]) + 1) ** 2 - 1
    if counts.shape != (n_m, n_m) or counts.dtype != np.int64 or (counts < 0).any():
        raise ValueError(f"counts must be non-negative int64 ({n_m}, {n_m}), got {counts.dtype} {counts.shape}")
    k = int(meta.get("k") or 0)
    if ((counts > 0) & (counts < k)).any():
        raise ValueError(f"TURN file says k = {k} but has a count between 1 and {k - 1}")


def write_release_turn(path, counts, meta):
    if not NAME_RE.fullmatch(os.path.basename(path)):
        raise ValueError(f"TURN file name must match {NAME_RE.pattern}, got {path!r}")
    _check(meta, counts)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, counts=counts, meta=np.array(json.dumps(meta)))


def read_release_turn(path, agg_meta):
    """-> counts, after checking that the file has the grid, offsets, cell factor and k of the other tables (agg_meta)."""
    z = np.load(path)
    meta, counts = json.loads(str(z["meta"])), z["counts"]
    _check(meta, counts)
    want = dict(f=(agg_meta.get("frame") or {}).get("cell_factor", 1), k=int(agg_meta.get("k") or 0),
                K=agg_meta["max_offset"], nx=agg_meta["grid"]["nx"], ny=agg_meta["grid"]["ny"])
    got = dict(f=meta["frame"]["cell_factor"], k=int(meta.get("k") or 0), K=meta["max_offset"],
               nx=meta["grid"]["nx"], ny=meta["grid"]["ny"])
    if want != got:
        raise ValueError(f"{path} does not match the other tables: {got} != {want}")
    return counts


def turn_path(cfg, root):
    """<artifacts>/release_turn[_f<f>s1][_k<k>].npz"""
    k, f = int(cfg["release"].get("k") or 0), (cfg.get("frame") or {}).get("cell_factor", 1)
    name = "release_turn" + (f"_f{f}s1" if f != 1 else "") + (f"_k{k}" if k else "") + ".npz"
    return os.path.join(root, cfg["artifacts"], name)
