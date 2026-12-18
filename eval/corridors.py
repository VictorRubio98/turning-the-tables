"""Corridor analysis: where do the trips that use a busy road section begin and end? (Tables VII and VIII)

    python eval/corridors.py --config configs/porto_v1_m.json --groups B_fv_m,B_turn_m,B_turn_rw_m,T:best.pt --device cuda
    python eval/corridors.py --config configs/porto_v1_f2s1_k5.json --corridors_from configs/porto_v1_m.json --groups B_turn_f2s1k5

Corridors: the 10 squares of about 1 km with the largest flow in MOVE, more than 2 squares apart. They are chosen from the
released table, never from real or generated trips. A trip uses a corridor if it makes a move from one of its cells. For
each corridor, generated and real trips are compared in
  zones_jsd    JSD of the zones (8 x 8 over the grid) where the trips begin and end, mean of both
  through_ae   absolute error in the share of through trips (both ends at least 2 km from the corridor)
  use_re       relative error in the share of all trips that use the corridor
and the means over the corridors are added to results/<dataset>/corridors.tsv, one row per run and sampling seed.
--corridors_from takes the corridors from the release of another config: the larger cells use those of the original cells.
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from eval.data import load_split  # noqa: E402
from eval.metrics import GridInfo, jsd, xy  # noqa: E402
from eval.models import Generator, ResultsFile, runs_to_evaluate  # noqa: E402
from train.common import load_aggregates, load_config  # noqa: E402

N_CORRIDORS = 10
BLOCK_M = 1000.0                    # side of a corridor
MIN_GAP = 2                         # squares this close to a chosen one are skipped
N_ZONES = 8                         # zones per side of the grid
THROUGH_M = 2000.0
MIN_REAL = 30                       # corridors used by fewer real trips are left out
KEYS = ["zones_jsd", "through_ae", "use_re"]
COLS = ["dataset", "model", "run", "seed", "split", "n_gen", "n_real", "n_corridors"] + KEYS + ["config"]


def block_cells(g):
    """Cells per side of a corridor square."""
    return max(1, round(BLOCK_M / g.cell_m))


def block_of(cells, g):
    s = block_cells(g)
    return (cells // g.nx // s) * -(-g.nx // s) + cells % g.nx // s


def zone_of(cells, g):
    return (cells // g.nx * N_ZONES // g.ny) * N_ZONES + cells % g.nx * N_ZONES // g.nx


def same_blocks(g, h):
    """True if the squares of grids g and h cover the same areas."""
    sg, sh = block_cells(g) * g.cell_m, block_cells(h) * h.cell_m
    return (abs(sg - sh) <= 0.01 * max(sg, sh) and -(-g.nx // block_cells(g)) == -(-h.nx // block_cells(h))
            and -(-g.ny // block_cells(g)) == -(-h.ny // block_cells(h)))


def choose_corridors(C, g):
    """MOVE table C (bins, cells, offsets) -> ids of the corridor squares, by decreasing flow (stays do not count)."""
    out = C.sum((0, 2), dtype=np.float64) - C[..., C.shape[-1] // 2].sum(0, dtype=np.float64)
    nbx = -(-g.nx // block_cells(g))
    flow = np.bincount(block_of(np.arange(g.nx * g.ny), g), weights=out)
    chosen = []
    for b in np.argsort(-flow, kind="stable"):
        if len(chosen) == N_CORRIDORS or flow[b] <= 0:
            break
        if all(max(abs(b // nbx - c // nbx), abs(b % nbx - c % nbx)) > MIN_GAP for c in chosen):
            chosen.append(int(b))
    return chosen


def corridor_stats(cells, length, corridors, g):
    """Per corridor: trips that use it (number, share), zones of their first and last cells, share of through trips."""
    cells, length = np.asarray(cells, np.int64), np.asarray(length, np.int64)
    n, T = cells.shape
    moving = (np.arange(1, T)[None] < length[:, None]) & (cells[:, 1:] != cells[:, :-1])
    blocks = np.where(moving, block_of(np.maximum(cells[:, :-1], 0), g), -1)
    first, last = cells[:, 0], cells[np.arange(n), length - 1]
    side, nbx = block_cells(g) * g.cell_m, -(-g.nx // block_cells(g))
    out = []
    for b in corridors:
        use = (blocks == b).any(1)
        o, d = first[use], last[use]
        cx, cy = (b % nbx + 0.5) * side, (b // nbx + 0.5) * side
        far = [np.hypot(x - cx, y - cy) >= THROUGH_M for x, y in (xy(o, g), xy(d, g))]
        out.append(dict(n=int(use.sum()), use=float(use.mean()), origin=np.bincount(zone_of(o, g), minlength=N_ZONES ** 2),
                        dest=np.bincount(zone_of(d, g), minlength=N_ZONES ** 2),
                        through=float((far[0] & far[1]).mean()) if len(o) else 0.0))
    return out


def compare_corridors(gen, real):
    """corridor_stats of generated and real trips -> means over the corridors with enough real trips."""
    per = []
    for a, r in zip(gen, real):
        if r["n"] >= MIN_REAL:
            z = [jsd(a[k], r[k]) if a["n"] else float(np.log(2)) for k in ("origin", "dest")]
            per.append([(z[0] + z[1]) / 2, abs(a["through"] - r["through"]), abs(a["use"] - r["use"]) / r["use"]])
    if not per:
        raise ValueError(f"no corridor is used by {MIN_REAL} real trips")
    return dict(zip(KEYS, map(float, np.mean(per, 0))), n_corridors=len(per))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--corridors_from", default=None, help="config whose release gives the corridors (default: --config)")
    ap.add_argument("--groups", default="", help="comma-separated run groups, each NAME or NAME:CHECKPOINT")
    ap.add_argument("--split", default="test", choices=["val", "test"], help="real trips to compare with")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--n_gen", type=int, default=10000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dry", action="store_true", help="print only")
    args = ap.parse_args()
    cfg = load_config(args.config)
    gen, g = Generator(cfg, args.device), GridInfo.from_cfg(cfg)
    ccfg = load_config(args.corridors_from or args.config)
    cg = GridInfo.from_cfg(ccfg)
    if not same_blocks(g, cg):
        sys.exit("the corridors of --corridors_from are not the same areas on the grid of --config")
    corridors = choose_corridors(load_aggregates(ccfg, ROOT)[0]["C"], cg)
    test = load_split(cfg, ROOT, args.split)
    real = corridor_stats(test["cells"], test["length"], corridors, g)
    print(f"corridor squares {corridors}; real trips that use them {[r['n'] for r in real]}", flush=True)
    out = ResultsFile(cfg, args.config, "corridors", COLS, dry=args.dry)

    def row(model, run, seed, cells, length):
        return dict(dataset=cfg["dataset"], model=model, run=run, seed=seed, split=args.split, n_gen=len(length),
                    n_real=len(test["length"]), **compare_corridors(corridor_stats(cells, length, corridors, g), real))

    if not out.has("real"):
        rel = load_split(cfg, ROOT, "train")
        out.add([row("real", "real", "-", rel["cells"], rel["length"])])
    for run, ck, turn in runs_to_evaluate(cfg["dataset"], args.groups):
        if not out.has(run):
            model, pol = gen.policy(ck, turn)
            out.add([row(model, run, s, *gen.generate(pol, args.n_gen, 1000 + s)) for s in map(int, args.seeds.split(","))])


if __name__ == "__main__":
    main()
