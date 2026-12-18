"""Utility of the generated trips, and their turning behavior (Tables IV, V and VIII).

    python eval/evaluate.py --config configs/porto_v1_m.json --groups B_fv_m,B_turn_m,B_turn_rw_m,T:best.pt --device cuda

Evaluates the real release trips, both Markov chains and the runs of each group. Every model generates 10,000 trips with
each of five sampling seeds, and they are compared with the real trips of the test part. Adds to
  results/<dataset>/results.tsv   JSD of jump, visits, duration, displacement and detour, and the medians of the last two
  results/<dataset>/turns.tsv     share of moves that repeat or reverse the previous move, and JSD to TURN (original cells)
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from eval.data import load_split  # noqa: E402
from eval.metrics import METRICS, GridInfo, compare  # noqa: E402
from eval.models import Generator, ResultsFile, runs_to_evaluate  # noqa: E402
from train.common import load_config  # noqa: E402
from train.frame import frame_of  # noqa: E402
from train.turn import direction_from_counts, jsd, read_release_turn, turn_counts, turn_path  # noqa: E402

BASE = ["dataset", "model", "run", "seed", "split"]
COLS = BASE + ["n_gen", "n_real"] + METRICS + ["gen_med_disp_m", "real_med_disp_m", "gen_med_detour", "real_med_detour", "config"]
TURN_COLS = BASE + ["repeat", "reverse", "turn_jsd", "config"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--groups", default="", help="comma-separated run groups, each NAME or NAME:CHECKPOINT")
    ap.add_argument("--split", default="test", choices=["val", "test"], help="real trips to compare with")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--n_gen", type=int, default=10000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dry", action="store_true", help="print only")
    args = ap.parse_args()
    cfg = load_config(args.config)
    gen, g = Generator(cfg, args.device), GridInfo.from_cfg(cfg)
    real = load_split(cfg, ROOT, args.split)
    real = real["cells"], real["length"]
    util = ResultsFile(cfg, args.config, "results", COLS, dry=args.dry)
    turns = ResultsFile(cfg, args.config, "turns", TURN_COLS, dry=args.dry)
    files = [util, turns] if frame_of(cfg) == 1 else [util]
    released = read_release_turn(turn_path(cfg, ROOT), gen.meta)

    def turn_row(cells, length):
        n = turn_counts(cells, length, g.nx, g.K)
        rep, rev = direction_from_counts(n, g.K)
        return {"repeat": rep, "reverse": rev, "turn_jsd": jsd(n, released)}

    base = dict(dataset=cfg["dataset"], model="real", run="real", seed="-", split=args.split)
    if not util.has("real"):
        rel = load_split(cfg, ROOT, "train")                                # the release trips against the test trips
        rel = rel["cells"], rel["length"]
        util.add([dict(base, n_gen=len(rel[1]), n_real=len(real[1]), **compare(rel, real, g))])
    if turns in files and not turns.has("real"):
        turns.add([dict(base, **turn_row(*real))])                          # the test trips against TURN
    for run, ck, turn in runs_to_evaluate(cfg["dataset"], args.groups):
        todo = [f for f in files if not f.has(run)]
        if not todo:
            continue
        model, pol = gen.policy(ck, turn)
        rows = [[] for _ in todo]
        for seed in map(int, args.seeds.split(",")):
            trips = gen.generate(pol, args.n_gen, 1000 + seed)
            base = dict(dataset=cfg["dataset"], model=model, run=run, seed=seed, split=args.split)
            for f, rs in zip(todo, rows):
                rs.append(dict(base, n_gen=args.n_gen, n_real=len(real[1]), **compare(trips, real, g)) if f is util
                          else dict(base, **turn_row(*trips)))
        for f, rs in zip(todo, rows):
            f.add(rs)


if __name__ == "__main__":
    main()
