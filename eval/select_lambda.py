"""Choose the smoothing constants lam (moves) and lam_stop (end of the trip) of a config on the validation part.

    python eval/select_lambda.py --config configs/porto_v1_m.json [--write]

Prints the negative log-likelihood per validation trip of the Markov chain for every pair of values, and the best pair.
The configs already hold the chosen values; --write replaces them.
"""
import argparse
import itertools
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from eval.data import load_split  # noqa: E402
from model.policy import actions_from_cells, neighbour_table, step_bins  # noqa: E402
from train.common import load_aggregates, load_config  # noqa: E402

VALUES = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--write", action="store_true", help="write the best values into the config file")
    args = ap.parse_args()
    cfg = load_config(args.config)
    tables, _ = load_aggregates(cfg, ROOT)
    C, S = (torch.as_tensor(tables[k], dtype=torch.float64) for k in "CS")
    nx, ny, K, n_moves = cfg["grid"]["nx"], cfg["grid"]["ny"], cfg["max_offset"], C.shape[-1]
    ok = neighbour_table(nx, ny, K)[1]
    val = {k: torch.as_tensor(v) for k, v in load_split(cfg, ROOT, "val").items()}
    cells = val["cells"].long()
    act = actions_from_cells(cells, val["length"].long(), val["truncated"], nx, K)
    dec = act != -100                                                   # one entry per decision
    b = step_bins(val["dep_min"].long(), cells.shape[1], cfg["step_s"], cfg["bin_hours"], cfg["n_bins"])[dec]
    c, a = cells[dec], act[dec]
    stop, n_ok = a == n_moves, ok[c].sum(-1).double()
    C_sum, S_bc = (C[b, c] * ok[c]).sum(-1), S[b, c]
    C_taken = C[b, c, a.clamp(max=n_moves - 1)]
    res = []
    for lam, lam_stop in itertools.product(VALUES, VALUES):
        p = torch.where(stop, S_bc + lam_stop, C_taken + lam) / (C_sum + lam * n_ok + S_bc + lam_stop)
        res.append((float(-p.log().sum() / len(cells)), lam, lam_stop))
        print(f"lam {lam:<5} lam_stop {lam_stop:<5} NLL per trip {res[-1][0]:.2f}")
    nll, lam, lam_stop = min(res)
    print(f"best: lam {lam}, lam_stop {lam_stop} (NLL per trip {nll:.2f}); the config has {cfg['lam']}, {cfg['lam_stop']}")
    if args.write:
        cfg["lam"], cfg["lam_stop"] = lam, lam_stop
        with open(args.config, "w", newline="\n") as f:
            json.dump(cfg, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
