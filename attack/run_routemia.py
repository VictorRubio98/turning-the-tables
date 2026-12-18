"""Membership inference with RouteMIA on the generated trips of a model (Tables VI and IX).

    python attack/run_routemia.py --config configs/porto_v1_m.json --run A                          # Markov (A_turn: Markov+T)
    python attack/run_routemia.py --config configs/porto_v1_m.json --run B_turn_m_s0 --ckpt runs/porto/B_turn_m_s0/ckpt_400.pt
    python attack/run_routemia.py --config configs/porto_v1_m.json --run A_planted --plant 0.1      # control with copies

Samples as many trips from the model as the release part has, writes the matrices that attack/routemia/fbb.py reads
(synthetic, members, non-members) and runs it once per attack seed, with one neighbor.
  members      trips of the release part, from which the tables were built
  non-members  trips of the validation and test parts
fbb.py balances both classes at random. --plant P replaces a share P of the generated trips by copies of members, to
check that the attack can detect leakage.
A trip is the (lat, lon) of its cell centres minus the centroid of the release, padded with zeros before its start; only
the last MAX_LENGTH steps of longer trips are kept. Trips with the same vector on both sides are left out.
Adds one row per attack seed to results/<dataset>/routemia.tsv.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.grid import Grid  # noqa: E402
from eval.data import load_split  # noqa: E402
from eval.models import Generator, ResultsFile  # noqa: E402
from train.common import load_config  # noqa: E402

MAX_LENGTH = {"porto": 104, "geolife": 128}              # as in the published attack
COLS = ["dataset", "model", "run", "plant", "n_syn", "n_member", "n_nonmember", "attack_seed", "n_attacked", "auc",
        "tpr@0.01", "config"]


def encode(cells, length, grid, centroid, T):
    """Padded trips -> (n, 2T) float32."""
    cells, length = np.asarray(cells, np.int64), np.asarray(length, np.int64)
    src = length[:, None] - T + np.arange(T)[None]                      # position in the trip of each output step
    ok = src >= 0
    lat, lon = grid.cell_to_latlon(np.take_along_axis(cells, np.where(ok, src, 0), 1))
    x = np.stack([lat - centroid[0], lon - centroid[1]], -1) * ok[..., None]
    return np.round(x.reshape(len(cells), -1), 6).astype(np.float32) + 0.0


def clean_sides(mem, non):
    """Unique vectors of members and non-members, without those present on both sides."""
    mem, non = np.unique(mem, axis=0), np.unique(non, axis=0)
    km, kn = ([r.tobytes() for r in x] for x in (mem, non))
    both = set(km) & set(kn)
    return mem[[a not in both for a in km]], non[[a not in both for a in kn]]


def attack(files, seed, work):
    """One run of fbb.py -> its RESULT line as a dict."""
    cmd = [sys.executable, os.path.join(ROOT, "attack", "routemia", "fbb.py"), "--out", os.path.join(work, "out"),
           "-k", "1", "-d", "euc", "-v", "0.99", "--attack-seed", str(seed)]
    for name, p in files.items():
        cmd += ["--" + name, p]
    r = subprocess.run(cmd, capture_output=True, text=True)
    line = [x for x in r.stdout.splitlines() if x.startswith("RESULT")]
    if r.returncode or not line:
        sys.exit(f"fbb.py failed:\n{r.stdout}\n{r.stderr}")
    return dict(re.findall(r"(\S+)=(\S+)", line[0]))


def main():
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", torch.get_num_threads())))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True, help="name in the results; without --ckpt: A, A_turn or A_planted")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--plant", type=float, default=0.0)
    ap.add_argument("--n_gen", type=int, default=0, help="generated trips (0: as many as release trips)")
    ap.add_argument("--attack_seeds", default="1,2,3,4,5")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dry", action="store_true", help="print only")
    args = ap.parse_args()
    if not args.ckpt and args.run not in ("A", "A_turn", "A_planted"):
        ap.error("without --ckpt, --run must be A, A_turn or A_planted")
    if (args.run == "A_planted") != (args.plant > 0):
        ap.error("--plant is for --run A_planted, and that run needs it")
    cfg = load_config(args.config)
    out = ResultsFile(cfg, args.config, "routemia", COLS, dry=args.dry)
    if out.has(args.run):
        return
    grid, T = Grid(cfg), MAX_LENGTH[cfg["dataset"]]
    rel = load_split(cfg, ROOT, "train")
    cen = tuple(float(x.mean()) for x in grid.cell_to_latlon(rel["cells"][rel["cells"] >= 0]))
    hold = [load_split(cfg, ROOT, part) for part in ("val", "test")]
    mem, non = clean_sides(encode(rel["cells"], rel["length"], grid, cen, T),
                           np.concatenate([encode(d["cells"], d["length"], grid, cen, T) for d in hold]))
    gen = Generator(cfg, args.device)
    model, pol = gen.policy(args.ckpt, turn=args.run == "A_turn")
    syn = encode(*gen.generate(pol, args.n_gen or len(rel["length"]), 2000), grid, cen, T)
    if args.plant:
        q = int(args.plant * len(syn))
        syn[:q] = mem[np.random.default_rng(0).choice(len(mem), q, replace=False)]
    rows = []
    with tempfile.TemporaryDirectory() as work:
        files = {name: os.path.join(work, name + ".data") for name in ("gene", "real", "neg")}
        for p, x in zip(files.values(), (syn, mem, non)):
            np.savetxt(p, x, fmt="%.6f", delimiter=" ")
        for s in map(int, args.attack_seeds.split(",")):
            r = attack(files, s, work)
            rows.append({"dataset": cfg["dataset"], "model": model, "run": args.run, "plant": args.plant, "n_syn": len(syn),
                         "n_member": len(mem), "n_nonmember": len(non), "attack_seed": s, "n_attacked": int(r["n"]),
                         "auc": float(r["auc"]), "tpr@0.01": float(r["tpr@0.01"])})
    out.add(rows)


if __name__ == "__main__":
    main()
