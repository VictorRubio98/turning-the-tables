"""Models under their names in the code, and the trips they generate. Shared by every evaluation and by the attack.

    A          Markov      the chain of the basic tables            no training
    A_turn     Markov+T    the chain with the turn table            no training
    B          RL          train/rl.py
    B_turn     RL+T        train/rl.py --turn_reward --turn_head
    B_turn_rw  RL+T_r      train/rl.py --turn_reward
    T          Trips       baseline/train_trips.py
"""
import csv
import glob
import json
import os
import re

import numpy as np
import torch

from train.common import OriginSampler, build_policy, load_aggregates
from train.turn import read_release_turn, turn_path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def model_of_run(args_json):
    """Name of the model that a run folder holds, from its args.json."""
    if args_json.get("trained_on") == "individual trips":
        return "T"
    if args_json.get("turn_reward"):
        return "B_turn" if args_json.get("turn_head") else "B_turn_rw"
    return "B"


class Generator:
    """Generates trips with the models of one config."""
    def __init__(self, cfg, device="cpu"):
        self.cfg, self.device = cfg, torch.device(device)
        self.tables, self.meta = load_aggregates(cfg, ROOT)
        self.sampler = OriginSampler(self.tables["O"], bin_hours=cfg["bin_hours"], device=self.device)

    def policy(self, ckpt=None, turn=False):
        """Policy of a checkpoint, or the Markov chain without one. turn: put the turn table in the chain (a trained run
        says in its args.json whether it has it). -> (model name, policy)"""
        model = "A_turn" if turn else "A"
        if ckpt:
            with open(os.path.join(os.path.dirname(ckpt), "args.json")) as f:
                ra = json.load(f)
            a, b = ra["cfg"], self.cfg
            for key in ("dataset", "grid", "n_bins", "max_offset", "lam", "lam_stop"):
                if a[key] != b[key]:
                    raise ValueError(f"{ckpt} was trained with another config: {key} = {a[key]}, not {b[key]}")
            if a["release"]["file"] != b["release"]["file"]:
                raise ValueError(f"{ckpt} was trained on {a['release']['file']}, not {b['release']['file']}")
            model = model_of_run(ra)
            turn = model == "B_turn"
        counts = read_release_turn(turn_path(self.cfg, ROOT), self.meta) if turn else None
        pol = build_policy(self.tables, self.meta, self.cfg, turn=counts)
        if ckpt:
            pol.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        return model, pol.eval().to(self.device)

    @torch.no_grad()
    def generate(self, pol, n, seed, batch=2048):
        """-> (cells (n, T) with -1 padding, length), numpy"""
        g = torch.Generator(device=self.device).manual_seed(seed)
        torch.manual_seed(seed)
        cs, ls = [], []
        for s in range(0, n, batch):
            c, l, _ = pol.sample(*self.sampler.sample(min(batch, n - s), gen=g))
            cs.append(c.cpu().numpy())
            ls.append(l.cpu().numpy())
        return np.concatenate(cs), np.concatenate(ls)


def runs_to_evaluate(dataset, groups):
    """[(run name, checkpoint or None, turn)]: the two chains, then the runs runs/<dataset>/<group>_s<seed>/ of each group.
    groups: comma-separated, each NAME (last checkpoint, ckpt_400.pt) or NAME:FILE."""
    todo = [("A", None, False), ("A_turn", None, True)]
    for item in (x for x in groups.split(",") if x):
        name, _, file = item.partition(":")
        file = file or "ckpt_400.pt"
        found = []
        for d in glob.glob(os.path.join(ROOT, "runs", dataset, f"{name}_s*")):
            m, ck = re.fullmatch(re.escape(name) + r"_s(\d+)", os.path.basename(d)), os.path.join(d, file)
            if m and os.path.isfile(ck):
                found.append((int(m[1]), os.path.basename(d), ck))
        if not found:
            raise SystemExit(f"no checkpoints runs/{dataset}/{name}_s<seed>/{file}")
        todo += [(run, ck, False) for _, run, ck in sorted(found)]
    return todo


class ResultsFile:
    """results/<dataset>/<name>.tsv. The rows of a run are added together when it ends, and a run that is already there
    (same config) is skipped, so an interrupted evaluation can be started again. dry: print only."""
    def __init__(self, cfg, config_path, name, cols, dry=False):
        self.path = os.path.join(ROOT, "results", cfg["dataset"], name + ".tsv")
        self.cols, self.config, self.dry, self.done = cols, os.path.basename(config_path), dry, set()
        if os.path.exists(self.path) and not dry:
            with open(self.path, newline="") as f:
                self.done = {r["run"] for r in csv.DictReader(f, delimiter="\t") if r["config"] == self.config}

    def has(self, run):
        if run in self.done:
            print(f"skip {run}: already in {os.path.relpath(self.path, ROOT)}", flush=True)
        return run in self.done

    def add(self, rows):
        for r in rows:
            print(r["run"], r.get("seed", r.get("attack_seed")), {k: round(v, 4) for k, v in r.items() if isinstance(v, float)}, flush=True)
        if self.dry:
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        new = not os.path.exists(self.path)
        with open(self.path, "a", newline="\n") as f:
            if new:
                f.write("\t".join(self.cols) + "\n")
            for r in rows:
                r = dict(r, config=self.config)
                f.write("\t".join(f"{r[c]:.5f}" if isinstance(r[c], float) else str(r[c]) for c in self.cols) + "\n")
