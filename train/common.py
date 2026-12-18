"""Shared by training and evaluation: configs, released tables, the policy built from them, and trip origins."""
import json
import os

import torch

from model.policy import TripPolicy
from train.frame import frame_of
from train.release_m import read_tables


def load_config(path):
    with open(path) as f:
        return json.load(f)


def aggregates_path(cfg, root):
    return os.path.join(root, cfg["artifacts"], cfg["release"]["file"])


def load_aggregates(cfg, root):
    """-> (tables, meta) of the release of cfg (train/release_m.read_tables), checked against the config."""
    path = aggregates_path(cfg, root)
    tables, meta = read_tables(path)
    want = dict(f=frame_of(cfg), k=cfg["release"].get("k"), nx=cfg["grid"]["nx"], ny=cfg["grid"]["ny"],
                **{k: cfg[k] for k in ("n_bins", "max_offset", "step_s", "max_len")})
    got = dict(f=(meta.get("frame") or {}).get("cell_factor", 1), k=meta.get("k"), nx=meta["grid"]["nx"],
               ny=meta["grid"]["ny"], **{k: meta[k] for k in ("n_bins", "max_offset", "step_s", "max_len")})
    if want != got:
        raise ValueError(f"{path} does not match the config: {got} != {want}")
    return tables, meta


def build_policy(tables, meta, cfg, turn=None):
    """The policy at its starting point, which is the Markov chain of the tables. turn: TURN counts, for the models that
    have the turn table inside (Markov+T and RL+T)."""
    return TripPolicy(tables, nx=meta["grid"]["nx"], ny=meta["grid"]["ny"], d=cfg["d_model"], layers=cfg["layers"],
                      heads=cfg["heads"], max_len=cfg["max_len"], n_bins=cfg["n_bins"], lam=cfg["lam"],
                      lam_stop=cfg["lam_stop"], step_s=cfg["step_s"], bin_hours=cfg["bin_hours"], turn_counts=turn)


class OriginSampler:
    """First cell and departure minute of the trips, from START. eps: share of uniform cells."""
    def __init__(self, O, bin_hours, eps=0.01, device="cpu"):
        O = torch.as_tensor(O, dtype=torch.float64)
        self.bin_p = (O.sum(1) / O.sum()).float().to(device)
        cell_p = O / O.sum(1, keepdim=True).clamp(min=1)
        self.cell_p = ((1 - eps) * cell_p + eps / O.shape[1]).float().to(device)
        self.bin_min = int(bin_hours * 60)
        self.device = device

    def sample(self, n, gen=None):
        b = torch.multinomial(self.bin_p, n, replacement=True, generator=gen)
        cells = torch.multinomial(self.cell_p[b], 1, replacement=True, generator=gen)[:, 0]
        minute = b * self.bin_min + torch.randint(0, self.bin_min, (n,), generator=gen, device=self.device)
        return cells, minute
