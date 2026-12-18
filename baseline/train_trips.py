"""Train the Trips model: the same policy and the same start as RL, but trained by maximum likelihood on the individual
trips of the release part. It is the reference without data minimization.

    python baseline/train_trips.py --config configs/porto_v1_m.json --name T_s0 --seed 0 --device cuda

The validation part picks best.pt. The test part is never read. Writes runs/<dataset>/<name>/: args.json, train.log (one
JSON line per epoch), best.pt (lowest validation loss: Trips in the paper) and last.pt (after all the epochs: "Trips,
overfitted" in the membership attack).
"""
import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from eval.data import load_split  # noqa: E402
from train.common import build_policy, load_aggregates, load_config  # noqa: E402
from train.frame import frame_of  # noqa: E402


def as_torch(d):
    return tuple(torch.as_tensor(d[k], dtype=torch.bool if k == "truncated" else torch.long)
                 for k in ("cells", "length", "truncated", "dep_min"))


def batch_logp(pol, data, idx, device):
    """Log-probability of every decision (moves, stays, STOP) of the trips idx, cut to their longest length."""
    cells, length, trunc, dep = (x[idx].to(device) for x in data)
    cells = cells[:, :int(length.max())]
    return pol.logp_actions(cells, dep, pol.actions(cells, length, trunc))[0]


@torch.no_grad()
def nll(pol, data, batch, device):
    """Mean negative log-likelihood per decision."""
    pol.eval()
    tot, n = 0.0, 0
    for idx in torch.arange(len(data[1])).split(batch):
        lp = batch_logp(pol, data, idx, device)
        tot, n = tot - float(lp.sum()), n + lp.numel()
    return tot / n


def main():
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", torch.get_num_threads())))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if frame_of(cfg) != 1:
        sys.exit("Trips is trained on the original cells only")
    out = os.path.join(ROOT, "runs", cfg["dataset"], args.name)
    if os.path.isdir(out) and any(f.endswith(".pt") or f == "train.log" for f in os.listdir(out)):
        sys.exit(f"{out} already holds a run; choose another --name")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    tables, meta = load_aggregates(cfg, ROOT)
    pol = build_policy(tables, meta, cfg).to(device)
    tr, va = as_torch(load_split(cfg, ROOT, "train")), as_torch(load_split(cfg, ROOT, "val"))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "args.json"), "w") as f:
        json.dump(vars(args) | {"trained_on": "individual trips", "train_trips": len(tr[1]), "cfg": cfg}, f, indent=1)
    opt = torch.optim.Adam(pol.parameters(), lr=args.lr)
    best = nll(pol, va, args.batch, device)
    torch.save(pol.state_dict(), os.path.join(out, "best.pt"))
    print(f"{len(tr[1])} trips | epoch 0 (the Markov chain) val_nll {best:.4f}", flush=True)
    with open(os.path.join(out, "train.log"), "a") as log:
        for ep in range(1, args.epochs + 1):
            t0, tot, n = time.time(), 0.0, 0
            pol.train()
            for idx in torch.randperm(len(tr[1])).split(args.batch):
                lp = batch_logp(pol, tr, idx, device)
                opt.zero_grad(set_to_none=True)
                (-lp.mean()).backward()
                torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
                opt.step()
                tot, n = tot - float(lp.detach().sum()), n + lp.numel()
            v = nll(pol, va, args.batch, device)
            if v < best:
                best = v
                torch.save(pol.state_dict(), os.path.join(out, "best.pt"))
            rec = dict(epoch=ep, train_nll=tot / n, val_nll=v, best_val_nll=best, sec=round(time.time() - t0, 1))
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
    torch.save(pol.state_dict(), os.path.join(out, "last.pt"))


if __name__ == "__main__":
    main()
