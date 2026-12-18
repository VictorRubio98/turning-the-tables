"""Train a policy on the released tables with reinforcement learning (RL, RL+T and RL+T_r in the paper).

    python train/rl.py --config configs/porto_v1_m.json --name B_fv_m_s0 --seed 0 --device cuda                              # RL
    python train/rl.py --config configs/porto_v1_m.json --name B_turn_m_s0 --seed 0 --turn_reward --turn_head --device cuda  # RL+T
    python train/rl.py --config configs/porto_v1_m.json --name B_turn_rw_m_s0 --seed 0 --turn_reward --device cuda           # RL+T_r

The policy starts as the Markov chain of the tables. In each update it generates a batch of trips, every decision gets
a reward (train/reward.py), and the policy takes one policy-gradient step. The defaults are the settings of the paper.
Reads only release files. Writes runs/<dataset>/<name>/: args.json, train.log (one JSON line per update) and
ckpt_<update>.pt.
"""
import argparse
import json
import math
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from train.common import OriginSampler, build_policy, load_aggregates, load_config  # noqa: E402
from train.reward import AggregateReward  # noqa: E402
from train.turn import read_release_turn, turn_path  # noqa: E402


def direction_shares(act, stay, stop):
    """Shares of the generated moves that repeat, and that reverse, the previous move (only for the log)"""
    n, T = act.shape
    moving = (act >= 0) & (act != stay) & (act != stop)
    pos = torch.arange(T, device=act.device).expand(n, T)
    last = torch.cummax(torch.where(moving, pos, torch.full_like(pos, -1)), 1).values
    last = torch.cat([torch.full_like(last[:, :1], -1), last[:, :-1]], 1)
    prev = torch.gather(act.clamp(min=0), 1, last.clamp(min=0))
    m = moving & (last >= 0)
    if not m.any():
        return float("nan"), float("nan")
    return float((act[m] == prev[m]).float().mean()), float((act[m] == 2 * stay - prev[m]).float().mean())


def reward_to_go(r, gamma):
    """G_t = r_t + gamma * G_{t+1}"""
    G = torch.zeros_like(r)
    acc = torch.zeros_like(r[:, 0])
    for t in range(r.shape[1] - 1, -1, -1):
        acc = r[:, t] + gamma * acc
        G[:, t] = acc
    return G


def leave_one_out(G, mask):
    """G minus the mean of the other trips of the batch at the same position"""
    base = (G.sum(0)[None] - G) / (mask.sum(0)[None] - 1).clamp(min=1)
    return (G - base) * mask


def main():
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", torch.get_num_threads())))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", required=True, help="run folder")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--turn_reward", action="store_true", help="add the reward of the turn table")
    ap.add_argument("--turn_head", action="store_true", help="put the turn table in the policy too (needs --turn_reward)")
    ap.add_argument("--iters", type=int, default=400, help="updates of the policy")
    ap.add_argument("--warm", type=int, default=30, help="batches that only fill the running estimates, before the updates")
    ap.add_argument("--batch", type=int, default=512, help="trips per update")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.9, help="discount of the event and turn rewards")
    ap.add_argument("--ema", type=float, default=0.98, help="decay of the running estimates")
    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if args.turn_head and not args.turn_reward:
        ap.error("--turn_head needs --turn_reward")

    cfg = load_config(args.config)
    out = os.path.join(ROOT, "runs", cfg["dataset"], args.name)
    if os.path.isdir(out) and any(f.endswith(".pt") or f == "train.log" for f in os.listdir(out)):
        sys.exit(f"{out} already holds a run; choose another --name")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    tables, meta = load_aggregates(cfg, ROOT)
    turn = read_release_turn(turn_path(cfg, ROOT), meta) if args.turn_reward else None
    pol = build_policy(tables, meta, cfg, turn=turn if args.turn_head else None).to(device)
    R = AggregateReward(tables, pol.nx, pol.ny, cfg["lam"], cfg["lam_stop"], cfg["step_s"], cfg["bin_hours"], cfg["n_bins"],
                        ema=args.ema, device=device, turn=turn)
    sampler = OriginSampler(tables["O"], bin_hours=cfg["bin_hours"], device=device)
    opt = torch.optim.Adam(pol.parameters(), lr=args.lr)
    stay = pol.K * pol.W + pol.K

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "args.json"), "w") as f:
        json.dump(vars(args) | {"cfg": cfg}, f, indent=1)
    log = open(os.path.join(out, "train.log"), "w")

    for it in range(1, args.warm + args.iters + 1):
        t0 = time.time()
        pol.eval()
        o, dep = sampler.sample(args.batch)
        cells, length, trunc = pol.sample(o, dep)
        cells = cells[:, :int(length.max())]
        act = pol.actions(cells, length, trunc)
        warm = it <= args.warm
        pol.train(not warm)
        with torch.set_grad_enabled(not warm):
            logp, lp_all, mask = pol.logp_actions(cells, dep, act)
        probs = torch.zeros(*mask.shape, pol.n_act, device=device)
        probs[mask] = lp_all.detach().exp()
        if warm:
            R.update(cells, length, dep, probs)
            continue

        # Events and turns are scored against the previous batches. The batch then enters the running estimates, and the
        # duration is scored against the updated ones.
        r = R.rewards(cells, dep, act)
        if turn is not None:
            rt, okt = R.turn_rewards(cells, act)
        losses = R.batch_losses(cells, length, dep, act)
        R.update(cells, length, dep, probs)
        rh = R.hazard_rewards(dep, act)

        # The event and turn rewards are centred where they are defined. Their mean is below zero (it is minus a
        # divergence), so without centring every extra step would cost reward and the trips would become shorter.
        rec = dict(it=it - args.warm, mean_len=float(length.float().mean()), trunc=float(trunc.float().mean()),
                   event_reward_raw=float(r.sum(1).mean()), haz_reward=float(rh[mask].mean()))
        r = (r - r[mask].mean()) * mask
        if turn is not None:
            rec["turn_reward"] = float(rt[okt].mean()) if okt.any() else float("nan")
            if okt.any():
                rt = (rt - rt[okt].mean()) * okt
            r = r + rt

        # Events and turns: discounted reward-to-go, credited to the action. Duration: the reward of each step,
        # credited only to the decision to stop or to continue. Both share one scale.
        A_ev = leave_one_out(reward_to_go(r, args.gamma) * mask, mask)
        A_h = leave_one_out(rh * mask, mask)
        scale = (A_ev + A_h)[mask].std().clamp(min=1e-6)
        lp_stop = lp_all[:, pol.stop].clamp(max=math.log(1 - 1e-6))
        logp_sc = torch.where(act[mask] == pol.stop, lp_stop, torch.log1p(-lp_stop.exp()))
        loss = -((A_ev[mask] * logp + A_h[mask] * logp_sc) / scale).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
        opt.step()

        k = it - args.warm
        rec["p_same_dir"], rec["p_reverse"] = direction_shares(act, stay, pol.stop)
        rec.update(losses)
        if turn is not None:
            rec["turn_jsd"] = R.turn_jsd(cells, act)
        rec["sec"] = round(time.time() - t0, 2)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if k % 10 == 0:
            print(json.dumps(rec), flush=True)
        if k % args.save_every == 0 or k == args.iters:
            torch.save(pol.state_dict(), os.path.join(out, f"ckpt_{k}.pt"))


if __name__ == "__main__":
    main()
