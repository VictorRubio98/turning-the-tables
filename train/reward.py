"""The reward: how much the generated trips differ from the released tables, as log-ratios log p / q.

p comes from the released tables and q from running estimates of what the policy generates (exponential moving averages over
the batches). There are three terms: the events (MOVE, END and the time spent in each cell), the hazard of stopping at
each step (DUR), and the pairs of consecutive moves (TURN). Nothing here reads a trip of the release.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from model.policy import neighbour_table, prev_slots_of, step_bins
from train.turn import jsd, move_slots, turn_law


def _smooth_1d(h, sigma):
    """Gaussian smoothing along the last axis of h"""
    r = int(3 * sigma)
    x = torch.arange(-r, r + 1, dtype=h.dtype, device=h.device)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    k = k / k.sum()
    return F.conv1d(F.pad(h[:, None], (r, r), mode="replicate"), k[None, None])[:, 0]


class AggregateReward:
    """mu: smoothing of the time spent in each cell. sigma_len: smoothing of DUR, in steps. ema: decay of the running
    estimates. kappa: share of p mixed into q, so that the ratios stay bounded. clip: largest absolute reward."""
    def __init__(self, tables, nx, ny, lam, lam_stop, step_s, bin_hours, n_bins, mu=0.01, sigma_len=2.0, ema=0.98,
                 kappa=0.05, clip=5.0, device="cpu", turn=None, turn_lam=1.0):
        self.step_s, self.bin_hours, self.n_bins, self.device = step_s, bin_hours, n_bins, device
        self.ema, self.kappa, self.clip = ema, kappa, clip
        C, S, N, D = (torch.as_tensor(tables[k], dtype=torch.float64, device=device) for k in "CSND")
        B, L, n_moves = C.shape                                                 # (time bins, cells, W * W)
        W = math.isqrt(n_moves)
        self.L, self.n_act, self.stop = L, n_moves + 1, n_moves
        self.nx, self.K, self.W, self.stay = nx, W // 2, W, (W // 2) * W + W // 2
        self.T = D.shape[1] - 1

        # released p: action given (bin, cell), share of time in (bin, cell), duration given the departure bin
        _, ok = neighbour_table(nx, ny, W // 2, device=device)
        prior = torch.cat([(lam + C).masked_fill(~ok[None], 0), (lam_stop + S)[..., None]], -1)
        self.logpA = (prior / prior.sum(-1, keepdim=True)).clamp_min(1e-30).log().float()
        pN = (N + mu) / (N + mu).sum()
        self.logpN = pN.log().float()
        Dn = _smooth_1d(D + 1e-3, sigma_len)
        self.logpD = (Dn / Dn.sum(-1, keepdim=True)).log().float()
        # hazard h[b, t] = P(stop at decision t | still running at t) = Dn[b, t+1] / sum_{s >= t+1} Dn[b, s]
        tail = Dn.flip(-1).cumsum(-1).flip(-1)
        self.hz_rel = (Dn[:, 1:] / tail[:, 1:]).clamp(1e-4, 1 - 1e-4).float()

        # generated q: running estimates, started at p. A (bin, cell) row of G_act is set to its batch mean the first
        # time it is visited, and updated with the moving average afterwards.
        self.G_bc = pN.float().clone()
        self.G_act = self.logpA.exp().clone()
        self.act_seen = torch.zeros(self.G_act.shape[:2], dtype=torch.bool, device=device)
        self.G_hz = self.hz_rel.clone()

        self.has_turn = turn is not None
        if self.has_turn:
            self.n_slots = n_moves - 1
            self.turn_counts = np.asarray(turn, np.int64)
            P, _ = turn_law(self.turn_counts, turn_lam)
            self.logP_turn = torch.as_tensor(np.log(P), dtype=torch.float32, device=device)
            self.G_turn = self.logP_turn.exp().clone()
            slot_of_off, off_of_slot = move_slots(self.K)
            sok = torch.as_tensor(slot_of_off, device=device)
            self.turn_slot_of_k = torch.where(sok < 0, torch.full_like(sok, self.n_slots), sok)
            self.turn_off = torch.as_tensor(off_of_slot, device=device)

    def _bins(self, dep_min, T):
        return step_bins(dep_min, T, self.step_s, self.bin_hours, self.n_bins)

    def _prev_slots(self, cells):
        return prev_slots_of(cells, self.nx, self.K, self.turn_slot_of_k, self.n_slots)

    @torch.no_grad()
    def update(self, cells, length, dep_min, probs):
        """Add a batch to the running estimates. probs (n, T, n_act): the policy's probabilities, 0 where there is no
        decision. Rows that are visited more often move faster: weight 1 - ema ** visits."""
        n, T = cells.shape
        bins = self._bins(dep_min, T)
        valid = torch.arange(T, device=self.device)[None] < length[:, None]
        b, c = bins[valid], cells[valid]
        w = 1 - self.ema
        one = torch.ones(b.numel(), device=self.device)
        cnt = torch.zeros_like(self.G_bc).index_put_((b, c), one, accumulate=True)
        self.G_bc.mul_(1 - w).add_(w * cnt / cnt.sum())

        soft = torch.zeros_like(self.G_act).index_put_((b, c), probs[valid].float(), accumulate=True)
        seen = cnt > 0
        new, old = seen & ~self.act_seen, seen & self.act_seen
        wo = (1 - (1 - w) ** cnt[old]).unsqueeze(-1)
        self.G_act[old] = (1 - wo) * self.G_act[old] + wo * soft[old] / cnt[old].unsqueeze(-1)
        self.G_act[new] = soft[new] / cnt[new].unsqueeze(-1)
        self.act_seen |= seen

        dec = probs.sum(-1) > 0
        tpos = torch.arange(T, device=self.device).expand(n, T)
        bb = bins[:, :1].expand(n, T)                                           # departure bin, as in DUR
        soft_h = torch.zeros_like(self.G_hz).index_put_((bb[dec], tpos[dec]), probs[..., self.stop][dec].float(), accumulate=True)
        cnt_h = torch.zeros_like(self.G_hz).index_put_((bb[dec], tpos[dec]), torch.ones(int(dec.sum()), device=self.device), accumulate=True)
        seen_h = cnt_h > 0
        wc_h = 1 - (1 - w) ** cnt_h[seen_h]
        self.G_hz[seen_h] = (1 - wc_h) * self.G_hz[seen_h] + wc_h * soft_h[seen_h] / cnt_h[seen_h]
        if self.has_turn:
            self._update_turn(cells, probs)

    def _update_turn(self, cells, probs):
        """Running estimate of P(next move | previous move), from the move probabilities renormalised without stay and stop."""
        ps = self._prev_slots(cells)
        dec = (probs.sum(-1) > 0) & (ps < self.n_slots)
        if not dec.any():
            return
        soft = probs[dec][:, self.turn_off].float()
        soft = soft / soft.sum(-1, keepdim=True).clamp_min(1e-12)
        i = ps[dec]
        acc = torch.zeros_like(self.G_turn).index_add_(0, i, soft)
        cnt = torch.zeros(self.n_slots, device=self.device).index_add_(0, i, torch.ones_like(i, dtype=torch.float32))
        seen = cnt > 0
        wc = (1 - self.ema ** cnt[seen]).unsqueeze(-1)
        self.G_turn[seen] = (1 - wc) * self.G_turn[seen] + wc * acc[seen] / cnt[seen].unsqueeze(-1)

    @torch.no_grad()
    def rewards(self, cells, dep_min, actions):
        """Event reward per decision: log-ratios of being in (bin, cell) and of the action taken there. 0 elsewhere."""
        bins = self._bins(dep_min, cells.shape[1])
        c, a, k = cells.clamp(min=0), actions.clamp(min=0)[..., None], self.kappa
        logpA_a = self.logpA[bins, c].gather(-1, a)[..., 0]
        q_bc = (1 - k) * self.G_bc[bins, c] + k * self.logpN[bins, c].exp()
        q_a = (1 - k) * self.G_act[bins, c].gather(-1, a)[..., 0] + k * logpA_a.exp()
        r = (self.logpN[bins, c] - q_bc.log()) + (logpA_a - q_a.log())
        return r.clamp(-self.clip, self.clip) * (actions != -100)

    @torch.no_grad()
    def hazard_rewards(self, dep_min, actions):
        """Duration reward per decision: log-ratio of stopping, or of continuing, at this step."""
        n, T = actions.shape
        b0 = self._bins(dep_min, 1).expand(n, T)
        t = torch.arange(T, device=self.device).clamp(max=self.T - 1).expand(n, T)
        h = self.hz_rel[b0, t]
        q = (1 - self.kappa) * self.G_hz[b0, t] + self.kappa * h
        r = torch.where(actions == self.stop, h.log() - q.log(), torch.log1p(-h) - torch.log1p(-q))
        return r.clamp(-self.clip, self.clip) * (actions != -100)

    def _pairs(self, cells, actions):
        """Previous slot i, and whether the decision is a move that has a previous move."""
        ps = self._prev_slots(cells)
        return ps, (actions >= 0) & (actions < self.stop) & (actions != self.stay) & (ps < self.n_slots)

    @torch.no_grad()
    def turn_rewards(self, cells, actions):
        """Turn reward per decision: log-ratio of the move given the previous move. -> (reward, where it is defined)"""
        ps, ok = self._pairs(cells, actions)
        j = self.turn_slot_of_k[actions.clamp(0, self.stop - 1)].clamp(max=self.n_slots - 1)
        i = ps.clamp(max=self.n_slots - 1)
        lp = self.logP_turn[i, j]
        q = (1 - self.kappa) * self.G_turn[i, j] + self.kappa * lp.exp()
        return (lp - q.log()).clamp(-self.clip, self.clip) * ok, ok

    # ------------------------------------------------------------ only for the training log
    @torch.no_grad()
    def turn_jsd(self, cells, actions):
        """JSD between the pairs of consecutive moves of the batch and TURN"""
        ps, ok = self._pairs(cells, actions)
        code = ps[ok] * self.n_slots + self.turn_slot_of_k[actions[ok]]
        return jsd(torch.bincount(code, minlength=self.n_slots ** 2).cpu().numpy(), self.turn_counts)

    @torch.no_grad()
    def batch_losses(self, cells, length, dep_min, actions):
        """JSD between the events and the durations of the batch and the released ones"""
        n, T = cells.shape
        bins = self._bins(dep_min, T)
        dec = actions != -100
        key = (bins[dec] * self.L + cells[dec]) * self.n_act + actions[dec]
        uniq, cnt = key.unique(return_counts=True)
        p_gen = cnt.double() / cnt.sum()
        b_, c_, a_ = uniq // self.n_act // self.L, uniq // self.n_act % self.L, uniq % self.n_act
        p_rel = (self.logpN[b_, c_] + self.logpA[b_, c_, a_]).double().exp()
        m = (p_gen + p_rel) / 2
        kl_g = (p_gen * (p_gen / m).log()).sum()
        kl_r = (p_rel * (p_rel / m).log()).sum() + (1 - p_rel.sum()) * math.log(2.0)    # events the batch never made
        h = torch.zeros(self.n_bins, self.T + 1, dtype=torch.float64, device=self.device)
        h.index_put_((bins[:, 0], length.clamp(max=self.T)), torch.ones(n, dtype=torch.float64, device=self.device), accumulate=True)
        pD = self.logpD.double().exp() * (h.sum(-1, keepdim=True) / h.sum())            # weighted by the batch's bins
        pD, pG = pD / pD.sum(), h / h.sum()
        mD = (pG + pD) / 2
        jd = 0.5 * (pG * (pG.clamp_min(1e-300) / mD).log()).sum() + 0.5 * (pD * (pD / mD).log()).sum()
        return dict(event_jsd=float(0.5 * kl_g + 0.5 * kl_r), length_jsd=float(jd))
