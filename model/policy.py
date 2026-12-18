"""The trip policy: a causal Transformer whose logits start at the log-counts of the released tables (the Markov chain)."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def neighbour_table(nx, ny, K, device='cpu'):
    """Cell reached with each offset of the window (n_cells, W*W), and whether it is inside the grid"""
    W = 2*K+1
    c = torch.arange(nx*ny, device=device)
    row = c // nx
    col = c % nx
    dr = torch.arange(-K, K +1, device=device).repeat_interleave(W)
    dc = torch.arange(-K, K+1, device=device).repeat(W)

    rr = row[:,None] + dr[None]
    cc = col[:, None] + dc[None]
    ok = (rr >= 0) & (rr < ny) & (cc >= 0) & (cc < nx)
    nbr = torch.where(ok, rr*nx+cc, torch.zeros_like(rr, device=device))
    return nbr, ok

def step_bins(dep_min, T, step_s=30, bin_hours=4, n_bins=6):
    """Time bin of each of the first T steps of trips that depart at minute dep_min of the day"""
    t = torch.arange(T, device=dep_min.device)
    minutes = dep_min[:, None].float() + t[None,:] * (step_s/60.0)
    return (torch.remainder(minutes, 1440) // (bin_hours * 60)).long() % n_bins

def actions_from_cells(cells, length, truncated, nx, K):
    """Action per position: offset index of the next step, W*W to stop, -100 where there is no decision"""
    W = 2 * K +1
    stop  = W*W
    n, T = cells.shape
    a = torch.full((n, T), -100, dtype=torch.long,  device=cells.device)
    cur = cells[:, :-1]
    nxt = cells[:, 1:]

    dr = torch.div(nxt, nx, rounding_mode='floor') - torch.div(cur, nx, rounding_mode='floor')
    dc = nxt % nx - cur % nx
    k = (dr + K) * W + (dc+K)
    mv = torch.arange(T-1, device=cells.device)[None] < (length[:,None] - 1)
    a[:, :-1] = torch.where(mv, k, a[:,:-1])
    ends = ~truncated
    a[torch.arange(n, device=cells.device)[ends], (length -1)[ends]] = stop
    return a

def prev_slots_of(cells, nx, K, slot_of_k, n_slots):
    """Previous-move slot per position (n, T), as defined in train/turn.py: the slot of the offset of the last cell
    change ending at a position <= t; n_slots where there is none yet. Padding (-1) is never a change.
    slot_of_k: (W*W,) long, n_slots at the stay offset."""
    n, T = cells.shape
    if T < 2:
        return torch.full_like(cells, n_slots)
    W = 2 * K + 1
    ch = torch.zeros_like(cells, dtype=torch.bool)
    ch[:, 1:] = (cells[:, 1:] != cells[:, :-1]) & (cells[:, 1:] >= 0) & (cells[:, :-1] >= 0)
    t = torch.arange(T, device=cells.device).expand(n, T)
    last = torch.where(ch, t, torch.full_like(t, -1)).cummax(1).values
    has = last >= 0
    li = last.clamp(min=1)
    c1 = cells.gather(1, li).clamp(min=0)
    c0 = cells.gather(1, li - 1).clamp(min=0)
    dr = torch.div(c1, nx, rounding_mode='floor') - torch.div(c0, nx, rounding_mode='floor')
    dc = c1 % nx - c0 % nx
    k = ((dr + K) * W + (dc + K)).clamp(0, W * W - 1)
    return torch.where(has, slot_of_k[k], torch.full_like(k, n_slots))


class AttentionBlock(nn.Module):
    def __init__(self, d, heads, ff=4):
        super().__init__()
        self.h = heads
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d)
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff*d), nn.GELU(), nn.Linear(ff*d, d))

    def _split(self, x):
        n, t, d = x.shape
        return x.view(n, t, self.h, d//self.h).transpose(1,2)

    def forward(self, x, cache=None, t=None):
        q,k,v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q = self._split(q)
        k = self._split(k)
        v = self._split(v)

        if cache is not None:
            cache['k'][:, :, t:t+1] = k
            cache['v'][:, :, t:t+1] = v
            a = F.scaled_dot_product_attention(q, cache['k'][:,:,:t+1], cache['v'][:,:,:t+1])
        else:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        n, _, tt, _ = a.shape
        x = x+ self.proj(a.transpose(1,2).reshape(n,tt,-1))
        return x + self.ff(self.ln2(x))

class TripPolicy(nn.Module):
    def __init__(self,
                 tables,
                 nx, ny,
                 d=64,
                 layers=2,
                 heads=4,
                 max_len=240,
                 n_bins=6,
                 lam=1.0,
                 lam_stop=1.0,
                 step_s=30,
                 bin_hours=4,
                 n_freq=8,
                 device='cpu',
                 turn_counts=None,
                 turn_lam=1.0):
        super().__init__()
        C = torch.as_tensor(tables["C"], dtype=torch.float32, device=device) # (B, L, W*W)
        S = torch.as_tensor(tables["S"], dtype=torch.float32, device=device) # (B, L)
        B, L, n_moves = C.shape
        W = math.isqrt(n_moves)

        assert W * W == n_moves and W % 2 == 1, f"C has {n_moves} offsets, not an odd square"
        assert L == nx * ny, f"tables have {L} cells but the grid is {nx} x {ny} = {nx * ny}"
        assert B == n_bins, f"tables have {B} time bins, config says {n_bins}"

        self.nx = nx
        self.ny = ny
        self.n_cells = L
        self.K = W // 2
        self.W = W
        self.n_moves, self.stop, self.n_act = n_moves, n_moves, n_moves + 1
        self.max_len, self.n_bins, self.step_s, self.bin_hours = max_len, n_bins, step_s, bin_hours

        nbr, ok = neighbour_table(nx, ny, self.K, device=device)
        self.register_buffer("nbr", nbr, persistent=False)
        self.register_buffer("nbr_ok", ok, persistent=False)
        prior = torch.cat([torch.log(lam + C), torch.log(lam_stop + S)[..., None]], dim=-1)
        self.register_buffer("prior", prior, persistent=False)

        c = torch.arange(L)
        xy = torch.stack([(c % nx).float() / nx, (c // nx).float() / ny], -1)
        f = (2.0 ** torch.arange(n_freq)) * math.pi
        ang = xy[:, :, None] * f
        self.register_buffer("fourier", torch.cat([ang.sin(), ang.cos()], -1).flatten(1), persistent=False)

        self.cell_emb = nn.Embedding(L, d)
        self.coord = nn.Linear(self.fourier.shape[1], d)
        self.bin_emb = nn.Embedding(n_bins, d)
        self.pos_emb = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([AttentionBlock(d, heads) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)

        # Turn table: fixed bias log(P(j|i) / P(j)) on the moves given the previous move i. It only redistributes
        # probability among the moves (stay and stop do not change) and it is not trained.
        self.has_turn = turn_counts is not None
        if self.has_turn:
            from train.turn import move_slots, turn_log_ratio
            n_m = n_moves - 1
            tc = np.asarray(turn_counts)
            assert tc.shape == (n_m, n_m), f"turn_counts {tc.shape} != ({n_m}, {n_m}) for K = {self.K}"
            slot_of_off, off_of_slot = move_slots(self.K)
            bias = torch.zeros(n_m + 1, n_moves, dtype=torch.float32)    # last row: no previous move
            bias[:n_m, torch.as_tensor(off_of_slot)] = torch.as_tensor(turn_log_ratio(tc, turn_lam), dtype=torch.float32)
            self.n_slots = n_m
            self.register_buffer("turn_bias", bias.to(device), persistent=False)
            sok = torch.as_tensor(slot_of_off)
            self.register_buffer("slot_of_k", torch.where(sok < 0, torch.full_like(sok, n_m), sok).to(device),
                                 persistent=False)
            tm = torch.ones(n_moves, dtype=torch.bool)
            tm[self.K * W + self.K] = False
            self.register_buffer("turn_is_move", tm.to(device), persistent=False)

        self.e_out = nn.Embedding(L, d)
        self.w_off = nn.Linear(d, self.n_act)
        self.alpha = nn.Parameter(torch.ones(()))
        nn.init.normal_(self.cell_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        nn.init.normal_(self.bin_emb.weight, std=0.02)
        nn.init.zeros_(self.e_out.weight)
        nn.init.zeros_(self.w_off.weight)
        nn.init.zeros_(self.w_off.bias)

    def bins(self, dep_min, T):
        return step_bins(dep_min, T, self.step_s, self.bin_hours, self.n_bins)

    def actions(self, cells, length, truncated):
        return actions_from_cells(cells, length, truncated, self.nx, self.K)

    def embed(self, cells, bins, pos):
        return self.cell_emb(cells) + self.coord(self.fourier[cells]) + self.bin_emb(bins) + self.pos_emb(pos)

    def prev_slots(self, cells):
        """Previous-move slot per position (n, T): slot of the offset of the last cell change ending at a
        position <= t; n_slots where there is none yet. Padding (-1) is never a change."""
        return prev_slots_of(cells, self.nx, self.K, self.slot_of_k, self.n_slots)

    def turn_redistribute(self, lg, ps):
        """Adds the turn table: for the moves M, logit'_j = l_j + b_j + D with b = turn_bias[ps] and
        D = lse_M(l) - lse_M(l + b); stay and STOP logits unchanged. ps == n_slots (no previous move): no change."""
        nm = self.n_moves
        b = self.turn_bias[ps]                                       # (..., n_moves), 0 at stay
        lm = lg[..., :nm]
        valid = torch.isfinite(lm) & self.turn_is_move
        bmax = b.masked_fill(~valid, float("-inf")).amax(-1, keepdim=True)
        bmax = torch.where(torch.isfinite(bmax), bmax, torch.zeros_like(bmax))
        bs = b - bmax
        neg = torch.full_like(lm, float("-inf"))
        lse0 = torch.logsumexp(torch.where(valid, lm, neg), -1, keepdim=True)
        lse1 = torch.logsumexp(torch.where(valid, lm + bs, neg), -1, keepdim=True)
        delta = torch.where(torch.isfinite(lse0), lse0 - lse1, torch.zeros_like(lse0))
        new_m = torch.where(self.turn_is_move, lm + bs + delta, lm)
        return torch.cat([new_m, lg[..., nm:]], -1)

    def logits(self, h, cells, bins, ps=None):
        """Inputs hidden from the transformer blocks, cells and bins and returns the masked logits.
        ps: previous-move slots (same shape as cells), needed when the policy has the turn table."""
        nb = self.nbr[cells]
        move = torch.einsum("...d,...kd->...k", h, self.e_out(nb))
        move = torch.cat([move, torch.zeros_like(move[..., :1])], -1)
        lg = move + self.w_off(h) + self.alpha * self.prior[bins, cells]
        ok = torch.cat([self.nbr_ok[cells], torch.ones_like(self.nbr_ok[cells][..., :1])], -1)
        lg = lg.masked_fill(~ok, float("-inf"))
        if self.has_turn:
            lg = self.turn_redistribute(lg, ps)
        return lg

    def _body(self, cells, dep_min):
        """Body of the model: embedding layers + attention blocks"""
        n, T = cells.shape
        c = cells.clamp(min=0)
        b = self.bins(dep_min, T)
        x = self.embed(c, b, torch.arange(T, device=cells.device).expand(n, T))
        for blk in self.blocks:
            x = blk(x)
        return self.ln_f(x), c, b

    def forward(self, cells, dep_min):
        """Body + head (embedding + attention blocks + logits & softmax)"""
        h, c, b = self._body(cells, dep_min)
        ps = self.prev_slots(cells) if self.has_turn else None
        return F.log_softmax(self.logits(h, c, b, ps), -1)

    def logp_actions(self, cells, dep_min, actions):
        """Log-prob of the actions and the full distribution"""
        h, c, b = self._body(cells, dep_min)
        mask = actions != -100
        ps = self.prev_slots(cells)[mask] if self.has_turn else None
        lp = F.log_softmax(self.logits(h[mask], c[mask], b[mask], ps), -1)
        return lp.gather(-1, actions[mask][:, None])[:, 0], lp, mask

    @torch.no_grad()
    def sample(self, origins, dep_min, max_len=None):
        """Sample trips from their first cells and departure minutes -> (cells (n, T) with -1 padding, length, truncated).
        Finished trips are dropped from the batch and from the key-value cache as they stop."""
        T = max_len or self.max_len
        n = origins.shape[0]
        device = origins.device
        cells = torch.full((n, T), -1, dtype=torch.long, device=device)
        cells[:, 0] = origins
        length = torch.full((n,), T, dtype=torch.long, device=device)
        truncated = torch.ones(n, dtype=torch.bool, device=device)
        bins_all = self.bins(dep_min, T)
        d = self.pos_emb.embedding_dim
        caches = [dict(k=torch.empty(n, blk.h, T, d // blk.h, device=device),
                       v=torch.empty(n, blk.h, T, d // blk.h, device=device)) for blk in self.blocks]
        rows = torch.arange(n, device=device)
        cur = origins.clone() # Current
        ps = torch.full((n,), self.n_slots, dtype=torch.long, device=device) if self.has_turn else None
        for t in range(T):
            m = rows.numel()
            b = bins_all[rows, t]
            x = self.embed(cur[:, None], b[:, None], torch.full((m, 1), t, device=device))
            for blk, cache in zip(self.blocks, caches):
                x = blk(x, cache, t)
            lg = self.logits(self.ln_f(x[:, 0]), cur, b, ps)
            a = torch.multinomial(F.softmax(lg, -1), 1, replacement=True)[:, 0]
            stop = a == self.stop
            if stop.any():
                length[rows[stop]] = t + 1
                truncated[rows[stop]] = False
            if t == T - 1:
                break
            keep = ~stop
            if not keep.any():
                break
            cur = self.nbr[cur, a.clamp(max=self.n_moves - 1)]
            if self.has_turn:
                mv = (a < self.n_moves) & (a != self.K * self.W + self.K)  # a stay keeps the previous slot
                ps = torch.where(mv, self.slot_of_k[a.clamp(max=self.n_moves - 1)], ps)
            if not keep.all():
                rows, cur = rows[keep], cur[keep] # Compacting array, dropping finished trips
                if self.has_turn:
                    ps = ps[keep]
                for cache in caches:
                    cache["k"], cache["v"] = cache["k"][keep], cache["v"][keep]
            cells[rows, t + 1] = cur
        return cells, length, truncated
