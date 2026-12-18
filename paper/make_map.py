"""Figure 2 of the paper: real and generated trips on the map of the released flows.

    python paper/make_map.py               # writes paper/figures/fig_map_geolife.pdf (about a minute on a CPU)
    python paper/make_map.py --dataset porto

Needs the released tables, the validation trips (real trips of the figure) and the checkpoint
runs/<dataset>/B_turn_m_s0/ckpt_400.pt. The trips are not chosen by hand: each panel shows the first 60 generated trips that
move, with a fixed seed. Squares: the ten corridors of eval/corridors.py.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from eval.corridors import block_cells, choose_corridors  # noqa: E402
from eval.data import load_split  # noqa: E402
from eval.metrics import GridInfo  # noqa: E402
from eval.models import Generator  # noqa: E402
from train.common import load_config  # noqa: E402

N_SHOW, SEED = 60, 1000


def lines(cells, length, g):
    """First N_SHOW trips that move, in km. Each trip has a small random shift, so that trips do not overlap."""
    rng, out = np.random.default_rng(SEED), []
    for c, n in zip(cells, length):
        c = c[:n]
        if (c != c[0]).any():
            dx, dy = rng.uniform(-.3, .3, 2)
            out.append(np.c_[c % g.nx + dx, c // g.nx + dy] * g.cell_m / 1000)
        if len(out) == N_SHOW:
            break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="geolife", choices=["geolife", "porto"])
    ds = ap.parse_args().dataset
    cfg = load_config(os.path.join(ROOT, "configs", f"{ds}_v1_m.json"))
    gen, g = Generator(cfg), GridInfo.from_cfg(cfg)
    val = load_split(cfg, ROOT, "val")
    order = np.random.default_rng(SEED).permutation(len(val["length"]))
    ckpt = os.path.join(ROOT, "runs", ds, "B_turn_m_s0", "ckpt_400.pt")
    panels = [("(a) Real", val["cells"][order], val["length"][order])]
    for title, args in (("(b) Markov", {}), ("(c) Markov+T", dict(turn=True)), ("(d) RL+T", dict(ckpt=ckpt))):
        panels.append((title, *gen.generate(gen.policy(**args)[1], 2048, SEED)))

    C = gen.tables["C"]
    flow = C.sum((0, 2)) - C[..., C.shape[-1] // 2].sum(0)
    bg = np.log1p(np.asarray(flow, float).reshape(g.ny, g.nx))
    w, h, s = g.nx * g.cell_m / 1000, g.ny * g.cell_m / 1000, block_cells(g) * g.cell_m / 1000
    nbx, ticks = -(-g.nx // block_cells(g)), range(0, int(w) + 1, 5 if w < 25 else 10)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "font.size": 8, "pdf.fonttype": 42})
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.1), sharey=True)
    for ax, (title, cells, length) in zip(axs, panels):
        ax.imshow(bg, origin="lower", extent=(0, w, 0, h), cmap="Greys", vmin=0, vmax=bg.max() * 2.2, interpolation="nearest")
        trips = lines(cells, length, g)
        ax.add_collection(LineCollection(trips, colors=plt.cm.tab10(np.arange(len(trips)) % 10), linewidths=.8, alpha=.9))
        ax.plot([t[0, 0] for t in trips], [t[0, 1] for t in trips], "o", ms=1.8, color="k", mew=0)      # origins
        ax.set_title(title, fontsize=8.5)
        ax.set(xlabel="km", xlim=(0, w), ylim=(0, h), xticks=ticks, yticks=ticks)
        ax.tick_params(length=2)
    for b in choose_corridors(C, g):
        axs[0].add_patch(plt.Rectangle((b % nbx * s, b // nbx * s), s, s, fill=False, ec="k", lw=.9, zorder=5))
    axs[0].set_ylabel("km")
    fig.tight_layout(pad=1.0, w_pad=.8)
    out = os.path.join(ROOT, "paper", "figures", f"fig_map_{ds}.pdf")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, metadata={"Author": None, "CreationDate": None}, dpi=300)
    print("wrote", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
