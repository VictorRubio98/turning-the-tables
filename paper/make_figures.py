"""Figures 3, 4 and 5 of the paper, from results/<dataset>/*.tsv and the training logs runs/<dataset>/<run>/train.log.

    python paper/make_figures.py           # writes paper/figures/*.pdf
"""
import json
import os
import statistics as st

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

from load_results import DATASETS, NAMES, ROOT, larger, load

OUT = os.path.join(ROOT, "paper", "figures")
TITLE = {"geolife": "GeoLife", "porto": "Porto"}
INK, MUTED = "#333333", "#777777"
STYLE = {"A": ("#2a78d6", "o"), "A_turn": ("#1baa7a", "s"), "B_turn_m": ("#eb6834", "^"), "B_fv_m": ("#6a4ce2", "D"),
         "B_turn_rw_m": ("#0a9fb5", "v")}
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8,
                     "axes.edgecolor": MUTED, "axes.linewidth": .6, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": .6, "pdf.fonttype": 42, "lines.linewidth": 1.4})


def finish(fig, axes, handles, name, ncol):
    for ax in axes:
        ax.set_ylim(bottom=0)
    fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=False, handlelength=2, columnspacing=1)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), metadata={"Author": None, "CreationDate": None})
    print("wrote", os.path.join("paper", "figures", name))


def line(ax, v, group):
    color, marker = STYLE[group]
    return ax.errorbar(range(len(v)), [m for m, _ in v], yerr=[s for _, s in v], color=color, marker=marker, ms=5, capsize=2,
                       elinewidth=.8, label=NAMES[group])


def training():
    """Figure 3: share of reversed moves during training, mean and std over the seeds, in blocks of 10 updates."""
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.1))
    for ax, d, t in zip(axs, DATASETS, "ab"):
        handles = []
        for group in ("B_fv_m", "B_turn_m", "B_turn_rw_m"):
            seeds = []
            for s in range(5):
                with open(os.path.join(ROOT, "runs", d, f"{group}_s{s}", "train.log")) as f:
                    v = [100 * json.loads(x)["p_reverse"] for x in f]
                seeds.append([st.mean(v[i:i + 10]) for i in range(0, len(v), 10)])
            x = [10 * i + 5 for i in range(len(seeds[0]))]
            mu, sd = [st.mean(c) for c in zip(*seeds)], [st.stdev(c) for c in zip(*seeds)]
            color, marker = STYLE[group]
            handles += ax.plot(x, mu, color=color, marker=marker, ms=4.5, markevery=(3, 9), label=NAMES[group])
            ax.fill_between(x, [a - b for a, b in zip(mu, sd)], [a + b for a, b in zip(mu, sd)], color=color, alpha=.15, lw=0)
        real = load(d, "turns", ["reverse"])["m", "real"]["reverse"][0]
        handles.append(ax.axhline(100 * real, color=INK, ls=":", lw=1.2, label="Real"))
        ax.set_title(f"({t}) {TITLE[d]}", fontsize=8.5)
        ax.set_xlabel("Update")
        ax.set_xlim(0, 400)
    axs[0].set_ylabel("Reversed moves (%)")
    fig.tight_layout(rect=(0, .1, 1, 1), w_pad=.6)
    finish(fig, axs, handles, "fig_training.pdf", 4)


def k_values(data, group, column):
    """Values on the larger cells for all counts, k = 5 and k = 10."""
    return [data[c, rl if group == "B_turn_m" else group][column] for c, rl in map(larger, (0, 5, 10))]


def kanonymity():
    """Figure 4: utility on the larger cells against k."""
    fig, axs = plt.subplots(2, 3, figsize=(7.1, 3.7), sharex=True)
    for i, d in enumerate(DATASETS):
        data = load(d, "results", ["displacement", "detour", "duration"])
        for j, q in enumerate(("displacement", "detour", "duration")):
            ax = axs[i][j]
            handles = [line(ax, k_values(data, g, q), g) for g in ("A", "A_turn", "B_turn_m")]
            handles.append(ax.axhline(data["f2s1_k0", "real"][q][0], color=INK, ls=":", lw=1.2, label="Real"))
            ax.set_title(f"({'abcdef'[3 * i + j]}) {TITLE[d]}: {q}", fontsize=8.5)
            ax.set_xticks([0, 1, 2], ["all counts", "$k=5$", "$k=10$"])
            ax.set_xlim(-.25, 2.25)
        axs[i][0].set_ylabel("JSD")
    fig.tight_layout(rect=(0, .06, 1, 1))
    finish(fig, axs.flat, handles, "fig_kanonymity.pdf", 4)


def corridors():
    """Figure 5: error in the zones of the corridors, from the original tables to the larger cells with k = 10."""
    fig, axs = plt.subplots(2, 1, figsize=(3.5, 3.7), sharex=True)
    for ax, d, t in zip(axs, DATASETS, "ab"):
        data = load(d, "corridors", ["zones_jsd"])
        handles = [line(ax, [data["m", g]["zones_jsd"]] + k_values(data, g, "zones_jsd"), g) for g in ("A", "A_turn", "B_turn_m")]
        for g, color, ls in (("T", MUTED, "--"), ("real", INK, ":")):
            handles.append(ax.axhline(data["m", g]["zones_jsd"][0], color=color, ls=ls, lw=1.2, label=NAMES[g]))
        ax.set_xticks(range(4), ["original\ntables", "larger\ncells", "larger,\n$k=5$", "larger,\n$k=10$"])
        ax.set_xlim(-.3, 3.3)
        ax.set_title(f"({t}) {TITLE[d]}", fontsize=8.5)
        ax.set_ylabel("Error in the zones (JSD)", fontsize=7.5)
    fig.tight_layout(rect=(0, .1, 1, 1))
    finish(fig, axs, handles, "fig_corridors.pdf", 3)


if __name__ == "__main__":
    training()
    kanonymity()
    corridors()
