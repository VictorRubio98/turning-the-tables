"""Mean and standard deviation of the rows of results/<dataset>/*.tsv, for the tables and the figures."""
import csv
import os
import re
import statistics as st
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ["geolife", "porto"]
NAMES = {"A": "Markov", "B_fv_m": "RL", "A_turn": "Markov+T", "B_turn_m": "RL+T", "B_turn_rw_m": "RL+T$_\\mathrm{r}$",
         "T": "Trips", "T_last": "Trips, overfitted", "A_planted": "Control: 10\\% copies", "real": "Real"}


def load(dataset, name, cols):
    """results/<dataset>/<name>.tsv -> {(config, group): {column: (mean, std)}}. config: m, f2s1_k0, f2s1_k5 or f2s1_k10; group:
    the run name without its training seed. std has ddof 1, over all the rows of the group (training x sampling seeds); it is None
    for a single row. In the attack, the attack seeds of a trained model are averaged first, so its std is over the
    training seeds."""
    rows = defaultdict(list)
    with open(os.path.join(ROOT, "results", dataset, name + ".tsv"), newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rows[re.sub(r".*_v1_|\.json", "", r["config"]), r["run"]].append([float(r[c]) for c in cols])
    groups = defaultdict(list)
    for (config, run), v in rows.items():
        group = re.sub(r"_s\d+$", "", run)
        groups[config, group] += [[st.mean(c) for c in zip(*v)]] if name == "routemia" and group != run else v
    return {k: {c: (st.mean(x), st.stdev(x) if len(x) > 1 else None) for c, x in zip(cols, zip(*v))} for k, v in groups.items()}


def larger(k):
    """Config and RL+T group of the larger cells with threshold k."""
    return f"f2s1_k{k}", f"B_turn_f2s1k{k}"
