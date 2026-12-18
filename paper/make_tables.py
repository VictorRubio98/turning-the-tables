"""Tables IV to IX of the paper, from results/<dataset>/*.tsv.

    python paper/make_tables.py            # writes paper/tables/*.tex (LaTeX tabulars, they need the package booktabs)
"""
import os

from load_results import DATASETS, NAMES, ROOT, larger, load

OUT = os.path.join(ROOT, "paper", "tables")
UTIL = ["displacement", "detour", "duration", "jump", "visits"]
K = [("--", 0), ("5", 5), ("10", 10)]


def cell(v, digits=3, scale=1, bold=False):
    m, s = v
    t = f"{scale * m:.{digits}f}"
    t = f"\\textbf{{{t}}}" if bold else t
    return t + (f"{{\\scriptsize$\\pm${scale * s:.{digits}f}}}" if s is not None else "")


def write(name, cols, head, body):
    """head: header of the columns of one dataset; body: rows of cells, or None for a gap."""
    w = len(head)
    first = cols - 2 * w
    lines = ["\\begin{tabular}{@{}" + "l" * first + "c" * (2 * w) + "@{}}", "\\toprule",
             " &" * first + f" \\multicolumn{{{w}}}{{c}}{{GeoLife}} & \\multicolumn{{{w}}}{{c}}{{Porto}}\\\\",
             f"\\cmidrule(lr){{{first + 1}-{first + w}}}\\cmidrule(l){{{first + w + 1}-{cols}}}",
             (" & $k$" if first == 2 else "") + " & " + " & ".join(head * 2) + "\\\\", "\\midrule"]
    lines += ["\\addlinespace[2pt]" if r is None else " & ".join(r) + "\\\\" for r in body]
    with open(os.path.join(OUT, name + ".tex"), "w", newline="\n") as f:
        f.write("\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n")
    print("wrote", os.path.join("paper", "tables", name + ".tex"))


def main():
    os.makedirs(OUT, exist_ok=True)
    util, turns, mia, corr = ([load(d, n, c) for d in DATASETS] for n, c in (
        ("results", UTIL), ("turns", ["repeat", "reverse", "turn_jsd"]), ("routemia", ["auc", "tpr@0.01"]),
        ("corridors", ["zones_jsd", "through_ae", "use_re"])))

    tables_only = ["A", "B_fv_m", "A_turn", "B_turn_m", "B_turn_rw_m"]          # bold: the best mean among these, as printed
    best = [{c: min(round(u["m", g][c][0], 3) for g in tables_only) for c in UTIL} for u in util]
    write("table4_utility", 11, ["Displ.", "Detour", "Duration", "Jump", "Visits"], [
        x for g in tables_only + ["T", "real"] for x in ([None] if g == "T" else []) + [[NAMES[g]] + [
            cell(u["m", g][c], bold=g in tables_only and round(u["m", g][c][0], 3) == b[c]) for u, b in zip(util, best) for c in UTIL]]])

    write("table5_turns", 7, ["Repeat (\\%)", "Reverse (\\%)", "JSD"], [[NAMES[g]] + [
        cell((t["m", g][c][0], None), *a) for t in turns for c, a in (("repeat", (1, 100)), ("reverse", (1, 100)), ("turn_jsd", ()))]
        for g in tables_only + ["real"]])

    def mia_row(label, config, group):
        return [label] + [cell(m[config, group][c], *a) for m in mia for c, a in (("auc", ()), ("tpr@0.01", (2, 100)))]
    write("table6_routemia", 5, ["AUC", "TPR"], [mia_row(NAMES[g], "m", g) for g in ("A", "A_turn", "B_fv_m", "B_turn_m", "T", "T_last")]
          + [None, mia_row(NAMES["A_planted"], "m", "A_planted")])

    write("table7_corridors", 7, ["Zones (JSD)", "Through (AE)", "Use (RE)"], [[NAMES[g]] + [
        cell(c["m", g][k]) for c in corr for k in ("zones_jsd", "through_ae", "use_re")] for g in tables_only + ["T", "real"]])

    def k_row(config, group):
        return [x for u, c in zip(util, corr) for x in [cell(u[config, group][m]) for m in ("displacement", "detour", "duration", "visits")]
                + [cell(c[config, group]["zones_jsd"])]]
    body, miak = [], []
    for g in ("A", "A_turn", "B_turn_m"):
        for i, (label, k) in enumerate(K):
            config, rl = larger(k)
            group = rl if g == "B_turn_m" else g
            body.append([NAMES[g] if i == 0 else "", label] + k_row(config, group))
            miak.append(mia_row(NAMES[g] + (f", $k={k}$" if k else ", all counts"), config, group))
        body.append(None)
    write("table8_kanonymity", 12, ["Displ.", "Detour", "Duration", "Visits", "Zones"], body + [["Real", ""] + k_row("f2s1_k0", "real")])
    write("table9_routemia_kanonymity", 5, ["AUC", "TPR"], miak + [None, mia_row(NAMES["A_planted"], "f2s1_k0", "A_planted")])


if __name__ == "__main__":
    main()
