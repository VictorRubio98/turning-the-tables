"""Build the released table TURN of a config from the gridded trips of the release part.

    python data/build_turn.py --config configs/porto_v1_m.json

Reads the same trips as data/build_m.py and writes <artifacts>/release_turn[_f<f>s1][_k<k>].npz (definition and format in
train/turn.py). With k > 0, the entries with a count below k are set to 0.
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.build_m import load_release_seq  # noqa: E402
from train.common import load_config  # noqa: E402
from train.frame import frame_of  # noqa: E402
from train.turn import FORMAT, FORMAT_VERSION, turn_counts, turn_path, write_release_turn  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    k = int(cfg["release"].get("k") or 0)
    seq = load_release_seq(cfg, ROOT)
    counts = turn_counts(seq["cells"], seq["length"], cfg["grid"]["nx"], cfg["max_offset"])
    out = np.where(counts >= k, counts, 0)
    meta = dict(format=FORMAT, format_version=FORMAT_VERSION, role="release", dataset=cfg["dataset"], grid=cfg["grid"],
                frame=dict(cell_factor=frame_of(cfg)), max_offset=cfg["max_offset"], step_s=cfg["step_s"], k=k)
    path = turn_path(cfg, ROOT)
    write_release_turn(path, out, meta)
    nz, de, dr = int((counts > 0).sum()), int(((counts > 0) & (out == 0)).sum()), int((counts - out).sum())
    print(f"wrote {os.path.relpath(path, ROOT)}\n  TURN  {counts.size} possible entries, {nz} non-zero, {counts.sum()} records"
          + (f" | removed {de} entries ({de / nz:.1%}), {dr} records ({dr / counts.sum():.2%})" if k else ""))


if __name__ == "__main__":
    main()
