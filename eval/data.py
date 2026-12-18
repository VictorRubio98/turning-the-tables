"""Trips of one part of a dataset, for the evaluation only."""
import os

import numpy as np

from train.frame import coarsen_cells, frame_of, native_cfg


def load_split(cfg, root, part):
    """Trips of seq_<part>.npz (part: train, val or test) on the cells of cfg -> dict of arrays (format in the README)."""
    z = np.load(os.path.join(root, cfg["artifacts"], f"seq_{part}.npz"))
    m = z["capped"].astype(bool)
    out = {k: z[k][m] for k in ("cells", "length", "truncated", "dep_min")}
    out["cells"] = coarsen_cells(out["cells"], frame_of(cfg), native_cfg(cfg)["grid"]["nx"])
    return out
