"""The square grid of a config: coordinates <-> cell ids (row * nx + col, row 0 in the south, column 0 in the west)."""
import math

import numpy as np

from train.frame import frame_of


class Grid:
    def __init__(self, cfg):
        b, g = cfg["bbox"], cfg["grid"]
        self.lat0, self.lon0 = b["lat_0"], b["lon_0"]
        self.nx, self.ny = int(g["nx"]), int(g["ny"])
        self.n_cells = self.nx * self.ny
        self.s = g["step"] * frame_of(cfg)                                          # cell side in metres
        self.ky = g["k_y"]                                                          # metres per degree of latitude
        self.kx = self.ky * math.cos(math.radians((b["lat_0"] + b["lat_1"]) / 2))   # and of longitude

    def latlon_to_cell(self, lat, lon):
        """Cell of each point, -1 outside the grid."""
        col = np.floor((np.asarray(lon, float) - self.lon0) * self.kx / self.s).astype(int)
        row = np.floor((np.asarray(lat, float) - self.lat0) * self.ky / self.s).astype(int)
        ok = (col >= 0) & (col < self.nx) & (row >= 0) & (row < self.ny)
        return np.where(ok, row * self.nx + col, -1)

    def cell_to_latlon(self, cell):
        """Centre of each cell."""
        cell = np.asarray(cell)
        row, col = cell // self.nx, cell % self.nx
        return self.lat0 + (row + 0.5) * self.s / self.ky, self.lon0 + (col + 0.5) * self.s / self.kx
