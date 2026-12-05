r"""Measured divergence and curl of the Biot-Savart field, relative to sum |dBi/dxj| (exploration).

Same points and definition as TestBiotSavartMaxwell, for the geometry of the tests and the config,
with three finite-difference steps (truncation error falls as h^2, round-off grows as 1/h).

    .venv\Scripts\python.exe validation\field_scans\scan_maxwell_residuals.py
    works on windonws
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from src.field import BiotSavartField
from src.utils.config_loader import load_config

m = load_config("config")["geometry"]["magnet"]

z_int = m["biot_savart"]["z_int_halfrange"]
Z0, L = m["z_start"], m["z_length"]
GEOMETRIES = {
    "tests (gap 50, height 100, n 20)": (Z0, L, 50.0, 100.0, 20),
    "config": (Z0, L, m["x_half_gap"], m["y_height"], m["biot_savart"]["n_filaments"], m["biot_savart"]["z_int_halfrange"]),
}
POINTS = [(20.0, 7.3, 550.0), (-12.0, 31.7, 480.0), (30.0, 3.1, 380.0),
          (0.0, 130.0, 550.0), (80.0, 20.0, 300.0)]
STEPS = (0.2, 0.05, 0.0125)                       # [mm]


def div_curl(f, p, h):
    p = np.asarray(p, dtype=float)
    J = np.zeros((3, 3))
    for j in range(3):
        d = np.zeros(3)
        d[j] = h
        J[:, j] = (f.B(*(p + d)) - f.B(*(p - d))) / (2.0 * h)
    scale = np.sum(np.abs(J))
    curl = np.array([J[2, 1] - J[1, 2], J[0, 2] - J[2, 0], J[1, 0] - J[0, 1]])
    return abs(np.trace(J)) / scale, np.linalg.norm(curl) / scale


for label, geom in GEOMETRIES.items():
    f = BiotSavartField(1.0, *geom, z_int)
    print(f"\n=== {label} ===")
    print(f"{'point (x, y, z)':>22} " + " ".join(f"{'div h=' + format(h, 'g'):>13}" for h in STEPS)
          + " " + " ".join(f"{'curl h=' + format(h, 'g'):>13}" for h in STEPS))
    for p in POINTS:
        res = [div_curl(f, p, h) for h in STEPS]
        print(f"{str(p):>22} " + " ".join(f"{r[0]:13.2e}" for r in res)
              + " " + " ".join(f"{r[1]:13.2e}" for r in res))