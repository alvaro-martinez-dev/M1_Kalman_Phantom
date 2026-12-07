r"""Convergence of the Runge-Kutta integrators of the Propagator, on the real system (run from repo root).

The ODEs have no closed-form solution with the real field and energy loss, so the reference is the
same propagation with a very small fixed step (H_REF). For each case, the error of the final state
(x, tx, q/p) is measured:
  - with fixed steps h (RKN in vacuum, RK4 in the phantom): should fall as h^4
  - with adaptive steps, for several tolerances (the yaml ones times a factor), as a function of the
    number of evaluations of the equations of motion (cost), next to the fixed steps

Cases (deterministic mean track, rng=None, no scattering kicks; geometry, field map and slices of
configs/config.yaml):
  magnet:            beam 'proton', from the phantom exit to the end of the system (vacuum + field, RKN)
  phantom:           beam 'proton', across the whole phantom (energy loss + field, RK4)
  phantom_low:       beam 'proton_low', from the phantom entrance to Z_LOW_END, before it stops
                     (steep dE/dx near the Bragg peak)

The field is the interpolated map of the simulation (cubic spline). This measures the error of the RK
integration of THAT field; the error of the map itself is checked in validation/field_scans.

Observed (and expected): the field changes sharply at the magnet edges, which are cuts of the
propagation. With fixed steps the local errors of the steps just before and just after a cut nearly
cancel, so a track crossing the edge is more precise than a propagation that STARTS on it (e.g. 1 mm
steps from z = 400 mm: ~2e-5 mm instead of ~1e-9 mm, still 1e4 below sigma_x). The adaptive
controller shrinks the step only near the edges, which breaks that cancellation: its global error is
then of the order of tol_x, larger than with fixed 1 mm steps, as its tolerance allows.

Output: data/validation_plots/rk_convergence/run_<date>/ with
  <case>.png:   left, error vs h (fixed); right, error in x vs number of evaluations (fixed and adaptive)
  metadata.yml: parameters, errors, fitted orders and the largest step meeting the target

Usage (Windows):
    python validation\rk_convergence\rk_convergence.py
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np

from src.field import build_field
from src.propagator.propagator import Propagator, State, kinetic_energy
from src.utils.config_loader import get_constant, load_config, make_geometry, make_propagator
from src.utils.validation_io import run_dir, save_run

# ---- Parameters --------------------------------------------------------------------------------
H_FIXED = 10.0 / 2.0**np.arange(8)          # [mm] 10 ... 0.078 mm
H_REF = 0.05                                # [mm] step of the reference solution. Smaller steps add
                                            # rounding (~N eps |x|) instead of removing truncation error
TOL_FACTORS = 10.0**np.arange(4, -4, -1)    # adaptive tolerances = yaml tolerances * factor
H_MAX_FREE = 100.0                          # [mm] maximum step of the "free" adaptive runs
Z_LOW_END = 90.0                            # [mm] end of the 'phantom_low' case (40 mm of water)
TARGET_FRACTION = 0.01                      # target: error in x below TARGET_FRACTION * sigma_x of the hits

# Errors below this are rounding: not used to fit the order
FLOOR = {"x": 1e-11, "tx": 1e-13, "qp_rel": 1e-13}


class CountingField:
    # Wraps a field and counts the calls to By: one per evaluation of the equations of motion
    def __init__(self, field):
        self.field = field
        self.calls = 0

    def By(self, x, z):
        self.calls += 1
        return self.field.By(x, z)

    def __getattr__(self, name):
        return getattr(self.field, name)


def make(base, field, step, adaptive=False, factor=1.0, h_max=None):
    # Copy of the Propagator of the yaml with another step / tolerances, on a counting field
    return Propagator(base.geometry, field, base.x_half_gap, base.particle,
                      step=h_max if adaptive and h_max is not None else step,
                      adaptive=adaptive,
                      tol_x=base.tol_x * factor, tol_tx=base.tol_tx * factor,
                      tol_qp_rel=base.tol_qp_rel * factor, max_slice=base.max_slice)


def run(prop, field, state, z_end):
    # Returns (final state as array (x, tx, q/p), evaluations, seconds)
    field.calls = 0
    t0 = time.perf_counter()
    res = prop.propagate(state, z_end)
    if res.stopped:
        raise RuntimeError(f"The track stopped at z = {res.final.z:.2f} mm, before z_end = {z_end} mm")
    f = res.final
    return np.array([f.x, f.tx, f.q_p]), field.calls, time.perf_counter() - t0


def errors(y, y_ref):
    return {"x": abs(y[0] - y_ref[0]), "tx": abs(y[1] - y_ref[1]),
            "qp_rel": abs(y[2] - y_ref[2]) / abs(y_ref[2])}


def fitted_order(fixed, key):
    # Slope of log(err) vs log(h), over the points that:
    #   - really used a different step: in the phantom the slices (max_slice) cap the step, so all
    #     h >= max_slice give the same result (same n_evals): only the smallest of them is kept
    #   - are above the rounding floor (FLOOR, and 20 times the smallest error of the series)
    rows = {}
    for r in fixed:                       # same n_evals -> same propagation: keep the smallest h
        if r["n_evals"] not in rows or r["h_mm"] < rows[r["n_evals"]]["h_mm"]:
            rows[r["n_evals"]] = r
    h = np.array([r["h_mm"] for r in rows.values()])
    err = np.array([r[key] for r in rows.values()])
    ok = err > max(FLOOR[key], 20 * err.min())
    if ok.sum() < 3:
        return None
    return float(np.polyfit(np.log(h[ok]), np.log(err[ok]), 1)[0])


def study(name, base, field, state, z_end, sigma_x):
    print(f"\n=== {name}: z = {state.z:.1f} -> {z_end:.1f} mm, "
          f"T0 = {kinetic_energy(state.q_p, base.particle):.1f} MeV ===")
    y_ref, n_ref, t_ref = run(make(base, field, H_REF), field, state, z_end)
    print(f"reference h = {H_REF} mm: {n_ref} evaluations, {t_ref:.1f} s, "
          f"x = {y_ref[0]:.6f} mm, tx = {y_ref[1]:.3e}, T = {kinetic_energy(y_ref[2], base.particle):.3f} MeV")

    fixed = []
    for h in H_FIXED:
        y, n, t = run(make(base, field, h), field, state, z_end)
        fixed.append({"h_mm": h, "n_evals": n, "seconds": t, **errors(y, y_ref)})
        print(f"  fixed h = {h:8.4f} mm: n = {n:7d}, |dx| = {fixed[-1]['x']:.2e} mm, "
              f"|dtx| = {fixed[-1]['tx']:.2e}, |dqp|/qp = {fixed[-1]['qp_rel']:.2e}")

    adaptive = {}
    for label, h_max in ((f"h_max = {base.step:g} mm (yaml)", base.step),
                         (f"h_max = {H_MAX_FREE:g} mm", H_MAX_FREE)):
        adaptive[label] = []
        for factor in TOL_FACTORS:
            y, n, t = run(make(base, field, base.step, adaptive=True, factor=factor, h_max=h_max),
                          field, state, z_end)
            adaptive[label].append({"tol_factor": factor, "tol_x_mm": base.tol_x * factor,
                                    "n_evals": n, "seconds": t, **errors(y, y_ref)})
        print(f"  adaptive {label}: |dx| from {adaptive[label][0]['x']:.1e} to {adaptive[label][-1]['x']:.1e} mm")

    orders = {k: fitted_order(fixed, k) for k in ("x", "tx", "qp_rel")}
    target = TARGET_FRACTION * sigma_x
    meeting = [r["h_mm"] for r in fixed if r["x"] < target]
    print(f"  fitted orders: {orders}; largest h with |dx| < {target:g} mm: {max(meeting) if meeting else None}")

    in_phantom = base.geometry.material_at(0.5 * (state.z + z_end)) is not None
    fig = plot_case(name, fixed, adaptive, orders, base, sigma_x, target, in_phantom)
    summary = {
        "beam_particle": base.particle.name,
        "z_start_mm": state.z, "z_end_mm": z_end,
        "T_start_MeV": kinetic_energy(state.q_p, base.particle),
        "T_end_MeV": kinetic_energy(y_ref[2], base.particle),
        "reference": {"h_mm": H_REF, "n_evals": n_ref, "x_mm": y_ref[0], "tx": y_ref[1], "q_p": y_ref[2]},
        "fitted_order": orders,
        "target_dx_mm": target,
        "largest_h_meeting_target_mm": max(meeting) if meeting else None,
        "fixed": fixed,
        "adaptive": adaptive,
    }
    return fig, summary


def plot_case(name, fixed, adaptive, orders, base, sigma_x, target, in_phantom):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    h = np.array([r["h_mm"] for r in fixed])

    labels = {"x": r"$|\Delta x|$ [mm]", "tx": r"$|\Delta t_x|$", "qp_rel": r"$|\Delta(q/p)|\,/\,|q/p|$"}
    for i, (key, lab) in enumerate(labels.items()):
        err = np.array([r[key] for r in fixed])
        if np.all(err < FLOOR[key]):     # e.g. q/p in vacuum: constant, no error
            continue
        order = f", slope {orders[key]:.2f}" if orders[key] is not None else ""
        ax1.loglog(h, np.maximum(err, 1e-17), "o-", color=f"C{i}", label=lab + order)
    # h^4 guide through the largest error in x
    err_x = np.array([r["x"] for r in fixed])
    ax1.loglog(h, err_x[0] * (h / h[0])**4, "k--", lw=1, label=r"$\propto h^4$")
    ax1.axhline(sigma_x, color="gray", ls=":", label=rf"$\sigma_x$ hits = {sigma_x:g} mm")
    ax1.axhline(target, color="gray", ls="-.", label=f"target = {target:g} mm")
    ax1.axvline(base.step, color="C3", ls=":", label=f"yaml step = {base.step:g} mm")
    if in_phantom and base.max_slice is not None:
        ax1.axvspan(base.max_slice, h.max() * 1.2, color="gray", alpha=0.12,
                    label=f"h > max_slice = {base.max_slice:g} mm (step capped)")
    ax1.set_xlabel("fixed step h [mm]")
    ax1.set_ylabel("error of the final state vs reference")
    ax1.set_title(f"{name}: fixed step")
    ax1.legend(fontsize=8)
    ax1.grid(True, which="major", alpha=0.3)

    n = np.array([r["n_evals"] for r in fixed])
    ax2.loglog(n, np.maximum(err_x, 1e-17), "o-", color="k", label="fixed step")
    for i, (label, rows) in enumerate(adaptive.items()):
        ax2.loglog([r["n_evals"] for r in rows], [max(r["x"], 1e-17) for r in rows], "s-",
                   color=f"C{i + 1}", label=f"adaptive, {label}")
        k = int(np.argmin(np.abs(np.log10([r["tol_factor"] for r in rows]))))   # factor 1 = yaml tolerances
        ax2.plot(rows[k]["n_evals"], max(rows[k]["x"], 1e-17), "*", ms=14, color=f"C{i + 1}",
                 mec="k", label="yaml tolerances" if i == 0 else None)
    ax2.axhline(sigma_x, color="gray", ls=":")
    ax2.axhline(target, color="gray", ls="-.")
    ax2.set_xlabel("evaluations of the equations of motion")
    ax2.set_ylabel(r"$|\Delta x|$ [mm]")
    ax2.set_title(f"{name}: cost vs precision")
    ax2.legend(fontsize=8)
    ax2.grid(True, which="major", alpha=0.3)

    fig.tight_layout()
    return fig


def main():
    cfg = load_config("config")
    geometry = make_geometry(cfg["geometry"])
    if not (geometry.has_phantom and geometry.has_magnet):
        raise SystemExit("This validation needs the phantom and the magnet enabled in configs/config.yaml")
    print("Building the field map...")
    field = CountingField(build_field(cfg, geometry))
    sigma_x = float(cfg["hits"]["sigma_x"])

    def initial(beam_name, z0):
        b = cfg["beams"][beam_name]
        particle = get_constant(b["particle"])
        base = make_propagator(cfg, geometry, field, particle)
        return base, State(z=z0, x=b["x0"], tx=b["theta0"], q_p=particle.charge / b["p0"])

    cases = {}
    base, s = initial("proton", geometry.z_end_phantom)
    cases["magnet"] = (base, s, geometry.z_end_system)
    base, s = initial("proton", geometry.z_start_phantom)
    cases["phantom"] = (base, s, geometry.z_end_phantom)
    base, s = initial("proton_low", geometry.z_start_phantom)
    cases["phantom_low"] = (base, s, Z_LOW_END)

    figures, results = {}, {}
    for name, (base, state, z_end) in cases.items():
        figures[name], results[name] = study(name, base, field, state, z_end, sigma_x)

    metadata = {
        "config_file": "configs/config.yaml",
        "propagator_config": cfg["propagator"],
        "field_model": type(field.field).__name__,
        "sigma_x_hits_mm": sigma_x,
        "h_fixed_mm": H_FIXED,
        "tol_factors": TOL_FACTORS,
        "h_max_free_mm": H_MAX_FREE,
        "note": ("Errors of the final state vs a fixed-step reference with h = H_REF. "
                 "n_evals counts the calls to By (one per evaluation of the equations of motion)."),
        "results": results,
    }
    out_dir = save_run(run_dir("rk_convergence", "run"), __file__, metadata, figures=figures)
    for fig in figures.values():
        plt.close(fig)
    print(f"\nSaved: {out_dir}")


if __name__ == "__main__":
    main()
