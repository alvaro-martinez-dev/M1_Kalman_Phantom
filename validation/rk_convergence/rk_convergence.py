r"""Validation of the Runge-Kutta integrators of the Propagator, on the real system (run from repo root).

Integrators of src/propagator/rk4.py used by the Propagator:
  vacuum with field  fixed step: RKN4 (Runge-Kutta-Nystrom, order 4) on x'' = f(z, x, x')
                     adaptive:   RKN4 with its embedded error estimate h^2 |k1 - k2 - k3 + k4|
  phantom            fixed step: RK4 (classic, order 4) on y = (x, tx, q/p)
                     adaptive:   RK5(4) Dormand-Prince: advances with the order-5 solution, the
                                 embedded order-4 one gives the local error estimate
Also run, for comparison: DP5 = the order-5 solution of Dormand-Prince (rk45_terms) with FIXED steps,
in vacuum on the first-order system (x, tx). It shows the order of the method behind RK5(4).

One figure per region, with one variable (x in the magnet, q/p in the phantom) and three questions:
  (a) Do the methods have the right order (4 and 5)?
      A smooth piece of the real equations, away from boundaries and slices (magnet body, inside one
      water layer), integrated with the same functions (rkn4, rk4, rk45_terms) and fixed steps h,
      against DP5 with a tiny step. Slope fitted on the N_FIT smallest steps whose error is above
      the rounding level of the reference (3x the smallest error reached).
  (b) Is the step of the yaml precise enough on the whole track?
      The Propagator itself (cuts at boundaries, field-map ends, scattering slices) with fixed steps,
      against the Propagator with H_REF. x-axis: the MEAN step actually taken (the slices of
      max_slice mm cap and split the step in the phantom).
  (c) Does the adaptive integrator give the error that its tolerance asks for?
      The Propagator with adaptive steps, tolerances = yaml tolerances x factor, two values of h_max.

Regions (deterministic mean track, rng=None; geometry and field map of configs/config.yaml):
  magnet:      beam 'proton', track from the phantom exit to the end of the system;
               smooth piece MAGNET_PIECE
  phantom:     beam 'proton' (232 MeV), track across the whole phantom; smooth piece PHANTOM_PIECE in
               water. dE/dx changes slowly: the errors reach the rounding level already at large steps
  phantom_low: beam 'proton_low' (78 MeV, stops near the bone, steep dE/dx), track from the phantom
               entrance to PHANTOM_LOW_END; smooth piece PHANTOM_PIECE in water

The field is the interpolated map of the simulation (cubic spline). This measures the error of the RK
integration of THAT field; the error of the map itself is checked in validation/field_scans.

What is observed, and why:
  - On the whole track in the magnet the error does not follow a clean h^4: the field changes on a
    ~1 mm scale at the magnet edges (that is why the map needs dz = 0.5 mm), so for h >~ 1 mm the
    integration is not yet asymptotic there, and below ~1 mm it is already at the ~1e-10 mm limit.
    The edges are cuts of the propagation and, with the symmetric nodes of RKN4 (0, h/2, h), the
    errors of the steps just before and after a cut nearly cancel (a propagation that STARTS on the
    edge, as the Kalman filter does from the plane there, has ~2e-5 mm with 1 mm steps instead of
    ~1e-9 mm: still 1e4 below sigma_x). The nodes of DP5 are not symmetric: no cancellation.
  - The ~1e-10 mm limit: rounding, and the clamping of z by TOL = 1e-6 mm at the ends of each piece
    (_clamped, needed for discontinuous fields), an O(h TOL) term. Irrelevant (1e-9 sigma_x).
  - RK5(4) advances with the order-5 solution but estimates the error of the order-4 one, so its
    global error stays far below the tolerance. The adaptive RKN4 with a free h_max gives a global
    error ~ tol_x. With h_max = 1 mm (yaml) the loose tolerances never act: h_max limits the step.

Output: data/validation_plots/rk_convergence/run_<date>/ with
  <region>.png:  panels (a), (b), (c); the same colour for a method in every panel
  metadata.yml:  parameters; errors of x, tx and q/p and number of evaluations of every run; fitted
                 orders; largest step meeting the target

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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.field import build_field
from src.phantom.materials import material_object
from src.propagator.equations import eom_magnet, eom_phantom_field, propagate_free_space
from src.propagator.propagator import Propagator, State, _clamped, kinetic_energy
from src.propagator.rk4 import rk4, rk45_terms, rkn4
from src.utils.config_loader import get_constant, load_config, make_geometry, make_propagator
from src.utils.validation_io import run_dir, save_run

# ---- Parameters --------------------------------------------------------------------------------
MAGNET_PIECE = (450.0, 650.0)               # [mm] smooth piece for (a): inside the magnet body
PHANTOM_PIECE = (52.0, 92.0)                # [mm] smooth piece for (a): inside the first water layer
PHANTOM_LOW_END = 90.0                      # [mm] end of the 'phantom_low' track (before it stops)
H_ORDER = {"magnet": 100.0 / 2.0**np.arange(8),     # [mm] steps for (a): the magnet body and the
           "phantom": 32.0 / 2.0**np.arange(9),     # 232 MeV protons are so smooth that long steps
           "phantom_low": 16.0 / 2.0**np.arange(9)} # are needed to see the order
H_ORDER_REF = {"magnet": 0.1, "phantom": 0.005, "phantom_low": 0.005}   # [mm] DP5 reference step of (a)
H_TRACK = 8.0 / 2.0**np.arange(8)           # [mm] steps for (b): 8, 4, 2, 1 (yaml), ..., 0.0625
H_REF = 0.05                                # [mm] reference of (b) and (c), the Propagator itself
TOL_FACTORS = 10.0**np.arange(4, -4, -1)    # (c): tolerances = yaml tolerances * factor
H_MAX_FREE = 100.0                          # [mm] maximum step of the "free" adaptive runs
TARGET_FRACTION = 0.01                      # target: error in x below TARGET_FRACTION * sigma_x of the hits
N_FIT = 3                                   # (a): slope fitted on the N_FIT smallest steps above the floor
                                            # (the asymptotic ones; larger steps can sit on a sign change)

PLOT_FLOOR = 1e-17                          # errors of exactly 0 are drawn here
LABELS = {"x": r"$|\Delta x|$ [mm]", "qp_rel": r"$|\Delta(q/p)|\,/\,|q/p|$"}
TOL_LABELS = {"x": r"tolerance in $x$ [mm]", "qp_rel": r"relative tolerance in $q/p$"}
TOL_KEYS = {"x": "tol_x_mm", "qp_rel": "tol_qp_rel"}
# One colour per method, the same in every panel
COLORS = {"fixed": "C0", "dp5": "C1", "adaptive_yaml": "C2", "adaptive_free": "C4"}
STAR = dict(marker="*", ms=18, color="gold", mec="k", zorder=5, ls="none")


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


def errors(y, y_ref):
    return {"x": abs(y[0] - y_ref[0]), "tx": abs(y[1] - y_ref[1]),
            "qp_rel": abs(y[2] - y_ref[2]) / abs(y_ref[2])}


# ---- (a) order of the methods on a smooth piece -------------------------------------------------

def dp5_fixed(fun, z_a, z_b, y, h):
    # Fixed-step integration with the order-5 solution of rk45_terms (k7 reused as next k1, FSAL)
    n = max(1, int(np.ceil(abs(z_b - z_a) / h)))
    zs = np.linspace(z_a, z_b, n + 1)
    hr = zs[1] - zs[0]
    y = np.asarray(y, dtype=float)
    k1 = fun(zs[0], y)
    for z in zs[:-1]:
        y, _, k1 = rk45_terms(fun, z, y, hr, k1)
    return y


def order_study(region, base, field, state, piece):
    # Fixed steps on one smooth piece, with the functions of src/propagator/rk4.py and the real
    # equations of motion. Returns the errors of the method used and of DP5 vs DP5 with a tiny step
    z_a, z_b = piece
    y0 = np.array([state.x, state.tx, state.q_p])
    if region == "magnet":     # vacuum: RKN4; else phantom: RK4
        f2 = eom_magnet(field, state.q_p, base.particle, x_half_gap=base.x_half_gap)
        f1 = lambda z, u: np.array([u[1], float(f2(z, u[0], u[1]))])     # (x, tx)' = (tx, f)
        used = lambda h: np.append(np.array([v[-1] for v in rkn4(f2, z_a, z_b, y0[0], y0[1], h)[1:]]), y0[2])
        comp = lambda h: np.append(dp5_fixed(f1, z_a, z_b, y0[:2], h), y0[2])
    else:
        material = material_object(base.geometry.material_at(0.5 * (z_a + z_b)))
        f3 = eom_phantom_field(field, material, base.particle, x_half_gap=base.x_half_gap)
        used = lambda h: rk4(f3, z_a, z_b, y0, h)[1][-1]
        comp = lambda h: dp5_fixed(f3, z_a, z_b, y0, h)
    y_ref = comp(H_ORDER_REF[region])
    rows = {"used": [], "dp5": []}
    for h in H_ORDER[region]:
        rows["used"].append({"h_mm": h, **errors(used(h), y_ref)})
        rows["dp5"].append({"h_mm": h, **errors(comp(h), y_ref)})
    return rows


def asymptotic_fit(rows, key, floor):
    # Slope of log(err) vs log(h) on the N_FIT smallest steps whose error is above the floor
    # (rounding of the reference). Returns (slope or None, h of the fitted points)
    pts = [(r["h_mm"], r[key]) for r in rows if r[key] > floor]
    pts = sorted(pts)[:N_FIT]
    if len(pts) < 2:
        return None, []
    h, err = np.array(pts).T
    return float(np.polyfit(np.log(h), np.log(err), 1)[0]), h


# ---- (b) and (c) whole track with the Propagator --------------------------------------------------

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


def mean_step(prop, z0, z_end, h):
    # Mean step actually taken with fixed steps h: each piece between cuts is split in ceil(L / h)
    # equal steps (straight pieces without field are not integrated and are not counted)
    z_cuts = prop.cuts(z0, z_end)
    length, n = 0.0, 0
    for z_a, z_b in zip(z_cuts[:-1], z_cuts[1:]):
        if prop.geometry.material_at(0.5 * (z_a + z_b)) is None and prop.field_is_zero(z_a, z_b):
            continue
        length += z_b - z_a
        n += max(1, int(np.ceil((z_b - z_a) / h)))
    return length / n


def track_study(base, field, state, z_end):
    y_ref, n_ref, _ = run(make(base, field, H_REF), field, state, z_end)
    fixed = []
    for h in H_TRACK:
        y, n, t = run(make(base, field, h), field, state, z_end)
        fixed.append({"h_mm": h, "mean_step_mm": mean_step(base, state.z, z_end, h),
                      "n_evals": n, "seconds": t, **errors(y, y_ref)})
    adaptive = {}
    for label, h_max in ((f"h_max = {base.step:g} mm (yaml)", base.step),
                         (f"h_max = {H_MAX_FREE:g} mm", H_MAX_FREE)):
        adaptive[label] = []
        for factor in TOL_FACTORS:
            y, n, t = run(make(base, field, base.step, adaptive=True, factor=factor, h_max=h_max),
                          field, state, z_end)
            adaptive[label].append({"tol_factor": factor, "tol_x_mm": base.tol_x * factor,
                                    "tol_tx": base.tol_tx * factor, "tol_qp_rel": base.tol_qp_rel * factor,
                                    "n_evals": n, "seconds": t, **errors(y, y_ref)})
    reference = {"h_mm": H_REF, "n_evals": n_ref, "x_mm": y_ref[0], "tx": y_ref[1], "q_p": y_ref[2]}
    return fixed, adaptive, reference


# ---- Figure --------------------------------------------------------------------------------------

def plot_region(title, key, methods, order, fits, floor_a, fixed, adaptive, base, sigma_x):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
    for ax in (ax1, ax2, ax3):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, which="major", alpha=0.3)
    val = lambda rows: np.maximum([r[key] for r in rows], PLOT_FLOOR)
    slope_txt = lambda s: f"{s:.1f}" if s is not None else "- (at the floor)"

    # (a) order on a smooth piece
    h = np.array([r["h_mm"] for r in order["used"]])
    for kind, rows, p, marker in (("fixed", order["used"], 4, "o"), ("dp5", order["dp5"], 5, "s")):
        ax1.plot(h, val(rows), marker=marker, color=COLORS[kind])
        slope, hf = fits[kind]
        if slope is not None:      # theoretical slope through the first fitted point
            e = np.array([r[key] for r in rows if r["h_mm"] in hf])
            hh = np.array([hf.max(), hf.min()])
            ax1.plot(hh, e[0] * (hh / hh[0])**p, color="k", ls=(0, (1, 2)), lw=1.2)
            ax1.text(hh[1], e[0] * (hh[1] / hh[0])**p, rf"$h^{p}$ ", ha="right", va="top", fontsize=10)
    box = ("fitted slope (expected)\n"
           f"{methods['fixed']}:  {slope_txt(fits['fixed'][0])}  (4)\n"
           f"DP5:   {slope_txt(fits['dp5'][0])}  (5)")
    if any(fits[k][0] is not None and fits[k][0] > p + 0.5 for k, p in (("fixed", 4), ("dp5", 5))):
        box += "\nabove the order: still\npre-asymptotic when it\nreaches the floor"
    ax1.text(0.03, 0.97, box,
             transform=ax1.transAxes, va="top", fontsize=10, family="monospace",
             bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    ax1.axhspan(PLOT_FLOOR, floor_a, color="0.88", zorder=0)
    ax1.set_ylim(floor_a / 30, None)
    ax1.set_xlabel("step h [mm]")
    ax1.set_ylabel(f"error at the end of the piece, {LABELS[key]}")
    ax1.set_title(f"(a) Order of the methods\n(smooth piece z = {order['piece'][0]:g}-{order['piece'][1]:g} mm, "
                  "no boundaries)")

    # (b) whole track with the Propagator, vs the mean step actually taken
    hm = np.array([r["mean_step_mm"] for r in fixed])
    ax2.plot(hm, val(fixed), marker="o", color=COLORS["fixed"])
    floor_b = 3 * min([r[key] for r in fixed if r[key] > 0], default=PLOT_FLOOR)
    ax2.axhspan(PLOT_FLOOR, floor_b, color="0.88", zorder=0)
    ax2.set_ylim(floor_b / 30, None)
    if not base.adaptive:
        r = min(fixed, key=lambda r: abs(r["h_mm"] - base.step))
        ax2.plot(r["mean_step_mm"], max(r[key], PLOT_FLOOR), **STAR)
        ax2.annotate(f"yaml: step {base.step:g} mm\nerror {r[key]:.0e}", (r["mean_step_mm"], max(r[key], PLOT_FLOOR)),
                     xytext=(14, -14), textcoords="offset points", va="top", fontsize=9)
    if key == "x":     # the resolution of the detectors, for scale: the margin is the message
        ax2.axhline(sigma_x, color="C3", ls="--", lw=1)
        ax2.set_ylim(None, sigma_x * 30)
        ax2.text(0.03, sigma_x * 1.5, rf"$\sigma_x$ of the hits = {sigma_x:g} mm",
                 transform=ax2.get_yaxis_transform(), ha="left", va="bottom", fontsize=9, color="C3")
    ax2.set_xlabel("mean step actually taken [mm]")
    ax2.set_ylabel(f"error at the end of the track, {LABELS[key]}")
    ax2.set_title(f"(b) Whole track with the Propagator\n({methods['fixed']}, fixed step)")

    # (c) adaptive: error obtained vs tolerance asked for
    tk = TOL_KEYS[key]
    (lab_yaml, ad_yaml), (lab_free, ad_free) = adaptive.items()
    in_phantom = key == "qp_rel"
    for kind, rows, marker, cap in (("adaptive_yaml", ad_yaml, "D", f"h_max = {base.step:g} mm"),
                                    ("adaptive_free", ad_free, "^",
                                     f"the {base.max_slice:g} mm slices" if in_phantom else None)):
        ax3.plot([r[tk] for r in rows], val(rows), marker=marker, color=COLORS[kind])
        # flat at the loose tolerances: the step is limited by something else than the tolerance
        if cap is not None and np.isclose(rows[0][key], rows[1][key], rtol=0.05) and rows[0][key] > floor_b:
            ax3.annotate(f"flat: step limited\nby {cap}", (rows[0][tk], max(rows[0][key], PLOT_FLOOR)),
                         xytext=(0, 12), textcoords="offset points", ha="right", va="bottom",
                         fontsize=9, color=COLORS[kind])
    tols = np.array([r[tk] for r in ad_yaml])
    ax3.plot(tols, tols, "k--", lw=1)
    ax3.axhspan(PLOT_FLOOR, floor_b, color="0.88", zorder=0)     # same reference as (b)
    k1 = int(np.argmin(np.abs(np.log10(TOL_FACTORS))))
    ax3.axvline(ad_yaml[k1][tk], color="k", ls=":", lw=1)
    ax3.text(ad_yaml[k1][tk], 0.98, " yaml tolerance", transform=ax3.get_xaxis_transform(), va="top", fontsize=8)
    if base.adaptive:
        ax3.plot(ad_yaml[k1][tk], max(ad_yaml[k1][key], PLOT_FLOOR), **STAR)
    lowest = min([r[key] for r in ad_yaml + ad_free if r[key] > 0] + [tols.min(), floor_b])
    ax3.set_ylim(lowest / 10, None)
    ax3.set_xlabel(TOL_LABELS[key])
    ax3.set_ylabel(f"error at the end of the track, {LABELS[key]}")
    ax3.set_title(f"(c) Adaptive {methods['adaptive']}: error vs tolerance\n"
                  "(below the dashed line: more precise than asked)")

    handles = [
        Line2D([], [], color=COLORS["fixed"], marker="o",
               label=f"{methods['fixed']}, fixed step (used by the Propagator)"),
        Line2D([], [], color=COLORS["dp5"], marker="s",
               label="DP5: order-5 solution of RK5(4), fixed step (comparison)"),
        Line2D([], [], color="k", ls=(0, (1, 2)), label=r"theoretical order: $\propto h^4$, $h^5$"),
        Line2D([], [], color=COLORS["adaptive_yaml"], marker="D", label=f"{methods['adaptive']}, {lab_yaml}"),
        Line2D([], [], color=COLORS["adaptive_free"], marker="^", label=f"{methods['adaptive']}, {lab_free}"),
        Line2D([], [], color="k", ls="--", lw=1, label="(c): error = tolerance"),
        Line2D([], [], label="setting of configs/config.yaml", **{**STAR, "ms": 14}),
        Patch(color="0.88", label="rounding / reference limit"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    return fig


# ---- Main ----------------------------------------------------------------------------------------

def study(region, beam, base, field, state, z_end, piece, sigma_x):
    in_phantom = region != "magnet"
    key = "qp_rel" if in_phantom else "x"
    methods = ({"fixed": "RKN4", "adaptive": "RKN4 + embedded estimate"} if not in_phantom else
               {"fixed": "RK4", "adaptive": "RK5(4) Dormand-Prince"})
    T0 = kinetic_energy(state.q_p, base.particle)
    print(f"\n=== {region}: beam '{beam}', T0 = {T0:.1f} MeV, track z = {state.z:.0f} -> {z_end:.0f} mm ===")

    # (a)
    piece_state = State(z=piece[0], x=state.x, tx=state.tx, q_p=state.q_p)
    order = order_study(region, base, field, piece_state, piece)
    floor_a = 3 * min([r[key] for rows in order.values() for r in rows if r[key] > 0], default=PLOT_FLOOR)
    fits = {"fixed": asymptotic_fit(order["used"], key, floor_a), "dp5": asymptotic_fit(order["dp5"], key, floor_a)}
    print(f"  (a) order on z = {piece}: {methods['fixed']} slope {fits['fixed'][0]}, DP5 slope {fits['dp5'][0]}")

    # (b), (c)
    fixed, adaptive, reference = track_study(base, field, state, z_end)
    target = TARGET_FRACTION * sigma_x
    meeting = [r["h_mm"] for r in fixed if r["x"] < target]
    for r in fixed:
        print(f"  (b) h = {r['h_mm']:7.4f} mm (mean {r['mean_step_mm']:.3f}): n = {r['n_evals']:6d}, "
              f"|dx| = {r['x']:.1e} mm, |dqp|/qp = {r['qp_rel']:.1e}")
    for label, rows in adaptive.items():
        print(f"  (c) {methods['adaptive']}, {label}: {LABELS[key]} from {rows[0][key]:.1e} to {rows[-1][key]:.1e}")

    title = (f"{region}: beam '{beam}', T = {T0:.0f} -> "
             f"{kinetic_energy(reference['q_p'], base.particle):.0f} MeV along z = {state.z:.0f} -> {z_end:.0f} mm "
             f"({'energy loss + field' if in_phantom else 'vacuum + magnetic field'})")
    order["piece"] = piece
    fig = plot_region(title, key, methods, order, fits, floor_a, fixed, adaptive, base, sigma_x)
    summary = {
        "beam": beam, "particle": base.particle.name, "T0_MeV": T0,
        "variable_plotted": key, "methods": methods,
        "order": {"piece_mm": piece, "reference": f"DP5 with h = {H_ORDER_REF[region]} mm",
                  "fitted_slope": {methods["fixed"]: fits["fixed"][0], "DP5": fits["dp5"][0]},
                  "fitted_on_h_mm": {methods["fixed"]: fits["fixed"][1], "DP5": fits["dp5"][1]},
                  "floor": floor_a, methods["fixed"]: order["used"], "DP5": order["dp5"]},
        "track": {"z_start_mm": state.z, "z_end_mm": z_end, "reference": reference,
                  "target_dx_mm": target, "largest_h_meeting_target_mm": max(meeting) if meeting else None,
                  "fixed": fixed, "adaptive": adaptive},
    }
    return fig, summary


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
        return base, State(z=z0, x=b["x0"], tx=np.tan(b["theta0"]), q_p=particle.charge / b["p0"])

    regions = {
        "magnet": ("proton", *initial("proton", geometry.z_end_phantom), geometry.z_end_system, MAGNET_PIECE),
        "phantom": ("proton", *initial("proton", geometry.z_start_phantom), geometry.z_end_phantom, PHANTOM_PIECE),
        "phantom_low": ("proton_low", *initial("proton_low", geometry.z_start_phantom), PHANTOM_LOW_END,
                        PHANTOM_PIECE),
    }
    figures, results = {}, {}
    for region, (beam, base, state, z_end, piece) in regions.items():
        figures[region], results[region] = study(region, beam, base, field, state, z_end, piece, sigma_x)

    metadata = {
        "config_file": "configs/config.yaml",
        "propagator_config": cfg["propagator"],
        "field_model": type(field.field).__name__,
        "sigma_x_hits_mm": sigma_x,
        "h_order_mm": H_ORDER, "h_track_mm": H_TRACK, "h_ref_track_mm": H_REF,
        "tol_factors": TOL_FACTORS, "h_max_free_mm": H_MAX_FREE,
        "note": ("(a) errors on a smooth piece vs DP5 with a tiny step; (b), (c) errors at the end of the "
                 "track vs the Propagator with h = H_REF. n_evals counts the calls to By (one per "
                 "evaluation of the equations of motion)."),
        "results": results,
    }
    out_dir = save_run(run_dir("rk_convergence", "run"), __file__, metadata, figures=figures)
    for fig in figures.values():
        plt.close(fig)
    print(f"\nSaved: {out_dir}")


if __name__ == "__main__":
    main()
