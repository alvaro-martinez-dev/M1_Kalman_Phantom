r"""Finite-difference Jacobian of the Kalman transport vs the size of the perturbation (run from repo root).

src/kalman/transport.py computes F = d x_pred / d x by finite differences on the propagator, with the
steps FD_STEPS = (dx [mm], dtx, d(q/p) relative to |q/p|). The error of a finite difference is
  truncation: ~ delta (forward) or ~ delta^2 (central)   -> grows with delta     (slope +1 / +2)
  rounding:   ~ eps |x_pred| / delta                      -> grows as delta falls (slope -1)
so the error vs delta has a "V" shape, and the chosen steps should sit near its bottom.

All the steps are scaled by a common factor f (delta_j = f * FD_STEPS[j]) and F is computed with
forward and central differences, through Transport.predict (the same code the Kalman filter uses).
Reference: Richardson extrapolation of central differences, (4 C(f_ref / 2) - C(f_ref)) / 3.

Regions (as validation/rk_convergence, fixed step of the yaml, deterministic mean track):
  magnet:      beam 'proton', from the phantom exit to the end of the system
  phantom:     beam 'proton', across the whole phantom
  phantom_low: beam 'proton_low', from the phantom entrance to Z_LOW_END, before it stops

One figure per region:
  (a)-(c) one panel per perturbed variable j: the WORST relative error |F_ij - F_ij,ref| / |F_ij,ref|
          among the elements of column j, vs delta_j, for forward and central differences. Box: the
          slopes of the two branches of the V (fitted on the 3 points at each end) and the expected
          ones. Star: the setting used by the Kalman filter (FD_STEPS, and forward or central as
          kalman.central_differences in the yaml).
  (d)     the relative error of each element of F with that setting.
Not counted (listed in metadata.yml):
  negligible couplings, |F_ij| * SCALE_j / SCALE_i < NEGLIGIBLE: a change of the input by its natural
    scale moves the output by less than NEGLIGIBLE of its own. E.g. dtx/dx ~ 1e-10 in the phantom
    (tiny field gradient there), or d(q/p)/dtx ~ 1e-6: the path length goes as sqrt(1 + tx^2), so
    this derivative is ~ tx ~ 0 for the beam on axis. Their relative error can be large (a finite
    difference of size ~ tx is not small compared to tx) without any effect on the filter
  exact elements: d(q/p)/d(q/p) = 1 in vacuum, reproduced to rounding (error < EXACT) at every delta

Output: data/validation_plots/finite_differences/run_<date>/ with <region>.png and metadata.yml

Usage (Windows):
    python validation\finite_differences\fd_jacobian.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from src.field import build_field
from src.kalman.transport import FD_STEPS, Transport
from src.propagator.propagator import kinetic_energy
from src.utils.config_loader import get_constant, load_config, make_geometry, make_propagator
from src.utils.validation_io import run_dir, save_run

# ---- Parameters --------------------------------------------------------------------------------
FACTORS = 10.0**np.arange(-5.0, 4.01, 0.5)   # delta_j = factor * FD_STEPS[j]
F_REF = 10.0                                 # factor of the Richardson reference
Z_LOW_END = 90.0                             # [mm] end of the 'phantom_low' track (40 mm of water)

# Natural scale of each variable, to decide which elements of F matter: (x [mm], tx, q/p relative)
SCALE = np.array([1.0, 1e-3, 1e-2])
NEGLIGIBLE = 1e-4      # coupling below this (see the header): not counted
EXACT = 1e-8           # relative error below this at every delta: exact element, not counted
N_BRANCH = 3           # points at each end of the V used to fit its slopes

NAMES = ["x", "tx", "q/p"]
TEX = ["x", "{t_x}", "(q/p)"]       # braces: they get a subscript in the labels
UNITS = [" [mm]", "", r" $/\,|q/p|$"]
COLORS = {"forward": "C0", "central": "C1"}
STAR = dict(marker="*", ms=18, color="gold", mec="k", zorder=5, ls="none")
PLOT_FLOOR = 1e-17


def jacobian(propagator, x0, z_a, z_b, factor, central):
    transport = Transport(propagator, fd_steps=np.array(FD_STEPS) * factor, central=central)
    _, F, _ = transport.predict(x0, z_a, z_b)
    return F


def branch_slopes(delta, err):
    # Slopes of log(err) vs log(delta) at the two ends of the V (N_BRANCH points each), or None when
    # that end is not a branch (the error there is within 10x of the bottom of the V)
    out = {}
    for name, sl in (("rounding", slice(0, N_BRANCH)), ("truncation", slice(-N_BRANCH, None))):
        d, e = delta[sl], err[sl]
        ok = np.all(e > 0) and e.max() > 10 * err.min()
        out[name] = float(np.polyfit(np.log(d), np.log(e), 1)[0]) if ok else None
    return out


def study(region, beam, propagator, x0, z_a, z_b, central_used):
    T0 = kinetic_energy(x0[2], propagator.particle)
    print(f"\n=== {region}: beam '{beam}', T0 = {T0:.1f} MeV, z = {z_a:.0f} -> {z_b:.0f} mm ===")
    F_ref = (4 * jacobian(propagator, x0, z_a, z_b, F_REF / 2, True)
             - jacobian(propagator, x0, z_a, z_b, F_REF, True)) / 3
    print("reference F (Richardson):\n", np.array2string(F_ref, precision=6))

    forward = np.array([jacobian(propagator, x0, z_a, z_b, f, False) for f in FACTORS])
    central = np.array([jacobian(propagator, x0, z_a, z_b, f, True) for f in FACTORS])
    with np.errstate(divide="ignore", invalid="ignore"):
        err = {"forward": np.abs(forward - F_ref) / np.abs(F_ref),
               "central": np.abs(central - F_ref) / np.abs(F_ref)}

    scale = SCALE * np.array([1.0, 1.0, abs(x0[2])])           # q/p scale relative to |q/p|
    coupling = np.abs(F_ref) * scale[None, :] / scale[:, None]
    status = np.full((3, 3), "counted", dtype=object)
    status[coupling < NEGLIGIBLE] = "negligible"
    exact = (np.nanmax(err["forward"], axis=0) < EXACT) & (np.nanmax(err["central"], axis=0) < EXACT)
    status[exact & (coupling >= NEGLIGIBLE)] = "exact"
    counted = status == "counted"

    k_used = int(np.argmin(np.abs(np.log10(FACTORS))))          # factor 1 = FD_STEPS
    used = "central" if central_used else "forward"
    columns = {}
    for j in range(3):
        delta = FACTORS * FD_STEPS[j]
        col = {}
        for m in ("forward", "central"):
            worst = (np.max(err[m][:, counted[:, j], j], axis=1) if counted[:, j].any()
                     else np.full(len(FACTORS), np.nan))
            col[m] = {"worst_rel_error": worst, "at_FD_STEPS": worst[k_used],
                      "best_factor": FACTORS[int(np.nanargmin(worst))] if counted[:, j].any() else None,
                      "slopes": branch_slopes(delta, worst) if counted[:, j].any() else None}
        columns[NAMES[j]] = col
        print(f"  perturbing {NAMES[j]:>3}: worst rel. error at FD_STEPS: forward {col['forward']['at_FD_STEPS']:.1e}, "
              f"central {col['central']['at_FD_STEPS']:.1e}; slopes forward {col['forward']['slopes']}, "
              f"central {col['central']['slopes']}")

    elements = {}
    for i in range(3):
        for j in range(3):
            e = {"F_ref": F_ref[i, j], "status": status[i, j], "coupling": coupling[i, j]}
            if status[i, j] == "counted":
                e.update({f"rel_error_{m}_at_FD_STEPS": err[m][k_used, i, j] for m in ("forward", "central")})
            elements[f"d{NAMES[i]}_b/d{NAMES[j]}_a"] = e

    title = (f"{region}: beam '{beam}', T0 = {T0:.0f} MeV, z = {z_a:.0f} -> {z_b:.0f} mm "
             f"({'energy loss + field' if region != 'magnet' else 'vacuum + magnetic field'}). "
             f"The Kalman filter uses {used} differences with FD_STEPS")
    fig = plot_region(title, columns, err[used][k_used], status, F_ref, used)
    results = {"beam": beam, "particle": propagator.particle.name, "z_a_mm": z_a, "z_b_mm": z_b,
               "x0": x0, "T0_MeV": T0, "F_reference": F_ref, "used_by_kalman": used,
               "worst_rel_error_used_at_FD_STEPS": float(np.nanmax(err[used][k_used][counted])),
               "columns": columns, "elements": elements}
    return fig, results


def plot_region(title, columns, err_used, status, F_ref, used):
    fig = plt.figure(figsize=(22, 5.8))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.85])
    axes = [fig.add_subplot(gs[0, j]) for j in range(3)]
    for j, ax in enumerate(axes):
        col = columns[NAMES[j]]
        delta = FACTORS * FD_STEPS[j]
        for m, marker in (("forward", "o"), ("central", "s")):
            ax.loglog(delta, np.maximum(col[m]["worst_rel_error"], PLOT_FLOOR), marker=marker, ms=4,
                      color=COLORS[m])
        ax.axvline(FD_STEPS[j], color="k", ls=":", lw=1)
        ax.text(FD_STEPS[j], 0.98, " FD_STEPS", transform=ax.get_xaxis_transform(), va="top", fontsize=8)
        k = int(np.argmin(np.abs(np.log10(FACTORS))))
        y = col[used]["worst_rel_error"][k]
        if np.isfinite(y):
            ax.plot(FD_STEPS[j], max(y, PLOT_FLOOR), **STAR)
            ax.annotate(f"{y:.0e}", (FD_STEPS[j], max(y, PLOT_FLOOR)), xytext=(10, -12),
                        textcoords="offset points", fontsize=9, va="top")

        def s(m, b):
            v = col[m]["slopes"][b] if col[m]["slopes"] else None
            return f"{v:5.1f}" if v is not None else "    -"
        ax.text(0.5, 0.97, "slopes     rounding  truncation\n"
                f"forward   {s('forward', 'rounding')} (-1) {s('forward', 'truncation')} (1)\n"
                f"central   {s('central', 'rounding')} (-1) {s('central', 'truncation')} (2)",
                transform=ax.transAxes, ha="center", va="top", fontsize=8.5, family="monospace",
                bbox=dict(boxstyle="round", fc="white", ec="0.7"))
        ax.set_ylim(None, ax.get_ylim()[1] * 1e3)        # room for the box
        ax.set_xlabel(rf"$\delta {TEX[j]}${UNITS[j]}")
        ax.set_title(f"({'abc'[j]}) perturbing ${TEX[j]}$: worst element of the column")
        ax.grid(True, which="major", alpha=0.3)
    axes[0].set_ylabel(r"relative error $|F_{ij} - F_{ij}^{\rm ref}|\,/\,|F_{ij}^{\rm ref}|$")

    # (d) every element with the setting used
    ax = fig.add_subplot(gs[0, 3])
    shown = np.where(status == "counted", np.log10(np.maximum(err_used, PLOT_FLOOR)), np.nan)
    im = ax.imshow(shown, cmap="viridis", vmin=-14, vmax=-2)
    for i in range(3):
        for j in range(3):
            if status[i, j] == "counted":
                txt, color = f"{err_used[i, j]:.0e}", "w" if shown[i, j] < -8 else "k"
            else:
                txt, color = f"{status[i, j]}\nF = {F_ref[i, j]:.1g}", "0.4"
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="0.92"))
            ax.text(j, i, txt, ha="center", va="center", fontsize=9, color=color)
    ax.set_xticks(range(3), [rf"$\partial/\partial {t}_a$" for t in TEX])
    ax.set_yticks(range(3), [rf"${t}_b$" for t in TEX])
    ax.set_title(f"(d) every element of F, {used}, FD_STEPS")
    fig.colorbar(im, ax=ax, fraction=0.046, label="log10 relative error")

    handles = [Line2D([], [], color=COLORS["forward"], marker="o", label="forward differences"),
               Line2D([], [], color=COLORS["central"], marker="s", label="central differences"),
               Line2D([], [], color="k", ls=":", label="FD_STEPS of src/kalman/transport.py"),
               Line2D([], [], label=f"setting used by the Kalman filter ({used})", **{**STAR, "ms": 14})]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=10, frameon=False)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def main():
    cfg = load_config("config")
    geometry = make_geometry(cfg["geometry"])
    if not (geometry.has_phantom and geometry.has_magnet):
        raise SystemExit("This validation needs the phantom and the magnet enabled in configs/config.yaml")
    print("Building the field map...")
    field = build_field(cfg, geometry)
    central_used = bool(cfg["kalman"]["central_differences"])

    def initial(beam_name):
        b = cfg["beams"][beam_name]
        particle = get_constant(b["particle"])
        propagator = make_propagator(cfg, geometry, field, particle)
        propagator.adaptive = False      # as the Transport does (it warns otherwise)
        return propagator, np.array([b["x0"], np.tan(b["theta0"]), particle.charge / b["p0"]])

    regions = {
        "magnet": ("proton", *initial("proton"), geometry.z_end_phantom, geometry.z_end_system),
        "phantom": ("proton", *initial("proton"), geometry.z_start_phantom, geometry.z_end_phantom),
        "phantom_low": ("proton_low", *initial("proton_low"), geometry.z_start_phantom, Z_LOW_END),
    }
    figures, results = {}, {}
    for region, (beam, propagator, x0, z_a, z_b) in regions.items():
        figures[region], results[region] = study(region, beam, propagator, x0, z_a, z_b, central_used)

    metadata = {
        "config_file": "configs/config.yaml",
        "propagator_step_mm": cfg["propagator"]["step"],
        "fd_steps": {"x_mm": FD_STEPS[0], "tx": FD_STEPS[1], "qp_relative": FD_STEPS[2]},
        "kalman_central_differences": central_used,
        "factors": FACTORS,
        "reference": f"Richardson of central differences at factors {F_REF / 2:g} and {F_REF:g}",
        "negligible_coupling": NEGLIGIBLE, "scale": {"x_mm": SCALE[0], "tx": SCALE[1], "qp_relative": SCALE[2]},
        "results": results,
    }
    out_dir = save_run(run_dir("finite_differences", "run"), __file__, metadata, figures=figures)
    for fig in figures.values():
        plt.close(fig)
    print(f"\nSaved: {out_dir}")


if __name__ == "__main__":
    main()
