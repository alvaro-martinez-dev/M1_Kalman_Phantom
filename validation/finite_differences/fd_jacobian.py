r"""Finite-difference Jacobian of the Kalman transport vs the size of the perturbation (run from repo root).

src/kalman/transport.py computes F = d x_pred / d x by finite differences on the propagator, with the
steps FD_STEPS = (dx [mm], dtx, d(q/p) relative to |q/p|). The error of a finite difference is
  truncation: ~ delta (forward) or ~ delta^2 (central)   -> grows with delta
  rounding:   ~ eps |x_pred| / delta                      -> grows as delta gets smaller
so the error vs delta has a "V" shape, and the chosen steps should sit near its bottom.

All the steps are scaled by a common factor f (delta_j = f * FD_STEPS[j]) and F is computed with
forward and central differences, through Transport.predict (the same code the Kalman filter uses).
Reference: Richardson extrapolation of central differences, (4 C(f_ref / 2) - C(f_ref)) / 3.

Cases (as validation/rk_convergence, with the fixed step of the yaml, deterministic mean track):
  magnet:      beam 'proton', from the phantom exit to the end of the system
  phantom:     beam 'proton', across the whole phantom
  phantom_low: beam 'proton_low', from the phantom entrance to Z_LOW_END, before it stops

Plotted: relative error |F_ij(delta) - F_ij,ref| / |F_ij,ref| of each element, one panel per perturbed
variable j. Skipped (listed in metadata.yml): negligible couplings (see NEGLIGIBLE), whose relative
error can be large without any effect on the filter, and elements reproduced exactly.

Note: for d(q/p)_b/dtx_a in the phantom the relative error stays ~1e-4: the extra path length goes
as sqrt(1 + tx^2), so this derivative is ~ tx ~ 0 for the beam on axis and a finite difference of
size ~tx is not small compared to it. Its absolute value (~1e-6) is negligible for the filter.

Output: data/validation_plots/finite_differences/run_<date>/ with <case>.png and metadata.yml

Usage (Windows):
    python validation\finite_differences\fd_jacobian.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np

from src.field import build_field
from src.kalman.transport import FD_STEPS, Transport
from src.propagator.propagator import kinetic_energy
from src.utils.config_loader import get_constant, load_config, make_geometry, make_propagator
from src.utils.validation_io import run_dir, save_run

# ---- Parameters --------------------------------------------------------------------------------
FACTORS = 10.0**np.arange(-5.0, 4.01, 0.5)   # delta_j = factor * FD_STEPS[j]
F_REF = 10.0                                 # factor of the Richardson reference
Z_LOW_END = 90.0                             # [mm] end of the 'phantom_low' case (40 mm of water)

# Natural scale of each variable, to decide which elements of F matter: (x [mm], tx, q/p relative)
SCALE = np.array([1.0, 1e-3, 1e-2])
# |F_ij| * SCALE_j / SCALE_i below this: negligible coupling (e.g. dtx/dx ~ 1e-11 in the phantom, from
# the tiny field gradient there). Its relative error can be large but it does not matter: not plotted
NEGLIGIBLE = 1e-6

NAMES = ["x", "t_x", "q/p"]
TEX = ["x", "{t_x}", "(q/p)"]      # for the labels of the plots


def jacobian(propagator, x0, z_a, z_b, factor, central):
    transport = Transport(propagator, fd_steps=np.array(FD_STEPS) * factor, central=central)
    _, F, _ = transport.predict(x0, z_a, z_b)
    return F


def study(name, propagator, x0, z_a, z_b):
    print(f"\n=== {name}: z = {z_a:.1f} -> {z_b:.1f} mm, "
          f"T0 = {kinetic_energy(x0[2], propagator.particle):.1f} MeV ===")
    F_ref = (4 * jacobian(propagator, x0, z_a, z_b, F_REF / 2, True)
             - jacobian(propagator, x0, z_a, z_b, F_REF, True)) / 3
    print("reference F (Richardson):\n", np.array2string(F_ref, precision=6))

    # scale of q/p relative to |q/p|
    scale = SCALE * np.array([1.0, 1.0, abs(x0[2])])
    scaled = np.abs(F_ref) * scale[None, :] / scale[:, None]
    nonzero = scaled > NEGLIGIBLE
    # elements exactly reproduced by any difference (e.g. d(q/p)/d(q/p) = 1 in vacuum) are not
    # informative either: found below as an error of exactly 0 for every factor
    forward = np.array([jacobian(propagator, x0, z_a, z_b, f, False) for f in FACTORS])
    central = np.array([jacobian(propagator, x0, z_a, z_b, f, True) for f in FACTORS])

    with np.errstate(divide="ignore", invalid="ignore"):
        err_fwd = np.abs(forward - F_ref) / np.abs(F_ref)
        err_cen = np.abs(central - F_ref) / np.abs(F_ref)
    exact = np.all(err_fwd == 0, axis=0) & np.all(err_cen == 0, axis=0)
    shown = nonzero & ~exact

    k_default = int(np.argmin(np.abs(np.log10(FACTORS))))      # factor 1 = FD_STEPS
    results = {"F_reference": F_ref, "elements": {}}
    for i in range(3):
        for j in range(3):
            key = f"d{NAMES[i]}/d{NAMES[j]}".replace("_", "")
            if not shown[i, j]:
                results["elements"][key] = {"F_ref": F_ref[i, j],
                                            "skipped": "negligible" if not nonzero[i, j] else "exact"}
                continue
            k_best_f = int(np.argmin(err_fwd[:, i, j]))
            k_best_c = int(np.argmin(err_cen[:, i, j]))
            results["elements"][key] = {
                "F_ref": F_ref[i, j],
                "rel_error_forward_at_FD_STEPS": err_fwd[k_default, i, j],
                "rel_error_central_at_FD_STEPS": err_cen[k_default, i, j],
                "best_factor_forward": FACTORS[k_best_f], "best_rel_error_forward": err_fwd[k_best_f, i, j],
                "best_factor_central": FACTORS[k_best_c], "best_rel_error_central": err_cen[k_best_c, i, j],
            }
            print(f"  {key:>10}: F = {F_ref[i, j]: .5e}, rel. error at FD_STEPS: "
                  f"forward {err_fwd[k_default, i, j]:.1e}, central {err_cen[k_default, i, j]:.1e}; "
                  f"best forward {err_fwd[k_best_f, i, j]:.1e} at f = {FACTORS[k_best_f]:g}")

    fig = plot_case(name, err_fwd, err_cen, shown, x0)
    results.update({"particle": propagator.particle.name, "z_a_mm": z_a, "z_b_mm": z_b,
                    "x0": x0, "T0_MeV": kinetic_energy(x0[2], propagator.particle),
                    "max_rel_error_forward_at_FD_STEPS": float(np.nanmax(err_fwd[k_default][shown])),
                    "max_rel_error_central_at_FD_STEPS": float(np.nanmax(err_cen[k_default][shown]))})
    return fig, results


def plot_case(name, err_fwd, err_cen, shown, x0):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    units = [" [mm]", "", r" $/\,|q/p|$"]
    floor = 1e-17       # errors of exactly 0 are drawn at the bottom of the plot
    for j, ax in enumerate(axes):
        delta = FACTORS * FD_STEPS[j]
        for i in range(3):
            if not shown[i, j]:
                continue
            lab = rf"$\partial {TEX[i]}_b / \partial {TEX[j]}_a$"
            ax.loglog(delta, np.maximum(err_fwd[:, i, j], floor), "o-", color=f"C{i}", ms=4,
                      label=f"{lab}, forward")
            ax.loglog(delta, np.maximum(err_cen[:, i, j], floor), "s--", color=f"C{i}", ms=4,
                      mfc="none", label=f"{lab}, central")
        ax.axvline(FD_STEPS[j], color="k", ls=":", label=f"FD_STEPS = {FD_STEPS[j]:g}")
        ax.set_xlabel(rf"$\delta\,{TEX[j]}${units[j]}")
        ax.set_title(rf"perturbing ${TEX[j]}$")
        ax.grid(True, which="major", alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel(r"relative error $|F_{ij} - F_{ij}^{\rm ref}|\,/\,|F_{ij}^{\rm ref}|$")
    fig.suptitle(f"{name}: finite-difference Jacobian vs perturbation size")
    fig.tight_layout()
    return fig


def main():
    cfg = load_config("config")
    geometry = make_geometry(cfg["geometry"])
    if not (geometry.has_phantom and geometry.has_magnet):
        raise SystemExit("This validation needs the phantom and the magnet enabled in configs/config.yaml")
    print("Building the field map...")
    field = build_field(cfg, geometry)

    def initial(beam_name):
        b = cfg["beams"][beam_name]
        particle = get_constant(b["particle"])
        propagator = make_propagator(cfg, geometry, field, particle)
        propagator.adaptive = False      # as the Transport does (it warns otherwise)
        return propagator, np.array([b["x0"], np.tan(b["theta0"]), particle.charge / b["p0"]])

    cases = {
        "magnet": (*initial("proton"), geometry.z_end_phantom, geometry.z_end_system),
        "phantom": (*initial("proton"), geometry.z_start_phantom, geometry.z_end_phantom),
        "phantom_low": (*initial("proton_low"), geometry.z_start_phantom, Z_LOW_END),
    }
    figures, results = {}, {}
    for name, (propagator, x0, z_a, z_b) in cases.items():
        figures[name], results[name] = study(name, propagator, x0, z_a, z_b)

    metadata = {
        "config_file": "configs/config.yaml",
        "propagator_step_mm": cfg["propagator"]["step"],
        "fd_steps": {"x_mm": FD_STEPS[0], "tx": FD_STEPS[1], "qp_relative": FD_STEPS[2]},
        "kalman_central_differences": cfg["kalman"]["central_differences"],
        "factors": FACTORS,
        "reference": f"Richardson of central differences at factors {F_REF / 2:g} and {F_REF:g}",
        "results": results,
    }
    out_dir = save_run(run_dir("finite_differences", "run"), __file__, metadata, figures=figures)
    for fig in figures.values():
        plt.close(fig)
    print(f"\nSaved: {out_dir}")


if __name__ == "__main__":
    main()
