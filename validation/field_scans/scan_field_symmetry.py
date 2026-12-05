r"""Symmetry check of final-state proton distributions under field reversal (B -> -B0).

Propagates identical tracks (with mirrored initial transverse coordinates x0 -> -x0,
tx0 -> -tx0 when evaluating -B0) through the entire spectrometer up to z_end_system
(downstream of the last detector plane), with the phantom disabled in memory.

Usage:
    .venv\Scripts\python.exe validation\field_scans\scan_field_symmetry.py --n 1000
    .venv\Scripts\python.exe validation\field_scans\scan_field_symmetry.py --n 5000 --beams proton proton_low
    both works on windows
"""
import argparse
import copy
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
from src.field import build_field
from src.montecarlo.propagation import plane_list
from src.propagator.propagator import State, kinetic_energy
from src.utils.config_loader import (
    get_constant,
    load_config,
    make_beam,
    make_detector_planes,
    make_geometry,
    make_propagator,
)

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=1000, help="tracks per beam")
parser.add_argument("--beams", nargs="*", default=None, help="beam names (default: all of the config)")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--no-plot", action="store_true", help="skip saving diagnostic plots and metadata")
args = parser.parse_args()

# Output directory (explicit Windows path requested, with fallback to repo-relative path)
PREFERRED_OUT_DIR = Path(
    r"C:\Users\andre\OneDrive\Desktop\Ecole\Numerical_Physics\Final Project\M1_Kalman_Phantom\data\field_plots"
)
OUT_DIR = PREFERRED_OUT_DIR if PREFERRED_OUT_DIR.parent.exists() else (ROOT / "data" / "field_plots")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load configuration in memory and disable the entire phantom without touching configs/config.yaml
cfg_pos = load_config("config")
cfg_pos["geometry"]["phantom"]["enabled"] = False

cfg_neg = copy.deepcopy(cfg_pos)
B0_nom = float(cfg_pos["geometry"]["magnet"]["B0"])
cfg_neg["geometry"]["magnet"]["B0"] = -B0_nom

geometry = make_geometry(cfg_pos["geometry"])
detectors = make_detector_planes(geometry, cfg_pos["geometry"]["detector_planes"])
planes = plane_list(detectors) if detectors is not None else []
z_last_plane = max(z for _, z in planes) if planes else None
z_end_system = float(geometry.z_end_system)

field_pos = build_field(cfg_pos, geometry)
field_neg = build_field(cfg_neg, geometry)

try:
    git_commit = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        stderr=subprocess.DEVNULL,
        text=True,
    ).strip()
except Exception:
    git_commit = None

print(f"z_last_plane = {z_last_plane} mm, z_end_system = {z_end_system} mm")
print(f"Nominal B0 = {B0_nom:+.4f} T vs Reversed B0 = {-B0_nom:+.4f} T | Phantom disabled | n = {args.n}")


def propagate_batch(propagator, x0, tx0, q_p0, z_target):
    """Propagate a batch of tracks deterministically (rng=None) up to z_target."""
    x_end = np.full(len(x0), np.nan)
    tx_end = np.full(len(x0), np.nan)
    qp_end = np.full(len(x0), np.nan)
    n_stopped = 0

    for i in range(len(x0)):
        res = propagator.propagate(
            State(0.0, float(x0[i]), float(tx0[i]), float(q_p0[i])),
            z_target,
            z_out=[z_target],
            rng=None,
        )
        s_final = res.at_z_out[0] if res.at_z_out else None
        if res.stopped or s_final is None:
            n_stopped += 1
            continue
        x_end[i] = s_final.x
        tx_end[i] = s_final.tx
        qp_end[i] = s_final.q_p

    return x_end, tx_end, qp_end, n_stopped


for name in (args.beams or list(cfg_pos["beams"])):
    b = cfg_pos["beams"][name]
    particle = get_constant(b["particle"])

    prop_pos = make_propagator(cfg_pos, geometry, field_pos, particle)
    prop_neg = make_propagator(cfg_neg, geometry, field_neg, particle)

    # Sample initial beam once and reuse with mirrored transverse coordinates for -B0
    df_beam = make_beam(b).generate(args.n, seed=args.seed)
    x0 = df_beam["x0"].to_numpy()
    tx0 = (df_beam["px0"] / df_beam["pz0"]).to_numpy()
    q_p0 = particle.charge / np.hypot(df_beam["px0"], df_beam["pz0"]).to_numpy()

    x_pos, tx_pos, qp_pos, stop_pos = propagate_batch(prop_pos, x0, tx0, q_p0, z_end_system)
    x_neg, tx_neg, qp_neg, stop_neg = propagate_batch(prop_neg, -x0, -tx0, q_p0, z_end_system)

    valid = ~np.isnan(x_pos) & ~np.isnan(x_neg)
    T = kinetic_energy(particle.charge / b["p0"], particle)

    print(
        f"\n=========== beam '{name}': {particle.name}, p0 = {b['p0']} MeV (T = {T:.1f} MeV) ===========\n"
        f"Surviving tracks at z_end_system ({z_end_system:.1f} mm): "
        f"+B0 -> {args.n - stop_pos}/{args.n}, -B0 -> {args.n - stop_neg}/{args.n}"
    )

    if not valid.any():
        print("No tracks reached z_end_system.")
        continue

    xp, xn = x_pos[valid], x_neg[valid]
    txp, txn = tx_pos[valid], tx_neg[valid]
    qpp, qpn = qp_pos[valid], qp_neg[valid]

    # Track-by-track parity residuals: x(+B0) + x(-B0) should vanish to machine precision
    asym_x = xp + xn
    asym_tx = txp + txn
    asym_qp = qpp - qpn

    max_asym_x = float(np.max(np.abs(asym_x)))
    rms_asym_x = float(np.sqrt(np.mean(asym_x**2)))
    max_asym_tx = float(np.max(np.abs(asym_tx)))
    rms_asym_tx = float(np.sqrt(np.mean(asym_tx**2)))
    max_asym_qp = float(np.max(np.abs(asym_qp)))

    print(
        f"  +B0 : <x_end> = {xp.mean():+9.4f} mm, std = {xp.std():8.4f} mm, "
        f"median = {np.median(xp):+9.4f} mm, [p5, p95] = [{np.percentile(xp, 5):+.2f}, {np.percentile(xp, 95):+.2f}]"
    )
    print(
        f"  -B0 : <x_end> = {xn.mean():+9.4f} mm, std = {xn.std():8.4f} mm, "
        f"median = {np.median(xn):+9.4f} mm, [p5, p95] = [{np.percentile(xn, 5):+.2f}, {np.percentile(xn, 95):+.2f}]"
    )
    print("  Track-by-track parity check (exact mirror symmetry):")
    print(f"    max |x(+B0) + x(-B0)|   = {max_asym_x:.3e} mm   (RMS = {rms_asym_x:.3e} mm)")
    print(f"    max |tx(+B0) + tx(-B0)| = {max_asym_tx:.3e}      (RMS = {rms_asym_tx:.3e})")
    print(f"    max |qp(+B0) - qp(-B0)| = {max_asym_qp:.3e} MeV^-1")

    if not args.no_plot:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = f"check_field_symmetry_{name}_{timestamp}"

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
        bins = np.linspace(min(xp.min(), (-xn).min()), max(xp.max(), (-xn).max()), 50)

        ax1.hist(xp, bins=bins, alpha=0.55, label=rf"$x_{{\mathrm{{end}}}}(+B_0 = {B0_nom:+.2f}\ \mathrm{{T}})$", density=True)
        ax1.hist(
            -xn,
            bins=bins,
            histtype="step",
            lw=2.0,
            color="C3",
            label=rf"$-x_{{\mathrm{{end}}}}(-B_0 = {-B0_nom:+.2f}\ \mathrm{{T}})$ (mirrored)",
            density=True,
        )
        ax1.axvline(0.0, color="gray", ls=":", lw=1)
        ax1.set_xlabel(r"$x_{\mathrm{end}}$ [mm]")
        ax1.set_ylabel("Probability density")
        ax1.set_title(f"Final distribution at z = {z_end_system:.0f} mm ({name})")
        ax1.legend()

        ax2.hist(asym_x, bins=40, color="C2", alpha=0.8)
        ax2.set_xlabel(r"$x_{\mathrm{end}}(+B_0) + x_{\mathrm{end}}(-B_0)$ [mm]")
        ax2.set_ylabel("Tracks")
        ax2.set_title("Track-by-track parity residual")

        fig.tight_layout()
        png_path = OUT_DIR / f"{stem}.png"
        fig.savefig(png_path, dpi=130)
        plt.close(fig)

        metadata = {
            "script": Path(__file__).name,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": git_commit,
            "config_file": "configs/config.yaml",
            "overrides_in_memory": {
                "geometry.phantom.enabled": False,
                "B0_positive_T": B0_nom,
                "B0_negative_T": -B0_nom,
            },
            "beam": {
                "name": name,
                "config": b,
                "particle": particle.name,
                "kinetic_energy_MeV": float(T),
                "n_requested": args.n,
                "seed": args.seed,
            },
            "geometry": {
                "z_last_plane_mm": float(z_last_plane) if z_last_plane is not None else None,
                "z_end_system_mm": z_end_system,
                "magnet": cfg_pos["geometry"]["magnet"],
            },
            "results": {
                "n_valid_both": int(valid.sum()),
                "n_stopped_pos": int(stop_pos),
                "n_stopped_neg": int(stop_neg),
                "positive_B0": {
                    "mean_x_end_mm": float(xp.mean()),
                    "std_x_end_mm": float(xp.std()),
                    "median_x_end_mm": float(np.median(xp)),
                    "p5_x_end_mm": float(np.percentile(xp, 5)),
                    "p95_x_end_mm": float(np.percentile(xp, 95)),
                },
                "negative_B0": {
                    "mean_x_end_mm": float(xn.mean()),
                    "std_x_end_mm": float(xn.std()),
                    "median_x_end_mm": float(np.median(xn)),
                    "p5_x_end_mm": float(np.percentile(xn, 5)),
                    "p95_x_end_mm": float(np.percentile(xn, 95)),
                },
                "parity_residuals": {
                    "max_abs_x_sum_mm": max_asym_x,
                    "rms_x_sum_mm": rms_asym_x,
                    "max_abs_tx_sum": max_asym_tx,
                    "rms_tx_sum": rms_asym_tx,
                    "max_abs_qp_diff_MeV_inv": max_asym_qp,
                },
            },
            "note": (
                "Initial beam sampled once with seed; propagated with (x0, tx0) for +B0 "
                "and mirrored (-x0, -tx0) for -B0. Phantom disabled in memory."
            ),
        }
        json_path = OUT_DIR / f"{stem}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, default=str)

        print(f"  Saved plot:     {png_path}")
        print(f"  Saved metadata: {json_path}")

