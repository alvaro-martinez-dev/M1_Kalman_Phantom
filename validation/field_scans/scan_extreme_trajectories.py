r"""Probe extreme proton trajectories at high magnetic field (B0 = 5 T) without phantom.

Propagates a batch of tracks up to z_end_system (downstream of the last detector plane)
with B0 = 5.0 T and the phantom disabled in memory. Identifies the most-deflected and
least-deflected tracks, determines the exact z coordinate where |x(z)| exceeds
x_half_gap (if crossed), and saves both plots and JSON metadata.

Usage:
    .venv\Scripts\python.exe validation\field_scans\scan_extreme_trajectories.py --n 1000
    .venv\Scripts\python.exe validation\field_scans\scan_extreme_trajectories.py --n 2000 --beams proton proton_low
    both works on windows
"""
import argparse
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
parser.add_argument("--b0", type=float, default=5.0, help="magnetic field amplitude B0 in Tesla (default: 5.0)")
parser.add_argument("--dz", type=float, default=0.5, help="z sampling step [mm] for trajectory recording")
args = parser.parse_args()

# Output directory requested, with fallback to repo-relative path
PREFERRED_OUT_DIR = Path(
    r"C:\Users\andre\OneDrive\Desktop\Ecole\Numerical_Physics\Final Project\M1_Kalman_Phantom\data\field_plots\trajectory_check"
)
OUT_DIR = PREFERRED_OUT_DIR if PREFERRED_OUT_DIR.parents[1].exists() else (ROOT / "data" / "field_plots" / "trajectory_check")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load configuration in memory, disable phantom, and override B0 = 5.0 T
cfg = load_config("config")
cfg["geometry"]["phantom"]["enabled"] = False
cfg["geometry"]["magnet"]["B0"] = float(args.b0)

m = cfg["geometry"]["magnet"]
Z_START = float(m["z_start"])
Z_LENGTH = float(m["z_length"])
Z_END = Z_START + Z_LENGTH
X_HALF_GAP = float(m["x_half_gap"])

geometry = make_geometry(cfg["geometry"])
detectors = make_detector_planes(geometry, cfg["geometry"]["detector_planes"])
planes = plane_list(detectors) if detectors is not None else []
z_end_system = float(geometry.z_end_system)

field = build_field(cfg, geometry)

# Fine z-grid from z = 0 to z_end_system to resolve exact gap-crossing coordinates
n_z = int(round(z_end_system / args.dz)) + 1
z_grid = np.linspace(0.0, z_end_system, n_z)

try:
    git_commit = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        stderr=subprocess.DEVNULL,
        text=True,
    ).strip()
except Exception:
    git_commit = None

print(f"Magnet z in [{Z_START:.1f}, {Z_END:.1f}] mm, x_half_gap = {X_HALF_GAP:.1f} mm, z_end_system = {z_end_system:.1f} mm")
print(f"Overrides in memory: phantom.enabled = False, magnet.B0 = {args.b0:+.2f} T | n = {args.n}, dz = {args.dz} mm")


def find_gap_crossing_z(z_arr, x_arr, threshold):
    """Return the first z where |x(z)| exceeds threshold (linearly interpolated), or None."""
    abs_x = np.abs(x_arr)
    valid = ~np.isnan(abs_x)
    z_v = z_arr[valid]
    ax_v = abs_x[valid]
    if len(ax_v) == 0:
        return None
    if ax_v[0] > threshold:
        return float(z_v[0])
    idx = np.where(ax_v > threshold)[0]
    if len(idx) == 0:
        return None
    k = int(idx[0])
    # Linear interpolation between k-1 (<= threshold) and k (> threshold)
    x0, x1 = ax_v[k - 1], ax_v[k]
    z0, z1 = z_v[k - 1], z_v[k]
    if x1 == x0:
        return float(z1)
    frac = (threshold - x0) / (x1 - x0)
    return float(z0 + frac * (z1 - z0))


for name in (args.beams or list(cfg["beams"])):
    b = cfg["beams"][name]
    particle = get_constant(b["particle"])
    propagator = make_propagator(cfg, geometry, field, particle)

    df_beam = make_beam(b).generate(args.n, seed=args.seed)
    x0 = df_beam["x0"].to_numpy()
    tx0 = (df_beam["px0"] / df_beam["pz0"]).to_numpy()
    p0_arr = np.hypot(df_beam["px0"], df_beam["pz0"]).to_numpy()
    q_p0 = particle.charge / p0_arr

    trajectories = np.full((args.n, len(z_grid)), np.nan)
    n_stopped = 0

    for i in range(args.n):
        res = propagator.propagate(
            State(0.0, float(x0[i]), float(tx0[i]), float(q_p0[i])),
            z_end_system,
            z_out=list(z_grid),
            rng=None,
        )
        row = [s.x if s is not None else np.nan for s in res.at_z_out]
        trajectories[i, :] = row
        if res.stopped or np.isnan(row[-1]):
            n_stopped += 1

    # Tracks that completed propagation up to z_end_system
    completed_mask = ~np.isnan(trajectories[:, -1])
    completed_indices = np.where(completed_mask)[0]
    T = kinetic_energy(particle.charge / b["p0"], particle)

    print(
        f"\n=========== beam '{name}': {particle.name}, p0 = {b['p0']} MeV (T = {T:.1f} MeV) ===========\n"
        f"Tracks reaching z_end_system ({z_end_system:.1f} mm): {len(completed_indices)}/{args.n} "
        f"(stopped/aborted: {n_stopped})"
    )

    if len(completed_indices) == 0:
        print("No completed tracks available for extreme-trajectory analysis.")
        continue

    x_end_all = trajectories[completed_indices, -1]
    max_abs_all = np.nanmax(np.abs(trajectories[completed_indices, :]), axis=1)

    # Identify extreme trajectories by total transverse deflection |x(z_end)|
    rel_max_idx = int(np.argmax(np.abs(x_end_all)))
    rel_min_idx = int(np.argmin(np.abs(x_end_all)))
    idx_most = int(completed_indices[rel_max_idx])
    idx_least = int(completed_indices[rel_min_idx])

    traj_most = trajectories[idx_most]
    traj_least = trajectories[idx_least]

    z_cross_most = find_gap_crossing_z(z_grid, traj_most, X_HALF_GAP)
    z_cross_least = find_gap_crossing_z(z_grid, traj_least, X_HALF_GAP)

    # Fraction of completed tracks that exceed x_half_gap inside the magnet and overall
    in_magnet = (z_grid >= Z_START) & (z_grid <= Z_END)
    frac_exceed_magnet = float(np.mean(np.nanmax(np.abs(trajectories[completed_indices][:, in_magnet]), axis=1) > X_HALF_GAP))
    frac_exceed_system = float(np.mean(max_abs_all > X_HALF_GAP))

    print(
        f"Final x_end distribution: mean = {x_end_all.mean():+.2f} mm, std = {x_end_all.std():.2f} mm, "
        f"min = {x_end_all.min():+.2f} mm, max = {x_end_all.max():+.2f} mm"
    )
    print(
        f"Fraction exceeding |x| > x_half_gap ({X_HALF_GAP:.1f} mm): "
        f"inside magnet = {frac_exceed_magnet:.3f}, full system = {frac_exceed_system:.3f}"
    )

    for label_tr, idx_tr, tr, z_cr in [
        ("Most deflected", idx_most, traj_most, z_cross_most),
        ("Least deflected", idx_least, traj_least, z_cross_least),
    ]:
        cross_str = f"z = {z_cr:.2f} mm" if z_cr is not None else "never (stays within |x| <= x_half_gap)"
        print(
            f"  {label_tr:<15} (track #{idx_tr:4d}): "
            f"x0 = {x0[idx_tr]:+.2f} mm, tx0 = {tx0[idx_tr]:+.4f}, p0 = {p0_arr[idx_tr]:.1f} MeV -> "
            f"x_end = {tr[-1]:+.2f} mm | |x| > {X_HALF_GAP:.0f} mm at: {cross_str}"
        )

    # Plot: Left = extreme trajectories x(z), Right = final distribution x(z_end_system)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"check_trajectories_{name}_{timestamp}"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Magnet region and aperture boundaries
    ax1.axvspan(Z_START, Z_END, color="steelblue", alpha=0.10, label=f"Magnet [{Z_START:.0f}, {Z_END:.0f}] mm")
    ax1.axhline(+X_HALF_GAP, color="black", ls="--", lw=1.2, label=rf"$\pm x_{{\mathrm{{half\_gap}}}} = \pm {X_HALF_GAP:.0f}$ mm")
    ax1.axhline(-X_HALF_GAP, color="black", ls="--", lw=1.2)
    ax1.axhline(0.0, color="gray", ls=":", lw=0.9)

    ax1.plot(
        z_grid,
        traj_most,
        color="C3",
        lw=2.0,
        label=f"Most deflected (#{idx_most}, $x_{{end}}={traj_most[-1]:+.1f}$ mm)",
    )
    ax1.plot(
        z_grid,
        traj_least,
        color="C0",
        lw=2.0,
        label=f"Least deflected (#{idx_least}, $x_{{end}}={traj_least[-1]:+.1f}$ mm)",
    )

    if z_cross_most is not None:
        x_cr_m = float(np.interp(z_cross_most, z_grid, traj_most))
        ax1.plot(z_cross_most, x_cr_m, marker="o", color="C3", ms=7, zorder=5)
        ax1.annotate(
            f"z = {z_cross_most:.1f} mm",
            xy=(z_cross_most, x_cr_m),
            xytext=(10, -14 if x_cr_m < 0 else 10),
            textcoords="offset points",
            color="C3",
            fontsize=9,
            fontweight="bold",
        )

    if z_cross_least is not None:
        x_cr_l = float(np.interp(z_cross_least, z_grid, traj_least))
        ax1.plot(z_cross_least, x_cr_l, marker="s", color="C0", ms=7, zorder=5)
        ax1.annotate(
            f"z = {z_cross_least:.1f} mm",
            xy=(z_cross_least, x_cr_l),
            xytext=(10, 10 if x_cr_l < 0 else -14),
            textcoords="offset points",
            color="C0",
            fontsize=9,
            fontweight="bold",
        )

    ax1.set_xlabel("z [mm]")
    ax1.set_ylabel("x(z) [mm]")
    ax1.set_title(f"Extreme trajectories at B0 = {args.b0:+.1f} T ({name})")
    ax1.legend(loc="best", fontsize=8.5)

    # Right panel: histogram of x_end
    ax2.hist(x_end_all, bins=50, color="C1", alpha=0.75, edgecolor="white", density=True)
    ax2.axvline(+X_HALF_GAP, color="black", ls="--", lw=1.2, label=rf"$\pm x_{{\mathrm{{half\_gap}}}}$")
    ax2.axvline(-X_HALF_GAP, color="black", ls="--", lw=1.2)
    ax2.axvline(traj_most[-1], color="C3", ls="-.", lw=1.5, label=f"Most deflected ({traj_most[-1]:+.1f} mm)")
    ax2.axvline(traj_least[-1], color="C0", ls="-.", lw=1.5, label=f"Least deflected ({traj_least[-1]:+.1f} mm)")
    ax2.set_xlabel(rf"$x(z={z_end_system:.0f}\ \mathrm{{mm}})$ [mm]")
    ax2.set_ylabel("Probability density")
    ax2.set_title(f"Final transverse distribution ({name}, n={len(completed_indices)})")
    ax2.legend(loc="best", fontsize=8.5)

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
            "geometry.magnet.B0": float(args.b0),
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
            "z_start_mm": Z_START,
            "z_end_mm": Z_END,
            "x_half_gap_mm": X_HALF_GAP,
            "z_end_system_mm": z_end_system,
            "dz_sampling_mm": float(args.dz),
        },
        "results": {
            "n_completed": int(len(completed_indices)),
            "n_stopped": int(n_stopped),
            "fraction_exceed_half_gap_in_magnet": frac_exceed_magnet,
            "fraction_exceed_half_gap_full_system": frac_exceed_system,
            "x_end_distribution_mm": {
                "mean": float(x_end_all.mean()),
                "std": float(x_end_all.std()),
                "median": float(np.median(x_end_all)),
                "min": float(x_end_all.min()),
                "max": float(x_end_all.max()),
                "p5": float(np.percentile(x_end_all, 5)),
                "p95": float(np.percentile(x_end_all, 95)),
            },
            "most_deflected_track": {
                "track_index": idx_most,
                "x0_mm": float(x0[idx_most]),
                "tx0": float(tx0[idx_most]),
                "p0_MeV": float(p0_arr[idx_most]),
                "x_end_mm": float(traj_most[-1]),
                "max_abs_x_mm": float(np.nanmax(np.abs(traj_most))),
                "z_cross_x_half_gap_mm": z_cross_most,
            },
            "least_deflected_track": {
                "track_index": idx_least,
                "x0_mm": float(x0[idx_least]),
                "tx0": float(tx0[idx_least]),
                "p0_MeV": float(p0_arr[idx_least]),
                "x_end_mm": float(traj_least[-1]),
                "max_abs_x_mm": float(np.nanmax(np.abs(traj_least))),
                "z_cross_x_half_gap_mm": z_cross_least,
            },
        },
    }
    json_path = OUT_DIR / f"{stem}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)

    print(f"  Saved plot:     {png_path}")
    print(f"  Saved metadata: {json_path}")