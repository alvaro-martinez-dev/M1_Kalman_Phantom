# Track Fitting with a Kalman Filter

Numerical physics project (PHY_51171_EP).
Authors: Alvaro Martinez, Yared Flores, Andrea Cursano

![Study concept](pdf_info/proposal/concept.png)


## Description

We simulate protons traversing a multi-layer phantom and a tracking detector and reconstruct
their trajectories with a Kalman filter, accounting for measurement noise, energy loss and
multiple scattering.

The study is restricted to protons: the other species (antiprotons, muons, J/ψ and its decays)
are commented out in `src/constants.py` and `configs/config.yaml`.

## Installation

```bash
git clone https://github.com/alvaro-martinez-dev/M1_Kalman_Phantom.git
cd M1_Kalman_Phantom
```

**conda / mamba** (with Miniforge, replace `conda` by `mamba`, faster):

```bash
conda env create -f environment.yml                        # first time
conda env update -n env_py312_kalman -f environment.yml    # after environment.yml changes
conda activate env_py312_kalman
```

**pip** (requires Python 3.12):

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # Linux / macOS
pip install -r requirements.txt   # add --upgrade after requirements.txt changes
```

On Windows, always activate the environment first: calling the `python.exe` of the conda
environment directly makes matplotlib fail to load its DLLs, and Python exits silently.


## Usage

Run every command from the root of the repository (`python -m` needs it to find `src/`,
`scripts/` and `plotting/`).

### `configs/config.yaml`: the key piece of the pipeline

**Every run is defined by `configs/config.yaml`.** The scripts take no physics from the command
line or the code: the beam, the geometry, the field, the propagator, the detector resolution and
the fit all come from this file. To change the study, edit the yaml, not the code.

| Block | Read by | What it sets |
|---|---|---|
| `run` | all the steps | `beam`, `n_events`, `seed`, `plot` |
| `beams` | (1) | kinematics of each particle (x0, θ0, p0 and their sigmas) |
| `geometry` | (2), (3) | phantom layers and materials, magnet and field model, detector planes |
| `propagator` | (3) | `input`, RK `step` / `adaptive` / `tolerances`, `scattering`, `n_max`, `seed`, `n_workers`, `bragg` |
| `hits` | (4) | `input`, `sigma_x`, `seed` |
| `kalman` | (5) | `input`, `smoother`, `central_differences`, finite-difference steps, `range_constraints`, `n_workers` |

The yaml also ties the pipeline together:

- **It chains the steps**: the `input` key of each block names the dataset of the previous step
  (`--input` overrides it for one run).
- **It names the outputs**: the parameters that change the result are hashed into the name of
  each dataset (see [Dataset names](#dataset-names)), so the same yaml gives the same folder on
  any computer and any change gives a new one, never overwriting an old result.
- **It is stored with the outputs**: each `metadata.yml` keeps the blocks that were used. The fit
  rebuilds the geometry, the field and the propagator from the metadata of its propagation, not
  from the current yaml, so editing the yaml never breaks an existing dataset.
- **The validations read it too** (see [Validation](#validation)): they check the geometry, field
  and integrator settings that the pipeline actually uses.

`configs/config_example.yaml` is a reference copy, not read by any script. Every script accepts
`--config <name or path>` to run with another yaml (e.g. a copy with another magnet) without
touching the main one.

### Pipeline

The pipeline has five steps. Each one reads the dataset of the previous one (the `input` key of
its block in the yaml, or `--input`) and writes a folder in `data/` with its tables (`.parquet`),
a `metadata.yml` (date, git commit and the yaml blocks used) and, if `run.plot` is `true`, a pdf
report:

| Step | Command | Output in `data/` |
|---|---|---|
| (1) Initial beam | `python -m scripts.generate_init_beam` | `init_beam/` |
| (2) Layout and field (optional check) | `python -m scripts.generate_layout`<br>`python -m scripts.check_field` | `geometry/`<br>`field/` |
| (3) Propagation (MC truth) | `python -m scripts.generate_propagation` | `propagation/` |
| (4) Hits (MC measurement) | `python -m scripts.generate_hits` | `hits/` |
| (5) Kalman fit | `python -m scripts.generate_fit` | `fit/` |

Every script accepts `--config <name or path>` and `--overwrite`; most also `--name <folder>` and
`--plot`/`--no-plot` (default: `run.plot`). `--help` lists all the options of each one.

### (1) Initial beam

```bash
python -m scripts.generate_init_beam --beam proton
```

Samples `run.n_events` protons of the block `beams.<beam>` (default: `run.beam`) with the seed
`run.seed`: Gaussian x0, θ0 and p0 at z = 0. Output in
`init_beam/<beam>_n<n_events>_seed<seed>_Beam<hash>/`: `tracks.parquet` (one row per track, see
`src/montecarlo/tracks.py`), `metadata.yml` and `report.pdf`.

### (2) Layout and magnetic field (optional)

Visual checks only: nothing reads their output, the propagation builds the geometry and the field
from the yaml by itself.

- `generate_layout` builds the phantom, the magnet and the detector planes of the `geometry`
  block and saves `layout.csv` (one row per z: boundary and/or plane, region and material on each
  side) and a schematic `report.pdf` in
  `geometry/layout_Lay<hash>_<n>Det_<m>Layers_<p>PhDet_<k>MagDet/` (`n` planes, `m` phantom
  layers, `p` planes at the internal interfaces of the phantom, `k` planes inside the magnet).
  `--no-detectors` keeps only the physical boundaries.
- `check_field` builds the field exactly as the propagator uses it (`src.field.build_field`) and
  plots By(z) at x = 0 and x = `--x-offset`, and By(x) across the gap at the magnet centre, in
  `field/field_Magn<hash>_<model>[_interp]/field.pdf`. Its `metadata.yml` holds By at the centre,
  the uniformity in `--window`, ∫By dz, the effective length and the interpolation error. It fails
  if the magnet is disabled.

The phantom, the magnet and the detector planes can each be removed with `enabled: false`.
Without phantom or magnet the free regions around it merge and get the planes of both
(`src/geometry/detectors.py`).

### (3) Propagation through the system (Monte Carlo truth)

```bash
python -m scripts.generate_propagation      # --input <dataset>, --n-max <n>, --workers <n>
```

Takes `propagator.n_max` tracks chosen at random from `propagator.input` (all of them if `null`),
propagates each one through the system and stores its **true** state (x, tx, q/p, T) at every
detector plane. The detector resolution is applied in step (4), so this slow step is done once.

From z0 to the end of the system:

- **Vacuum**: straight line where there is no field, Runge-Kutta-Nyström where there may be (also
  the fringe field around the magnet). |p| is constant.
- **Phantom**: energy loss (Bethe-Bloch) and field coupled, RK4 on (x, tx, q/p). Each layer is cut
  into slices of at most `scattering.max_slice` mm, with a random multiple-scattering kick
  (dx, dtx) at the end of each one (Highland, with the local momentum). A proton whose range ends
  in the phantom stops there. No straggling and no nuclear interactions.
- **Magnet**: field of `geometry.magnet` (Biot-Savart, tabulated once if `interpolation.enabled`,
  or hard edge), zero outside the gap (|x| > `x_half_gap`).

Output in `propagation/<beam>_Beam<h>_Lay<h>_Magn<h>_Prop<h>_seed<seed>[_n<n_max>]/`:

- `tracks.parquet`: one row per track (`stopped`, final state, number of planes reached)
- `states.parquet`: one row per (track, plane reached). A track that stops has no rows after it
- `metadata.yml`: with the `geometry` and `propagator` blocks used, from which the fit and the
  reports rebuild the system
- `tracks_on_layout.pdf`: a few tracks drawn on the schematic (⊙ / ⊗: sign and size of B_y), and
  the distributions of the states at the phantom exit, the magnet exit and the last plane
- `bragg.pdf`: Bragg curve and dose, if there is a phantom (see below)

`propagator.seed` gives one random stream for the choice of the tracks and one per track (from its
row in the input) for its kicks. So any track can be propagated again on its own (the reports do
it) and the result does not depend on the number of processes.

**Speed**: ~70 ms per track that crosses the whole system with `step: 1.0`, in one process. The
tracks are shared among `propagator.n_workers` processes (`null` = half the logical CPUs, about the
physical cores; `1` = serial). With 1000 tracks on 8 cores / 16 logical CPUs:

| processes | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| time | 71 s | 30 s | 30 s | 50 s |

Each process takes a few seconds to start, so with a few hundred tracks or fewer `--workers 1` is
faster. On Windows, a script that starts processes must keep its code under
`if __name__ == "__main__":`.

#### Bragg curve and dose

`bragg.pdf` propagates the first `propagator.bragg.n_tracks` tracks again through the phantom (same
random streams: the same tracks) on a grid of `bragg.dz` mm, and deposits in each bin the energy
lost in it (a proton that stops deposits all it has left). Pages: depth-dose curve of the MC
against the analytic CSDA curve of one proton of the mean beam energy (`src/phantom/dose.py`);
energy deposited in the (z, x) plane and lateral profiles; depth where the protons stop against the
CSDA range. The `bragg` block is not part of the `Prop<h>` hash (it does not change the
propagation).

### (4) Hits on the detector planes

```bash
python -m scripts.generate_hits             # --input <dataset>, --sigma-x <mm>, --seed <n>
```

Smears the true x of each track at each plane it reached: x_meas = x_true + N(0, `hits.sigma_x`).
The system is 2D, so each plane measures only x (H = [1, 0, 0] on (x, tx, q/p)). It takes seconds
and needs neither the geometry nor the field, so several resolutions or seeds can be tried on the
same propagation.

Output in `hits/<propagation name>_hits_sigma<sigma_x>mm_seed<seed>/`: `hits.parquet` (only what
the detector measures; the truth is joined from `states.parquet` by (`track_id`, `plane_index`)),
`tracks.parquet`, `metadata.yml` and `report.pdf` (residuals and pulls against the truth, globally
and per plane).

### (5) Kalman fit

```bash
python -m scripts.generate_fit              # --input <dataset>, --n-max <n>, --no-smoother, --no-range-constraints, --workers <n>
```

Fits each track of `kalman.input` with an extended Kalman filter on (x, tx, q/p) and, if
`kalman.smoother`, the Rauch-Tung-Striebel smoother on top of it (`src/kalman/`). The fit only sees
`x_meas` and `sigma_x`.

**The model of the fit is the one of the Monte Carlo**: the geometry, the field and the propagator
are rebuilt from the metadata of the propagation, and the prior from the `beam` block of its
initial beam, not from the current yaml. The *code* must still be the same: if the field or the
propagator code changed after the propagation, regenerate the propagation and the hits.

- **Prior**: the beam at z = 0, x0 = `beam.x0`, tx0 = tan(`beam.theta0`), q/p0 = 1/`beam.p0`, with
  C0 = diag(σ_x0², ((1 + tx0²) σ_θ0)², (σ_p0 / p0²)²). Never the true initial state of the track.
- **Prediction** (`transport.py`): the mean track is transported with the MC propagator without
  kicks, cut exactly as the MC cuts it. The Jacobian F comes from finite differences on each piece
  (forward, or central with `kalman.central_differences`), chained. The process noise Q is the
  scattering covariance of each slice (`src/propagator/scattering.py`, the one the MC samples)
  transported to the plane. Always fixed RK steps, so that the nominal and the perturbed
  propagations take the same steps.
- **Range constraints** (`kalman.range_constraints`, `constraints.py`): in the phantom the hits
  barely measure the energy, and a track that stops there never reaches the magnet. Its last hit
  (it got there) and the missing next one (it did not) bound s = 1/p. The bounds are found with the
  propagator itself and applied to the prior by truncating its Gaussian. Tracks with energy to
  spare are not affected.
- **Update** (`filter.py`): r = m − H x_pred, S = H C_pred Hᵀ + σ_x², K = C_pred Hᵀ / S, covariance
  in Joseph form, χ²_k = r² / S.
- **Smoother** (`smoother.py`): brings the q/p measured by the bending in the magnet, after the
  phantom, back to the phantom planes.

Since the prior is the true distribution of the beam, χ² = Σ χ²_k has **ndf = n_hits** (not
n_hits − 3).

Output in `fit/<hits name>_Kal<hash>[_n<n_max>]/`:

- `tracks.parquet`: status, χ², ndf and range bounds of each track
- `fit.parquet`: per hit, the predicted, filtered and smoothed states with their errors and
  correlations, and the residuals
- `metadata.yml`: what the fit was made from, the prior, the options and a summary
- `report.pdf`: the fit against the MC truth. Pulls, fit and true distributions, χ² and its
  probability, innovations and their whiteness (the only test without MC truth), NEES, resolution
  and pulls per plane, tracks that stop (coverage of the range bounds, range verification), proton
  radiography (WEPL) and a few example tracks. Each page is described in the header of
  `plotting/plot_fit.py`

**Speed**: ~0.12 s per track in one process (each piece is propagated 4 times for the Jacobian,
7 with central differences), in parallel with `kalman.n_workers` as in step (3).

### Redoing a report

Every pdf can be redone from its dataset, without generating the data again (`--help` for the
options, `--out <pdf>` for another file):

```bash
python -m plotting.plot_init_beam init_beam/<name>
python -m plotting.plot_layout    geometry/<name>
python -m plotting.plot_tracks    propagation/<name>    # --n-tracks, --seed, --dz
python -m plotting.plot_bragg     propagation/<name>    # --n-tracks, --dz, --dx, --workers
python -m plotting.plot_hits      hits/<name>
python -m plotting.plot_fit       fit/<name>
```

### Dataset names

Each folder of `data/` is named after the parameters it was generated from, through short
deterministic hashes (`src/utils/hashing.py`: the first 6 hex characters of the sha256 of the
parameters as sorted json; `100` and `100.0` give the same hash). The same parameters give the same
name on any computer, and anything that changes the result gives another name.

| Hash | Parameters |
|---|---|
| `Beam<h>` | beam kinematics (x0, theta0, p0 and their sigmas, not the particle), `n_events`, `seed` |
| `Lay<h>` | geometry and detector planes |
| `Magn<h>` | what changes the field in the `magnet` block, + the extent of the system if interpolated (`Magnoff` without magnet) |
| `Prop<h>` | `step`, `adaptive`, `tolerances` (if adaptive), `scattering.max_slice` |
| `Kal<h>` | `smoother`, `central_differences`, finite-difference steps, `range_constraints` (only when true) |

Each dataset inherits the name of the one it was made from:

```
init_beam/   proton_n100000_seed42_Beamca5fcd
geometry/    layout_Lay255033_10Det_2Layers_1PhDet_1MagDet
field/       field_Magn5a08f2_biot_savart_interp
propagation/ proton_Beamca5fcd_Lay255033_Magn5a08f2_Propb14662_seed45_n1000
hits/        proton_Beamca5fcd_Lay255033_Magn5a08f2_Propb14662_seed45_n1000_hits_sigma0.1mm_seed46
fit/         proton_Beamca5fcd_Lay255033_Magn5a08f2_Propb14662_seed45_n1000_hits_sigma0.1mm_seed46_Kalceea7b
```

What does not change the result (`n_workers`, `plot`, `bragg`) is in no hash. Nor is the code: it
is the `git_commit` of each `metadata.yml`.

### Validation

Numerical checks of the pipeline, run by hand (they are not part of pytest). They read
`configs/config.yaml` and check the settings the pipeline uses (geometry, field map, RK step,
finite-difference steps), with a proton that crosses the whole system and a low-energy one that
stops in the phantom (`beams.proton` and `beams.proton_low`). The phantom and the magnet must be
enabled.

```bash
python validation\rk_convergence\rk_convergence.py          # ~1 min
python validation\finite_differences\fd_jacobian.py         # ~30 s
python validation\field_scans\scan_field_symmetry.py
python validation\field_scans\scan_extreme_trajectories.py
python validation\field_scans\check_biot_savart.py
```

- `rk_convergence`: error of the integrators against a fine reference, in the magnet (RKN4) and
  in the phantom (RK4), for both protons. (a) The order of each method on a smooth piece, against
  Dormand-Prince 5 with a fixed step. (b) The error of the whole track against the mean step, with
  the step of the yaml marked and compared with the detector resolution `hits.sigma_x`. (c) The
  adaptive RK5(4) / RKN4: error against tolerance.
- `fd_jacobian`: the finite-difference Jacobian of the Kalman transport against the step δ, forward
  and central (truncation slope +1 / +2, rounding slope −1), with the steps of the `kalman` block
  marked, and the relative error of each element of F.
- `field_scans/`: the field model (Biot-Savart profile, x → −x symmetry, extreme trajectories in
  the gap). The other scripts of the folder are exploratory studies that only print or show.

Each run writes a new folder (never overwritten) with its figures and a `metadata.yml` (date, git
commit, script, parameters and numerical results), as the datasets (`src/utils/validation_io.py`):

```
data/validation_plots/
├── rk_convergence/       run_<YYYYmmdd_HHMMSS>/   magnet.png, phantom.png, phantom_low.png
├── finite_differences/   run_<YYYYmmdd_HHMMSS>/   magnet.png, phantom.png, phantom_low.png
└── field/
    ├── biot_savart_profile/   run_<date>/          plot.png
    ├── field_symmetry/        <beam>_<date>/       plot.png
    └── trajectory_check/      <beam>_<date>/       plot.png
```

### Tests

```bash
python -m pytest                            # all the tests of tests/
python -m pytest -q tests/test_geometry.py
```


## Repository structure

```
M1_Kalman_Phantom/
├── configs/                 config.yaml: every parameter of the pipeline (see Usage);
│                            config_example.yaml: reference copy, not read
├── src/                     main code (importable as src.*)
│   ├── constants.py         particles, materials, physical constants
│   ├── geometry/            layout along z: phantom layers, magnet, detector planes
│   ├── field/               magnetic field models (hard edge, Biot-Savart, interpolated, no field)
│   ├── phantom/             Bethe-Bloch, CSDA range, Highland, dose, WEPL, MC depth-dose
│   ├── propagator/          track propagation: region by region, equations of motion, RK/RKN,
│   │                        multiple scattering, parallel propagation
│   ├── montecarlo/          initial beam, track table, MC propagation, hits
│   │                        (two_body_decay.py is not used: decays are out of the scope)
│   ├── kalman/              transport (F, Q), range constraints, filter, smoother, fit of many tracks
│   └── utils/               yaml loading, dataset and validation-run I/O, hashes, input validation,
│                            parallel processes
├── scripts/                 entry points of the pipeline (python -m scripts.<name>)
├── plotting/                pdf reports of each kind of dataset
├── validation/              numerical checks, run by hand (not part of pytest, see Validation)
│   ├── rk_convergence/      convergence of the RK / RKN integrators (fixed and adaptive)
│   ├── finite_differences/  finite-difference Jacobian of the Kalman transport
│   ├── field_scans/         studies of the field model (Biot-Savart, filaments, interpolation,
│   │                        symmetry, Maxwell residuals)
│   └── notebooks/           MC validation and exploration of the propagation / hits datasets
├── tests/                   pytest tests
├── data/                    generated datasets, one folder per run (see Dataset names)
│   └── validation_plots/    outputs of validation/, one folder per run (png + metadata.yml)
├── pdf_info/                project proposal, concept figure, guides and references
├── environment.yml          conda / mamba environment
└── requirements.txt         pip dependencies
```

## Results

(Add the main figures here once available: residuals, pulls,
χ² distribution...)

## References

- R. Frühwirth, *Application of Kalman filtering to track and vertex
  fitting*, Nucl. Instrum. Meth. A 262 (1987) 444.
- R. Frühwirth and A. Strandlie, *Pattern Recognition, Tracking and Vertex
  Reconstruction in Particle Detectors*, Springer (2021). Open access.
- A. Strandlie and R. Frühwirth, *Track and vertex reconstruction: From
  classical to adaptive methods*, Rev. Mod. Phys. 82 (2010) 1419.
- R. E. Kalman, *A New Approach to Linear Filtering and Prediction
  Problems*, J. Basic Eng. 82 (1960) 35.
- D. Simon and D. L. Simon, *Constrained Kalman Filtering via Density Function
  Truncation for Turbofan Engine Health Estimation*, NASA/TM-2006-214129, NASA Glenn
  Research Center (2006). https://ntrs.nasa.gov/citations/20060012173
- E. Lund et al., *Track parameter propagation through the application of
  a new adaptive Runge-Kutta-Nyström method in the ATLAS experiment*,
  JINST 4 (2009) P04001.
- M. Zeltkevic, *Runge-Kutta methods*, Course 10.001 Notes, MIT (1998).
  https://web.mit.edu/10.001/Web/Course_Notes/Differential_Equations_Notes/node5.html
- V. D. Elvira, *Impact of detector simulation in particle physics collider experiments highlights*,
  EPJ Web Conf. 214 (2019) 02019. doi:10.1051/epjconf/201921402019
- S. Navas et al. (Particle Data Group), *Review of Particle Physics*,
  Phys. Rev. D 110 (2024) 030001. See the reviews *Passage of particles
  through matter* and *Kinematics*.
- Particle Data Group, *Atomic and Nuclear Properties of Materials*.
  https://pdg.lbl.gov/2026/AtomicNuclearProperties/
- NIST PSTAR database, *Stopping-power and range tables for protons*,
  https://physics.nist.gov/PhysRefData/Star/Text/PSTAR.html
- G. R. Lynch and O. I. Dahl, *Approximations to multiple Coulomb scattering*,
  Nucl. Instrum. Meth. B 58 (1991) 6.
- M. Raissi, P. Perdikaris and G. E. Karniadakis, *Physics-informed neural networks*,
  J. Comput. Phys. 378 (2019) 686.
