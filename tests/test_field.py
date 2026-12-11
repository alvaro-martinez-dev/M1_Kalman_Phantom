# tests/test_field.py
# tests/test_field.py
"""Tests for the magnetic field models (src/field).

Units: positions in mm, field in tesla.
"""
import copy

import numpy as np
import pytest
from scipy.integrate import quad

from src.field import (HardEdgeField, BiotSavartField, InterpolatedField,
                   NoField, MagneticField)
from src.field.biot_savart import _segment_field

# Reference geometry
Z_START, Z_LENGTH, X_HALF_GAP, Y_HEIGHT = 400.0, 300.0, 50.0, 100.0
Z_END = Z_START + Z_LENGTH
Z_CENTRE = Z_START + Z_LENGTH / 2.0


# ---------------------------------------------------------------- HardEdge
class TestHardEdgeField:

    def make(self, B0=1.0):
        return HardEdgeField(B0=B0, z_start=Z_START, z_length=Z_LENGTH,
                             x_half_gap=X_HALF_GAP)

    def test_symmetry_x(self):
        f = self.make()
        assert f.By(10.0, 450.0) == f.By(-10.0, 450.0)

    def test_inside_value(self):
        assert self.make(B0=1.5).By(0.0, Z_CENTRE) == 1.5

    def test_outside_is_zero(self):
        f = self.make()
        assert f.By(0.0, 100.0) == 0.0         # before the magnet
        assert f.By(0.0, 800.0) == 0.0         # after the magnet
        assert f.By(100.0, Z_CENTRE) == 0.0    # outside the gap in x

    def test_only_By_nonzero(self):
        b = self.make().B(0.0, 0.0, Z_CENTRE)
        assert b.shape == (3,)
        assert b[0] == 0.0 and b[2] == 0.0

    def test_vectorised_shape(self):
        x = np.linspace(-60, 60, 7)[:, None]
        z = np.linspace(300, 800, 11)[None, :]
        assert self.make().By(x, z).shape == (7, 11)

    def test_discontinuities_and_support(self):
        f = self.make()
        assert tuple(f.z_discontinuities()) == (Z_START, Z_END)
        assert tuple(f.z_support()) == (Z_START, Z_END)


# ----------------------------------------------------------------- NoField
class TestNoField:

    def test_zero_everywhere(self):
        f = NoField()
        assert np.all(f.B(1.0, 2.0, 3.0) == 0.0)
        assert f.By(np.array([0.0, 10.0]), 500.0).shape == (2,)

    def test_empty_support(self):
        lo, hi = NoField().z_support()
        assert lo > hi


# ------------------------------------------------------------- Biot-Savart
class TestSegmentField:
    """Analytic finite-segment formula against independent references."""

    def test_vs_numerical_integration(self):
        """Compare with quad on dB = (1/4pi) dl x r / r^3 (mu0 = I = 1)."""
        p1 = np.array([0.0, 0.0, -30.0])
        p2 = np.array([0.0, 0.0, 70.0])
        r = np.array([[20.0, 5.0, 10.0]])

        def integrand(t, comp):
            pos = p1 + t * (p2 - p1)
            dl = p2 - p1
            d = r[0] - pos
            return (np.cross(dl, d)[comp] / (4 * np.pi * np.linalg.norm(d) ** 3))

        expected = np.array([quad(integrand, 0, 1, args=(c,))[0] for c in range(3)])
        got = _segment_field(r, p1, p2)[0]
        np.testing.assert_allclose(got, expected, rtol=1e-8, atol=1e-14)

    def test_infinite_wire_limit(self):
        """Very long wire along z: |B| -> 1/(2 pi d)."""
        half = 1e6
        p1 = np.array([0.0, 0.0, -half])
        p2 = np.array([0.0, 0.0, half])
        d = 25.0
        b = _segment_field(np.array([[d, 0.0, 0.0]]), p1, p2)[0]
        assert abs(np.linalg.norm(b) - 1.0 / (2 * np.pi * d)) < 1e-9
        # direction: z x x = +y
        assert b[1] > 0 and abs(b[0]) < 1e-12 and abs(b[2]) < 1e-12


class TestBiotSavartField:

    def make(self, B0=1.0, n=20, y_height=Y_HEIGHT):
        return BiotSavartField(B0=B0, z_start=Z_START, z_length=Z_LENGTH,
                               x_half_gap=X_HALF_GAP, y_height=y_height,
                               n_filaments=n)

    def test_axis_integral_normalisation(self):
        """Integral of By along the axis equals B0 * z_length (finer step than the
        one used internally, so this is an independent check)."""
        f = self.make(B0=1.0)
        z = np.arange(Z_START - 2400.0, Z_END + 2400.0 + 0.1, 0.5)
        integral = np.trapezoid(f.By(0.0, z), z)
        assert integral == pytest.approx(1.0 * Z_LENGTH, rel=1e-4)

    def test_axis_integral_independent_of_geometry(self):
        """The bending power does not depend on y_height or n_filaments."""
        z = np.arange(Z_START - 2400.0, Z_END + 2400.0 + 0.1, 0.5)
        for y_height, n in [(100.0, 20), (400.0, 80)]:
            f = self.make(B0=0.8, n=n, y_height=y_height)
            assert np.trapezoid(f.By(0.0, z), z) == pytest.approx(0.8 * Z_LENGTH, rel=1e-4)

    def test_sign_follows_B0(self):
        z = np.arange(Z_START - 2400.0, Z_END + 2400.0 + 0.1, 1.0)
        f = self.make(B0=-1.0)
        assert np.trapezoid(f.By(0.0, z), z) == pytest.approx(-1.0 * Z_LENGTH, rel=1e-4)
        assert f.By(0.0, Z_CENTRE) < 0.0

    def test_invalid_range_raises(self):
        with pytest.raises(ValueError):
            # zero-width magnet and zero range give a null integral
            BiotSavartField(1.0, Z_START, 0.0, X_HALF_GAP, Y_HEIGHT, 4,
                            z_int_halfrange=0.0)

    def test_linear_in_B0(self):
        z = np.linspace(300, 800, 21)
        np.testing.assert_allclose(self.make(B0=2.0).By(10.0, z),
                                   2.0 * self.make(B0=1.0).By(10.0, z),
                                   rtol=1e-12, atol=1e-14)

    def test_symmetry_x(self):
        f = self.make()
        x = np.array([5.0, 20.0, 40.0])
        np.testing.assert_allclose(f.By(x, 500.0), f.By(-x, 500.0),
                                   rtol=1e-10, atol=1e-12)

    def test_symmetry_z_about_centre(self):
        f = self.make()
        dz = np.array([10.0, 80.0, 200.0, 350.0])
        np.testing.assert_allclose(f.By(0.0, Z_CENTRE + dz),
                                   f.By(0.0, Z_CENTRE - dz),
                                   rtol=1e-10, atol=1e-12)

    def test_Bx_Bz_vanish_at_y0(self):
        b = self.make().B(10.0, 0.0, 500.0)
        assert b.shape == (3,)
        assert abs(b[0]) < 1e-10 * abs(b[1])
        assert abs(b[2]) < 1e-10 * abs(b[1])

    def test_vectorised_shape(self):
        x = np.linspace(-20, 20, 5)[:, None]
        z = np.linspace(300, 800, 9)[None, :]
        assert self.make().By(x, z).shape == (5, 9)

    def test_default_support_is_unbounded(self):
        f = self.make()
        lo, hi = f.z_support()
        assert lo == -np.inf and hi == np.inf
        assert tuple(f.z_discontinuities()) == ()

    def test_is_a_magnetic_field(self):
        assert isinstance(self.make(), MagneticField)


# ------------------------------------------------------------ Interpolated
class TestInterpolatedField:

    def test_grid_covers_requested_range(self):
        src = HardEdgeField(1.0, Z_START, Z_LENGTH, X_HALF_GAP)
        f = InterpolatedField.from_field(src, x_max=52.0, z_min=0.0,
                                         z_max=1000.0, dx=1.0, dz=0.5)
        assert f._xs[0] <= -52.0 and f._xs[-1] >= 52.0
        assert f._zs[0] == 0.0 and f._zs[-1] >= 1000.0
        assert 0.0 in f._xs                      # grid symmetric, contains x = 0

    def test_support_and_discontinuities_are_grid_ends(self):
        src = HardEdgeField(1.0, Z_START, Z_LENGTH, X_HALF_GAP)
        f = InterpolatedField.from_field(src, 52.0, 0.0, 1000.0, 1.0, 0.5)
        ends = (float(f._zs[0]), float(f._zs[-1]))
        assert tuple(f.z_support()) == ends
        assert tuple(f.z_discontinuities()) == ends

    def test_zero_outside_grid(self):
        src = HardEdgeField(1.0, Z_START, Z_LENGTH, X_HALF_GAP)
        f = InterpolatedField.from_field(src, 52.0, 0.0, 1000.0, 1.0, 0.5)
        assert f.By(0.0, -10.0) == 0.0
        assert f.By(0.0, 1500.0) == 0.0
        assert f.By(200.0, 500.0) == 0.0

    def test_matches_biot_savart_in_smooth_region(self):
        """Away from the steep fringe, the spline reproduces the source."""
        src = BiotSavartField(1.0, Z_START, Z_LENGTH, X_HALF_GAP, Y_HEIGHT, 20)
        f = InterpolatedField.from_field(src, x_max=52.0, z_min=200.0,
                                         z_max=900.0, dx=1.0, dz=0.5)
        x = np.linspace(-25.0, 25.0, 11)[:, None]
        z = np.linspace(450.0, 650.0, 21)[None, :]
        exact = src.By(x, z)
        interp = f.By(x, z)
        assert np.max(np.abs(interp - exact)) < 1e-4

    def test_error_near_edge_is_reported(self):
        """Not an assertion on accuracy: prints the spline error at the steep
        edge z = z_start, to decide the grid spacing (run with pytest -s)."""
        src = BiotSavartField(1.0, Z_START, Z_LENGTH, X_HALF_GAP, Y_HEIGHT, 20)
        f = InterpolatedField.from_field(src, 52.0, 200.0, 900.0, 1.0, 0.5)
        z = np.linspace(Z_START - 10, Z_START + 10, 81)
        err = np.max(np.abs(f.By(0.0, z) - src.By(0.0, z)))
        print(f"\nmax interpolation error within 10 mm of z_start: {err:.3e} T")
        assert np.isfinite(err)
class TestInterpolatedScalarPath:
    """By has a fast path for scalar arguments (used by the propagator at every
    RK stage). It must agree exactly with the array path through B."""

    @staticmethod
    def make():
        src = BiotSavartField(1.0, Z_START, Z_LENGTH, X_HALF_GAP, Y_HEIGHT, 20)
        return InterpolatedField.from_field(src, x_max=52.0, z_min=0.0, z_max=1000.0, dx=1.0, dz=0.5)

    def test_scalar_returns_python_float(self):
        f = self.make()
        assert isinstance(f.By(0.0, 550.0), float)
        assert isinstance(f.By(0.0, -10.0), float)      # outside the grid

    def test_scalar_matches_array_path(self):
        f = self.make()
        rng = np.random.default_rng(0)
        xs = rng.uniform(-60.0, 60.0, 200)     # includes points beyond |x| = 52
        zs = rng.uniform(-50.0, 1050.0, 200)   # includes points beyond the z range
        array_path = f.B(xs, 0.0, zs)[..., 1]
        scalar_path = np.array([f.By(float(x), float(z)) for x, z in zip(xs, zs)])
        np.testing.assert_allclose(scalar_path, array_path, rtol=1e-12, atol=1e-14)

    def test_grid_edges_are_inclusive_in_both_paths(self):
        """x = +/-x_max and z = z_lo, z_hi belong to the grid in both paths;
        a hair beyond them the field is zero in both paths."""
        f = self.make()
        eps = 1e-6
        for x, z in [(f._x_max, 500.0), (-f._x_max, 500.0),
                     (0.0, f._z_lo), (0.0, f._z_hi)]:
            assert f.By(x, z) == pytest.approx(f.B(x, 0.0, z)[1], abs=1e-14)
        for x, z in [(f._x_max + eps, 500.0), (-f._x_max - eps, 500.0),
                     (0.0, f._z_lo - eps), (0.0, f._z_hi + eps)]:
            assert f.By(x, z) == 0.0
            assert f.B(x, 0.0, z)[1] == 0.0

    def test_zero_dim_numpy_inputs(self):
        """0-d numpy scalars go through the fast path and must still work."""
        f = self.make()
        assert f.By(np.float64(10.0), np.float64(500.0)) == pytest.approx(
            f.By(np.array([10.0]), np.array([500.0]))[0], abs=1e-14)

def test_edge_error_at_dz_0p5():
    """Interpolation error near the steep edges at the chosen dz = 0.5 mm."""
    src = BiotSavartField(1.0, Z_START, Z_LENGTH, X_HALF_GAP, Y_HEIGHT, 20)
    f = InterpolatedField.from_field(src, x_max=52.0, z_min=0.0,
                                     z_max=1000.0, dx=1.0, dz=0.5)
    z = np.linspace(Z_START - 10, Z_START + 10, 801)
    assert np.max(np.abs(f.By(0.0, z) - src.By(0.0, z))) < 2e-4

class TestBuildFieldFromConfig:
    """Integration: the field built from configs/config.yaml."""

    def test_build_field(self):
        from src.utils.config_loader import load_config, make_geometry
        from src.field import build_field

        cfg = load_config("config")
        geometry = make_geometry(cfg["geometry"])
        field = build_field(cfg, geometry)
        assert isinstance(field, MagneticField)

        m = cfg["geometry"]["magnet"]
        z_centre = m["z_start"] + m["z_length"] / 2.0
        assert np.isfinite(field.By(0.0, z_centre))


class TestZIntHalfrangeOfOldDatasets:
    """biot_savart.z_int_halfrange: required in a yaml config, defaulted only for the metadata of old
    datasets (made before it was a key, with Z_INT_HALFRANGE_DEFAULT), so they are rebuilt exactly."""

    @staticmethod
    def _cfg(z_int_halfrange=None):
        # Biot-Savart without interpolation and few filaments: build_field returns the cheap source
        from src.utils.config_loader import load_config, make_geometry
        cfg = copy.deepcopy(load_config("config"))
        m = cfg["geometry"]["magnet"]
        m.update(enabled=True, model="biot_savart")
        m["interpolation"]["enabled"] = False
        m["biot_savart"]["n_filaments"] = 4
        m["biot_savart"].pop("z_int_halfrange", None)
        if z_int_halfrange is not None:
            m["biot_savart"]["z_int_halfrange"] = z_int_halfrange
        return cfg, make_geometry(cfg["geometry"])

    def test_missing_key_in_config_raises(self):
        from src.field import build_field
        cfg, geometry = self._cfg()
        with pytest.raises(KeyError, match="z_int_halfrange"):
            build_field(cfg, geometry)

    def test_old_metadata_gets_the_old_default(self):
        from src.field import build_field, with_dataset_defaults
        from src.field.biot_savart import Z_INT_HALFRANGE_DEFAULT
        cfg, geometry = self._cfg()
        field = build_field(with_dataset_defaults(cfg), geometry)
        assert isinstance(field, BiotSavartField)
        assert field.z_int_halfrange == Z_INT_HALFRANGE_DEFAULT == 2400.0
        assert "z_int_halfrange" not in cfg["geometry"]["magnet"]["biot_savart"]   # input not modified

    def test_value_present_is_kept(self):
        from src.field import build_field, with_dataset_defaults
        cfg, geometry = self._cfg(z_int_halfrange=500.0)
        assert build_field(with_dataset_defaults(cfg), geometry).z_int_halfrange == 500.0
# ------------------------------------------- Biot-Savart: full 3D vector field
def _jacobian(f, p, h=0.05):
    """Central finite-difference Jacobian J[i, j] = dB_i / dx_j at p = (x, y, z) [mm]."""
    p = np.asarray(p, dtype=float)
    J = np.zeros((3, 3))
    for j in range(3):
        dp = np.zeros(3)
        dp[j] = h
        J[:, j] = (f.B(*(p + dp)) - f.B(*(p - dp))) / (2.0 * h)
    return J


def _div_curl_relative(f, p, h=0.05):
    """(|div B|, |curl B|) normalised by the sum of |dB_i/dx_j|."""
    J = _jacobian(f, p, h)
    scale = np.sum(np.abs(J))
    div = np.trace(J)
    curl = np.array([J[2, 1] - J[1, 2], J[0, 2] - J[2, 0], J[1, 0] - J[0, 1]])
    return abs(div) / scale, np.linalg.norm(curl) / scale


# Points away from every wire (nearest wire at least ~20 mm), inside and outside the gap
POINTS_OFF_WIRE = [
    (20.0, 7.3, 550.0),     # inside the magnet
    (-12.0, 31.7, 480.0),   # inside, off the median plane
    (30.0, 3.1, 380.0),     # just before the entrance
    (0.0, 130.0, 550.0),    # above the plates (|y| > y_height/2)
    (80.0, 20.0, 300.0),    # outside the gap
]


class TestBiotSavartMaxwell:
    """Magnetostatics off the conductors: div B = 0 and curl B = 0."""

    @staticmethod
    def make():
        return BiotSavartField(1.0, Z_START, Z_LENGTH, X_HALF_GAP, Y_HEIGHT, 20)

    def test_symmetries_in_y(self):
        f = self.make()
        b_plus = f.B(20.0, 17.0, 480.0)
        b_minus = f.B(20.0, -17.0, 480.0)
        assert b_minus[1] == pytest.approx(b_plus[1], rel=1e-10)    # By even in y
        assert b_minus[0] == pytest.approx(-b_plus[0], rel=1e-10)   # Bx odd in y
        assert b_minus[2] == pytest.approx(-b_plus[2], rel=1e-10)   # Bz odd in y

    def test_B_matches_By_method(self):
        f = self.make()
        assert f.B(10.0, 0.0, 500.0)[1] == pytest.approx(f.By(10.0, 500.0), rel=1e-12)

    @pytest.mark.parametrize("p", POINTS_OFF_WIRE)
    def test_divergence_free(self, p):
        div, _ = _div_curl_relative(self.make(), p)
        assert div < 1e-4

    @pytest.mark.parametrize("p", POINTS_OFF_WIRE)
    def test_curl_free_off_conductors(self, p):
        _, curl = _div_curl_relative(self.make(), p)
        assert curl < 1e-4

    def test_curl_nonzero_without_return_paths(self):
        """Negative control: removing the return paths at z = z_end opens the loops,
        and the curl off the conductors must no longer vanish."""
        f = self.make()
        # segments per loop: 0 = plate +x, 1 = return at z_end, 2 = plate -x, 3 = return at z_start
        f._loops = [s for i, s in enumerate(f._loops) if i % 4 != 1]
        _, curl = _div_curl_relative(f, (0.0, 7.3, 690.0))
        assert curl > 1e-2

    def test_infinite_plates_limit(self):
        """Very large plates: |By| -> mu0 K between them (mu0 = 1 in the raw units).

        Each filament carries unit current and the filaments are spaced by `pitch`
        in y, so the surface current density is K = 1 / pitch.
        """
        n, y_height = 800, 4000.0
        pitch = y_height / (n - 1)
        f = BiotSavartField(1.0, z_start=-2000.0, z_length=4000.0, x_half_gap=50.0,
                            y_height=y_height, n_filaments=n,
                            z_int_halfrange=10.0, z_int_step=5.0)   # cheap normalisation
        raw = abs(f._raw_By(0.0, 0.0))
        assert raw == pytest.approx(1.0 / pitch, rel=0.02)
class TestPlateJump:
    """By jumps by mu0 K across each current plate (Ampere), K = 1 / pitch in raw units."""

    N, Y_H = 80, 400.0     # pitch = 5 mm

    @classmethod
    def jump(cls, f, delta, side=+1):
        d = side * X_HALF_GAP
        out = f._raw_B(d + side * delta, 0.0, Z_CENTRE)[1]
        inn = f._raw_B(d - side * delta, 0.0, Z_CENTRE)[1]
        return (out - inn) * (cls.Y_H / (cls.N - 1))

    @classmethod
    def make(cls):
        return BiotSavartField(1.0, Z_START, Z_LENGTH, X_HALF_GAP, cls.Y_H, cls.N,
                               z_int_halfrange=10.0, z_int_step=5.0)   # cheap normalisation

    def test_jump_equals_mu0K(self):
        """Linear extrapolation of the jump to delta -> 0 gives mu0 K (2 pitch <= delta <= 4 pitch)."""
        f = self.make()
        j1, j2 = self.jump(f, 10.0), self.jump(f, 20.0)
        j0 = 2.0 * j1 - j2
        assert j0 == pytest.approx(1.0, rel=0.02)

    def test_jump_sign(self):
        """Outer minus inner By is positive: By = -mu0 K between the plates, 0 outside."""
        f = self.make()
        assert self.jump(f, 10.0, side=+1) > 0.0
        assert self.jump(f, 10.0, side=-1) > 0.0

    def test_jump_same_on_both_plates(self):
        f = self.make()
        assert self.jump(f, 10.0, side=+1) == pytest.approx(self.jump(f, 10.0, side=-1),
                                                            rel=1e-10)
class TestBuildFieldModels:
    """build_field picks the right class for each model / interpolation setting."""

    @staticmethod
    def cfg_geometry(model, interpolation_enabled):
        import copy
        from src.utils.config_loader import load_config, make_geometry
        cfg = copy.deepcopy(load_config("config"))
        m = cfg["geometry"]["magnet"]
        m["enabled"] = True
        m["model"] = model
        m["interpolation"]["enabled"] = interpolation_enabled
        return cfg, make_geometry(cfg["geometry"])

    def test_hard_edge_is_never_interpolated(self):
        from src.field import build_field
        cfg, geometry = self.cfg_geometry("hard_edge", True)
        assert type(build_field(cfg, geometry)) is HardEdgeField

    def test_biot_savart_without_interpolation_is_the_source(self):
        from src.field import build_field
        cfg, geometry = self.cfg_geometry("biot_savart", False)
        assert type(build_field(cfg, geometry)) is BiotSavartField

    @pytest.mark.parametrize("model, enabled, expected", [("hard_edge", True, False), ("hard_edge", False, False),
                                                          ("biot_savart", True, True), ("biot_savart", False, False)])
    def test_check_field_calls_interpolated_what_build_field_interpolates(self, model, enabled, expected):
        # scripts/check_field.py names the folder _interp and draws the source only for a tabulated field
        from scripts.check_field import field_is_interpolated
        cfg, _ = self.cfg_geometry(model, enabled)
        assert field_is_interpolated(cfg["geometry"]["magnet"]) is expected

    def test_unknown_model_raises(self):
        from src.field import build_field
        cfg, geometry = self.cfg_geometry("hard_edge", False)
        cfg["geometry"]["magnet"]["model"] = "unknown"
        with pytest.raises(ValueError):
            build_field(cfg, geometry)

def test_odd_n_filaments_raises():
    with pytest.raises(ValueError):
        BiotSavartField(1.0, Z_START, Z_LENGTH, X_HALF_GAP, Y_HEIGHT, 21)
def test_interpolation_error_in_x_inside_proton_region():
    """Map vs source for |x| <= 25 mm (5 filament pitches from the plates), magnet interior."""
    src = BiotSavartField(1.0, Z_START, Z_LENGTH, X_HALF_GAP, 400.0, 80,
                          z_int_halfrange=10.0, z_int_step=5.0)   # cheap normalisation
    f = InterpolatedField.from_field(src, x_max=X_HALF_GAP + 2.0, z_min=Z_START - 50.0,
                                     z_max=Z_END + 50.0, dx=1.0, dz=0.5)
    rng = np.random.default_rng(0)
    x = rng.uniform(-25.0, 25.0, 500)
    z = rng.uniform(Z_START + 20.0, Z_END - 20.0, 500)
    assert np.max(np.abs(f.By(x, z) - src.By(x, z))) < 1e-6