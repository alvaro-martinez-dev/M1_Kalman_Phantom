"""Magnetic field models.

Public API:
    build_field(cfg, geometry) -> MagneticField
    with_dataset_defaults(cfg) -> cfg with the keys that old dataset metadata lacks
"""
import copy

from .base import MagneticField
from .hard_edge import HardEdgeField
from .biot_savart import BiotSavartField, Z_INT_HALFRANGE_DEFAULT
from .interpolated import InterpolatedField
from .no_field import NoField


def with_dataset_defaults(cfg: dict) -> dict:
    """Copy of a config rebuilt from the metadata of a dataset, with the field keys that datasets made
    before they existed lack, set to the values those datasets were made with:
        geometry.magnet.biot_savart.z_int_halfrange = Z_INT_HALFRANGE_DEFAULT

    Only for metadata: a yaml config must give every key (build_field raises if one is missing), so
    that a typo is not silently replaced by a default.
    """
    cfg = copy.deepcopy(cfg)
    bs = (cfg.get("geometry") or {}).get("magnet", {}).get("biot_savart")
    if isinstance(bs, dict):
        bs.setdefault("z_int_halfrange", Z_INT_HALFRANGE_DEFAULT)
    return cfg


def build_field(cfg: dict, geometry) -> MagneticField:
    """Build the field model selected in the config.

    Args:
        cfg: full config dict, as returned by src.utils.config_loader.load_config.
            The magnet block is read from cfg["geometry"]["magnet"] (B0 in tesla).
        geometry: Geometry built from cfg (make_geometry), for the extent of the field map.

    If the magnet is disabled (magnet.enabled: false) there is no field: NoField.
    The hard-edge model is returned as it is: it is exact and cheap to evaluate, while a
    spline on a step function only adds Gibbs oscillations. The interpolation block is
    not read for it.
    The Biot-Savart source is expensive, so if magnet.interpolation.enabled it is tabulated
    on a grid and the returned object is an InterpolatedField. The grid covers the whole
    system in z, [0, z_end_system], so the map never ends inside it (no artificial cut of
    the fringe field), and the magnet gap in x, |x| <= x_half_gap + 2 dx: the propagator
    takes the field as zero outside the gap, and the 2 extra cells keep the spline accurate
    at the plates.
    """
    from src.utils.config_loader import is_enabled   # local: config_loader imports src.geometry

    m = cfg["geometry"]["magnet"]
    if not is_enabled(m, "geometry.magnet"):
        return NoField()

    if m["model"] == "hard_edge":
        return HardEdgeField(m["B0"], m["z_start"], m["z_length"], m["x_half_gap"])

    if m["model"] == "biot_savart":
        bs = m["biot_savart"]
        if "z_int_halfrange" not in bs:
            # datasets made before it was a yaml key lack it: rebuild them through with_dataset_defaults
            raise KeyError("geometry.magnet.biot_savart.z_int_halfrange is missing from the config (for the "
                           "metadata of an old dataset, pass the config through with_dataset_defaults)")
        src = BiotSavartField(m["B0"], m["z_start"], m["z_length"],
                              m["x_half_gap"], m["y_height"],
                              bs["n_filaments"], z_int_halfrange=bs["z_int_halfrange"])
        ip = m["interpolation"]
        if not ip["enabled"]:
            return src
        return InterpolatedField.from_field(
            src, x_max=m["x_half_gap"] + 2 * ip["dx"], z_min=0.0, z_max=geometry.z_end_system,
            dx=ip["dx"], dz=ip["dz"])

    raise ValueError(f"Unknown field model: {m['model']}")


__all__ = ["MagneticField", "HardEdgeField", "BiotSavartField",
           "InterpolatedField", "NoField", "build_field", "with_dataset_defaults"]