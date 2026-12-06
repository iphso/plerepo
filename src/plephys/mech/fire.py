"""Backward-compatible re-export: fire correlations now live in ``plephys.fire``
(fire.plume, fire.smoke, fire.fire_tests). Nothing is defined here, so the API registry lists each
tool once, under its new module."""

from __future__ import annotations

from ..fire.fire_tests import astm_e119, iso834  # noqa: F401
from ..fire.plume import (  # noqa: F401
    AMBIENT,
    d_star,
    heskestad_flame_height,
    heskestad_plume_dT,
    heskestad_plume_velocity,
    heskestad_virtual_origin,
    mccaffrey_plume,
    mesh_resolution_index,
    puffing_frequency,
)
