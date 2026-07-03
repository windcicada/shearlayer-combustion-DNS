"""Conservative-state component layouts for validation cases."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class StateLayout:
    """Index layout for conservative state arrays."""

    rho: int
    rho_u: int
    rho_v: int
    rho_E: int
    rho_Z: int
    rho_Y: int
    rho_Z2: Optional[int] = None

    @property
    def variable_count(self) -> int:
        return 6 if self.rho_Z2 is None else 7


SMOKE_LAYOUT = StateLayout(
    rho=0,
    rho_u=1,
    rho_v=2,
    rho_E=3,
    rho_Z=4,
    rho_Y=5,
)

MOM_REPRO_LAYOUT = StateLayout(
    rho=0,
    rho_u=1,
    rho_v=2,
    rho_E=3,
    rho_Z=4,
    rho_Y=5,
    rho_Z2=6,
)


def layout_for_config(cfg) -> StateLayout:
    """Return the state layout requested by a case configuration."""

    return MOM_REPRO_LAYOUT if cfg.track_z2 else SMOKE_LAYOUT
