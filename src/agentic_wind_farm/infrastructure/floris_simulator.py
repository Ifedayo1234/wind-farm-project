"""FLORIS-backed implementation of the :class:`WakeSimulator` port.

The whole batch of yaw configurations is packed into FLORIS's ``n_findex``
dimension and solved in one call. Measured against the per-angle loop used by
the original script, this is bit-identical and roughly 35 times faster for a
61-angle sweep, which is what makes larger searches practical.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import yaml
from floris import FlorisModel

from agentic_wind_farm.domain.models import (
    AtmosphericConditions,
    FarmEvaluation,
    FarmLayout,
    TurbineResult,
    YawSettings,
)
from agentic_wind_farm.infrastructure.config import DEFAULT_FLORIS_CONFIG


class FlorisWakeSimulator:
    """Evaluates yaw configurations with the FLORIS Gauss-Curl hybrid model."""

    def __init__(self, config_path: Path | str | None = None) -> None:
        self._config_path = Path(config_path or DEFAULT_FLORIS_CONFIG)
        if not self._config_path.is_file():
            raise FileNotFoundError(
                f"FLORIS configuration not found: {self._config_path}"
            )
        self._model = FlorisModel(str(self._config_path))
        self._applied_turbine_type = self._configured_turbine_type()
        self._freestream_cache: dict[tuple, np.ndarray] = {}

    def _configured_turbine_type(self) -> str | None:
        """The turbine type declared in the FLORIS YAML, if any."""
        with self._config_path.open(encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
        declared = (config.get("farm") or {}).get("turbine_type") or []
        return str(declared[0]) if declared else None

    @property
    def config_path(self) -> Path:
        return self._config_path

    def evaluate(
        self,
        layout: FarmLayout,
        conditions: AtmosphericConditions,
        yaw_batch: Sequence[YawSettings],
    ) -> list[FarmEvaluation]:
        """Solve every yaw configuration in a single vectorised FLORIS run."""
        if not yaw_batch:
            return []

        for yaw in yaw_batch:
            if not yaw.matches(layout):
                raise ValueError(
                    f"yaw setting has {len(yaw.angles)} angles for a farm of "
                    f"{layout.n_turbines} turbines"
                )

        yaw_angles = np.array(
            [yaw.angles for yaw in yaw_batch], dtype=float
        )
        n_conditions = len(yaw_batch)

        self._apply(layout, conditions, n_conditions, yaw_angles)
        self._model.run()
        waked_power = np.asarray(self._model.get_turbine_powers(), dtype=float)

        freestream_power = self._freestream_powers(layout, conditions)

        return [
            FarmEvaluation(
                conditions=conditions,
                yaw=yaw,
                turbines=tuple(
                    TurbineResult(
                        index=turbine_index,
                        yaw_angle=yaw.angles[turbine_index],
                        power_w=max(float(waked_power[row, turbine_index]), 0.0),
                        freestream_power_w=max(
                            float(freestream_power[turbine_index]), 0.0
                        ),
                    )
                    for turbine_index in range(layout.n_turbines)
                ),
            )
            for row, yaw in enumerate(yaw_batch)
        ]

    def horizontal_plane(
        self,
        layout: FarmLayout,
        conditions: AtmosphericConditions,
        yaw: YawSettings,
        height: float,
        x_bounds: tuple[float, float],
        y_bounds: tuple[float, float],
        x_resolution: int = 300,
        y_resolution: int = 150,
    ):
        """Sample the flow field on a horizontal slice, for visualisation.

        Kept on the adapter because the returned cut plane is a FLORIS object;
        the domain layer stays free of solver types.
        """
        self._apply(layout, conditions, 1, np.array([yaw.angles], dtype=float))
        return self._model.calculate_horizontal_plane(
            height=height,
            x_resolution=x_resolution,
            y_resolution=y_resolution,
            x_bounds=x_bounds,
            y_bounds=y_bounds,
        )

    def _apply(
        self,
        layout: FarmLayout,
        conditions: AtmosphericConditions,
        n_conditions: int,
        yaw_angles: np.ndarray,
    ) -> None:
        """Broadcast one operating point across every row of the yaw batch."""
        arguments: dict = {
            "layout_x": list(layout.x),
            "layout_y": list(layout.y),
            "wind_directions": [conditions.wind_direction] * n_conditions,
            "wind_speeds": [conditions.wind_speed] * n_conditions,
            "turbulence_intensities": [conditions.turbulence_intensity]
            * n_conditions,
            "yaw_angles": yaw_angles,
        }

        turbine_type_changed = layout.turbine_type != self._applied_turbine_type
        if turbine_type_changed:
            arguments["turbine_type"] = [layout.turbine_type]

        self._model.set(**arguments)

        if turbine_type_changed:
            self._model.assign_hub_height_to_ref_height()
            self._applied_turbine_type = layout.turbine_type
            self._freestream_cache.clear()

    def _freestream_powers(
        self,
        layout: FarmLayout,
        conditions: AtmosphericConditions,
    ) -> np.ndarray:
        """Per-turbine power with wakes disabled, i.e. undisturbed inflow.

        This is the reference against which wake losses are measured: a
        turbine's shortfall relative to its own freestream output is exactly
        the "wake interaction information" the advisor is given.
        """
        key = (
            layout.x,
            layout.y,
            layout.turbine_type,
            conditions.wind_speed,
            conditions.wind_direction,
            conditions.turbulence_intensity,
        )
        cached = self._freestream_cache.get(key)
        if cached is not None:
            return cached

        aligned = np.zeros((1, layout.n_turbines), dtype=float)
        self._apply(layout, conditions, 1, aligned)
        self._model.run_no_wake()
        powers = np.asarray(self._model.get_turbine_powers(), dtype=float)[0]
        self._freestream_cache[key] = powers
        return powers
