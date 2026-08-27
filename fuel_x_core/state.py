from dataclasses import dataclass, field


@dataclass
class GeometryState:

    fuel_shape: str = "circular"

    equivalent_radius: float = 0.0

    semi_major: float = 0.0

    semi_minor: float = 0.0

    eccentricity: float = 0.0

    gap_min: float = 0.0

    gap_max: float = 0.0


@dataclass
class ThermalState:

    fuel_surface_temperature: float = 0.0

    fuel_center_temperature: float = 0.0

    gap_conductance: float = 0.0


@dataclass
class MechanicalState:

    thermal_expansion: float = 0.0

    stress_indicator: float = 0.0


@dataclass
class FuelState:

    geometry: GeometryState = field(
        default_factory=GeometryState
    )

    thermal: ThermalState = field(
        default_factory=ThermalState
    )

    mechanical: MechanicalState = field(
        default_factory=MechanicalState
    )

    metadata: dict = field(
        default_factory=dict
    )
