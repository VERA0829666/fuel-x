"""
Simplified thermal models for FUEL-X.

This module estimates local bond/gap conductance and fuel temperatures.
The conductance calculation is delegated to fuel_x_core.conductance so that
different conductance model levels can be introduced without changing the
temperature calculation interface.
"""

from fuel_x_core.conductance import (
    CONDUCTANCE_MODEL_EQUIVALENT,
    effective_conductance,
)


def gap_conductance(k_bond_or_gap, gap):
    """
    Backward-compatible wrapper for the original equivalent conductance model.

    Original FUEL-X model:

        h = k_bond_or_gap / gap

    This function is kept so older tests and code paths remain valid.
    """
    return effective_conductance(
        gap=gap,
        k_bond_or_gap=k_bond_or_gap,
        conductance_model=CONDUCTANCE_MODEL_EQUIVALENT,
    )


def fuel_temperatures(
    gap,
    k_bond_or_gap,
    k_fuel,
    q_flux,
    t_clad_inner,
    equivalent_radius,
    conductance_model=CONDUCTANCE_MODEL_EQUIVALENT,
    jump_distance=0.0,
    roughness_correction=0.0,
):
    """
    Estimate local fuel surface and center temperatures.

    Parameters
    ----------
    gap:
        Local bond/gap thickness in m.
    k_bond_or_gap:
        Equivalent bond/gap thermal conductivity in W/m/K.
    k_fuel:
        Fuel thermal conductivity in W/m/K.
    q_flux:
        Fuel surface heat flux in W/m2.
    t_clad_inner:
        Reference cladding inner surface temperature in K.
    equivalent_radius:
        Area-equivalent fuel radius in m.
    conductance_model:
        Conductance model name defined in fuel_x_core.conductance.
    jump_distance:
        Optional simplified gas temperature jump distance in m.
    roughness_correction:
        Optional simplified roughness correction length in m.

    Returns
    -------
    dict
        h_gap, gap temperature drop, estimated fuel surface temperature,
        estimated center-surface temperature rise, and estimated fuel center
        temperature.
    """
    if k_fuel <= 0:
        raise ValueError("k_fuel must be positive.")

    if q_flux < 0:
        raise ValueError("q_flux must be non-negative.")

    if equivalent_radius <= 0:
        raise ValueError("equivalent_radius must be positive.")

    h_gap = effective_conductance(
        gap=gap,
        k_bond_or_gap=k_bond_or_gap,
        conductance_model=conductance_model,
        jump_distance=jump_distance,
        roughness_correction=roughness_correction,
    )

    delta_t_gap = q_flux / h_gap
    t_fuel_surface = t_clad_inner + delta_t_gap

    # Simplified cylindrical estimate based on surface heat flux.
    # This is not a finite-element heat conduction solution.
    delta_t_center_surface = q_flux * equivalent_radius / (2.0 * k_fuel)
    t_fuel_center = t_fuel_surface + delta_t_center_surface

    return {
        "h_gap": h_gap,
        "delta_t_gap": delta_t_gap,
        "t_fuel_surface": t_fuel_surface,
        "delta_t_center_surface": delta_t_center_surface,
        "t_fuel_center": t_fuel_center,
    }
