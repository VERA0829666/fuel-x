"""
Bond/gap conductance models for FUEL-X.

Current FUEL-X uses simplified screening-level conductance models.
These functions separate conductance logic from the thermal temperature model.
"""

CONDUCTANCE_MODEL_EQUIVALENT = "equivalent k/gap"
CONDUCTANCE_MODEL_SODIUM_BOND = "sodium bond conduction"
CONDUCTANCE_MODEL_GAS_GAP_SIMPLIFIED = "gas gap simplified"
CONDUCTANCE_MODEL_FULL_PLACEHOLDER = "full gap conductance placeholder"


CONDUCTANCE_MODEL_OPTIONS = [
    CONDUCTANCE_MODEL_EQUIVALENT,
    CONDUCTANCE_MODEL_SODIUM_BOND,
    CONDUCTANCE_MODEL_GAS_GAP_SIMPLIFIED,
    CONDUCTANCE_MODEL_FULL_PLACEHOLDER,
]


def default_conductance_model(bond_medium):
    """
    Return the recommended simplified conductance model for a selected medium.
    """
    if bond_medium == "sodium bond":
        return CONDUCTANCE_MODEL_SODIUM_BOND

    if bond_medium == "gas gap":
        return CONDUCTANCE_MODEL_GAS_GAP_SIMPLIFIED

    return CONDUCTANCE_MODEL_EQUIVALENT


def equivalent_conductance(gap, k_equiv):
    """
    Equivalent conductance model:

        h = k_equiv / gap

    This is the simplest screening-level formulation.
    """
    if gap <= 0:
        raise ValueError("gap must be positive.")
    if k_equiv <= 0:
        raise ValueError("k_equiv must be positive.")

    return k_equiv / gap


def sodium_bond_conductance(gap, k_sodium):
    """
    Simplified sodium bond conduction model:

        h_bond = k_sodium / bond_thickness

    This does not include sodium relocation, local voids, or bond disruption.
    """
    return equivalent_conductance(gap=gap, k_equiv=k_sodium)


def gas_gap_simplified_conductance(
    gap,
    k_gas,
    jump_distance=0.0,
    roughness_correction=0.0,
):
    """
    Simplified gas gap conductance model:

        h_gas = k_gas / (gap + jump_distance + roughness_correction)

    This is still a simplified model. It only introduces placeholders for
    jump distance and roughness correction. It does not yet calculate these
    terms from gas composition, pressure, temperature, or surface state.
    """
    if gap <= 0:
        raise ValueError("gap must be positive.")
    if k_gas <= 0:
        raise ValueError("k_gas must be positive.")
    if jump_distance < 0:
        raise ValueError("jump_distance must be non-negative.")
    if roughness_correction < 0:
        raise ValueError("roughness_correction must be non-negative.")

    effective_gap = gap + jump_distance + roughness_correction

    if effective_gap <= 0:
        raise ValueError("effective_gap must be positive.")

    return k_gas / effective_gap


def effective_conductance(
    gap,
    k_bond_or_gap,
    conductance_model=CONDUCTANCE_MODEL_EQUIVALENT,
    jump_distance=0.0,
    roughness_correction=0.0,
):
    """
    Dispatch different simplified conductance models.

    Parameters
    ----------
    gap:
        Local bond/gap thickness in m.
    k_bond_or_gap:
        Equivalent thermal conductivity in W/m/K.
    conductance_model:
        Selected conductance model name.
    jump_distance:
        Simplified gas temperature jump distance in m.
    roughness_correction:
        Simplified roughness correction length in m.

    Returns
    -------
    h:
        Local conductance in W/m2/K.
    """
    if conductance_model == CONDUCTANCE_MODEL_EQUIVALENT:
        return equivalent_conductance(gap=gap, k_equiv=k_bond_or_gap)

    if conductance_model == CONDUCTANCE_MODEL_SODIUM_BOND:
        return sodium_bond_conductance(gap=gap, k_sodium=k_bond_or_gap)

    if conductance_model == CONDUCTANCE_MODEL_GAS_GAP_SIMPLIFIED:
        return gas_gap_simplified_conductance(
            gap=gap,
            k_gas=k_bond_or_gap,
            jump_distance=jump_distance,
            roughness_correction=roughness_correction,
        )

    if conductance_model == CONDUCTANCE_MODEL_FULL_PLACEHOLDER:
        raise NotImplementedError(
            "Full gap conductance model is not implemented yet. "
            "Future model should include gas conduction, radiation, and contact conduction."
        )

    raise ValueError(f"Unknown conductance model: {conductance_model}")
def conductance_breakdown(
    gap,
    k_equiv,
    model,
    k_sodium=70.0,
    radiation_h=0.0,
    solid_contact_h=0.0
):
    """
    Return conductance components for diagnostics.

    This is a screening-level decomposition.
    """

    if gap <= 0:
        raise ValueError("gap must be positive")


    if model == CONDUCTANCE_MODEL_SODIUM_BOND:

        h_sodium = k_sodium / gap

        return {
            "model": model,
            "h_gas": 0.0,
            "h_solid": h_sodium,
            "h_radiation": 0.0,
            "h_total": h_sodium
        }


    elif model == CONDUCTANCE_MODEL_GAS_GAP_SIMPLIFIED:

        h_gas = k_equiv / gap

        return {
            "model": model,
            "h_gas": h_gas,
            "h_solid": solid_contact_h,
            "h_radiation": radiation_h,
            "h_total": h_gas + solid_contact_h + radiation_h
        }


    else:

        h_equivalent = k_equiv / gap

        return {
            "model": model,
            "h_gas": h_equivalent,
            "h_solid": 0.0,
            "h_radiation": 0.0,
            "h_total": h_equivalent
        }

