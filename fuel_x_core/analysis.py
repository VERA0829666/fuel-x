"""
Core analysis routines for FUEL-X.

This module converts input parameters into circumferential profiles,
shape-comparison tables, safe eccentricity boundaries, and sensitivity tables.

It keeps numerical analysis separate from the Streamlit UI.
"""

import math
import pandas as pd

from fuel_x_core.geometry import (
    gap_thickness,
    ellipse_axes_from_equivalent_radius,
)
from fuel_x_core.thermal import fuel_temperatures
from fuel_x_core.mechanics import radial_expansion, constrained_thermal_stress_mpa
from fuel_x_core.risk import summarize_profile, gap_status
from fuel_x_core.conductance import CONDUCTANCE_MODEL_EQUIVALENT


def build_profile(
    model_name,
    eccentricity,
    equivalent_radius,
    clad_inner_radius,
    k_bond_or_gap,
    k_fuel,
    q_surface,
    t_clad_inner,
    alpha_fuel,
    e_fuel_pa,
    nu_fuel,
    t_ref,
    n_theta,
    fuel_semi_major=None,
    fuel_semi_minor=None,
    conductance_model=CONDUCTANCE_MODEL_EQUIVALENT,
    jump_distance=0.0,
    roughness_correction=0.0,
):
    """
    Build a circumferential profile for centered or eccentric fuel slug geometry.
    """
    if n_theta <= 0:
        raise ValueError("n_theta must be positive.")

    if fuel_semi_major is None:
        fuel_semi_major = equivalent_radius

    if fuel_semi_minor is None:
        fuel_semi_minor = equivalent_radius

    rows = []

    for i in range(n_theta + 1):
        theta = 2.0 * math.pi * i / n_theta
        theta_deg = theta * 180.0 / math.pi

        gap = gap_thickness(
            theta=theta,
            equivalent_radius=equivalent_radius,
            clad_inner_radius=clad_inner_radius,
            eccentricity=eccentricity,
            fuel_semi_major=fuel_semi_major,
            fuel_semi_minor=fuel_semi_minor,
        )

        if gap is None:
            continue

        if gap <= 0:
            continue

        thermal_result = fuel_temperatures(
            gap=gap,
            k_bond_or_gap=k_bond_or_gap,
            k_fuel=k_fuel,
            q_flux=q_surface,
            t_clad_inner=t_clad_inner,
            equivalent_radius=equivalent_radius,
            conductance_model=conductance_model,
            jump_distance=jump_distance,
            roughness_correction=roughness_correction,
        )

        h_gap = thermal_result["h_gap"]
        delta_t_gap = thermal_result["delta_t_gap"]
        t_fuel_surface_est = thermal_result["t_fuel_surface"]
        delta_t_fuel_center_surface = thermal_result["delta_t_center_surface"]
        t_fuel_center_est = thermal_result["t_fuel_center"]

        radial_expansion_m = radial_expansion(
            alpha_fuel=alpha_fuel,
            temperature=t_fuel_center_est,
            t_ref=t_ref,
            equivalent_radius=equivalent_radius,
        )

        constrained_stress_mpa = constrained_thermal_stress_mpa(
            e_fuel_pa=e_fuel_pa,
            alpha_fuel=alpha_fuel,
            temperature=t_fuel_center_est,
            t_ref=t_ref,
            nu_fuel=nu_fuel,
        )

        rows.append({
            "model": model_name,
            "theta_deg": theta_deg,
            "gap_m": gap,
            "gap_mm": gap * 1000.0,
            "h_gap_W_m2_K": h_gap,
            "delta_T_gap_K": delta_t_gap,
            "T_fuel_surface_est_K": t_fuel_surface_est,
            "delta_T_fuel_center_surface_K": delta_t_fuel_center_surface,
            "T_fuel_center_est_K": t_fuel_center_est,
            "radial_expansion_m": radial_expansion_m,
            "radial_expansion_mm": radial_expansion_m * 1000.0,
            "constrained_thermal_stress_MPa": constrained_stress_mpa,
        })

    return pd.DataFrame(rows)


def build_centered_and_eccentric_profiles(
    equivalent_radius,
    clad_inner_radius,
    eccentricity,
    k_bond_or_gap,
    k_fuel,
    q_surface,
    t_clad_inner,
    alpha_fuel,
    e_fuel_pa,
    nu_fuel,
    t_ref,
    n_theta,
    fuel_semi_major=None,
    fuel_semi_minor=None,
    conductance_model=CONDUCTANCE_MODEL_EQUIVALENT,
    jump_distance=0.0,
    roughness_correction=0.0,
):
    """
    Build both centered and eccentric circumferential profiles.
    """
    df_centered = build_profile(
        model_name="centered",
        eccentricity=0.0,
        equivalent_radius=equivalent_radius,
        clad_inner_radius=clad_inner_radius,
        k_bond_or_gap=k_bond_or_gap,
        k_fuel=k_fuel,
        q_surface=q_surface,
        t_clad_inner=t_clad_inner,
        alpha_fuel=alpha_fuel,
        e_fuel_pa=e_fuel_pa,
        nu_fuel=nu_fuel,
        t_ref=t_ref,
        n_theta=n_theta,
        fuel_semi_major=fuel_semi_major,
        fuel_semi_minor=fuel_semi_minor,
        conductance_model=conductance_model,
        jump_distance=jump_distance,
        roughness_correction=roughness_correction,
    )

    df_eccentric = build_profile(
        model_name="eccentric",
        eccentricity=eccentricity,
        equivalent_radius=equivalent_radius,
        clad_inner_radius=clad_inner_radius,
        k_bond_or_gap=k_bond_or_gap,
        k_fuel=k_fuel,
        q_surface=q_surface,
        t_clad_inner=t_clad_inner,
        alpha_fuel=alpha_fuel,
        e_fuel_pa=e_fuel_pa,
        nu_fuel=nu_fuel,
        t_ref=t_ref,
        n_theta=n_theta,
        fuel_semi_major=fuel_semi_major,
        fuel_semi_minor=fuel_semi_minor,
        conductance_model=conductance_model,
        jump_distance=jump_distance,
        roughness_correction=roughness_correction,
    )

    return df_centered, df_eccentric


def sampled_min_gap_for_shape(
    eccentricity,
    equivalent_radius,
    clad_inner_radius,
    fuel_semi_major,
    fuel_semi_minor,
    n_sample=720,
):
    """
    Return sampled minimum gap for a given fuel slug shape and eccentricity.
    """
    gaps = []

    for i in range(n_sample + 1):
        theta = 2.0 * math.pi * i / n_sample

        gap = gap_thickness(
            theta=theta,
            equivalent_radius=equivalent_radius,
            clad_inner_radius=clad_inner_radius,
            eccentricity=eccentricity,
            fuel_semi_major=fuel_semi_major,
            fuel_semi_minor=fuel_semi_minor,
        )

        if gap is not None:
            gaps.append(gap)

    if not gaps:
        return float("nan")

    return min(gaps)


def find_eccentricity_boundary(
    equivalent_radius,
    clad_inner_radius,
    fuel_semi_major,
    fuel_semi_minor,
    target_gap,
    n_sample=720,
):
    """
    Find eccentricity where sampled minimum gap reaches target_gap.
    """
    g0 = sampled_min_gap_for_shape(
        eccentricity=0.0,
        equivalent_radius=equivalent_radius,
        clad_inner_radius=clad_inner_radius,
        fuel_semi_major=fuel_semi_major,
        fuel_semi_minor=fuel_semi_minor,
        n_sample=n_sample,
    )

    if math.isnan(g0):
        return float("nan")

    if g0 <= target_gap:
        return 0.0

    lo = 0.0
    hi = clad_inner_radius

    ghi = sampled_min_gap_for_shape(
        eccentricity=hi,
        equivalent_radius=equivalent_radius,
        clad_inner_radius=clad_inner_radius,
        fuel_semi_major=fuel_semi_major,
        fuel_semi_minor=fuel_semi_minor,
        n_sample=n_sample,
    )

    if math.isnan(ghi):
        return float("nan")

    if ghi > target_gap:
        return hi

    for _ in range(60):
        mid = 0.5 * (lo + hi)

        gmid = sampled_min_gap_for_shape(
            eccentricity=mid,
            equivalent_radius=equivalent_radius,
            clad_inner_radius=clad_inner_radius,
            fuel_semi_major=fuel_semi_major,
            fuel_semi_minor=fuel_semi_minor,
            n_sample=n_sample,
        )

        if math.isnan(gmid):
            hi = mid
            continue

        if gmid <= target_gap:
            hi = mid
        else:
            lo = mid

    return hi


def build_safe_boundary_table(
    equivalent_radius,
    clad_inner_radius,
    current_eccentricity,
    near_contact_threshold,
    shape_cases=None,
    n_sample=720,
):
    """
    Build safe eccentricity boundary table for generic shape cases.
    """
    if shape_cases is None:
        shape_cases = [
            ("circle", 1.00),
            ("mild ellipse", 1.10),
            ("strong ellipse", 1.20),
        ]

    rows = []

    for case_name, axis_ratio in shape_cases:
        semi_major, semi_minor = ellipse_axes_from_equivalent_radius(
            equivalent_radius,
            axis_ratio,
        )

        current_min_gap = sampled_min_gap_for_shape(
            eccentricity=current_eccentricity,
            equivalent_radius=equivalent_radius,
            clad_inner_radius=clad_inner_radius,
            fuel_semi_major=semi_major,
            fuel_semi_minor=semi_minor,
            n_sample=n_sample,
        )

        e_near = find_eccentricity_boundary(
            equivalent_radius=equivalent_radius,
            clad_inner_radius=clad_inner_radius,
            fuel_semi_major=semi_major,
            fuel_semi_minor=semi_minor,
            target_gap=near_contact_threshold,
            n_sample=n_sample,
        )

        e_contact = find_eccentricity_boundary(
            equivalent_radius=equivalent_radius,
            clad_inner_radius=clad_inner_radius,
            fuel_semi_major=semi_major,
            fuel_semi_minor=semi_minor,
            target_gap=0.0,
            n_sample=n_sample,
        )

        rows.append({
            "case": case_name,
            "axis_ratio": axis_ratio,
            "semi_major_a_mm": semi_major * 1000.0,
            "semi_minor_b_mm": semi_minor * 1000.0,
            "current_min_gap_mm": current_min_gap * 1000.0,
            "current_status": gap_status(current_min_gap, near_contact_threshold),
            "near_contact_boundary_ecc_mm": e_near * 1000.0,
            "contact_boundary_ecc_mm": e_contact * 1000.0,
            "margin_to_near_contact_mm": (e_near - current_eccentricity) * 1000.0,
            "margin_to_contact_mm": (e_contact - current_eccentricity) * 1000.0,
        })

    return pd.DataFrame(rows)


def build_shape_comparison_table(
    equivalent_radius,
    clad_inner_radius,
    current_eccentricity,
    near_contact_threshold,
    k_bond_or_gap,
    k_fuel,
    q_surface,
    t_clad_inner,
    alpha_fuel,
    e_fuel_pa,
    nu_fuel,
    t_ref,
    n_theta,
    shape_cases=None,
    conductance_model=CONDUCTANCE_MODEL_EQUIVALENT,
    jump_distance=0.0,
    roughness_correction=0.0,
):
    """
    Compare generic circular and elliptical fuel slug shapes.

    This is a Paaren-inspired screening comparison, not a direct reproduction
    of reported literature dimensions.
    """
    if shape_cases is None:
        shape_cases = [
            ("circle", 1.00),
            ("mild ellipse", 1.10),
            ("strong ellipse", 1.20),
        ]

    rows = []

    for case_name, axis_ratio in shape_cases:
        semi_major, semi_minor = ellipse_axes_from_equivalent_radius(
            equivalent_radius,
            axis_ratio,
        )

        current_min_gap = sampled_min_gap_for_shape(
            eccentricity=current_eccentricity,
            equivalent_radius=equivalent_radius,
            clad_inner_radius=clad_inner_radius,
            fuel_semi_major=semi_major,
            fuel_semi_minor=semi_minor,
        )

        status = gap_status(current_min_gap, near_contact_threshold)

        if current_min_gap <= 0:
            rows.append({
                "case": case_name,
                "axis_ratio": axis_ratio,
                "semi_major_a_mm": semi_major * 1000.0,
                "semi_minor_b_mm": semi_minor * 1000.0,
                "min_gap_mm": current_min_gap * 1000.0,
                "max_gap_mm": float("nan"),
                "gap_diff_mm": float("nan"),
                "temp_diff_K": float("nan"),
                "max_center_temp_K": float("nan"),
                "max_stress_MPa": float("nan"),
                "status": status,
            })
            continue

        df_case = build_profile(
            model_name=case_name,
            eccentricity=current_eccentricity,
            equivalent_radius=equivalent_radius,
            clad_inner_radius=clad_inner_radius,
            k_bond_or_gap=k_bond_or_gap,
            k_fuel=k_fuel,
            q_surface=q_surface,
            t_clad_inner=t_clad_inner,
            alpha_fuel=alpha_fuel,
            e_fuel_pa=e_fuel_pa,
            nu_fuel=nu_fuel,
            t_ref=t_ref,
            n_theta=n_theta,
            fuel_semi_major=semi_major,
            fuel_semi_minor=semi_minor,
            conductance_model=conductance_model,
            jump_distance=jump_distance,
            roughness_correction=roughness_correction,
        )

        summary = summarize_profile(df_case)

        rows.append({
            "case": case_name,
            "axis_ratio": axis_ratio,
            "semi_major_a_mm": semi_major * 1000.0,
            "semi_minor_b_mm": semi_minor * 1000.0,
            "min_gap_mm": summary["gap_min"],
            "max_gap_mm": summary["gap_max"],
            "gap_diff_mm": summary["gap_diff"],
            "temp_diff_K": summary["tc_diff"],
            "max_center_temp_K": summary["tc_max"],
            "max_stress_MPa": summary["stress_max"],
            "status": status,
        })

    return pd.DataFrame(rows)


def build_eccentricity_sensitivity_table(
    equivalent_radius,
    clad_inner_radius,
    max_eccentricity,
    k_bond_or_gap,
    k_fuel,
    q_surface,
    t_clad_inner,
    alpha_fuel,
    e_fuel_pa,
    nu_fuel,
    t_ref,
    n_theta,
    fuel_semi_major=None,
    fuel_semi_minor=None,
    n_ecc=30,
    conductance_model=CONDUCTANCE_MODEL_EQUIVALENT,
    jump_distance=0.0,
    roughness_correction=0.0,
):
    """
    Build eccentricity sensitivity table within open-gap range.
    """
    if fuel_semi_major is None:
        fuel_semi_major = equivalent_radius

    if fuel_semi_minor is None:
        fuel_semi_minor = equivalent_radius

    rows = []

    for j in range(n_ecc + 1):
        e_test = max_eccentricity * j / n_ecc

        df_test = build_profile(
            model_name="eccentricity_sensitivity",
            eccentricity=e_test,
            equivalent_radius=equivalent_radius,
            clad_inner_radius=clad_inner_radius,
            k_bond_or_gap=k_bond_or_gap,
            k_fuel=k_fuel,
            q_surface=q_surface,
            t_clad_inner=t_clad_inner,
            alpha_fuel=alpha_fuel,
            e_fuel_pa=e_fuel_pa,
            nu_fuel=nu_fuel,
            t_ref=t_ref,
            n_theta=n_theta,
            fuel_semi_major=fuel_semi_major,
            fuel_semi_minor=fuel_semi_minor,
            conductance_model=conductance_model,
            jump_distance=jump_distance,
            roughness_correction=roughness_correction,
        )

        summary = summarize_profile(df_test)

        rows.append({
            "eccentricity_mm": e_test * 1000.0,
            "gap_diff_mm": summary["gap_diff"],
            "fuel_center_temp_diff_K": summary["tc_diff"],
            "radial_expansion_diff_mm": summary["u_diff"],
            "thermal_stress_diff_MPa": summary["stress_diff"],
            "max_thermal_stress_MPa": summary["stress_max"],
        })

    return pd.DataFrame(rows)
from fuel_x_core.state import (
    FuelState,
    GeometryState,
    ThermalState,
    MechanicalState
)


def build_state_from_summary(
    summary,
    fuel_shape,
    equivalent_radius,
    semi_major,
    semi_minor,
    eccentricity,
    gap_min,
    gap_max
):

    state = FuelState()

    state.geometry = GeometryState(
        fuel_shape=fuel_shape,
        equivalent_radius=equivalent_radius,
        semi_major=semi_major,
        semi_minor=semi_minor,
        eccentricity=eccentricity,
        gap_min=gap_min,
        gap_max=gap_max
    )


    state.thermal = ThermalState(
        fuel_surface_temperature=summary.get(
            "t_surface_max",
            0.0
        ),

        fuel_center_temperature=summary.get(
            "tc_max",
            0.0
        ),

        gap_conductance=summary.get(
            "h_gap",
            0.0
        )
    )


    state.mechanical = MechanicalState(
        thermal_expansion=summary.get(
            "u_max",
            0.0
        ),

        stress_indicator=summary.get(
            "stress_max",
            0.0
        )
    )


    return state
