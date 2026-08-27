"""
Verification utilities for FUEL-X.

These checks verify basic mathematical consistency of the simplified
circumferential screening model. They are not experimental validation.
"""

from fuel_x_core.geometry import (
    equivalent_radius_from_smeared_density,
    ellipse_axes_from_equivalent_radius,
    smeared_density_from_axes,
    min_max_gap,
)


def verification_centered_circular_gap(clad_inner_radius, smeared_density, tolerance=1e-9):
    """
    For a centered circular fuel slug, circumferential gap should be uniform.
    """
    rf = equivalent_radius_from_smeared_density(clad_inner_radius, smeared_density)
    gmin, gmax = min_max_gap(
        equivalent_radius=rf,
        clad_inner_radius=clad_inner_radius,
        eccentricity=0.0,
        n_sample=720,
    )

    gap_diff = gmax - gmin

    return {
        "check": "centered circular gap uniformity",
        "passed": abs(gap_diff) <= tolerance,
        "value": gap_diff,
        "expected": 0.0,
        "unit": "m",
        "message": "For centered circular fuel slug, gap difference should be zero.",
    }


def verification_eccentric_circular_gap_diff(
    clad_inner_radius,
    smeared_density,
    eccentricity,
    tolerance=1e-7,
):
    """
    For circular fuel slug with x-direction eccentricity, sampled gap difference
    should be approximately 2e before contact.
    """
    rf = equivalent_radius_from_smeared_density(clad_inner_radius, smeared_density)

    gmin, gmax = min_max_gap(
        equivalent_radius=rf,
        clad_inner_radius=clad_inner_radius,
        eccentricity=eccentricity,
        n_sample=720,
    )

    gap_diff = gmax - gmin
    expected = 2.0 * eccentricity

    return {
        "check": "eccentric circular gap difference",
        "passed": abs(gap_diff - expected) <= tolerance,
        "value": gap_diff,
        "expected": expected,
        "unit": "m",
        "message": "For circular eccentric fuel slug, gap difference should be approximately 2e.",
    }


def verification_smeared_density_roundtrip(
    clad_inner_radius,
    smeared_density,
    axis_ratio,
    tolerance=1e-12,
):
    """
    Equivalent radius -> ellipse axes -> smeared density should preserve area.
    """
    rf = equivalent_radius_from_smeared_density(clad_inner_radius, smeared_density)
    a, b = ellipse_axes_from_equivalent_radius(rf, axis_ratio)
    sd_back = smeared_density_from_axes(a, b, clad_inner_radius)

    return {
        "check": "smeared density roundtrip",
        "passed": abs(sd_back - smeared_density) <= tolerance,
        "value": sd_back,
        "expected": smeared_density,
        "unit": "dimensionless",
        "message": "Ellipse axes generated from equivalent radius should preserve smeared density.",
    }


def run_basic_verification(
    clad_inner_radius=6.75e-3,
    smeared_density=0.75,
    eccentricity=0.50e-3,
    axis_ratio=1.10,
):
    """
    Run the basic FUEL-X verification checks.
    """
    checks = [
        verification_centered_circular_gap(
            clad_inner_radius=clad_inner_radius,
            smeared_density=smeared_density,
        ),
        verification_eccentric_circular_gap_diff(
            clad_inner_radius=clad_inner_radius,
            smeared_density=smeared_density,
            eccentricity=eccentricity,
        ),
        verification_smeared_density_roundtrip(
            clad_inner_radius=clad_inner_radius,
            smeared_density=smeared_density,
            axis_ratio=axis_ratio,
        ),
    ]

    all_passed = all(item["passed"] for item in checks)

    return {
        "all_passed": all_passed,
        "checks": checks,
    }
