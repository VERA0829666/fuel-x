import math


def equivalent_radius_from_smeared_density(clad_inner_radius, smeared_density):
    if clad_inner_radius <= 0:
        raise ValueError("clad_inner_radius must be positive")
    if not (0 < smeared_density < 1):
        raise ValueError("smeared_density must be between 0 and 1")
    return clad_inner_radius * math.sqrt(smeared_density)


def ellipse_axes_from_equivalent_radius(equivalent_radius, axis_ratio):
    if equivalent_radius <= 0:
        raise ValueError("equivalent_radius must be positive")
    if axis_ratio < 1:
        raise ValueError("axis_ratio must be >= 1")
    a = equivalent_radius * math.sqrt(axis_ratio)
    b = equivalent_radius / math.sqrt(axis_ratio)
    return a, b


def smeared_density_from_axes(semi_major, semi_minor, clad_inner_radius):
    if semi_major <= 0 or semi_minor <= 0 or clad_inner_radius <= 0:
        raise ValueError("all dimensions must be positive")
    return semi_major * semi_minor / (clad_inner_radius ** 2)


def gap_thickness(theta, equivalent_radius, clad_inner_radius, eccentricity,
                  fuel_semi_major=None, fuel_semi_minor=None):
    if fuel_semi_major is None:
        fuel_semi_major = equivalent_radius
    if fuel_semi_minor is None:
        fuel_semi_minor = equivalent_radius

    ux = math.cos(theta)
    uy = math.sin(theta)

    b_quad = eccentricity * ux
    c_quad = eccentricity * eccentricity - clad_inner_radius * clad_inner_radius
    disc = b_quad * b_quad - c_quad

    if disc < 0:
        return None

    s_clad = -b_quad + math.sqrt(disc)

    denom = (
        ux * ux / (fuel_semi_major * fuel_semi_major)
        + uy * uy / (fuel_semi_minor * fuel_semi_minor)
    )

    if denom <= 0:
        return None

    s_fuel = 1.0 / math.sqrt(denom)
    return s_clad - s_fuel


def sample_gaps(equivalent_radius, clad_inner_radius, eccentricity,
                fuel_semi_major=None, fuel_semi_minor=None, n_sample=360):
    out = []
    for i in range(n_sample + 1):
        theta = 2.0 * math.pi * i / n_sample
        gap = gap_thickness(
            theta,
            equivalent_radius,
            clad_inner_radius,
            eccentricity,
            fuel_semi_major,
            fuel_semi_minor
        )
        if gap is not None:
            out.append((theta * 180.0 / math.pi, gap))
    return out


def min_max_gap(equivalent_radius, clad_inner_radius, eccentricity,
                fuel_semi_major=None, fuel_semi_minor=None, n_sample=720):
    data = sample_gaps(
        equivalent_radius,
        clad_inner_radius,
        eccentricity,
        fuel_semi_major,
        fuel_semi_minor,
        n_sample
    )
    if not data:
        return float("nan"), float("nan")
    gaps = [g for _, g in data]
    return min(gaps), max(gaps)
