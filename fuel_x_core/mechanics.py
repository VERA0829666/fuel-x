def radial_expansion(alpha_fuel, temperature, t_ref, equivalent_radius):
    return alpha_fuel * (temperature - t_ref) * equivalent_radius


def constrained_thermal_stress_mpa(e_fuel_pa, alpha_fuel, temperature, t_ref, nu_fuel):
    stress_pa = e_fuel_pa * alpha_fuel * (temperature - t_ref) / (1.0 - nu_fuel)
    return stress_pa / 1.0e6
