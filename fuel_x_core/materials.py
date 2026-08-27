FUEL_LIBRARY = {
    "自定义": {
        "k_fuel": 15.0,
        "alpha_fuel": 1.0e-5,
        "E_fuel_GPa": 100.0,
        "nu_fuel": 0.30,
        "note": "用户自定义参数。"
    },
    "UO2": {
        "k_fuel": 3.0,
        "alpha_fuel": 1.0e-5,
        "E_fuel_GPa": 200.0,
        "nu_fuel": 0.31,
        "note": "示例 UO2 参数，仅用于程序测试，后续需按文献修正。"
    },
    "MOX": {
        "k_fuel": 2.5,
        "alpha_fuel": 1.1e-5,
        "E_fuel_GPa": 170.0,
        "nu_fuel": 0.30,
        "note": "示例 MOX 参数，仅用于程序测试，后续需按文献修正。"
    },
    "metallic U-Zr": {
        "k_fuel": 15.0,
        "alpha_fuel": 1.5e-5,
        "E_fuel_GPa": 80.0,
        "nu_fuel": 0.30,
        "note": "示例金属 U-Zr 燃料参数，适合 fuel slug eccentricity 原型方向。"
    }
}


def default_bond_conductivity(bond_medium):
    if bond_medium == "sodium bond":
        return 70.0
    if bond_medium == "gas gap":
        return 0.30
    return 1.00
