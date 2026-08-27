import json
from pathlib import Path

# 云端 / 任意工作目录下都能稳定定位仓库根的 cases/ 目录（本文件位于 fuel_x_core/ 下）
_DEFAULT_CASES_DIR = Path(__file__).resolve().parent.parent / "cases"


REQUIRED_TOP_LEVEL_KEYS = {
    "case_name",
    "description",
    "parameters",
}

REQUIRED_PARAMETER_KEYS = {
    "fuel_material",
    "clad_inner_radius_mm",
    "geometry_mode",
    "target_smeared_density_percent",
    "fuel_slug_shape",
    "ellipse_axis_ratio",
    "eccentricity_mm",
    "near_contact_threshold_mm",
    "bond_medium",
    "k_gap",
    "k_fuel",
    "q_flux",
    "t_clad_inner",
    "alpha_fuel",
    "E_fuel_GPa",
    "nu_fuel",
    "t_ref",
    "n_theta",
}


def validate_case(case_data):
    missing_top = REQUIRED_TOP_LEVEL_KEYS - set(case_data.keys())
    if missing_top:
        raise ValueError(f"Missing top-level case keys: {sorted(missing_top)}")

    params = case_data["parameters"]
    missing_params = REQUIRED_PARAMETER_KEYS - set(params.keys())
    if missing_params:
        raise ValueError(f"Missing parameter keys: {sorted(missing_params)}")

    if params["clad_inner_radius_mm"] <= 0:
        raise ValueError("clad_inner_radius_mm must be positive.")

    if not (0 < params["target_smeared_density_percent"] < 100):
        raise ValueError("target_smeared_density_percent must be in (0, 100).")

    if params["fuel_slug_shape"] not in {"circular", "elliptical"}:
        raise ValueError("fuel_slug_shape must be circular or elliptical.")

    if params["ellipse_axis_ratio"] < 1:
        raise ValueError("ellipse_axis_ratio must be >= 1.")

    if params["eccentricity_mm"] < 0:
        raise ValueError("eccentricity_mm must be non-negative.")

    if params["near_contact_threshold_mm"] <= 0:
        raise ValueError("near_contact_threshold_mm must be positive.")

    return True


def load_case_file(path):
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    validate_case(data)
    data["_file"] = str(path)
    return data


def load_case_presets(cases_dir=None):
    cases_dir = Path(_DEFAULT_CASES_DIR if cases_dir is None else cases_dir)
    cases = {}

    if not cases_dir.exists():
        return cases

    for path in sorted(cases_dir.glob("*.json")):
        data = load_case_file(path)
        cases[data["case_name"]] = data

    return cases



def case_filename_from_name(case_name):
    """
    Convert a case name to a safe JSON filename.
    """
    name = str(case_name).strip()
    if not name:
        name = "imported_case"

    safe_chars = []
    for ch in name:
        if ch.isalnum() or ch in ["_", "-"]:
            safe_chars.append(ch)
        else:
            safe_chars.append("_")

    filename = "".join(safe_chars).strip("_")
    if not filename:
        filename = "imported_case"

    return filename + ".json"


def save_case_file(case_data, cases_dir=None, overwrite=False):
    """
    Save a validated FUEL-X case JSON into the local cases directory.
    """
    validate_case(case_data)

    cases_dir = Path(_DEFAULT_CASES_DIR if cases_dir is None else cases_dir)
    cases_dir.mkdir(parents=True, exist_ok=True)

    filename = case_filename_from_name(case_data["case_name"])
    path = cases_dir / filename

    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Case file already exists: {path}. Enable overwrite to replace it."
        )

    data_to_save = dict(case_data)
    data_to_save.pop("_file", None)

    path.write_text(
        json.dumps(data_to_save, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    return path
