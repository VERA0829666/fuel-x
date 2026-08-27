"""
FUEL-X central configuration.
All software metadata is managed here.
"""

# ==================================================
# Basic metadata
# ==================================================

APP_NAME = "FUEL-X"

APP_FULL_NAME = "Fuel Element Unified eXplorer"

APP_VERSION = "v1.2.0"

# Backward-compatible alias
VERSION = APP_VERSION

APP_DESCRIPTION = (
    "A screening-level fuel element analysis framework for geometry "
    "asymmetry, gap/bond variation, thermal-risk and simplified "
    "thermo-mechanical assessment."
)

# Capability label shown in the FUEL-X user interface.
MODEL_LEVEL = "screening-level fuel element analysis framework"


def software_banner():
    return f"{APP_NAME} {APP_VERSION}\n{APP_FULL_NAME}"


def limitation_statement():
    return (
        f"{APP_NAME} is a {MODEL_LEVEL}.\n"
        "It is designed for geometry, gap, thermal-risk and simplified "
        "mechanics screening.\n"
        "It is not a replacement for full 3D finite-element fuel "
        "performance codes."
    )
