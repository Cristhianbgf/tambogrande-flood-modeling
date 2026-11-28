"""Hydrologic helper formulas for the HEC-HMS inputs: time of concentration, reach lag, soil tables.

All formulas take SI inputs and return hours. Sources are quoted next to each function; the numbers
produced are first guesses for calibration, not results.
"""
from __future__ import annotations

import math

import numpy as np

FT_PER_M = 3.280839895


def kirpich_tc_h(length_m: float, slope_mm: float) -> float:
    """Kirpich (1940): tc [min] = 0.0195 L^0.77 S^-0.385, L in m, S in m/m. Returns hours."""
    return 0.0195 * length_m ** 0.77 * slope_mm ** -0.385 / 60.0


def temez_tc_h(length_km: float, slope_mm: float) -> float:
    """Temez (1978): tc [h] = 0.3 (L / S^0.25)^0.76, L in km, S in m/m."""
    return 0.3 * (length_km / slope_mm ** 0.25) ** 0.76


def scs_lag_h(length_m: float, basin_slope_pct: float, cn: float) -> float:
    """SCS (NRCS NEH-4 ch. 15) watershed lag [h] = L^0.8 (S+1)^0.7 / (1900 Y^0.5).

    L hydraulic length in feet, S = 1000/CN - 10 (inches), Y average land slope in percent.
    """
    s = 1000.0 / cn - 10.0
    return (length_m * FT_PER_M) ** 0.8 * (s + 1.0) ** 0.7 / (1900.0 * basin_slope_pct ** 0.5)


def scs_tc_h(length_m: float, basin_slope_pct: float, cn: float) -> float:
    """Tc from the SCS lag with tlag = 0.6 Tc (HEC-HMS Technical Reference Manual, ch. 6, Eq. 6-10)."""
    return scs_lag_h(length_m, basin_slope_pct, cn) / 0.6


def reach_lag_h(length_m: float, velocity_ms: float = 2.5) -> float:
    """Lag routing time [h] = reach length / assumed celerity."""
    return length_m / velocity_ms / 3600.0


# --- Soil texture ---------------------------------------------------------------------------------
def usda_texture(sand_pct: float, clay_pct: float) -> str:
    """USDA texture class from sand and clay percent (silt = 100 - sand - clay), after the USDA triangle."""
    sand, clay = sand_pct, clay_pct
    silt = 100.0 - sand - clay
    if silt + 1.5 * clay < 15:
        return "sand"
    if silt + 1.5 * clay >= 15 and silt + 2 * clay < 30:
        return "loamy sand"
    if (7 <= clay < 20 and sand > 52 and silt + 2 * clay >= 30) or             (clay < 7 and silt < 50 and silt + 2 * clay >= 30):
        return "sandy loam"
    if 7 <= clay < 27 and 28 <= silt < 50 and sand <= 52:
        return "loam"
    if (silt >= 50 and 12 <= clay < 27) or (50 <= silt < 80 and clay < 12):
        return "silt loam"
    if silt >= 80 and clay < 12:
        return "silt"
    if 20 <= clay < 35 and silt < 28 and sand > 45:
        return "sandy clay loam"
    if 27 <= clay < 40 and 20 < sand <= 45:
        return "clay loam"
    if 27 <= clay < 40 and sand <= 20:
        return "silty clay loam"
    if clay >= 35 and sand > 45:
        return "sandy clay"
    if clay >= 40 and silt >= 40:
        return "silty clay"
    return "clay"


# Green-Ampt hydraulic conductivity K [cm/h] by texture: Rawls, Brakensiek & Miller (1983), J. Hydraul.
# Eng. 109(1), Table 2, column 7 (values taken from Rawls et al., 1982). By their Eq. 6, K = Ks / 2, so
# the saturated conductivity is 2 K. Silt is not listed there and is not used (the silt class is mapped
# to silt loam, the closest listed class).
GREEN_AMPT_K_CM_H = {
    "sand": 11.78, "loamy sand": 2.99, "sandy loam": 1.09, "loam": 0.34, "silt loam": 0.65,
    "sandy clay loam": 0.15, "clay loam": 0.10, "silty clay loam": 0.10, "sandy clay": 0.06,
    "silty clay": 0.05, "clay": 0.03,
}

# Water content at field capacity (-33 kPa) and wilting point (-1500 kPa), m3/m3, by texture. Values as
# tabulated in Hydrol. Earth Syst. Sci. 22, 4935 (2018), Table 4 (Rawls-type texture means). The caption
# with the original citation could not be read in the downloaded file.
FIELD_CAPACITY = {
    "sand": 0.091, "loamy sand": 0.125, "sandy loam": 0.207, "silt loam": 0.330, "silt": 0.370,
    "loam": 0.270, "sandy clay loam": 0.255, "silty clay loam": 0.366, "clay loam": 0.318,
    "sandy clay": 0.339, "silty clay": 0.387, "clay": 0.396,
}
WILTING_POINT = {
    "sand": 0.033, "loamy sand": 0.055, "sandy loam": 0.095, "silt loam": 0.133, "silt": 0.110,
    "loam": 0.117, "sandy clay loam": 0.148, "silty clay loam": 0.208, "clay loam": 0.197,
    "sandy clay": 0.239, "silty clay": 0.250, "clay": 0.272,
}


def saturated_k_mm_h(texture: str) -> float:
    """Saturated hydraulic conductivity Ks = 2 K [mm/h] (Rawls et al. 1983, Eq. 6)."""
    tex = "silt loam" if texture == "silt" else texture
    return 2.0 * GREEN_AMPT_K_CM_H[tex] * 10.0


def available_water_mm(texture: str, depth_m: float = 0.5) -> float:
    """Available water capacity (field capacity - wilting point) times the root depth [mm]."""
    return (FIELD_CAPACITY[texture] - WILTING_POINT[texture]) * depth_m * 1000.0


def hydrologic_soil_group(texture: str) -> str:
    """Hydrologic soil group from texture (NRCS NEH-630 ch. 7 texture groupings)."""
    return {"sand": "A", "loamy sand": "A", "sandy loam": "B", "loam": "B", "silt loam": "B", "silt": "B",
            "sandy clay loam": "C", "clay loam": "D", "silty clay loam": "D", "sandy clay": "D",
            "silty clay": "D", "clay": "D"}[texture]


# Curve numbers, AMC II, from USDA TR-55 (1986) Table 2-2, per ESA WorldCover class. The mapping of
# land-cover class to a TR-55 cover type is a modelling choice (used only for the SCS lag estimate).
CN_TABLE = {  # class code: (cover used, {A, B, C, D})
    10: ("woods, fair", (36, 60, 73, 79)),
    20: ("brush, fair", (35, 56, 70, 77)),
    30: ("pasture/grassland, fair", (49, 69, 79, 84)),
    40: ("row crops, straight row, good", (67, 78, 85, 89)),
    50: ("residential 1/4 acre (38% impervious)", (61, 75, 83, 87)),
    60: ("desert shrub, fair", (55, 72, 81, 86)),
    70: ("impervious", (98, 98, 98, 98)),
    80: ("water (treated as impervious)", (98, 98, 98, 98)),
    90: ("water (treated as impervious)", (98, 98, 98, 98)),
    95: ("woods, fair", (36, 60, 73, 79)),
    100: ("desert shrub, fair", (55, 72, 81, 86)),
}


def composite_cn(class_fractions: dict[int, float], hsg: str) -> float:
    """Area-weighted CN for a WorldCover class histogram {code: fraction} and one soil group."""
    idx = "ABCD".index(hsg)
    tot = sum(class_fractions.values())
    return sum(f * CN_TABLE[c][1][idx] for c, f in class_fractions.items()) / tot


def mean_slope_pct(z: np.ndarray, dx_m: np.ndarray | float, dy_m: float) -> np.ndarray:
    """Slope magnitude in percent of an elevation grid with cell sizes dx (per row) and dy [m]."""
    gy, gx = np.gradient(z.astype(float), dy_m, axis=(0, 1))
    if isinstance(dx_m, np.ndarray):
        gx = np.gradient(z.astype(float), axis=1) / dx_m[:, None]
    return 100.0 * np.hypot(gx, gy)


def median3(a: float, b: float, c: float) -> float:
    return float(np.median([a, b, c]))


def cell_lengths_m(lat_deg: float, res_deg: float) -> tuple[float, float]:
    """East-west and north-south cell size [m] at a latitude (spherical-ellipsoid approximation)."""
    lat = math.radians(lat_deg)
    m_per_deg_lat = 111132.92 - 559.82 * math.cos(2 * lat) + 1.175 * math.cos(4 * lat)
    m_per_deg_lon = 111412.84 * math.cos(lat) - 93.5 * math.cos(3 * lat)
    return res_deg * m_per_deg_lon, res_deg * m_per_deg_lat


# Maximum canopy storage [mm] per WorldCover class. These are STARTING VALUES chosen by the modeller (order
# of magnitude of values quoted for vegetation interception); no source was checked, so calibration or a
# literature check should replace them.
CANOPY_MAX_STORAGE_MM = {10: 2.0, 20: 1.0, 30: 0.5, 40: 0.5, 50: 0.0, 60: 0.0, 70: 0.0, 80: 0.0, 90: 0.0,
                         95: 2.0, 100: 0.0}


def canopy_storage_mm(class_fractions: dict[int, float]) -> float:
    """Area-weighted maximum canopy storage for a WorldCover class histogram."""
    tot = sum(class_fractions.values())
    return sum(f * CANOPY_MAX_STORAGE_MM[c] for c, f in class_fractions.items()) / tot
