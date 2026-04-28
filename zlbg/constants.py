"""
Single source of truth for spectral type lists, line catalogs,
and absorber wavelength dictionaries used across zlbg.
"""

LBG_LIKE_TYPES: tuple[str, ...] = ("LBG", "LBGEA", "LAE")
CONTAMINANT_TYPES: tuple[str, ...] = ("QSO", "ELG")
CONTRACTED_SPECTRA_TYPES: list[str] = ["UNKNOWN", "ELG", "QSO", "LBG", "BAD"]

VI_SPECTYPE_TYPES: list[str] = [
    "UNKNOWN",
    "BAD",
    "ELG",
    "QSO",
    "LBG",
    "LBGEA",
    "LAE",
    "STAR",
]

VI_SPECTYPE_MAP: dict[str, str] = {
    "GALAXY": "ELG",
    "ELG": "ELG",
    "QSO": "QSO",
    "LBG": "LBG",
    "LAE": "LAE",
    "LBGEA": "LBGEA",
    "STAR": "STAR",
    "TBD": "UNKNOWN",
    "NOISE": "BAD",
    "WEAKCONT": "UNKNOWN",
}

VI_SPECTYPE_WITH_Z: list[str] = ["ELG", "GALAXY", "QSO", "LBG", "LAE", "LBGEA"]

VI_CLASS_MAP: dict[str, str] = {
    "UNKNOWN": "UNKNOWN",
    "ELG": "ELG",
    "QSO": "QSO",
    "LBG": "LBG",
    "BAD": "BAD",
}

VI_CLASS_WITH_Z: list[str] = ["ELG", "QSO", "LBG"]

TEMPLATE_ID_TO_INDEX: dict[str, list[int]] = {
    "LBG": [0],
    "LBGEA": [1, 2],
    "LAE": [3],
}

LBG_LINES: list[str] = [
    "LYB",
    "CIII(1175)",
    "SiII(1190)",
    "SiIII(1207)",
    "LYA",
    "LYA(em)",
    "SiII(1260)",
    "OI(1302)",
    "SiII(1304)",
    "CII(1335)",
    "SiIV(1394)",
    "SiIV(1403)",
    "SiII(1527)",
    "CIV(1548)",
    "AlII(1671)",
    "CIII(1909)",
]

ABSORBER_IGM: dict[str, float] = {
    "Halpha": 6562.8,
    "OIII(5007)": 5006.843,  # changed from QuasarNET value
    "OIII(4959)": 4958.911,  # changed from QuasarNET value
    "Hbeta": 4862.68,
    "OII(doublet)": 3726.032,
    "MgI(2853)": 2852.96,
    "MgII(2804)": 2803.5324,
    "MgII(2796)": 2796.3511,
    "FeII(2600)": 2600.1724835,
    "FeII(2587)": 2586.6495659,
    "MnII(2577)": 2576.877,
    "FeII(2383)": 2382.7641781,
    "FeII(2374)": 2374.4603294,
    "FeII(2344)": 2344.2129601,
    "CIII(1909)": 1908.734,
    "AlIII(1863)": 1862.79113,
    "AlIII(1855)": 1854.71829,
    "AlII(1671)": 1670.7886,
    "FeII(1608)": 1608.4511,
    "CIV(1551)": 1550.77845,
    "CIV(eff)": 1549.06,
    "CIV(1548)": 1548.2049,
    "SiII(1527)": 1526.70698,
    "SiIV(1403)": 1402.77291,
    "SiIV(1394)": 1393.76018,
    "CII(1335)": 1334.5323,
    "SiII(1304)": 1304.3702,
    "OI(1302)": 1302.1685,
    "SiII(1260)": 1260.4221,
    "NV(1243)": 1242.804,
    "NV(1239)": 1238.821,
    "LYA(em)": 1217.5,  # LBG line partially absorbed
    "LYA": 1215.67,
    "SiIII(1207)": 1206.500,
    "NI(1200)": 1200.0,
    "SiII(1193)": 1193.2897,
    "SiII(1190)": 1190.4158,
    "CIII(1175)": 1175.0,  # to be updated with exact value
    "OI(1039)": 1039.230,
    "OVI(1038)": 1037.613,
    "OVI(1032)": 1031.912,
    "LYB": 1025.72,
}
