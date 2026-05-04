"""
Single source of truth for spectral type lists, line catalogs,
and absorber wavelength dictionaries used across zlbg.
"""

LBG_LIKE_TYPES: tuple[str, ...] = ("LBG", "LBGEA", "LAE")
CONTAMINANT_TYPES: tuple[str, ...] = ("QSO", "ELG")
CONTRACTED_SPECTRA_TYPES: list[str] = ["UNKNOWN", "ELG", "QSO", "LBG", "BAD"]

DEFAULT_RUN_COLORS: list[str] = [
    "cornflowerblue",
    "crimson",
    "seagreen",
    "darkorange",
    "mediumpurple",
    "teal",
    "goldenrod",
    "hotpink",
]

CLASS_LABEL_ALIASES: dict[str, str] = {
    "ELG": "ELG",
    "GALAXY": "ELG",
    "QSO": "QSO",
    "LBG": "LBG",
    "LBGA": "LBG",
    "LAE": "LAE",
    "LBGSE": "LAE",
    "LBGEA": "LBGEA",
    "LBGME": "LBGEA",
}

METRIC_DEFINITIONS: dict[str, dict[str, tuple[str, ...]]] = {
    "default": {
        "good": LBG_LIKE_TYPES,
        "bad": CONTAMINANT_TYPES,
    },
    "exclude_lbg": {
        "good": ("LBGEA", "LAE"),
        "bad": ("LBG",) + CONTAMINANT_TYPES,
    },
    "no_lbg": {
        "good": ("LBGEA", "LAE"),
        "bad": CONTAMINANT_TYPES,
    },
}

DEFAULT_KNN_CONFIG: dict[str, object] = {
    "n_neighbors": 40,
    "weights": "distance",
    "metric": "cosine",
    "algorithm": "auto",
    "leaf_size": 30,
    "p": 2,
    "embed_layer": "repr",
}

DEFAULT_CLASSIFIER_CONFIG: dict[str, object] = {
    "epochs": 30,
    "batch_size": 256,
    "learning_rate": 1e-3,
    "early_stopping_patience": 8,
    "hidden_dims": [128, 64],
    "dropout": 0.3,
    "l2": 1e-4,
    # one of: "inverse_freq" (cap-clipped, current default),
    # "balanced" (sklearn-style, uncapped), "none" (no weighting)
    "class_weight_strategy": "inverse_freq",
    "class_weight_cap": 10.0,
    "embed_layer": "repr",
    # one of: "cross_entropy" (default) | "focal" (Lin et al. 2017,
    # focuses gradient on hard / minority examples).
    "loss_type": "cross_entropy",
    "focal_gamma": 2.0,
}

DEFAULT_CONTRASTIVE_TRAIN_CONFIG: dict[str, object] = {
    "epochs": 30,
    "batch_size": 512,
    "learning_rate": 2e-3,
    "early_stopping_patience": 8,
    "balanced_batches": False,
    "balanced_n_zbins": 8,
}

DEFAULT_QUASARNET_CONFIG: dict[str, object] = {
    "nb_boxes": 40,
    "epochs": 50,
    "batch_size": 64,
    "early_stopping_patience": 6,
}

# Stages of the contrastive (zlbg) backend that can be trained
# independently via ``scripts/train.py --train``. Order matches dependency:
# encoder -> {knn, classifier}.
ZLBG_TRAIN_STAGES: tuple[str, ...] = ("encoder", "knn", "classifier")

# Shared run definitions consumed by ``scripts/train.py`` (both zlbg and
# lbgnet backends). Each entry parameterises augmentation / VI-mimicking /
# val-merging behaviour for a single run name.
DEFAULT_SHARED_TRAINING_CONFIGS: dict[str, dict[str, object]] = {
    "aug": {
        "no_aug_train": False,
        "no_aug_val": False,
        "no_aug_test": True,
        "mimic_vi_densities": False,
        "mimic_vi_use_unique_tids": False,
        "merge_val_with_train": False,
        "random_state": 2048,
    },
    "aug_merge_val_with_train": {
        "no_aug_train": False,
        "no_aug_val": False,
        "no_aug_test": False,
        "mimic_vi_densities": False,
        "mimic_vi_use_unique_tids": False,
        "merge_val_with_train": True,
        "random_state": 2048,
    },
    "no_aug_merge_val_with_train": {
        "no_aug_train": True,
        "no_aug_val": True,
        "no_aug_test": True,
        "mimic_vi_densities": False,
        "mimic_vi_use_unique_tids": False,
        "merge_val_with_train": True,
        "random_state": 2048,
    },
    "no_aug_mimic_vi_merge_val_with_train": {
        "no_aug_train": True,
        "no_aug_val": True,
        "no_aug_test": True,
        "mimic_vi_densities": True,
        "mimic_vi_use_unique_tids": False,
        "merge_val_with_train": True,
        "random_state": 2048,
    },
    "no_aug": {
        "no_aug_train": True,
        "no_aug_val": True,
        "no_aug_test": True,
        "mimic_vi_densities": False,
        "mimic_vi_use_unique_tids": False,
        "merge_val_with_train": False,
        "random_state": 2048,
    },
}

# Human-readable plot labels for common run-name fragments.
RUN_LABEL_ALIASES: dict[str, str] = {
    "no_aug": "No z-aug",
    "aug": "Aug",
    "mimic_vi": "VI-matched",
    "merge_val_with_train": "No val",
}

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
