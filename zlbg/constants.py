"""
Single source of truth for spectral type lists, line catalogs,
and absorber wavelength dictionaries used across zlbg.
"""

from typing import Literal, TypedDict


class MetricDefinition(TypedDict):
    """Definition of a named scalar metric built from classifier probabilities."""

    good: tuple[str, ...]
    bad: tuple[str, ...]
    score_mode: Literal[
        "max_times_inverse_max",
        "max_minus_max",
        "grouped_fraction",
        "sum_minus_max",
        "logsumexp_margin",
    ]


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

METRIC_DEFINITIONS: dict[str, MetricDefinition] = {
    "default": {
        "good": LBG_LIKE_TYPES,
        "bad": CONTAMINANT_TYPES,
        "score_mode": "grouped_fraction",
    },
    # "default_max_times_inverse_max": {
    #    "good": LBG_LIKE_TYPES,
    #    "bad": CONTAMINANT_TYPES,
    #    "score_mode": "max_times_inverse_max",
    # },
    # "exclude_lbg": {
    #    "good": ("LBGEA", "LAE"),
    #    "bad": ("LBG",) + CONTAMINANT_TYPES,
    #    "score_mode": "max_times_inverse_max",
    # },
    # "no_lbg": {
    #    "good": ("LBGEA", "LAE"),
    #    "bad": CONTAMINANT_TYPES,
    #    "score_mode": "max_times_inverse_max",
    # },
    # "default_max_minus_max": {
    #    "good": LBG_LIKE_TYPES,
    #    "bad": CONTAMINANT_TYPES,
    #    "score_mode": "max_minus_max",
    # },
    # "exclude_lbg_max_minus_max": {
    #    "good": ("LBGEA", "LAE"),
    #    "bad": ("LBG",) + CONTAMINANT_TYPES,
    #    "score_mode": "max_minus_max",
    # },
    # "no_lbg_max_minus_max": {
    #    "good": ("LBGEA", "LAE"),
    #    "bad": CONTAMINANT_TYPES,
    #    "score_mode": "max_minus_max",
    # },
    # "default_grouped_fraction": {
    #    "good": LBG_LIKE_TYPES,
    #    "bad": CONTAMINANT_TYPES,
    #    "score_mode": "grouped_fraction",
    # },
    # "exclude_lbg_grouped_fraction": {
    #    "good": ("LBGEA", "LAE"),
    #    "bad": ("LBG",) + CONTAMINANT_TYPES,
    #    "score_mode": "grouped_fraction",
    # },
    # "no_lbg_grouped_fraction": {
    #    "good": ("LBGEA", "LAE"),
    #    "bad": CONTAMINANT_TYPES,
    #    "score_mode": "grouped_fraction",
    # },
    # "sum_good_minus_max_bad": {
    #    "good": LBG_LIKE_TYPES,
    #    "bad": CONTAMINANT_TYPES,
    #    "score_mode": "sum_minus_max",
    # },
    # "logsumexp_margin": {
    #    "good": LBG_LIKE_TYPES,
    #    "bad": CONTAMINANT_TYPES,
    #    "score_mode": "logsumexp_margin",
    # },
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
    "batch_size": 512,
    "learning_rate": 1e-3,
    "early_stopping_patience": 10,
    "hidden_dims": [128, 64],
    "dropout": 0.3,
    "l2": 1e-4,
    # one of: "inverse_freq" (cap-clipped, current default),
    # "balanced" (uncapped), "none" (no weighting)
    "class_weight_strategy": "inverse_freq",
    "class_weight_cap": 10.0,
    "embed_layer": "repr",
    # one of: "cross_entropy" (Lin et al, 2017)
    "loss_type": "cross_entropy",
    "focal_gamma": 2.0,
}

DEFAULT_ZLBG_CONFIG: dict[str, object] = {
    "temperature": 0.3,
    "seed": 123,
    "reg_conv": 0.0,
    "proj_dim": 128,
    "epochs": 30,
    "batch_size": 512,
    "learning_rate": 1e-3,
    "early_stopping_patience": 10,
    "balanced_batches": True,
    "balanced_n_zbins": 10,
    "scale_z_by_1pz": True,
}

DEFAULT_QUASARNET_CONFIG: dict[str, object] = {
    "nb_boxes": 40,
    "epochs": 30,
    "batch_size": 64,
    "early_stopping_patience": 10,
    "seed": 123,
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

# Template written to stdout by ``python scripts/train.py --print-template``.
# Copy to <model_dir>/training_config.yaml and customise before training.
DEFAULT_TRAINING_CONFIG_TEMPLATE: dict = {
    "zlbg": {
        "temperature": 0.3,
        "seed": 74,
        "reg_conv": 0.0,
        "proj_dim": 128,
        "epochs": 30,
        "batch_size": 512,
        "learning_rate": 1e-3,
        "early_stopping_patience": 10,
        "balanced_batches": True,
        "balanced_n_zbins": 10,
        "sigma_z": 0.025,
        "scale_z_by_1pz": True,
        "relationships": [
            ["LBG", "LAE", 0.5],
            ["LBG", "LBGEA", 0.5],
            ["LAE", "LBGEA", 0.5],
        ],
        "classifier": {
            "epochs": 30,
            "batch_size": 512,
            "learning_rate": 1e-3,
            "early_stopping_patience": 10,
            "hidden_dims": [128, 64],
            "dropout": 0.3,
            "l2": 1e-4,
            "class_weight_strategy": "inverse_freq",
            "class_weight_cap": 10.0,
            "embed_layer": "repr",
            "loss_type": "cross_entropy",
            "focal_gamma": 2.0,
        },
        "knn": {
            "n_neighbors": 50,
            "weights": "distance",
            "metric": "cosine",
            "algorithm": "auto",
            "leaf_size": 30,
            "p": 2,
            "embed_layer": "repr",
        },
    },
    "quasarnet": {
        "nb_boxes": 40,
        "epochs": 30,
        "batch_size": 64,
        "early_stopping_patience": 10,
        "seed": 123,
    },
}

RUN_LABEL_ALIASES: dict[str, str] = {
    "aug": "Base",
    "aug_merge_val_with_train": "Base+Val",
    "no_aug": "Base (no z-aug)",
    "no_aug_merge_val_with_train": "Base+Val (no z-aug)",
    "no_aug_mimic_vi_merge_val_with_train": "VI-matched, No val",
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
