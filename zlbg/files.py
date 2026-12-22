"""
Store pathing utilities, such as fetching files in the repository.
"""

import logging
from pathlib import Path
from typing import Any

import fitsio
import numpy as np
import pandas as pd
import tensorflow as tf
import yaml
from quasarnet.models import custom_loss

from zlbg.constants import (
    LBG_LIKE_TYPES,
    CONTAMINANT_TYPES,
    CONTRACTED_SPECTRA_TYPES,
)

logger = logging.getLogger(__name__)


def get_base_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def get_zenodo_data_dir() -> Path:
    return get_base_dir() / "zenodo" / "data"


def get_datasets_dir() -> Path:
    return get_base_dir() / "datasets"


def get_figures_dir() -> Path:
    return get_base_dir() / "figures"


def get_data_dirs(data_run_name: str = "data_fiducial") -> dict[str, Path]:
    """Return parquet paths for train/validation/test splits in *data_run_name*.

    Parameters
    ----------
    data_run_name : str, optional
        Name of the sub-directory under ``data/`` to use.  Defaults to
        ``"data_fiducial"``.  The directory is created on first call if it
        does not already exist.

    Returns
    -------
    dict[str, Path]
        Mapping from split name to file path.
    """
    data_dir = get_base_dir() / "data" / data_run_name
    data_dir.mkdir(parents=True, exist_ok=True)
    return {
        "train": data_dir / "data_train.parquet",
        "val": data_dir / "data_val.parquet",
        "test": data_dir / "data_test.parquet",
        "ids_description": data_dir / "ids_description.npz",
        "ingestor": data_dir / "ingestor_config.yaml",
        "augmentation_config": data_dir / "augmentation_config.yaml",
        "ext_test": data_dir / "data_ext_test.parquet",
    }


def dataframe_to_split_arrays(
    df: pd.DataFrame,
    ingestor: "LBGIngestor",
    contract_labels: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert a split DataFrame into the standard array tuple.

    The returned order matches the convention used throughout the project:
    ``(tids, X, Y, z, is_aug, depth)``.

    Parameters
    ----------
    df : pd.DataFrame
        Split DataFrame containing the standard saved-split columns.
    ingestor : LBGIngestor
        Ingestor used to convert class labels into one-hot arrays.
    contract_labels : bool, optional
        Whether to contract labels to the QuasarNET label set.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        Tuple containing ``tids``, ``X``, ``Y``, ``z``, ``is_aug``, and ``depth``.
    """
    required_columns = {"tids", "spectra", "gal_type", "z", "is_aug", "depth"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"df is missing required columns: {sorted(missing_columns)}")

    tids = df["tids"].to_numpy()
    X = np.asarray(df["spectra"].tolist(), dtype=float)
    Y = ingestor.labels_to_one_hot(
        df["gal_type"].astype(str).to_list(),
        use_original_spectra_types=contract_labels,
    )
    if contract_labels:
        Y = ingestor.contract_labels(Y, update_ingestor=False)
    z = df["z"].to_numpy(dtype=float)
    is_aug = df["is_aug"].to_numpy(dtype=bool)
    depth = df["depth"].to_numpy()
    return tids, X, Y, z, is_aug, depth


def load_saved_split(
    split_path: Path | str,
    ingestor: "LBGIngestor | None" = None,
    contract_labels: bool = False,
    return_dataframe: bool = False,
) -> pd.DataFrame | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load a saved zlbg split from parquet.

    Parameters
    ----------
    split_path : Path | str
        Path to the parquet file containing the saved split.
    ingestor : LBGIngestor | None, optional
        Ingestor used to convert labels into one-hot form. Required unless
        ``return_dataframe`` is True.
    contract_labels : bool, optional
        Whether to contract the labels to the QuasarNET label set.
    return_dataframe : bool, optional
        If True, return the parquet content as a pandas DataFrame without any
        label conversion.

    Returns
    -------
    pandas.DataFrame or tuple[np.ndarray, ...]
        Either the raw DataFrame or the tuple ``(tids, X, Y, z, is_aug, depth)``.
    """
    df = pd.read_parquet(Path(split_path))
    if return_dataframe:
        return df

    if ingestor is None:
        raise ValueError("ingestor is required when return_dataframe is False")
    return dataframe_to_split_arrays(
        df,
        ingestor=ingestor,
        contract_labels=contract_labels,
    )


def get_qnet_model_path(qnet_dir: Path) -> Path:
    """Return the best-validation-epoch lbgNET model, or the last epoch for runs trained without a validation set."""
    best_path = qnet_dir / "quasarnet_best.keras"
    return best_path if best_path.exists() else qnet_dir / "quasarnet.keras"


def load_qnet_model(qnet_dir: Path) -> "tf.keras.Model":
    """Load the lbgNET model selected by :func:`get_qnet_model_path`."""
    return tf.keras.models.load_model(
        get_qnet_model_path(qnet_dir),
        custom_objects={"custom_loss": custom_loss},
        safe_mode=False,
    )


def get_vi_lbg_like_contaminant_ratios(
    filter_bad_unknown: bool = True,
) -> dict[str, float]:
    """Measure QSO and ELG ratios in the VI sample relative to LBG-like targets.

    The denominator is defined as the union of ``LBG``, ``LBGEA``, and ``LAE``
    objects on unique TARGETIDs. The VI sample is re-read each time using a
    ``VI_spectype`` ingestor so these ratios are not hardcoded.

    Parameters
    ----------
    depths : list[str] | None, optional
        Optional VI depths forwarded to ``request_sample``.
    filter_bad_unknown : bool, optional
        If True, remove bad and unknown VI objects before computing the ratios.

    Returns
    -------
    dict[str, float]
        Dictionary containing the QSO and ELG ratios relative to LBG-like
        targets, plus the underlying unique counts.
    """
    from zlbg.ingestor import LBGIngestor

    # we can use defaults on l_min, l_max, dl since we only care about the ratios and not the spectra themselves
    vi_ingestor = LBGIngestor(
        classification="VI_spectype",
    )
    tids_vi, _, Y_vi, _, _ = vi_ingestor.request_sample(sample="VI", depths=["max"])

    if filter_bad_unknown:
        mask_bad_unknown = vi_ingestor.which_type(
            Y_vi,
            types=["UNKNOWN", "BAD", "NOISE", "unknown", "bad"],
        )
        tids_vi = tids_vi[~mask_bad_unknown]
        Y_vi = Y_vi[~mask_bad_unknown]

    unique_indices = np.unique(tids_vi, return_index=True)[1]
    tids_vi_unique = tids_vi[unique_indices]
    Y_vi_unique = Y_vi[unique_indices]

    is_qso_vi = vi_ingestor.which_type(Y_vi_unique, types=["QSO"])
    is_elg_vi = vi_ingestor.which_type(Y_vi_unique, types=["ELG"])
    is_lbg_like_vi = vi_ingestor.which_type(Y_vi_unique, types=["LBG", "LBGEA", "LAE"])

    n_lbg_like = int(np.sum(is_lbg_like_vi))
    if n_lbg_like == 0:
        raise ValueError("No LBG-like objects found in the VI sample.")

    n_qso = int(np.sum(is_qso_vi))
    n_elg = int(np.sum(is_elg_vi))
    assert n_qso + n_elg + n_lbg_like == len(tids_vi_unique), "Miss-classified objects found in the VI sample."
    assert n_qso >= 0 and n_elg >= 0, "Negative counts found in the VI sample."
    return {
        "qso_to_lbg_like": n_qso / n_lbg_like,
        "elg_to_lbg_like": n_elg / n_lbg_like,
        "n_lbg_like": n_lbg_like,
        "n_qso": n_qso,
        "n_elg": n_elg,
        "n_total_unique": int(len(tids_vi_unique)),
    }


def get_target_contaminant_counts(
    n_lbg_like: int,
    qso_to_lbg_like: float,
    elg_to_lbg_like: float,
) -> dict[str, int | float]:
    """Convert contaminant-to-LBG-like ratios into integer target counts.

    Parameters
    ----------
    n_lbg_like : int
        Number of LBG-like reference objects.
    qso_to_lbg_like : float
        Desired QSO-to-LBG-like ratio.
    elg_to_lbg_like : float
        Desired ELG-to-LBG-like ratio.

    Returns
    -------
    dict[str, int | float]
        Integer target counts for QSOs and ELGs.
    """
    if n_lbg_like <= 0:
        raise ValueError("n_lbg_like must be strictly positive.")
    if qso_to_lbg_like < 0 or elg_to_lbg_like < 0:
        raise ValueError("Contaminant ratios must be non-negative.")

    n_qso_target = int(np.round(qso_to_lbg_like * n_lbg_like))
    n_elg_target = int(np.round(elg_to_lbg_like * n_lbg_like))
    return {
        "n_lbg_like": int(n_lbg_like),
        "n_qso_target": n_qso_target,
        "n_elg_target": n_elg_target,
        "qso_to_lbg_like": float(qso_to_lbg_like),
        "elg_to_lbg_like": float(elg_to_lbg_like),
    }


def _select_resampled_subset(
    df: pd.DataFrame,
    n_target: int,
    rng: np.random.Generator,
    use_unique_tids: bool,
) -> pd.DataFrame:
    """Select a resampled subset from a single-class candidate pool."""
    if n_target < 0:
        raise ValueError("n_target must be non-negative.")

    if use_unique_tids:
        candidate_df = df.drop_duplicates(subset="tids", keep="first").copy()
        assert candidate_df["tids"].is_unique, "Candidate pool should be unique on tids."
    else:
        candidate_df = df.copy()

    if n_target == 0:
        return candidate_df.iloc[0:0].copy()
    if n_target > len(candidate_df):
        raise ValueError(f"Requested {n_target} rows from a pool of {len(candidate_df)} candidates.")

    selected_indices = rng.choice(candidate_df.index.to_numpy(), size=n_target, replace=False)
    selected_df = candidate_df.loc[np.sort(selected_indices)].copy()
    if use_unique_tids:
        assert selected_df["tids"].is_unique, "Selected subset should be unique on tids."
    return selected_df


def resample_df_to_match_contaminant_ratios(
    df: pd.DataFrame,
    qso_to_lbg_like: float,
    elg_to_lbg_like: float,
    random_state: int = 4,
    use_unique_tids: bool = True,
) -> tuple[pd.DataFrame, dict[str, float | int | bool | str]]:
    """Resample QSO and ELG rows in a DataFrame to match target contaminant ratios.

    LBG-like rows are always kept. QSO and ELG rows are downsampled to the
    requested ratios relative to the LBG-like population.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing at least ``tids`` and ``gal_type`` columns.
    qso_to_lbg_like : float
        Desired QSO-to-LBG-like ratio.
    elg_to_lbg_like : float
        Desired ELG-to-LBG-like ratio.
    random_state : int, optional
        Seed used for reproducible resampling.
    use_unique_tids : bool, optional
        If True, deduplicate QSO and ELG pools on ``tids`` before resampling so
        the returned contaminant subset contains one spectrum per TARGETID. If
        False, resample directly over rows.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, float | int | bool | str]]
        Resampled DataFrame and metadata describing the achieved ratios.
    """
    required_columns = {"tids", "gal_type"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"df is missing required columns: {sorted(missing_columns)}")

    lbg_like_mask = df["gal_type"].isin(LBG_LIKE_TYPES)
    qso_mask = df["gal_type"].eq("QSO")
    elg_mask = df["gal_type"].eq("ELG")
    other_mask = ~(lbg_like_mask | qso_mask | elg_mask)
    if other_mask.any():
        unexpected_types = sorted(df.loc[other_mask, "gal_type"].astype(str).unique().tolist())
        raise ValueError(
            "resample_df_to_match_contaminant_ratios only supports "
            f"LBG-like, QSO, and ELG rows. Found: {unexpected_types}"
        )

    df_lbg_like = df.loc[lbg_like_mask].copy()
    df_qso = df.loc[qso_mask].copy()
    df_elg = df.loc[elg_mask].copy()
    if df_lbg_like.empty:
        raise ValueError("No LBG-like rows found in the input DataFrame.")

    count_basis = "unique_tids" if use_unique_tids else "rows"
    n_lbg_like = int(df_lbg_like["tids"].nunique() if use_unique_tids else len(df_lbg_like))
    target_counts = get_target_contaminant_counts(
        n_lbg_like=n_lbg_like,
        qso_to_lbg_like=qso_to_lbg_like,
        elg_to_lbg_like=elg_to_lbg_like,
    )

    rng = np.random.default_rng(random_state)
    selected_qso = _select_resampled_subset(
        df_qso,
        n_target=int(target_counts["n_qso_target"]),
        rng=rng,
        use_unique_tids=use_unique_tids,
    )
    selected_elg = _select_resampled_subset(
        df_elg,
        n_target=int(target_counts["n_elg_target"]),
        rng=rng,
        use_unique_tids=use_unique_tids,
    )

    resampled_df = pd.concat([df_lbg_like, selected_qso, selected_elg], axis=0)
    resampled_df = resampled_df.sort_index().reset_index(drop=True)

    if use_unique_tids:
        assert selected_qso["tids"].is_unique, "QSO subset must be unique on tids."
        assert selected_elg["tids"].is_unique, "ELG subset must be unique on tids."

    n_qso_after = int(selected_qso["tids"].nunique() if use_unique_tids else len(selected_qso))
    n_elg_after = int(selected_elg["tids"].nunique() if use_unique_tids else len(selected_elg))
    assert n_qso_after == int(target_counts["n_qso_target"]), "QSO target count mismatch."
    assert n_elg_after == int(target_counts["n_elg_target"]), "ELG target count mismatch."

    metadata = {
        **target_counts,
        "random_state": int(random_state),
        "use_unique_tids": bool(use_unique_tids),
        "count_basis": count_basis,
        "n_qso_available_rows": int(len(df_qso)),
        "n_elg_available_rows": int(len(df_elg)),
        "n_qso_available_unique": int(df_qso["tids"].nunique()),
        "n_elg_available_unique": int(df_elg["tids"].nunique()),
        "n_qso_after": n_qso_after,
        "n_elg_after": n_elg_after,
        "qso_to_lbg_like_after": n_qso_after / n_lbg_like,
        "elg_to_lbg_like_after": n_elg_after / n_lbg_like,
    }
    return resampled_df, metadata


def resample_df_to_vi_ratios(
    df: pd.DataFrame,
    random_state: int = 4,
    use_unique_tids: bool = True,
) -> tuple[pd.DataFrame, dict[str, float | int | bool | str]]:
    """Downsample QSO and ELG objects in a training DataFrame to match VI ratios.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing at least ``tids`` and ``gal_type`` columns.
    random_state : int, optional
        Seed used for reproducible TARGETID resampling.
    use_unique_tids : bool, optional
        If True, deduplicate contaminant pools on ``tids`` before resampling.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, float]]
        Resampled training DataFrame and a metadata dictionary summarizing the
        target and achieved ratios.
    """
    target_ratios = get_vi_lbg_like_contaminant_ratios(filter_bad_unknown=True)
    return resample_df_to_match_contaminant_ratios(
        df,
        qso_to_lbg_like=float(target_ratios["qso_to_lbg_like"]),
        elg_to_lbg_like=float(target_ratios["elg_to_lbg_like"]),
        random_state=random_state,
        use_unique_tids=use_unique_tids,
    )


def make_trainset_qnet(train_config, df_train, df_val, df_test, ingestor):
    """Build QuasarNET train/validation/test DataFrames from saved split DataFrames.

    This first pass supports per-split augmented-row filtering and optional
    training-set resampling to match the VI QSO/ELG densities.

    Parameters
    ----------
    train_config : dict
        Training configuration. Required keys are ``no_aug_train``,
        ``no_aug_val``, ``no_aug_test``, ``mimic_vi_densities``,
        ``merge_val_with_train``, and ``random_state``.
    df_train : pd.DataFrame
        Input training split.
    df_val : pd.DataFrame
        Input validation split.
    df_test : pd.DataFrame
        Input test split.
    ingestor : LBGIngestor
        Ingestor used for VI-based resampling.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float | int | bool]]
        Transformed train, validation, and test DataFrames plus metadata.
    """
    required_keys = [
        "no_aug_train",
        "no_aug_val",
        "no_aug_test",
        "mimic_vi_densities",
        "merge_val_with_train",
        "random_state",
    ]
    missing_keys = [key for key in required_keys if key not in train_config]
    if missing_keys:
        raise ValueError(f"train_config must contain the following keys: {missing_keys}")

    random_state = train_config["random_state"]
    if random_state is None:
        random_state = int(ingestor.rng.integers(0, 2**31 - 1))
    else:
        random_state = int(random_state)

    new_df_train = df_train.copy()
    new_df_val = df_val.copy()
    new_df_test = df_test.copy()

    metadata = {
        "n_train_before": int(len(new_df_train)),
        "n_val_before": int(len(new_df_val)),
        "n_test_before": int(len(new_df_test)),
        "no_aug_train": bool(train_config["no_aug_train"]),
        "no_aug_val": bool(train_config["no_aug_val"]),
        "no_aug_test": bool(train_config["no_aug_test"]),
        "mimic_vi_densities": bool(train_config["mimic_vi_densities"]),
        "mimic_vi_use_unique_tids": bool(train_config.get("mimic_vi_use_unique_tids", False)),
        "merge_val_with_train": bool(train_config["merge_val_with_train"]),
        "random_state": random_state,
        "resampling_info": None,
    }

    if train_config["no_aug_train"]:
        new_df_train = new_df_train[~new_df_train["is_aug"].astype(bool)].copy()
    if train_config["no_aug_val"]:
        new_df_val = new_df_val[~new_df_val["is_aug"].astype(bool)].copy()
    if train_config["no_aug_test"]:
        new_df_test = new_df_test[~new_df_test["is_aug"].astype(bool)].copy()

    metadata.update(
        {
            "n_train_after_no_aug": int(len(new_df_train)),
            "n_val_after_no_aug": int(len(new_df_val)),
            "n_test_after_no_aug": int(len(new_df_test)),
        }
    )

    if train_config["mimic_vi_densities"]:
        new_df_train, resampling_metadata = resample_df_to_vi_ratios(
            new_df_train,
            random_state=random_state,
            use_unique_tids=bool(train_config.get("mimic_vi_use_unique_tids", False)),
        )
        metadata["resampling_info"] = resampling_metadata

    if train_config["merge_val_with_train"]:
        new_df_train = pd.concat([new_df_train, new_df_val], ignore_index=True)
        new_df_val = new_df_val.iloc[0:0].copy()  # empty df with copied columns

    metadata.update(
        {
            "n_train_final": int(len(new_df_train)),
            "n_val_final": int(len(new_df_val)),
            "n_test_final": int(len(new_df_test)),
        }
    )
    return new_df_train, new_df_val, new_df_test, metadata


def get_saved_split_paths(data_dir: Path) -> dict[str, Path]:
    """Return a mapping from split name to its parquet path under *data_dir*."""
    return {
        "train": data_dir / "data_train.parquet",
        "val": data_dir / "data_val.parquet",
        "test": data_dir / "data_test.parquet",
    }


def load_experiment_config(model_dir: Path) -> dict[str, Any]:
    """Load the experiment training config from ``<model_dir>/training_config.yaml``.

    Run definitions are always taken from
    :data:`zlbg.constants.DEFAULT_SHARED_TRAINING_CONFIGS` — any ``runs``
    section in the YAML is ignored.  The YAML should only contain ``zlbg``
    and ``quasarnet`` hyperparameter sections.

    Parameters
    ----------
    model_dir : Path
        Root directory of the experiment.

    Returns
    -------
    dict[str, Any]
        Parsed YAML payload with ``runs`` populated from constants.
    """
    from zlbg.constants import DEFAULT_SHARED_TRAINING_CONFIGS

    config_path = Path(model_dir) / "training_config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(
            f"No training_config.yaml found in {model_dir}. " "Create one before running the training script."
        )
    with open(config_path, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh) or {}
    config["runs"] = DEFAULT_SHARED_TRAINING_CONFIGS
    return config


def ensure_serializable(value: Any) -> Any:
    """Convert numpy values and paths into YAML-safe Python objects."""
    if isinstance(value, dict):
        return {key: ensure_serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [ensure_serializable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def save_yaml(payload: dict[str, Any], output_path: Path) -> None:
    """Write a serialisable dictionary to YAML."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(ensure_serializable(payload), handle, sort_keys=False)


def save_split_frames(
    run_dir: Path,
    split_frames: dict[str, pd.DataFrame],
    nested: bool = True,
) -> None:
    """Persist split DataFrames either directly or under a local ``data/`` sub-dir."""
    data_dir = run_dir / "data" if nested else run_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    for split_name, frame in split_frames.items():
        output_path = data_dir / f"zlbg_{split_name}.parquet"
        frame.to_parquet(output_path, index=False)


def save_ids_description(
    ids_description: dict[str, np.ndarray],
    output_path: Path,
) -> None:
    """Save ``ids_description.npz``."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **ids_description)


def build_ids_description(
    base_ids_description: dict[str, Any],
    split_frames: dict[str, pd.DataFrame],
) -> dict[str, np.ndarray]:
    """Update the ids description with the transformed split memberships."""
    ids_description = {key: np.asarray(value) for key, value in base_ids_description.items()}
    for split_name, frame in split_frames.items():
        tids = frame["tids"].to_numpy()
        labels = frame["gal_type"].astype(str)
        ids_description[f"{split_name}_ids"] = np.unique(tids)
        ids_description[f"{split_name}_ids_lbg"] = np.unique(tids[labels.isin(LBG_LIKE_TYPES)])
        ids_description[f"{split_name}_ids_qso"] = np.unique(tids[labels.eq("QSO")])
        ids_description[f"{split_name}_ids_elg"] = np.unique(tids[labels.eq("ELG")])
    return ids_description


def load_source_artifacts(
    experiment_config: dict[str, Any] | None = None,
    data_dir: Path | None = None,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """Load dataset metadata from *data_dir*.

    Reads ingestor and augmentation configs from the given data directory.
    Model hyperparameters (``zlbg``, ``quasarnet``) come from the experiment
    config rather than the data directory — pass the result of
    :func:`load_experiment_config` as *experiment_config*.

    Parameters
    ----------
    experiment_config : dict | None
        Parsed ``training_config.yaml``.  When provided, its ``zlbg`` and
        ``quasarnet`` sections are merged into the returned *base_config*.
    data_dir : Path | None
        Directory containing the split parquet files and config YAMLs.
        Defaults to ``data/data_fiducial`` when None.

    Returns
    -------
    tuple[Path, dict, dict]
        ``(data_dir, base_config, ids_description)``.
    """
    if data_dir is None:
        data_dir = get_base_dir() / "data" / "data_fiducial"
    ingestor_path = data_dir / "ingestor_config.yaml"
    augmentation_path = data_dir / "augmentation_config.yaml"
    ids_path = data_dir / "ids_description.npz"

    if not ingestor_path.exists():
        raise FileNotFoundError(f"Missing ingestor config: {ingestor_path}")

    with open(ingestor_path, "r", encoding="utf-8") as handle:
        ingestor_config = yaml.safe_load(handle) or {}

    augmentation_config: dict[str, Any] = {}
    if augmentation_path.exists():
        with open(augmentation_path, "r", encoding="utf-8") as handle:
            augmentation_config = yaml.safe_load(handle) or {}

    cfg = experiment_config or {}
    base_config: dict[str, Any] = {
        "ingestor": ingestor_config,
        "augmentation": augmentation_config,
        "zlbg": cfg.get("zlbg", {}),
        "quasarnet": cfg.get("quasarnet", {}),
    }

    ids_description: dict[str, Any] = {}
    if ids_path.exists():
        with np.load(ids_path, allow_pickle=False) as npz:
            ids_description = {key: npz[key] for key in npz.files}

    return data_dir, base_config, ids_description


def copy_data_configs(data_dir: Path, model_dir: Path) -> None:
    """Copy ingestor and augmentation configs from *data_dir* into *model_dir*/data_configs/.

    Called by the training script so each model directory records the exact
    data configuration it was trained on.

    Parameters
    ----------
    data_dir : Path
        Source data directory (e.g. ``data/data_fiducial``).
    model_dir : Path
        Root of the model experiment directory.
    """
    import shutil

    dest_dir = Path(model_dir) / "data_configs"
    dest_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("ingestor_config.yaml", "augmentation_config.yaml"):
        src = Path(data_dir) / filename
        if src.exists():
            shutil.copy2(src, dest_dir / filename)


_FIBERMAP_COORD_COLS = [
    "TARGETID",
    "TARGET_RA",
    "TARGET_DEC",
    "PMRA",
    "PMDEC",
    "PARALLAX",
    "PLATE_RA",
    "PLATE_DEC",
]


def collect_tid_radec(
    fits_paths: list[Path | str],
    return_metadata: bool = False,
) -> "dict[int, tuple[float, float]] | dict[int, dict[str, Any]]":
    """Build a TID → coordinates mapping from the FIBERMAP of coadd FITS files.

    Parameters
    ----------
    fits_paths : list[Path | str]
        Paths to coadd FITS files.  Non-existent paths are silently skipped.
    return_metadata : bool, optional
        If False (default), return ``{TARGETID: (TARGET_RA, TARGET_DEC)}``.
        If True, return ``{TARGETID: dict}`` with all available coordinate
        columns: TARGET_RA, TARGET_DEC, PMRA, PMDEC, PARALLAX, PLATE_RA,
        PLATE_DEC.

    Returns
    -------
    dict[int, tuple[float, float]] or dict[int, dict[str, Any]]
        First occurrence of each TARGETID wins; duplicates across files are
        ignored.
    """
    out: dict = {}
    for path in fits_paths:
        if not Path(path).is_file():
            continue
        with fitsio.FITS(str(path)) as h:
            available = set(h["FIBERMAP"].get_colnames())
            cols = [c for c in _FIBERMAP_COORD_COLS if c in available]
            fm = h["FIBERMAP"].read(columns=cols)
        for row in fm:
            tid = int(row["TARGETID"])
            if tid in out:
                continue
            if return_metadata:
                out[tid] = {
                    c: (row[c].item() if hasattr(row[c], "item") else float(row[c])) for c in cols if c != "TARGETID"
                }
            else:
                out[tid] = (float(row["TARGET_RA"]), float(row["TARGET_DEC"]))
    return out


def collect_tid_radec_from_tile(
    prefix: str,
    suffix: str,
    return_metadata: bool = False,
) -> "dict[int, tuple[float, float]] | dict[int, dict[str, Any]]":
    """Collect TID coordinates from petals 0–9 of a tile-based coadd directory.

    Mirrors the ``read_one_tile_desi`` iteration pattern in the ingestor.
    """
    paths = [prefix + str(p) + suffix for p in range(10)]
    return collect_tid_radec(paths, return_metadata=return_metadata)


def collect_tid_radec_from_healpix(
    prefix: str,
    suffix: str,
    pixel_list: list[int],
    return_metadata: bool = False,
) -> "dict[int, tuple[float, float]] | dict[int, dict[str, Any]]":
    """Collect TID coordinates from healpix-indexed coadd files.

    Mirrors the ``read_pixels_desi`` iteration pattern in the ingestor.
    """
    paths = [prefix + str(px) + suffix for px in pixel_list]
    return collect_tid_radec(paths, return_metadata=return_metadata)


def load_saved_split_frames(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Load the canonical saved zlbg parquet splits as DataFrames."""
    split_paths = get_saved_split_paths(data_dir)
    split_frames: dict[str, pd.DataFrame] = {}
    for split_name, split_path in split_paths.items():
        if not split_path.exists():
            raise FileNotFoundError(f"Missing saved split for {split_name}: {split_path}")
        split_frames[split_name] = load_saved_split(split_path, return_dataframe=True)
    return split_frames
