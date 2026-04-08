"""
Store pathing utilities, such as fetching files in the repository.
"""

import numpy as np
import pandas as pd
import fitsio
import astropy.io.fits as fits
import tensorflow as tf
import yaml

from pathlib import Path
from astropy.table import Table
from scipy.interpolate import interp1d
from astropy.stats import sigma_clip

from quasarnet.models import QuasarNET, custom_loss


def get_base_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def get_data_dir() -> Path:
    return get_base_dir() / "datasets"

def get_figures_dir() -> Path:
    return get_base_dir() / "figures"

def get_model_directory(model_index: int) -> Path:
    assert isinstance(model_index, int), "model_index must be an integer"
    return get_base_dir() / "models" / f"contrastive_{model_index}"


def get_redrock_dir() -> Path:
    return get_data_dir() / "rr"


def get_saved_split_paths(model_dir: Path) -> dict[str, Path]:
    """Return the parquet paths for saved zlbg train/validation/test splits.

    Parameters
    ----------
    model_dir : Path
        Directory containing the saved model artifacts.

    Returns
    -------
    dict[str, Path]
        Mapping from split name to parquet file path.
    """
    data_dir = model_dir / "data"
    return {
        "train": data_dir / "zlbg_train.parquet",
        "val": data_dir / "zlbg_val.parquet",
        "test": data_dir / "zlbg_test.parquet",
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
        raise ValueError(
            f"df is missing required columns: {sorted(missing_columns)}"
        )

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

def save_qnet_model(directory, model, loss_history, metadata, overwrite=False):
    qnet_model_fname = directory / "quasarnet.keras"
    qnet_history_fname = directory / "quasarnet_history.npz"
    qnet_config_fname = directory / "quasarnet_config.yaml"

    if qnet_model_fname.exists() is False or overwrite:
        tf.keras.models.save_model(model, qnet_model_fname)
        np.savez(qnet_history_fname, **loss_history.history)
        with open(qnet_config_fname, "w") as handle:
            yaml.safe_dump(
                metadata,
                handle,
            )
        print("Model saved to", qnet_model_fname)
        print("Training history saved to", qnet_history_fname)
        print("QuasarNET config saved to", qnet_config_fname)
    else:
        print("Model already exists at", qnet_model_fname)
        print("Loading model from", qnet_model_fname)
        return load_qnet_model(qnet_dir=directory)
        
def load_qnet_model(qnet_dir):
    model = tf.keras.models.load_model(
        qnet_dir / "quasarnet.keras",
        custom_objects={'custom_loss': custom_loss},
        safe_mode=False,
    )
    return model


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
    ## we can use defaults on l_min, l_max, dl since we only care about the ratios and not the spectra themselves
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


def resample_training_to_vi_ratios(
    df_train: pd.DataFrame,
    random_state: int = 4,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Downsample QSO and ELG objects in a training DataFrame to match VI ratios.

    Resampling is performed on unique TARGETIDs and all rows associated with the
    selected TARGETIDs are kept in the returned DataFrame.

    Parameters
    ----------
    df_train : pd.DataFrame
        Training split containing at least ``tids`` and ``gal_type`` columns.
    ingestor : LBGIngestor
        Ingestor used to read the VI sample and provide class semantics.
    depths : list[str] | None, optional
        Optional VI depths forwarded to ``request_sample``.
    random_state : int, optional
        Seed used for reproducible TARGETID resampling.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, float]]
        Resampled training DataFrame and a metadata dictionary summarizing the
        target and achieved ratios.
    """
    required_columns = {"tids", "gal_type"}
    missing_columns = required_columns - set(df_train.columns)
    if missing_columns:
        raise ValueError(
            f"df_train is missing required columns: {sorted(missing_columns)}"
        )

    target_ratios = get_vi_lbg_like_contaminant_ratios(
        filter_bad_unknown=True
    )
    unique_objects = df_train[["tids", "gal_type"]].drop_duplicates(subset="tids")

    is_lbg_like = unique_objects["gal_type"].isin(["LBG", "LBGEA", "LAE"])
    is_qso = unique_objects["gal_type"].eq("QSO")
    is_elg = unique_objects["gal_type"].eq("ELG")

    n_lbg_like = int(is_lbg_like.sum())
    if n_lbg_like == 0:
        raise ValueError("No LBG-like TARGETIDs found in the training DataFrame.")

    qso_tids = unique_objects.loc[is_qso, "tids"].to_numpy()
    elg_tids = unique_objects.loc[is_elg, "tids"].to_numpy()
    lbg_like_tids = unique_objects.loc[is_lbg_like, "tids"].to_numpy()

    rng = np.random.default_rng(random_state)
    n_qso_target = int(target_ratios["qso_to_lbg_like"] * n_lbg_like)
    assert n_qso_target < len(qso_tids), "Not enough QSO TARGETIDs to achieve the target ratio."
    assert n_qso_target > 0, "Target number of QSO is 0"
    n_elg_target = int(target_ratios["elg_to_lbg_like"] * n_lbg_like)
    assert n_elg_target < len(elg_tids), "Not enough ELG TARGETIDs to achieve the target ratio."
    assert n_elg_target > 0, "Target number of ELG is 0"

    selected_qso_tids = rng.choice(qso_tids, size=n_qso_target, replace=False)
    selected_elg_tids = rng.choice(elg_tids, size=n_elg_target, replace=False)
    selected_tids = np.concatenate([lbg_like_tids, selected_qso_tids, selected_elg_tids])
    resampled_df = df_train[df_train["tids"].isin(selected_tids)].copy()

    metadata = {
        **target_ratios,
        "random_state": random_state,
        "n_train_unique_lbg_like": n_lbg_like,
        "n_train_unique_qso_before": int(len(qso_tids)),
        "n_train_unique_elg_before": int(len(elg_tids)),
        "n_train_unique_qso_after": int(n_qso_target),
        "n_train_unique_elg_after": int(n_elg_target),
        "qso_to_lbg_like_after": n_qso_target / n_lbg_like,
        "elg_to_lbg_like_after": n_elg_target / n_lbg_like,
    }
    return resampled_df, metadata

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
        raise ValueError(
            f"train_config must contain the following keys: {missing_keys}"
        )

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
        new_df_train, resampling_metadata = resample_training_to_vi_ratios(
            new_df_train,
            random_state=random_state,
        )
        metadata["resampling_info"] = resampling_metadata

    if train_config["merge_val_with_train"]:
        new_df_train = pd.concat([new_df_train, new_df_val], ignore_index=True)
        new_df_val = new_df_val.iloc[0:0].copy()  # empty DataFrame with same columns as new_df_val

    metadata.update(
        {
            "n_train_final": int(len(new_df_train)),
            "n_val_final": int(len(new_df_val)),
            "n_test_final": int(len(new_df_test)),
        }
    )
    return new_df_train, new_df_val, new_df_test, metadata