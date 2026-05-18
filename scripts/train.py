"""Training entrypoints for lbgnet and contrastive zlbg runs.

This module centralises the run-loop logic that previously lived in notebooks.
It reuses saved zlbg parquet splits and applies the same shared training
configuration variants to either backend while writing artefacts to the
structured experiment layout under ``data/data_{n}`` and
``models/model_{n}/{zlbg,lbgnet}``.

Usage
-----
    python scripts/train.py --backend zlbg --model-index 0
    python scripts/train.py --backend quasarnet --model-index 0 --data-number 1
    python scripts/train.py --backend both --model-index 0 --nproc 8
"""

from __future__ import annotations

import argparse
import copy
import logging
import multiprocessing
import os
import random
import shutil
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
import yaml

import zlbg.characteristics as zchar
import zlbg.contrastive as zcon
import zlbg.files as zfile
import zlbg.ingestor as zing
import zlbg.training as ztrain
from zlbg.constants import (
    DEFAULT_QUASARNET_CONFIG,
    DEFAULT_SHARED_TRAINING_CONFIGS,
    ZLBG_TRAIN_STAGES,
)

from quasarnet.io_lbg import objective
from quasarnet.models import QuasarNET, custom_loss


def get_logger(name: str, log_path: Path | None = None) -> logging.Logger:
    """Create a logger with stream and optional file handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def load_run_configs(config_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load shared run definitions from YAML or use the defaults."""
    if config_path is None:
        return copy.deepcopy(DEFAULT_SHARED_TRAINING_CONFIGS)

    with open(config_path, "r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}

    runs = loaded.get("runs", loaded)
    if not isinstance(runs, dict) or not runs:
        raise ValueError("Run configuration file must contain a non-empty mapping.")
    return runs


def filter_run_configs(
    run_configs: dict[str, dict[str, Any]],
    selected_runs: list[str] | None,
) -> dict[str, dict[str, Any]]:
    """Restrict the run mapping to an explicit subset."""
    if not selected_runs:
        return run_configs
    missing = [name for name in selected_runs if name not in run_configs]
    if missing:
        raise ValueError(f"Unknown run names: {missing}")
    return {name: copy.deepcopy(run_configs[name]) for name in selected_runs}


def seed_training(seed: int) -> None:
    """Seed Python, NumPy, and TensorFlow for deterministic training runs."""
    random.seed(seed)
    np.random.seed(seed)

    keras_utils = getattr(tf.keras, "utils", None)
    if keras_utils is not None and hasattr(keras_utils, "set_random_seed"):
        keras_utils.set_random_seed(seed)
    else:
        tf_random = getattr(tf, "random", None)
        if tf_random is not None and hasattr(tf_random, "set_seed"):
            tf_random.set_seed(seed)


def copy_data_configs_to_model_root(data_dir: Path, model_root: Path) -> None:
    """Copy data config YAML files into the model root directory."""
    model_root.mkdir(parents=True, exist_ok=True)
    for config_path in data_dir.glob("*config*.yaml"):
        shutil.copy2(config_path, model_root / config_path.name)


def assert_excluded_labels_absent(split_frames: dict[str, pd.DataFrame]) -> None:
    """Assert labels excluded from learning are absent from train and validation."""
    excluded_learning_labels = {"BAD", "UNKNOWN", "STAR"}
    learning_splits = {"train", "val"}
    found_labels = {
        split_name: sorted(set(frame["gal_type"].astype(str)) & excluded_learning_labels)
        for split_name, frame in split_frames.items()
        if split_name in learning_splits
    }
    found_labels = {key: values for key, values in found_labels.items() if values}
    assert not found_labels, f"Excluded labels found in learning splits: {found_labels}"


def train_contrastive_runs(
    model_index: int,
    data_number: int | None,
    run_configs: dict[str, dict[str, Any]],
    overwrite: bool = False,
    stages: tuple[str, ...] = ZLBG_TRAIN_STAGES,
) -> None:
    """Train contrastive variants using the shared run definitions.

    Both zlbg and lbgnet read from the **same** ``data/data_{n}`` parquet
    splits and apply identical augmentation / resampling logic via
    :func:`zlbg.files.make_trainset_qnet` so the training data is guaranteed
    to be consistent across backends for a given run name.
    """
    experiment_paths = zfile.get_experiment_paths(model_index, data_number)
    data_dir, base_config, base_ids_description = zfile.load_source_artifacts(data_number)
    base_split_frames = zfile.load_saved_split_frames(data_dir)
    zlbg_root = experiment_paths["zlbg_root"]
    zlbg_root.mkdir(parents=True, exist_ok=True)
    copy_data_configs_to_model_root(data_dir, experiment_paths["model_root"])

    for run_name, shared_train_config in run_configs.items():
        run_dir = zlbg_root / run_name
        log_path = run_dir / "training.log"
        run_logger = get_logger(f"zlbg.train.{model_index}.{run_name}", log_path)
        run_logger.info("Starting zlbg contrastive run '%s' (stages=%s)", run_name, stages)
        run_logger.info("Data directory: %s", data_dir)

        backend_dir = run_dir / "backend"
        training_dir = run_dir / "training"
        model_path = backend_dir / "model.keras"

        # -- prepare splits (same logic as lbgnet) --
        ingestor = zing.create_ingestor_from_config(base_config["ingestor"])
        df_train, df_val, df_test, split_metadata = zfile.make_trainset_qnet(
            train_config=shared_train_config,
            df_train=base_split_frames["train"],
            df_val=base_split_frames["val"],
            df_test=base_split_frames["test"],
            ingestor=ingestor,
        )
        split_frames = {"train": df_train, "val": df_val, "test": df_test}
        assert_excluded_labels_absent(split_frames)
        split_arrays = ztrain.build_split_arrays(
            split_frames,
            ingestor=ingestor,
            contract_labels=False,
        )

        _, X_train, Y_train, z_train, _, _ = split_arrays["train"]
        _, X_val, Y_val, z_val, _, _ = split_arrays["val"]
        _, X_test, Y_test, z_test, _, _ = split_arrays["test"]

        if len(X_train) == 0:
            raise ValueError(f"Run {run_name} produced an empty training split.")

        run_logger.info(
            "Split sizes -- train: %d, val: %d, test: %d",
            len(X_train),
            len(X_val),
            len(X_test),
        )

        merged_val = shared_train_config.get("merge_val_with_train", False)
        has_val = len(X_val) > 0 and not merged_val

        nbins = X_train.shape[1]
        run_config = ztrain.build_contrastive_training_config(
            base_config,
            shared_train_config,
        )
        run_config["split_metadata"] = split_metadata
        run_config["backend_metadata"] = {
            "experiment_index": model_index,
            "data_dir": str(data_dir),
            "model_root": str(experiment_paths["model_root"]),
            "backend_root": str(zlbg_root),
            "run_dir": str(run_dir),
        }

        train_config = run_config["train"]

        # ---------------- Stage: encoder ----------------
        contrastive: zcon.ContrastiveLearning | None = None
        if "encoder" in stages:
            if model_path.exists() and not overwrite:
                run_logger.info(
                    "Encoder %s already exists; loading instead of retraining " "(pass --overwrite to retrain).",
                    model_path,
                )
                encoder = tf.keras.models.load_model(model_path, safe_mode=False)
            else:
                seed_training(int(train_config["seed"]))
                encoder = zcon.twin_encoder(
                    input_shape=(nbins, 1),
                    reg_conv=float(train_config["reg_conv"]),
                    proj_dim=int(train_config["proj_dim"]),
                    verbosity=True,
                )
                contrastive = zcon.ContrastiveLearning(
                    model=encoder,
                    ingestor=ingestor,
                    temperature=float(train_config["temperature"]),
                    seed=int(train_config["seed"]),
                    logger=run_logger,
                )
                x_train_input = ztrain.get_model_input_array(encoder, X_train)
                x_val_input: np.ndarray | None = None
                if has_val:
                    x_val_input = ztrain.get_model_input_array(encoder, X_val)

                if not has_val:
                    run_logger.info("No validation set (merged into train). Training without validation.")
                run_logger.info(
                    "train config: %s",
                    {k: v for k, v in train_config.items()},
                )
                run_logger.info("Training contrastive encoder (%d bins)...", nbins)
                losses = contrastive.train(
                    x=x_train_input,
                    y=Y_train,
                    z=z_train,
                    x_val=x_val_input,
                    y_val=Y_val if has_val else None,
                    z_val=z_val if has_val else None,
                    epochs=int(train_config["epochs"]),
                    batch_size=int(train_config["batch_size"]),
                    learning_rate=float(train_config["learning_rate"]),
                    early_stopping_patience=int(train_config["early_stopping_patience"]),
                    weight_matrix=train_config.get("weight_matrix"),
                    delta_z=train_config.get("delta_z"),
                    sigma_z=train_config.get("sigma_z"),
                    balanced_batches=bool(train_config["balanced_batches"]),
                    balanced_n_zbins=int(train_config["balanced_n_zbins"]),
                    verbosity=True,
                    diagnostics_dir=run_dir / "figures" / "training",
                )

                # -- save encoder artefacts --
                backend_dir.mkdir(parents=True, exist_ok=True)
                training_dir.mkdir(parents=True, exist_ok=True)
                tf.keras.models.save_model(contrastive.model, model_path, overwrite=True)
                np.savez(training_dir / "training_losses.npz", **losses)
                zfile.save_yaml(run_config, training_dir / "training_config.yaml")
                zfile.save_ids_description(
                    zfile.build_ids_description(base_ids_description, split_frames),
                    training_dir / "ids_description.npz",
                )
                data_info = ztrain.build_data_info(
                    data_dir,
                    data_number,
                    split_frames,
                    shared_train_config,
                    split_metadata,
                )
                zfile.save_yaml(data_info, training_dir / "data_info.yaml")
                run_logger.info("Saved contrastive encoder to %s", model_path)

                figures_dir = run_dir / "figures"
                zchar.plot_training_summary(
                    split_frames=split_frames,
                    losses=losses,
                    run_name=f"zlbg / {run_name}",
                    save_path=figures_dir / "training_summary.png",
                )
                plt.close("all")
                run_logger.info("Saved diagnostic figures to %s", figures_dir)
        else:
            # Encoder stage skipped; load it from disk for downstream heads.
            assert model_path.exists(), (
                f"Cannot train downstream heads for run {run_name!r}: encoder "
                f"{model_path} does not exist. Train the encoder first."
            )
            run_logger.info("Loading existing encoder from %s", model_path)
            encoder = tf.keras.models.load_model(model_path, safe_mode=False)

        # ---------------- Stage: knn ----------------
        if "knn" in stages:
            ztrain.train_knn_regressors(
                model=encoder,
                ingestor=ingestor,
                train_arrays=split_arrays["train"],
                run_dir=run_dir / "redshifts",
                run_logger=run_logger,
                knn_config=train_config.get("knn"),
            )
        else:
            run_logger.info("Skipping KNN stage (not in --train).")

        # ---------------- Stage: classifier ----------------
        if "classifier" in stages:
            val_arrays = split_arrays["val"] if has_val else None
            ztrain.train_embedding_classifier(
                model=encoder,
                ingestor=ingestor,
                train_arrays=split_arrays["train"],
                val_arrays=val_arrays,
                test_arrays=split_arrays["test"],
                run_dir=run_dir / "classifier",
                run_logger=run_logger,
                classifier_config=train_config.get("classifier"),
            )
        else:
            run_logger.info("Skipping classifier stage (not in --train).")

        run_logger.info("Finished zlbg contrastive run '%s'", run_name)


def train_quasarnet_runs(
    model_index: int,
    data_number: int | None,
    run_configs: dict[str, dict[str, Any]],
    overwrite: bool = False,
) -> None:
    """Train lbgnet variants using the shared run definitions.

    Uses the **same** ``make_trainset_qnet`` call as the contrastive loop to
    guarantee identical training splits for a given run name and data number.
    """
    experiment_paths = zfile.get_experiment_paths(model_index, data_number)
    data_dir, base_config, _ = zfile.load_source_artifacts(data_number)
    base_split_frames = zfile.load_saved_split_frames(data_dir)
    lbgnet_root = experiment_paths["lbgnet_root"]
    lbgnet_root.mkdir(parents=True, exist_ok=True)
    copy_data_configs_to_model_root(data_dir, experiment_paths["model_root"])

    qnet_cfg = base_config.get("quasarnet", {})
    nb_boxes = int(qnet_cfg.get("nb_boxes", DEFAULT_QUASARNET_CONFIG["nb_boxes"]))
    qnet_epochs = int(qnet_cfg.get("epochs", DEFAULT_QUASARNET_CONFIG["epochs"]))
    qnet_batch_size = int(qnet_cfg.get("batch_size", DEFAULT_QUASARNET_CONFIG["batch_size"]))
    qnet_es_patience = int(
        qnet_cfg.get(
            "early_stopping_patience",
            DEFAULT_QUASARNET_CONFIG["early_stopping_patience"],
        )
    )
    qnet_seed = int(qnet_cfg.get("seed", DEFAULT_QUASARNET_CONFIG["seed"]))

    for run_name, shared_train_config in run_configs.items():
        run_dir = lbgnet_root / run_name
        log_path = run_dir / "training.log"
        run_logger = get_logger(f"zlbg.lbgnet.{model_index}.{run_name}", log_path)
        run_logger.info("Starting lbgnet run '%s'", run_name)
        run_logger.info("Data directory: %s", data_dir)

        seed_training(qnet_seed)
        run_logger.info("QuasarNET seed: %d", qnet_seed)

        backend_dir = run_dir / "backend"
        training_dir = run_dir / "training"
        model_path = backend_dir / "quasarnet.keras"
        best_model_path = backend_dir / "quasarnet_best.keras"
        if model_path.exists() and not overwrite:
            run_logger.info("Skipping %s -- %s already exists.", run_name, model_path)
            continue

        # -- prepare splits (same logic as contrastive) --
        run_ingestor = zing.create_ingestor_from_config(base_config["ingestor"])
        run_lines = run_ingestor.lbg_lines
        df_train, df_val, df_test, split_metadata = zfile.make_trainset_qnet(
            train_config=shared_train_config,
            df_train=base_split_frames["train"],
            df_val=base_split_frames["val"],
            df_test=base_split_frames["test"],
            ingestor=run_ingestor,
        )
        split_frames = {"train": df_train, "val": df_val, "test": df_test}
        assert_excluded_labels_absent(split_frames)
        split_arrays = ztrain.build_split_arrays(
            split_frames,
            ingestor=run_ingestor,
            contract_labels=True,
        )
        ztrain.maybe_contract_ingestor(run_ingestor, contract_labels=True)

        _, X_train, Y_train, z_train, _, _ = split_arrays["train"]
        if len(X_train) == 0:
            raise ValueError(f"Run {run_name} produced an empty training split.")

        _, X_val, Y_val, z_val, _, _ = split_arrays["val"]
        _, X_test, Y_test, z_test, _, _ = split_arrays["test"]
        merged_val = shared_train_config.get("merge_val_with_train", False)
        has_val = len(X_val) > 0 and not merged_val

        run_logger.info(
            "Split sizes -- train: %d, val: %d, test: %d | bins=%d | lines=%s",
            len(X_train),
            len(X_val),
            len(X_test),
            X_train.shape[1],
            list(run_lines),
        )

        model = QuasarNET(
            (X_train.shape[1], 1),
            nlines=len(run_lines),
            boxes=nb_boxes,
        )
        model.compile(
            optimizer=tf.keras.optimizers.Adam(),
            loss=[custom_loss] * len(run_lines),
        )

        objective_model, sample_weight = objective(
            z_train,
            Y_train,
            lines=run_lines,
            nboxes=nb_boxes,
        )
        validation_data = None
        callbacks_list: list = []
        if has_val:
            val_objective, _ = objective(
                z_val,
                Y_val,
                lines=run_lines,
                nboxes=nb_boxes,
            )
            validation_data = (X_val[:, :, None], val_objective)
            run_logger.info(
                "Using validation set: %d spectra | checkpoint=%s | early_stopping(patience=%d)",
                len(X_val),
                best_model_path.name,
                qnet_es_patience,
            )
            backend_dir.mkdir(parents=True, exist_ok=True)
            callbacks_list.append(
                tf.keras.callbacks.ModelCheckpoint(
                    filepath=str(best_model_path),
                    monitor="val_loss",
                    save_best_only=True,
                    save_weights_only=False,
                    verbose=1,
                )
            )
            callbacks_list.append(
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=qnet_es_patience,
                    restore_best_weights=False,
                    verbose=1,
                )
            )
        else:
            run_logger.info("No validation set (merged into train or empty). Training without validation.")
        run_logger.info(
            "quasarnet config: nb_boxes=%d, epochs=%d, batch_size=%d, es_patience=%d",
            nb_boxes,
            qnet_epochs,
            qnet_batch_size,
            qnet_es_patience,
        )
        run_logger.info(
            "Training QuasarNET (epochs=%d, batch=%d)...",
            qnet_epochs,
            qnet_batch_size,
        )
        loss_history = model.fit(
            X_train[:, :, None],
            objective_model,
            epochs=qnet_epochs,
            batch_size=qnet_batch_size,
            sample_weight=sample_weight,
            validation_data=validation_data,
            callbacks=callbacks_list,
            verbose=1,
        )

        n_epochs_run = len(loss_history.history.get("loss", []))
        final_train_loss = float(loss_history.history["loss"][-1])
        best_epoch: int | None = None
        if has_val and "val_loss" in loss_history.history:
            val_losses = loss_history.history["val_loss"]
            final_val_loss = float(val_losses[-1])
            best_epoch = int(np.argmin(val_losses)) + 1
            run_logger.info(
                "Training stopped after %d/%d epochs; final loss=%.4f; "
                "final val_loss=%.4f; best val_loss=%.4f at epoch %d",
                n_epochs_run,
                qnet_epochs,
                final_train_loss,
                final_val_loss,
                float(min(val_losses)),
                best_epoch,
            )
        else:
            run_logger.info(
                "Training completed: %d/%d epochs; final loss=%.4f.",
                n_epochs_run,
                qnet_epochs,
                final_train_loss,
            )

        metadata = {
            "backend": "lbgnet",
            "experiment_index": model_index,
            "data_dir": str(data_dir),
            "model_root": str(experiment_paths["model_root"]),
            "backend_root": str(lbgnet_root),
            "run_name": run_name,
            "shared_train_config": copy.deepcopy(shared_train_config),
            "split_metadata": split_metadata,
            "contract_labels": True,
            "nb_boxes": nb_boxes,
            "epochs": qnet_epochs,
            "batch_size": qnet_batch_size,
            "early_stopping_patience": qnet_es_patience,
            "seed": qnet_seed,
            "epochs_run": n_epochs_run,
            "best_epoch": best_epoch,
        }

        backend_dir.mkdir(parents=True, exist_ok=True)
        training_dir.mkdir(parents=True, exist_ok=True)
        tf.keras.models.save_model(model, model_path, overwrite=True)
        np.savez(backend_dir / "quasarnet_history.npz", **loss_history.history)
        zfile.save_yaml(metadata, training_dir / "quasarnet_config.yaml")
        data_info = ztrain.build_data_info(
            data_dir,
            data_number,
            split_frames,
            shared_train_config,
            split_metadata,
        )
        zfile.save_yaml(data_info, training_dir / "data_info.yaml")

        figures_dir = run_dir / "figures"
        qnet_losses = {
            "train_loss": loss_history.history.get("loss", []),
        }
        zchar.plot_training_summary(
            split_frames=split_frames,
            losses=qnet_losses,
            run_name=f"lbgnet / {run_name}",
            save_path=figures_dir / "training_summary.png",
        )
        plt.close("all")
        run_logger.info("Finished lbgnet run '%s'", run_name)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Train lbgnet or zlbg variants from saved zlbg splits.",
    )
    parser.add_argument(
        "--backend",
        choices=["quasarnet", "zlbg", "both"],
        required=True,
        help="Which backend to train.",
    )
    parser.add_argument(
        "--model-index",
        type=int,
        required=True,
        help="Shared experiment index (models/model_{n}).",
    )
    parser.add_argument(
        "--data-number",
        type=int,
        default=None,
        help=("Data split index (data/data_{n}). " "Omit to use the fiducial split (data/data_fiducial)."),
    )
    parser.add_argument(
        "--run-name",
        nargs="+",
        dest="run_names",
        default=None,
        help=("Restrict training to one or more explicit run names " "(space-separated, e.g. --run-name aug no_aug)."),
    )
    parser.add_argument(
        "--training-config-file",
        type=Path,
        default=None,
        help="Optional YAML file with shared run definitions.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing artefacts instead of skipping completed runs.",
    )
    parser.add_argument(
        "--train",
        nargs="+",
        choices=list(ZLBG_TRAIN_STAGES),
        default=list(ZLBG_TRAIN_STAGES),
        help=(
            "Which zlbg sub-stages to train (any subset of "
            "encoder/knn/classifier). Defaults to all three. Stages other "
            "than 'encoder' require an existing encoder on disk."
        ),
    )
    parser.add_argument(
        "--nproc",
        type=int,
        default=None,
        help=("Number of threads for TF inter/intra-op parallelism. " "Defaults to system CPU count."),
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU-only execution (sets CUDA_VISIBLE_DEVICES=-1).",
    )
    return parser


def configure_threading(nproc: int | None, cpu_only: bool = False) -> int:
    """Set TensorFlow threading and return the effective thread count."""
    if cpu_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if nproc is None:
        nproc = multiprocessing.cpu_count()
    tf.config.threading.set_intra_op_parallelism_threads(nproc)
    tf.config.threading.set_inter_op_parallelism_threads(nproc)
    os.environ["OMP_NUM_THREADS"] = str(nproc)
    return nproc


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    nproc = configure_threading(args.nproc, cpu_only=args.cpu)
    root_logger = get_logger("zlbg.train")
    root_logger.info(
        "Backend: %s  |  model-index: %d  |  nproc: %d  |  cpu-only: %s",
        args.backend,
        args.model_index,
        nproc,
        args.cpu,
    )
    if args.data_number is not None:
        root_logger.info("Using data split: data/data_%d", args.data_number)
        if args.data_number != args.model_index:
            root_logger.warning(
                "data-number (%d) differs from model-index (%d); reading inputs from "
                "data/data_%d but writing outputs under models/model_%d.",
                args.data_number,
                args.model_index,
                args.data_number,
                args.model_index,
            )
    else:
        root_logger.info("Using fiducial data split: data/data_fiducial")

    run_configs = filter_run_configs(
        load_run_configs(args.training_config_file),
        args.run_names,
    )
    root_logger.info("Run configs: %s", list(run_configs.keys()))

    if args.backend in {"zlbg", "both"}:
        train_contrastive_runs(
            model_index=args.model_index,
            data_number=args.data_number,
            run_configs=run_configs,
            overwrite=args.overwrite,
            stages=tuple(args.train),
        )

    if args.backend in {"quasarnet", "both"}:
        train_quasarnet_runs(
            model_index=args.model_index,
            data_number=args.data_number,
            run_configs=run_configs,
            overwrite=args.overwrite,
        )

    root_logger.info("All runs completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
