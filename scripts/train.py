"""Train zlbg (contrastive) or lbgnet (QuasarNET) from a dataset directory.

The experiment directory (--model-dir) must contain a training_config.yaml with
zlbg and quasarnet hyperparameter sections.  Run definitions (aug / no_aug / …)
are loaded from the global configs/runs_config.yaml and do not need to be
repeated in the model-specific file.  Print a blank template with --print-template.

Data is read from data/data_fiducial by default — populated once by running
notebooks 1_training_set.ipynb and 2_test_set.ipynb.  Pass --data NAME
to use a different sub-directory under data/ (e.g. data_dl2A).

Config files from the data directory are copied into models/model_name/data_configs/
so each experiment records the exact data configuration it was trained on.

Examples
--------
  python scripts/train.py --model-dir models/fiducial --run aug
  python scripts/train.py --model-dir models/fiducial --run aug aug_merge_val_with_train --backend both
  python scripts/train.py --model-dir models/fiducial --run aug --train knn classifier
  python scripts/train.py --model-dir models/fiducial --run aug --data data_dl2A
  python scripts/train.py --print-template
"""

from __future__ import annotations

import argparse
import copy
import logging
import multiprocessing
import os
import random
import textwrap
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
    DEFAULT_TRAINING_CONFIG_TEMPLATE,
    ZLBG_TRAIN_STAGES,
)
from quasarnet.io_lbg import objective
from quasarnet.models import QuasarNET, custom_loss

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def get_logger(name: str, log_path: Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        return logger
    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def _log_config(logger: logging.Logger, label: str, cfg: dict) -> None:
    """Log a config dict as indented YAML under a header line."""
    rendered = yaml.dump(cfg, default_flow_style=False, sort_keys=False).rstrip()
    logger.info("%s:\n%s", label, textwrap.indent(rendered, "    "))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def seed_training(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    keras_utils = getattr(tf.keras, "utils", None)
    if keras_utils is not None and hasattr(keras_utils, "set_random_seed"):
        keras_utils.set_random_seed(seed)
    else:
        tf_random = getattr(tf, "random", None)
        if tf_random is not None and hasattr(tf_random, "set_seed"):
            tf_random.set_seed(seed)


def assert_excluded_labels_absent(split_frames: dict[str, pd.DataFrame]) -> None:
    excluded = {"BAD", "UNKNOWN", "STAR"}
    found = {
        split: sorted(set(frame["gal_type"].astype(str)) & excluded)
        for split, frame in split_frames.items()
        if split in {"train", "val"}
    }
    found = {k: v for k, v in found.items() if v}
    assert not found, f"Excluded labels found in learning splits: {found}"


def _verify_shared_train_config(cfg: dict, split_frames: dict, run_name: str) -> None:
    """Assert that the split frames are consistent with the shared_train_config flags."""
    train_df = split_frames["train"]
    val_df = split_frames["val"]

    no_aug_train = bool(cfg.get("no_aug_train", False))
    no_aug_val = bool(cfg.get("no_aug_val", False))
    merge_val = bool(cfg.get("merge_val_with_train", False))

    if no_aug_train and "is_aug" in train_df.columns:
        n_aug_in_train = int(train_df["is_aug"].astype(bool).sum())
        assert (
            n_aug_in_train == 0
        ), f"[{run_name}] no_aug_train=True but {n_aug_in_train} augmented rows remain in train."
    if no_aug_val and "is_aug" in val_df.columns and len(val_df) > 0:
        n_aug_in_val = int(val_df["is_aug"].astype(bool).sum())
        assert n_aug_in_val == 0, f"[{run_name}] no_aug_val=True but {n_aug_in_val} augmented rows remain in val."
    if merge_val:
        assert len(val_df) == 0, f"[{run_name}] merge_val_with_train=True but val split has {len(val_df)} rows."


def _verify_zlbg_train_config(cfg: dict, run_name: str) -> None:
    """Assert logical consistency of the resolved zlbg training config."""
    sigma_z = cfg.get("sigma_z")
    delta_z = cfg.get("delta_z")
    scale_by_1pz = bool(cfg.get("scale_z_by_1pz", False))

    assert not (
        sigma_z is not None and delta_z is not None
    ), f"[{run_name}] Both sigma_z and delta_z are set — only one may be used."
    if scale_by_1pz:
        assert (
            sigma_z is not None or delta_z is not None
        ), f"[{run_name}] scale_z_by_1pz=True requires sigma_z or delta_z to be set."

    assert int(cfg.get("epochs", 0)) > 0, f"[{run_name}] epochs must be > 0."
    assert int(cfg.get("batch_size", 0)) > 0, f"[{run_name}] batch_size must be > 0."
    assert float(cfg.get("temperature", 0)) > 0, f"[{run_name}] temperature must be > 0."
    assert int(cfg.get("proj_dim", 0)) > 0, f"[{run_name}] proj_dim must be > 0."


# ---------------------------------------------------------------------------
# Training — zlbg
# ---------------------------------------------------------------------------


def train_contrastive_run(
    model_dir: Path,
    run_name: str,
    shared_train_config: dict[str, Any],
    base_config: dict[str, Any],
    data_dir: Path,
    base_ids_description: dict[str, Any],
    base_split_frames: dict[str, pd.DataFrame],
    overwrite: bool = False,
    stages: tuple[str, ...] = ZLBG_TRAIN_STAGES,
) -> None:
    run_dir = model_dir / "zlbg" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    run_logger = get_logger(f"zlbg.train.{run_name}", run_dir / "training.log")
    run_logger.info("=== zlbg run '%s' — stages=%s ===", run_name, list(stages))
    run_logger.info("model_dir : %s", model_dir)
    run_logger.info("data_dir  : %s", data_dir)
    _log_config(run_logger, "shared_train_config", shared_train_config)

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
    _verify_shared_train_config(shared_train_config, split_frames, run_name)
    split_arrays = ztrain.build_split_arrays(split_frames, ingestor=ingestor, contract_labels=False)

    _, X_train, Y_train, z_train, _, _ = split_arrays["train"]
    _, X_val, Y_val, z_val, _, _ = split_arrays["val"]
    _, X_test, _, _, _, _ = split_arrays["test"]

    if len(X_train) == 0:
        raise ValueError(f"Run '{run_name}' produced an empty training split.")

    merged_val = shared_train_config.get("merge_val_with_train", False)
    has_val = len(X_val) > 0 and not merged_val
    run_logger.info(
        "Splits — train: %d, val: %d, test: %d  (has_val=%s)",
        len(X_train),
        len(X_val),
        len(X_test),
        has_val,
    )

    run_config = ztrain.build_contrastive_training_config(base_config, shared_train_config)
    run_config["split_metadata"] = split_metadata
    run_config["backend_metadata"] = {
        "model_dir": str(model_dir),
        "run_dir": str(run_dir),
        "data_dir": str(data_dir),
    }
    train_config = run_config["train"]
    _verify_zlbg_train_config(train_config, run_name)

    # Log the full resolved training config so the user can verify what will run
    loggable = {k: v for k, v in train_config.items() if k != "weight_matrix"}
    _log_config(run_logger, "zlbg train_config (excluding weight_matrix)", loggable)
    _log_config(run_logger, "ingestor_config", base_config["ingestor"])

    backend_dir = run_dir / "backend"
    training_dir = run_dir / "training"
    model_path = backend_dir / "model.keras"

    # ---- encoder ----
    if "encoder" in stages:
        if model_path.exists() and not overwrite:
            run_logger.info("Encoder already exists; loading (pass --overwrite to retrain).")
            encoder = tf.keras.models.load_model(model_path, safe_mode=False)
        else:
            nbins = X_train.shape[1]
            seed_training(int(train_config["seed"]))
            encoder = zcon.twin_encoder(
                input_shape=(nbins, 1),
                reg_conv=float(train_config["reg_conv"]),
                proj_dim=int(train_config["proj_dim"]),
                verbosity=True,
            )
            cl = zcon.ContrastiveLearning(
                model=encoder,
                ingestor=ingestor,
                temperature=float(train_config["temperature"]),
                seed=int(train_config["seed"]),
                logger=run_logger,
            )
            x_tr = ztrain.get_model_input_array(encoder, X_train)
            x_val_in = ztrain.get_model_input_array(encoder, X_val) if has_val else None
            if not has_val:
                run_logger.info("No validation set (merged into train).")
            losses = cl.train(
                x=x_tr,
                y=Y_train,
                z=z_train,
                x_val=x_val_in,
                y_val=Y_val if has_val else None,
                z_val=z_val if has_val else None,
                epochs=int(train_config["epochs"]),
                batch_size=int(train_config["batch_size"]),
                learning_rate=float(train_config["learning_rate"]),
                early_stopping_patience=int(train_config["early_stopping_patience"]),
                weight_matrix=train_config.get("weight_matrix"),
                delta_z=train_config.get("delta_z"),
                sigma_z=train_config.get("sigma_z"),
                scale_z_by_1pz=bool(train_config.get("scale_z_by_1pz", False)),
                balanced_batches=bool(train_config["balanced_batches"]),
                balanced_n_zbins=int(train_config["balanced_n_zbins"]),
                verbosity=True,
                diagnostics_dir=run_dir / "figures" / "training",
            )
            backend_dir.mkdir(parents=True, exist_ok=True)
            training_dir.mkdir(parents=True, exist_ok=True)
            tf.keras.models.save_model(encoder, model_path, overwrite=True)
            np.savez(training_dir / "training_losses.npz", **losses)
            zfile.save_yaml(run_config, training_dir / "training_config.yaml")
            zfile.save_ids_description(
                zfile.build_ids_description(base_ids_description, split_frames),
                training_dir / "ids_description.npz",
            )
            zfile.save_yaml(
                ztrain.build_data_info(data_dir, None, split_frames, shared_train_config, split_metadata),
                training_dir / "data_info.yaml",
            )
            zchar.plot_training_summary(
                split_frames=split_frames,
                losses=losses,
                run_name=f"zlbg / {run_name}",
                save_path=run_dir / "figures" / "training_summary.png",
            )
            plt.close("all")
            run_logger.info("Saved encoder → %s", model_path)
    else:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Encoder for run '{run_name}' not found at {model_path}. " "Run the encoder stage first."
            )
        run_logger.info("Loading existing encoder from %s", model_path)
        encoder = tf.keras.models.load_model(model_path, safe_mode=False)

    # ---- knn ----
    if "knn" in stages:
        knn_cfg = train_config.get("knn") or {}
        _log_config(run_logger, "knn_config", knn_cfg)
        ztrain.train_knn_regressors(
            model=encoder,
            ingestor=ingestor,
            train_arrays=split_arrays["train"],
            run_dir=run_dir / "redshifts",
            run_logger=run_logger,
            knn_config=knn_cfg,
        )

    # ---- classifier ----
    if "classifier" in stages:
        clf_cfg = train_config.get("classifier") or {}
        _log_config(run_logger, "classifier_config", clf_cfg)
        ztrain.train_embedding_classifier(
            model=encoder,
            ingestor=ingestor,
            train_arrays=split_arrays["train"],
            val_arrays=split_arrays["val"] if has_val else None,
            test_arrays=split_arrays["test"],
            run_dir=run_dir / "classifier",
            run_logger=run_logger,
            classifier_config=clf_cfg,
        )

    run_logger.info("=== Finished zlbg run '%s' ===", run_name)


# ---------------------------------------------------------------------------
# Training — lbgnet
# ---------------------------------------------------------------------------


def train_quasarnet_run(
    model_dir: Path,
    run_name: str,
    shared_train_config: dict[str, Any],
    base_config: dict[str, Any],
    data_dir: Path,
    base_split_frames: dict[str, pd.DataFrame],
    overwrite: bool = False,
) -> None:
    run_dir = model_dir / "lbgnet" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    run_logger = get_logger(f"zlbg.lbgnet.{run_name}", run_dir / "training.log")
    run_logger.info("=== lbgnet run '%s' ===", run_name)
    run_logger.info("model_dir : %s", model_dir)
    run_logger.info("data_dir  : %s", data_dir)
    _log_config(run_logger, "shared_train_config", shared_train_config)

    backend_dir = run_dir / "backend"
    training_dir = run_dir / "training"
    model_path = backend_dir / "quasarnet.keras"
    best_model_path = backend_dir / "quasarnet_best.keras"

    if model_path.exists() and not overwrite:
        run_logger.info("Skipping '%s' — %s already exists.", run_name, model_path)
        return

    qnet_cfg = base_config.get("quasarnet") or {}
    nb_boxes = int(qnet_cfg.get("nb_boxes", DEFAULT_QUASARNET_CONFIG["nb_boxes"]))
    qnet_epochs = int(qnet_cfg.get("epochs", DEFAULT_QUASARNET_CONFIG["epochs"]))
    qnet_batch = int(qnet_cfg.get("batch_size", DEFAULT_QUASARNET_CONFIG["batch_size"]))
    qnet_patience = int(qnet_cfg.get("early_stopping_patience", DEFAULT_QUASARNET_CONFIG["early_stopping_patience"]))
    qnet_seed = int(qnet_cfg.get("seed", DEFAULT_QUASARNET_CONFIG["seed"]))

    resolved_qnet_cfg = {
        "nb_boxes": nb_boxes,
        "epochs": qnet_epochs,
        "batch_size": qnet_batch,
        "early_stopping_patience": qnet_patience,
        "seed": qnet_seed,
    }
    _log_config(run_logger, "quasarnet_config (resolved)", resolved_qnet_cfg)
    _log_config(run_logger, "ingestor_config", base_config["ingestor"])

    assert qnet_epochs > 0, f"[{run_name}] quasarnet epochs must be > 0."
    assert qnet_batch > 0, f"[{run_name}] quasarnet batch_size must be > 0."

    seed_training(qnet_seed)

    run_ingestor = zing.create_ingestor_from_config(base_config["ingestor"])
    df_train, df_val, df_test, split_metadata = zfile.make_trainset_qnet(
        train_config=shared_train_config,
        df_train=base_split_frames["train"],
        df_val=base_split_frames["val"],
        df_test=base_split_frames["test"],
        ingestor=run_ingestor,
    )
    split_frames = {"train": df_train, "val": df_val, "test": df_test}
    assert_excluded_labels_absent(split_frames)
    _verify_shared_train_config(shared_train_config, split_frames, run_name)
    split_arrays = ztrain.build_split_arrays(split_frames, ingestor=run_ingestor, contract_labels=True)
    ztrain.maybe_contract_ingestor(run_ingestor, contract_labels=True)

    _, X_train, Y_train, z_train, _, _ = split_arrays["train"]
    _, X_val, Y_val, z_val, _, _ = split_arrays["val"]
    _, X_test, _, _, _, _ = split_arrays["test"]

    if len(X_train) == 0:
        raise ValueError(f"Run '{run_name}' produced an empty training split.")

    merged_val = shared_train_config.get("merge_val_with_train", False)
    has_val = len(X_val) > 0 and not merged_val
    run_lines = run_ingestor.lbg_lines

    run_logger.info(
        "Splits — train: %d, val: %d, test: %d | bins=%d | lines=%s | has_val=%s",
        len(X_train),
        len(X_val),
        len(X_test),
        X_train.shape[1],
        list(run_lines),
        has_val,
    )

    model = QuasarNET((X_train.shape[1], 1), nlines=len(run_lines), boxes=nb_boxes)
    model.compile(optimizer=tf.keras.optimizers.Adam(), loss=[custom_loss] * len(run_lines))
    obj_model, sample_weight = objective(z_train, Y_train, lines=run_lines, nboxes=nb_boxes)

    callbacks_list: list = []
    val_data = None
    if has_val:
        val_obj, _ = objective(z_val, Y_val, lines=run_lines, nboxes=nb_boxes)
        val_data = (X_val[:, :, None], val_obj)
        backend_dir.mkdir(parents=True, exist_ok=True)
        callbacks_list += [
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(best_model_path),
                monitor="val_loss",
                save_best_only=True,
                save_weights_only=False,
                verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=qnet_patience,
                restore_best_weights=False,
                verbose=1,
            ),
        ]
    else:
        run_logger.info("No validation set; training without early stopping.")

    history = model.fit(
        X_train[:, :, None],
        obj_model,
        epochs=qnet_epochs,
        batch_size=qnet_batch,
        sample_weight=sample_weight,
        validation_data=val_data,
        callbacks=callbacks_list,
        verbose=1,
    )

    n_run = len(history.history.get("loss", []))
    val_losses = history.history.get("val_loss", [])
    best_epoch: int | None = int(np.argmin(val_losses)) + 1 if val_losses else None
    run_logger.info(
        "Training done: %d epochs, final_loss=%.4f%s",
        n_run,
        float(history.history["loss"][-1]),
        f", best_val_epoch={best_epoch}" if best_epoch else "",
    )

    metadata = {
        "backend": "lbgnet",
        "model_dir": str(model_dir),
        "run_name": run_name,
        "shared_train_config": copy.deepcopy(shared_train_config),
        "split_metadata": split_metadata,
        **resolved_qnet_cfg,
        "contract_labels": True,
        "epochs_run": n_run,
        "best_epoch": best_epoch,
    }
    backend_dir.mkdir(parents=True, exist_ok=True)
    training_dir.mkdir(parents=True, exist_ok=True)
    tf.keras.models.save_model(model, model_path, overwrite=True)
    np.savez(backend_dir / "quasarnet_history.npz", **history.history)
    zfile.save_yaml(metadata, training_dir / "quasarnet_config.yaml")
    zfile.save_yaml(
        ztrain.build_data_info(data_dir, None, split_frames, shared_train_config, split_metadata),
        training_dir / "data_info.yaml",
    )
    zchar.plot_training_summary(
        split_frames=split_frames,
        losses={"train_loss": history.history.get("loss", [])},
        run_name=f"lbgnet / {run_name}",
        save_path=run_dir / "figures" / "training_summary.png",
    )
    plt.close("all")
    run_logger.info("=== Finished lbgnet run '%s' ===", run_name)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train zlbg or lbgnet from the fiducial dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples
            --------
              python scripts/train.py --model-dir models/fiducial --run aug
              python scripts/train.py --model-dir models/fiducial --run aug aug_merge_val_with_train --backend both
              python scripts/train.py --model-dir models/fiducial --run aug --train knn classifier
              python scripts/train.py --model-dir models/fiducial --run aug --data data_dl2A
              python scripts/train.py --print-template
        """),
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Experiment directory containing training_config.yaml.",
    )
    parser.add_argument(
        "--run",
        nargs="+",
        dest="run_names",
        default=None,
        metavar="NAME",
        help="One or more run names defined in training_config.yaml.",
    )
    parser.add_argument(
        "--backend",
        choices=["zlbg", "quasarnet", "both"],
        default="zlbg",
        help="Which backend to train (default: zlbg).",
    )
    parser.add_argument(
        "--train",
        nargs="+",
        choices=list(ZLBG_TRAIN_STAGES),
        default=list(ZLBG_TRAIN_STAGES),
        dest="stages",
        help="zlbg sub-stages to train (encoder/knn/classifier). Defaults to all three.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing artifacts instead of skipping.",
    )
    parser.add_argument(
        "--nproc",
        type=int,
        default=None,
        help="TensorFlow inter/intra-op thread count (default: CPU count).",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU-only (sets CUDA_VISIBLE_DEVICES=-1).",
    )
    parser.add_argument(
        "--print-template",
        action="store_true",
        help="Print a template training_config.yaml and exit.",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        dest="data_dir",
        metavar="NAME",
        help=(
            "Name of the data sub-directory to use (looked up inside data/).  "
            "Defaults to 'data_fiducial'.  "
            "Example: --data data_dl2A uses data/data_dl2A."
        ),
    )
    return parser


def configure_threading(nproc: int | None, cpu_only: bool = False) -> int:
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

    if args.print_template:
        print(yaml.dump(DEFAULT_TRAINING_CONFIG_TEMPLATE, default_flow_style=False, sort_keys=False))
        return 0

    if args.model_dir is None:
        parser.error("--model-dir is required.")
    if args.run_names is None:
        parser.error("--run is required: specify one or more run names from training_config.yaml.")

    nproc = configure_threading(args.nproc, cpu_only=args.cpu)
    root_logger = get_logger("zlbg.train")

    data_dir: Path | None = None
    if args.data_dir is not None:
        data_dir = zfile.get_base_dir() / "data" / args.data_dir
        if not data_dir.is_dir():
            raise FileNotFoundError(
                f"Data directory not found: {data_dir}. "
                f"Available under data/: {sorted(p.name for p in (zfile.get_base_dir() / 'data').iterdir() if p.is_dir())}"
            )

    root_logger.info("=== desi-lbg training ===")
    root_logger.info("model-dir : %s", args.model_dir)
    root_logger.info("runs      : %s", args.run_names)
    root_logger.info("backend   : %s", args.backend)
    root_logger.info("stages    : %s", args.stages)
    root_logger.info("nproc     : %d  |  cpu-only: %s  |  overwrite: %s", nproc, args.cpu, args.overwrite)

    experiment_config = zfile.load_experiment_config(args.model_dir)
    all_runs = experiment_config["runs"]

    missing = [r for r in args.run_names if r not in all_runs]
    if missing:
        available = ", ".join(sorted(all_runs))
        raise ValueError(f"Unknown run(s) {missing}. Available in training_config.yaml: {available}")
    run_configs = {name: all_runs[name] for name in args.run_names}

    # Log the global model-level configs so the user can verify before training starts
    _log_config(root_logger, "zlbg model config", experiment_config.get("zlbg", {}))
    if args.backend in {"quasarnet", "both"}:
        _log_config(root_logger, "quasarnet model config", experiment_config.get("quasarnet", {}))

    data_dir, base_config, base_ids_description = zfile.load_source_artifacts(experiment_config, data_dir=data_dir)
    zfile.copy_data_configs(data_dir, args.model_dir)
    base_split_frames = zfile.load_saved_split_frames(data_dir)
    root_logger.info(
        "data_dir  : %s  (%d train / %d val / %d test rows)",
        data_dir,
        len(base_split_frames["train"]),
        len(base_split_frames["val"]),
        len(base_split_frames["test"]),
    )
    _log_config(root_logger, "ingestor config", base_config["ingestor"])

    for run_name, shared_train_config in run_configs.items():
        if args.backend in {"zlbg", "both"}:
            train_contrastive_run(
                model_dir=args.model_dir,
                run_name=run_name,
                shared_train_config=shared_train_config,
                base_config=base_config,
                data_dir=data_dir,
                base_ids_description=base_ids_description,
                base_split_frames=base_split_frames,
                overwrite=args.overwrite,
                stages=tuple(args.stages),
            )
        if args.backend in {"quasarnet", "both"}:
            train_quasarnet_run(
                model_dir=args.model_dir,
                run_name=run_name,
                shared_train_config=shared_train_config,
                base_config=base_config,
                data_dir=data_dir,
                base_split_frames=base_split_frames,
                overwrite=args.overwrite,
            )

    root_logger.info("=== All runs completed ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
