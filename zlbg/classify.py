"""
Code to classify, evaluate and set confidence levels on LBG classification and redshift prediction.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from sklearn.metrics import confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity
from scipy.special import softmax


def predict_from_similarity(sim_matrix, y_train, statistic="mean"):
    unique_classes = np.array(sorted(list(set(y_train))))
    y_pred_classes = []
    for i in range(sim_matrix.shape[0]):
        summary_values = []
        for y in unique_classes:
            mask = y_train == y
            if statistic == "mean":
                summary_values.append(np.mean(sim_matrix[i][mask]))
            elif statistic == "median":
                summary_values.append(np.median(sim_matrix[i][mask]))
            elif statistic == "argmax":
                summary_values.append(np.max(sim_matrix[i][mask]))
            else:
                raise ValueError("Statistic must be 'mean', 'median', or 'argmax'")
        y_pred_classes.append(unique_classes[np.argmax(summary_values)])
    return np.array(y_pred_classes)


def get_class_confidences(sim_matrix, y_train, unique_classes, temperature=1.0):
    """
    Returns confidence scores for each class for each test sample.

    Parameters:
    sim_matrix : np.ndarray
        Similarity matrix of shape (n_test_samples, n_train_samples).
    y_train : np.ndarray
        Array of training labels of shape (n_train_samples,).
    unique_classes : np.ndarray
        Array of unique class labels.
    temperature : float
        Temperature parameter for softmax scaling.
    """
    confidences = []

    for i in range(sim_matrix.shape[0]):
        class_scores = np.array(
            [np.median(sim_matrix[i][y_train == c]) for c in unique_classes]
        )

        probs = softmax(class_scores / temperature)
        confidences.append(probs)

    confidences = np.array(confidences)
    # this makes so that the sum of probabilities for each sample is 1,
    # i.e a 0.2 chance for ELGs, a 0.5 chance for QSO, a 0.3 chance for LBG..
    # For ease of understanding, we normalize such that the max probability per each sample is 1.
    # therefore, this acts more like a confidence score for each tracer; e.g 1.0 for QSO, 0.6 for LBG, 0.4 for ELG, etc
    return confidences / np.max(confidences, axis=1, keepdims=True)


def display_predictions(
    confidences, y_test, unique_classes, spec_labels, spectra_types, n_samples=10
):
    """Display predictions with confidence for each class"""

    results = []
    for i in range(min(n_samples, len(confidences))):
        result = {"Sample": i, "True_Label": [y_test[i]]}

        for j, label in enumerate(spec_labels):
            result[f"{label}_conf"] = confidences[i, j]

        pred_idx = np.argmax(confidences[i])
        result["predicted"] = spec_labels[pred_idx]
        result["max_confidence"] = confidences[i, pred_idx]

        results.append(result)

    df = pd.DataFrame(results)
    return df


def export_confidences(confidences, unique_classes, spec_labels):
    """Export confidence scores for test samples"""

    conf_df = pd.DataFrame(
        confidences, columns=[f"{label}_confidence" for label in spec_labels]
    )

    conf_df["predicted"] = [spec_labels[i] for i in np.argmax(confidences, axis=1)]
    conf_df["max_confidence"] = np.max(confidences, axis=1)

    return conf_df


def predict_with_per_class_thresholds(confidences, unique_classes, thresholds_dict):
    predictions = []

    for i in range(len(confidences)):
        predicted_classes = []
        predicted_confs = []

        for class_idx, cls in enumerate(unique_classes):
            if confidences[i, class_idx] >= thresholds_dict[cls]:
                predicted_classes.append(cls)
                predicted_confs.append(confidences[i, class_idx])

        if len(predicted_classes) == 0:
            best_idx = np.argmax(confidences[i])
            predictions.append(
                {
                    "predicted_class": unique_classes[best_idx],
                    "confidence": confidences[i, best_idx],
                    "passes_threshold": False,
                }
            )
        elif len(predicted_classes) == 1:
            predictions.append(
                {
                    "predicted_class": predicted_classes[0],
                    "confidence": predicted_confs[0],
                    "passes_threshold": True,
                }
            )
        else:
            best = np.argmax(predicted_confs)
            predictions.append(
                {
                    "predicted_class": predicted_classes[best],
                    "confidence": predicted_confs[best],
                    "passes_threshold": True,
                    "ambiguous": True,
                }
            )

    return predictions


def compute_combined_metrics(
    confidences, y_test, unique_classes, spec_labels, combined_classes, threshold
):
    combined_indices = [
        i for i, label in enumerate(spec_labels) if label in combined_classes
    ]
    combined_unique = [unique_classes[i] for i in combined_indices]

    y_pred_binary = np.any(confidences[:, combined_indices] >= threshold, axis=1)
    y_true_binary = np.isin(y_test, combined_unique)

    tp = np.sum(y_pred_binary & y_true_binary)
    fp = np.sum(y_pred_binary & ~y_true_binary)
    fn = np.sum(~y_pred_binary & y_true_binary)

    precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    n_predicted = np.sum(y_pred_binary)
    n_true = np.sum(y_true_binary)

    return {
        "purity": precision,
        "efficiency": recall,
        "n_predicted": n_predicted,
        "n_true": n_true,
    }


def compute_per_class_metrics(confidences, y_test, unique_classes, threshold):
    metrics = {}

    for class_idx, class_label in enumerate(unique_classes):
        y_pred_binary = confidences[:, class_idx] >= threshold
        y_true_binary = y_test == class_label

        tp = np.sum(y_pred_binary & y_true_binary)
        fp = np.sum(y_pred_binary & ~y_true_binary)
        fn = np.sum(~y_pred_binary & y_true_binary)

        precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        n_predicted = np.sum(y_pred_binary)

        metrics[class_label] = {
            "purity": precision,
            "efficiency": recall,
            "n_predicted": n_predicted,
            "n_true": np.sum(y_true_binary),
        }

    return metrics


def compute_combined_metrics(
    confidences, y_test, unique_classes, spec_labels, combined_classes, threshold
):
    combined_indices = [
        i for i, label in enumerate(spec_labels) if label in combined_classes
    ]
    combined_unique = [unique_classes[i] for i in combined_indices]

    y_pred_binary = np.any(confidences[:, combined_indices] >= threshold, axis=1)
    y_true_binary = np.isin(y_test, combined_unique)

    tp = np.sum(y_pred_binary & y_true_binary)
    fp = np.sum(y_pred_binary & ~y_true_binary)
    fn = np.sum(~y_pred_binary & y_true_binary)

    precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    n_predicted = np.sum(y_pred_binary)
    n_true = np.sum(y_true_binary)

    return {
        "purity": precision,
        "efficiency": recall,
        "n_predicted": n_predicted,
        "n_true": n_true,
    }


def predict_with_per_class_thresholds(confidences, unique_classes, thresholds_dict):
    predictions = []

    for i in range(len(confidences)):
        predicted_classes = []
        predicted_confs = []

        for class_idx, cls in enumerate(unique_classes):
            if confidences[i, class_idx] >= thresholds_dict[cls]:
                predicted_classes.append(cls)
                predicted_confs.append(confidences[i, class_idx])

        if len(predicted_classes) == 0:
            best_idx = np.argmax(confidences[i])
            predictions.append(
                {
                    "predicted_class": unique_classes[best_idx],
                    "confidence": confidences[i, best_idx],
                    "passes_threshold": False,
                }
            )
        elif len(predicted_classes) == 1:
            predictions.append(
                {
                    "predicted_class": predicted_classes[0],
                    "confidence": predicted_confs[0],
                    "passes_threshold": True,
                }
            )
        else:
            best = np.argmax(predicted_confs)
            predictions.append(
                {
                    "predicted_class": predicted_classes[best],
                    "confidence": predicted_confs[best],
                    "passes_threshold": True,
                    "ambiguous": True,
                }
            )

    return predictions
