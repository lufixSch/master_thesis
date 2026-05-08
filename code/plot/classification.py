from typing import Optional
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve as sklearn_roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
)


def roc_curve(
    targets: dict[str, np.ndarray],
    predictions: dict[str, np.ndarray],
    title: Optional[str] = "ROC Curve",
):
    """Plot ROC curve for multiple predictors

    Returns:
        dict[str, float]: Area under ROC curve (AUROC) for each predictor
    """

    plt.figure(figsize=(5, 4))

    auc_score = {}
    for name, target in targets.items():
        prediction = predictions[name]

        if prediction.shape[1] == 2:
            prediction = prediction[:, 1]
        else:
            print(
                f"WARNING: ROC Curve/Score for multi class labels is currently not supported ({name})"
            )
            continue

        auc_score[name] = roc_auc_score(target, prediction)
        fpr, tpr, _ = sklearn_roc_curve(target, prediction)
        plt.plot(fpr, tpr, label=f"{name} (AUROC = {auc_score[name]:.3f})")

    plt.plot([0, 1], [0, 1], "k--", label="Random classifier")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.grid(True)

    if title:
        plt.title(title)

    plt.tight_layout()

    return auc_score


def prc_curve(
    targets: dict[str, np.ndarray],
    predictions: dict[str, np.ndarray],
    title: Optional[str] = "PRC Curve",
):
    """Plot PRC curve for multiple predictors

    Returns:
        dict[str, float]: Average precision score for each predictor
    """

    plt.figure(figsize=(5, 4))

    auprc_score = {}
    for name, target in targets.items():
        prediction = predictions[name]

        if prediction.shape[1] == 2:
            prediction = prediction[:, 1]
        else:
            print(
                f"WARNING: PRC Curve/Score for multi class labels is currently not supported ({name})"
            )
            continue

        auprc_score[name] = average_precision_score(target, prediction)
        precision, recall, _ = precision_recall_curve(target, prediction)
        line = plt.plot(
            recall, precision, label=f"{name} (AUPRC = {auprc_score[name]:.3f})"
        )

        pos_ratio = target.mean()
        plt.axhline(
            pos_ratio,
            color=line[0].get_color(),
            linestyle="--",
            label=f"Chance level ({name}, {pos_ratio:.2})",
        )

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend(loc="upper right")
    plt.grid(True)

    if title:
        plt.title(title)

    plt.tight_layout()

    return auprc_score
