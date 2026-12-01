"""
Shared evaluation utilities for CrohnIPI lesion classification.
Computes Accuracy, Macro-F1, Weighted-F1, per-class metrics,
saves JSON results, and plots normalized confusion matrices.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)

from src.dataset import CLASS_NAMES


@torch.no_grad()
def predict_loader(model, dataloader, device):
    """Runs inference on a DataLoader and returns y_true, y_pred, and probabilities."""
    model.eval()
    all_labels, all_preds, all_probs = [], [], []

    for images, labels in dataloader:
        images = images.to(device)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    return np.array(all_labels), np.array(all_preds), np.vstack(all_probs)


def evaluate_predictions(y_true, y_pred, model_name: str, save_dir: str = "results"):
    """Computes metrics, prints report, saves JSON, and saves Confusion Matrix PNG."""
    os.makedirs(save_dir, exist_ok=True)

    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    report_dict = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )

    print(f"\n===== Evaluation Results: {model_name} =====")
    print(f"Accuracy:          {acc:.4f}")
    print(f"Balanced Accuracy: {bal_acc:.4f}")
    print(f"Macro-F1:          {macro_f1:.4f}")
    print(f"Weighted-F1:       {weighted_f1:.4f}\n")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4, zero_division=0))

    # Save metrics to JSON
    metrics = {
        "model": model_name,
        "accuracy": round(float(acc), 4),
        "balanced_accuracy": round(float(bal_acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "per_class_f1": {
            cls: round(float(report_dict[cls]["f1-score"]), 4) for cls in CLASS_NAMES
        },
        "per_class_recall": {
            cls: round(float(report_dict[cls]["recall"]), 4) for cls in CLASS_NAMES
        },
    }
    json_path = os.path.join(save_dir, f"{model_name}_metrics.json")
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)

    # Plot & save normalized confusion matrix (row-normalized = recall per class)
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        vmin=0,
        vmax=1,
    )
    plt.title(f"Normalized Confusion Matrix — {model_name}", fontsize=12, fontweight="bold")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    fig_path = os.path.join(save_dir, f"{model_name}_confusion_matrix.png")
    plt.savefig(fig_path, dpi=200)
    plt.show()

    print(f"Saved metrics to {json_path} and plot to {fig_path}")
    return metrics
