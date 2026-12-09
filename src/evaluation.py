"""Evaluation metrics and publication-ready figure generation for Chapter 5."""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_classifier(name: str, model, X_train_sc, y_train, X_test_sc, y_test) -> tuple[dict, object, object]:
    """Compute Train vs Test metrics to verify generalization and zero overfitting."""
    tr_preds = model.predict(X_train_sc)
    preds = model.predict(X_test_sc)
    probs = model.predict_proba(X_test_sc)[:, 1]
    tr_acc = accuracy_score(y_train, tr_preds)
    te_acc = accuracy_score(y_test, preds)
    tr_f1 = f1_score(y_train, tr_preds, zero_division=0)
    te_f1 = f1_score(y_test, preds, zero_division=0)
    row = {
        "Model": name,
        "Train_Acc": round(tr_acc, 4),
        "Test_Acc": round(te_acc, 4),
        "Acc_Gap": round(tr_acc - te_acc, 4),
        "Train_F1": round(tr_f1, 4),
        "Test_F1": round(te_f1, 4),
        "F1_Gap": round(tr_f1 - te_f1, 4),
        "Balanced_Acc": round(balanced_accuracy_score(y_test, preds), 4),
        "Precision_YES": round(precision_score(y_test, preds, zero_division=0), 4),
        "Recall_YES": round(recall_score(y_test, preds, zero_division=0), 4),
        "ROC_AUC": round(roc_auc_score(y_test, probs), 4),
        "PR_AUC": round(average_precision_score(y_test, probs), 4),
    }
    return row, preds, probs


def save_epoch_curves(hist_100: pd.DataFrame, hist_300: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for row, (hist, label) in enumerate([(hist_100, "100 Epochs"), (hist_300, "300 Epochs")]):
        axes[row, 0].plot(hist["epoch"], hist["tr_acc"], label="Train Acc")
        axes[row, 0].plot(hist["epoch"], hist["val_acc"], label="Val Acc")
        axes[row, 0].set_title(f"Proposed LSTM Accuracy ({label})")
        axes[row, 0].legend()

        axes[row, 1].plot(hist["epoch"], hist["tr_loss"], label="Train Loss")
        axes[row, 1].plot(hist["epoch"], hist["val_loss"], label="Val Loss")
        axes[row, 1].set_title(f"Proposed LSTM Loss ({label})")
        axes[row, 1].legend()

    plt.suptitle("Proposed LSTM Training & Validation Curves (100 & 300 Epochs)", y=1.02)
    plt.tight_layout()
    plt.savefig(out_dir / "lstm_100_300_epochs.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix(y_test, preds, title: str, out_path: Path) -> None:
    cm = confusion_matrix(y_test, preds)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["NO", "YES"], yticklabels=["NO", "YES"], ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_roc_pr_curves(probs_dict: dict, y_test, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, probs in probs_dict.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        prec, rec, _ = precision_recall_curve(y_test, probs)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, probs):.3f})")
        axes[1].plot(rec, prec, label=f"{name} (AP={average_precision_score(y_test, probs):.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("ROC Curves — Baselines vs Proposed Models")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8)

    axes[1].set_title("Precision-Recall Curves — Baselines vs Proposed")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_lime_plot(global_lime: pd.Series, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    global_lime.head(15).sort_values().plot(kind="barh", color="#0284c7", ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Mean |Local Surrogate Weight|")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
