"""
End-to-end Chapter 5 AI Training, Fusion, Evaluation & LIME Explainability Runner.
Executes all models (RandomForest, AdaBoost, GradientBoosting, XGBoost,
PyTorch LSTM 100/300 epochs, Soft Voting Fusion, Stacking Fusion) + LIME.
"""

import pickle
from pathlib import Path
import pandas as pd

from src.data_loader import load_train_test_data
from src.deep_models import PyTorchLSTMClassifier
from src.ensemble_models import build_all_models
from src.evaluation import (
    evaluate_classifier,
    save_confusion_matrix,
    save_epoch_curves,
    save_lime_plot,
    save_roc_pr_curves,
)
from src.xai_lime import compute_global_lime

SEED = 42


def main():
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    print("[1/5] Loading leak-free SMOTE-balanced train & untouched test data...")
    bundle = load_train_test_data(data_dir="data", use_smote_train=True)
    X_train_sc = bundle["X_train_sc"]
    y_train = bundle["y_train"]
    X_test_sc = bundle["X_test_sc"]
    y_test = bundle["y_test"]
    feature_names = bundle["feature_names"]
    print(f"      Train: {X_train_sc.shape}, Test: {X_test_sc.shape}")

    print("[2/5] Training PyTorch LSTM for 100 and 300 epochs (tracking curves)...")
    lstm_100 = PyTorchLSTMClassifier(epochs=100, random_state=SEED).fit(X_train_sc, y_train, track_val=True)
    lstm_300 = PyTorchLSTMClassifier(epochs=300, random_state=SEED).fit(X_train_sc, y_train, track_val=True)
    save_epoch_curves(lstm_100.history_, lstm_300.history_, out_dir)
    print(f"      100-ep val acc: {lstm_100.history_['val_acc'].iloc[-1]:.4f} | 300-ep val acc: {lstm_300.history_['val_acc'].iloc[-1]:.4f}")

    print("[3/5] Training all Chapter 5 Ensemble, Deep Learning & Fusion models...")
    models = build_all_models(seed=SEED)
    metrics_rows = []
    probs_dict = {}
    preds_dict = {}

    for name, clf in models.items():
        print(f"      -> Fitting {name}...")
        clf.fit(X_train_sc, y_train)
        row, preds, probs = evaluate_classifier(name, clf, X_test_sc, y_test)
        metrics_rows.append(row)
        preds_dict[name] = preds
        probs_dict[name] = probs

    results_df = pd.DataFrame(metrics_rows).sort_values("ROC_AUC", ascending=False)
    results_df.to_csv(out_dir / "model_comparison_table_5_2.csv", index=False)
    print("\n=== Model Comparison (Table 5.2) ===")
    print(results_df.to_string(index=False))

    print("\n[4/5] Saving ROC/PR curves and Confusion Matrix...")
    save_roc_pr_curves(probs_dict, y_test, out_dir / "roc_pr_curves.png")
    save_confusion_matrix(
        y_test,
        preds_dict["Fusion_SoftVoting_LSTM"],
        "Fusion SoftVoting + PyTorch LSTM Confusion Matrix",
        out_dir / "confusion_matrix_fusion.png",
    )

    print("[5/5] Computing Global LIME Explanations on Fusion_SoftVoting_LSTM...")
    global_lime = compute_global_lime(X_test_sc, models["Fusion_SoftVoting_LSTM"], feature_names, max_samples=40, seed=SEED)
    global_lime.to_frame("mean_abs_lime_weight").to_csv(out_dir / "lime_global_importance.csv")
    save_lime_plot(global_lime, out_dir / "lime_explanations.png")

    with open(out_dir / "ch5_all_models.pkl", "wb") as f:
        pickle.dump({"scaler": bundle["scaler"], "models": models, "feature_names": feature_names}, f)

    print("\nPipeline complete! All outputs saved to outputs/")


if __name__ == "__main__":
    main()

