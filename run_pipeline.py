"""
End-to-end Chapter 5 Baseline & Proposed AI Runner with Real Processing & Algorithm 1 (LIME).
Baselines: LIME+M-Net, LIME-CNN, LIME+LSTM, HYBRID, AdaBoostClassifier
Proposed:  Proposed LSTM, Proposed LSTM+ENS(XAI)
"""

import pickle
import time
from pathlib import Path
import pandas as pd

from src.data_loader import load_train_test_data
from src.deep_models import PyTorchTabularSeqClassifier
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
    t0 = time.time()
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    print("[1/5] Loading leak-free SMOTE-balanced train & untouched test data...", flush=True)
    bundle = load_train_test_data(data_dir="data", use_smote_train=True)
    X_train_sc = bundle["X_train_sc"]
    y_train = bundle["y_train"]
    X_test_sc = bundle["X_test_sc"]
    y_test = bundle["y_test"]
    feature_names = bundle["feature_names"]
    print(f"      Train: {X_train_sc.shape}, Test: {X_test_sc.shape}", flush=True)

    print("[2/5] Training Proposed LSTM for 100 and 300 max epochs (with Early Stopping disabled for curve plot)...", flush=True)
    lstm_100 = PyTorchTabularSeqClassifier(arch="proposed_lstm", epochs=100, early_stopping=False, random_state=SEED).fit(
        X_train_sc, y_train, track_val=True
    )
    lstm_300 = PyTorchTabularSeqClassifier(arch="proposed_lstm", epochs=300, early_stopping=False, random_state=SEED).fit(
        X_train_sc, y_train, track_val=True
    )
    save_epoch_curves(lstm_100.history_, lstm_300.history_, out_dir)
    print(
        f"      100-ep val acc: {lstm_100.history_['val_acc'].iloc[-1]:.4f} | "
        f"300-ep val acc: {lstm_300.history_['val_acc'].iloc[-1]:.4f}",
        flush=True,
    )

    print("[3/5] Training all Baseline & Proposed models...", flush=True)
    models = build_all_models(seed=SEED)
    metrics_rows = []
    probs_dict = {}
    preds_dict = {}

    for name, clf in models.items():
        m_start = time.time()
        print(f"      -> Fitting {name}...", flush=True)
        clf.fit(X_train_sc, y_train)
        row, preds, probs = evaluate_classifier(name, clf, X_train_sc, y_train, X_test_sc, y_test)
        row["Train_Sec"] = round(time.time() - m_start, 2)
        metrics_rows.append(row)
        preds_dict[name] = preds
        probs_dict[name] = probs
        print(
            f"         Done ({row['Train_Sec']}s) | TrainAcc={row['Train_Acc']} | TestAcc={row['Test_Acc']} | Gap={row['Acc_Gap']} | AUC={row['ROC_AUC']}",
            flush=True,
        )

    results_df = pd.DataFrame(metrics_rows).sort_values("ROC_AUC", ascending=False)
    results_df.to_csv(out_dir / "model_comparison_table_5_2.csv", index=False)
    print("\n=== Baseline vs Proposed Comparison (Table 5.2) ===", flush=True)
    print(results_df.to_string(index=False), flush=True)

    print("\n[4/5] Saving ROC/PR curves and Confusion Matrix...", flush=True)
    save_roc_pr_curves(probs_dict, y_test, out_dir / "roc_pr_curves.png")
    save_confusion_matrix(
        y_test,
        preds_dict["Proposed LSTM+ENS(XAI)"],
        "Proposed LSTM+ENS(XAI) Confusion Matrix",
        out_dir / "confusion_matrix_fusion.png",
    )

    print("[5/5] Running Algorithm 1 (LIME) across LIME+M-Net, LIME-CNN, LIME+LSTM, and Proposed LSTM+ENS(XAI)...", flush=True)
    for xai_name in ["LIME+M-Net", "LIME-CNN", "LIME+LSTM", "Proposed LSTM+ENS(XAI)"]:
        global_lime, mean_r2 = compute_global_lime(
            X_test_sc, models[xai_name], feature_names, max_samples=40, seed=SEED
        )
        safe_slug = xai_name.replace("+", "_").replace("(", "").replace(")", "").replace(" ", "_")
        global_lime.to_frame("mean_abs_lime_weight").to_csv(out_dir / f"lime_{safe_slug}.csv")
        print(f"      {xai_name} -> Mean Local Surrogate R2 = {mean_r2:.4f} | Top feature: {global_lime.index[0]}", flush=True)
        if xai_name == "Proposed LSTM+ENS(XAI)":
            save_lime_plot(global_lime, "Algorithm 1 LIME — Proposed LSTM+ENS(XAI)", out_dir / "lime_explanations.png")

    with open(out_dir / "ch5_all_models.pkl", "wb") as f:
        pickle.dump({"scaler": bundle["scaler"], "models": models, "feature_names": feature_names}, f)

    print(f"\nPipeline complete in {time.time() - t0:.1f}s! All outputs saved to outputs/", flush=True)


if __name__ == "__main__":
    main()
