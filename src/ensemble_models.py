"""Regularized Baseline and Proposed Models from Chapter 5."""

from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from xgboost import XGBClassifier

from src.deep_models import PyTorchTabularSeqClassifier


def build_all_models(seed: int = 42) -> dict:
    """
    Build regularized Baseline and Proposed models from Chapter 5
    (without boosting_score leakage and with Early Stopping / L2 / tree regularization).
    """
    mnet = PyTorchTabularSeqClassifier(arch="mnet", epochs=120, weight_decay=1e-3, dropout=0.35, patience=20, random_state=seed)
    cnn = PyTorchTabularSeqClassifier(arch="cnn", epochs=120, weight_decay=1e-3, dropout=0.35, patience=20, random_state=seed)
    lstm_base = PyTorchTabularSeqClassifier(arch="lstm", epochs=120, weight_decay=1e-3, dropout=0.35, patience=20, random_state=seed)

    hybrid = VotingClassifier(
        estimators=[
            ("cnn", PyTorchTabularSeqClassifier(arch="cnn", epochs=120, weight_decay=1e-3, dropout=0.35, patience=20, random_state=seed)),
            ("lstm", PyTorchTabularSeqClassifier(arch="lstm", epochs=120, weight_decay=1e-3, dropout=0.35, patience=20, random_state=seed)),
            ("rf", RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=seed)),
        ],
        voting="soft",
    )

    adaboost = AdaBoostClassifier(n_estimators=80, learning_rate=0.5, random_state=seed)

    proposed_lstm = PyTorchTabularSeqClassifier(
        arch="proposed_lstm", epochs=150, weight_decay=1e-3, dropout=0.35, patience=20, random_state=seed
    )

    proposed_lstm_ens = VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=250, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=seed)),
            ("gb", GradientBoostingClassifier(n_estimators=150, max_depth=3, subsample=0.8, random_state=seed)),
            ("xgb", XGBClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, eval_metric="logloss", random_state=seed)),
            ("proposed_lstm", PyTorchTabularSeqClassifier(arch="proposed_lstm", epochs=150, weight_decay=1e-3, dropout=0.35, patience=20, random_state=seed)),
        ],
        voting="soft",
    )

    return {
        "LIME+M-Net": mnet,
        "LIME-CNN": cnn,
        "LIME+LSTM": lstm_base,
        "HYBRID": hybrid,
        "AdaBoostClassifier": adaboost,
        "Proposed LSTM": proposed_lstm,
        "Proposed LSTM+ENS(XAI)": proposed_lstm_ens,
    }
