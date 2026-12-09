"""Ensemble & Model Fusion architectures from Chapter 5."""

from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.deep_models import PyTorchLSTMClassifier


def build_all_models(seed: int = 42) -> dict:
    """Instantiate all Chapter 5 individual, deep learning, and fused models."""
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed)
    ada = AdaBoostClassifier(n_estimators=100, random_state=seed)
    gb = GradientBoostingClassifier(n_estimators=200, random_state=seed)
    xgb = XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        eval_metric="logloss",
        random_state=seed,
    )
    lstm_150 = PyTorchLSTMClassifier(
        epochs=150,
        batch_size=32,
        lr=1e-3,
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
        random_state=seed,
    )

    soft_voting = VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed)),
            ("gb", GradientBoostingClassifier(n_estimators=200, random_state=seed)),
            ("xgb", XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, eval_metric="logloss", random_state=seed)),
            ("lstm", PyTorchLSTMClassifier(epochs=150, batch_size=32, lr=1e-3, hidden_size=64, num_layers=2, dropout=0.2, random_state=seed)),
        ],
        voting="soft",
    )

    stacking = StackingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed)),
            ("gb", GradientBoostingClassifier(n_estimators=200, random_state=seed)),
            ("xgb", XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, eval_metric="logloss", random_state=seed)),
            ("lstm", PyTorchLSTMClassifier(epochs=150, batch_size=32, lr=1e-3, hidden_size=64, num_layers=2, dropout=0.2, random_state=seed)),
        ],
        final_estimator=LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed),
        cv=5,
    )

    return {
        "RandomForest": rf,
        "AdaBoost": ada,
        "GradientBoosting": gb,
        "XGBoost": xgb,
        "PyTorch_LSTM_150ep": lstm_150,
        "Fusion_SoftVoting_LSTM": soft_voting,
        "Fusion_Stacking_LSTM": stacking,
    }

