"""LIME (Local Interpretable Model-agnostic Explanations) engine from Chapter 5."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


def explain_instance_lime(
    x_sc: np.ndarray,
    model,
    feature_names: list[str],
    n_samples: int = 800,
    kernel_width: float | None = None,
    seed: int = 42,
) -> tuple[float, pd.Series]:
    """Generate local LIME explanations via Gaussian perturbation and weighted Ridge surrogate."""
    rng = np.random.default_rng(seed)
    n_features = len(x_sc)
    if kernel_width is None:
        kernel_width = np.sqrt(n_features) * 0.75

    Z = x_sc + rng.normal(loc=0.0, scale=0.5, size=(n_samples, n_features))
    Z[0] = x_sc

    probs = model.predict_proba(Z)[:, 1]
    distances = np.linalg.norm(Z - x_sc, axis=1)
    weights = np.exp(-(distances ** 2) / (kernel_width ** 2))

    surrogate = Ridge(alpha=1.0)
    surrogate.fit(Z, probs, sample_weight=weights)
    contributions = pd.Series(surrogate.coef_, index=feature_names).sort_values(key=abs, ascending=False)
    return float(probs[0]), contributions


def compute_global_lime(
    X_test_sc: np.ndarray,
    model,
    feature_names: list[str],
    max_samples: int = 40,
    seed: int = 42,
) -> pd.Series:
    """Aggregate mean absolute LIME weights across multiple test instances."""
    weights_list = []
    for i in range(min(max_samples, len(X_test_sc))):
        _, w = explain_instance_lime(X_test_sc[i], model, feature_names, n_samples=400, seed=seed + i)
        weights_list.append(w.abs())
    return pd.concat(weights_list, axis=1).mean(axis=1).sort_values(ascending=False)

