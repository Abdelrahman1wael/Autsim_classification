"""Algorithm 1: LIME (Local Interpretable Model-agnostic Explanations) for Chapter 5."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


def algorithm1_lime_explain(
    x: np.ndarray,
    ensemble_model,
    feature_names: list[str],
    n_perturbed: int = 800,
    bandwidth: float | None = None,
    seed: int = 42,
) -> dict:
    """
    Chapter 5 Algorithm 1:
      Input:  Instance x, Ensemble Model F, N perturbed samples, distance metric d (Euclidean)
      Step 1: Generate perturbed samples x'_i = x + D, D ~ N(0, sigma_D^2)
      Step 2: Calculate proximity w_i = exp(-d(x, x'_i)^2 / sigma^2)
      Step 3: Evaluate ensemble predictions F(x'_i) and F_local(x) = sum(w_i * F(x'_i)) / sum(w_i)
      Step 4: Fit weighted local surrogate g in G minimizing L(F, g, pi_x) + Omega(g)
      Step 5: Return local explanation weights g(x) and F_local(x)
    """
    rng = np.random.default_rng(seed)
    n_features = len(x)
    if bandwidth is None:
        bandwidth = np.sqrt(n_features) * 0.75

    # Step 1: Perturb around x with D ~ N(0, 0.5^2)
    perturbation = rng.normal(loc=0.0, scale=0.5, size=(n_perturbed, n_features))
    X_pert = x + perturbation
    X_pert[0] = x

    # Step 2: Euclidean distance d(x, x'_i) and proximity weights w_i
    distances = np.linalg.norm(X_pert - x, axis=1)
    weights = np.exp(-(distances ** 2) / (bandwidth ** 2))

    # Step 3: Ensemble predictions F(x'_i) and weighted local prediction F_local(x)
    f_probs = ensemble_model.predict_proba(X_pert)[:, 1]
    f_local = float(np.sum(weights * f_probs) / np.sum(weights))

    # Step 4 & 5: Fit interpretable local surrogate model g(x)
    surrogate = Ridge(alpha=1.0)
    surrogate.fit(X_pert, f_probs, sample_weight=weights)

    contributions = pd.Series(surrogate.coef_, index=feature_names).sort_values(key=abs, ascending=False)
    return {
        "f_x": float(f_probs[0]),
        "f_local": f_local,
        "surrogate_r2": float(surrogate.score(X_pert, f_probs, sample_weight=weights)),
        "weights": contributions,
    }


def compute_global_lime(
    X_test_sc: np.ndarray,
    model,
    feature_names: list[str],
    max_samples: int = 40,
    seed: int = 42,
) -> tuple[pd.Series, float]:
    """Run Algorithm 1 across test instances and return mean |weights| + mean surrogate R2."""
    weights_list = []
    r2_list = []
    for i in range(min(max_samples, len(X_test_sc))):
        res = algorithm1_lime_explain(
            X_test_sc[i], model, feature_names, n_perturbed=400, seed=seed + i
        )
        weights_list.append(res["weights"].abs())
        r2_list.append(res["surrogate_r2"])
    global_imp = pd.concat(weights_list, axis=1).mean(axis=1).sort_values(ascending=False)
    return global_imp, float(np.mean(r2_list))
