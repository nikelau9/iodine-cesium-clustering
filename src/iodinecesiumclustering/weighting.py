"""Learn one weight per variable with weighted k-means (Huang et al., 2005).

The weights are computed from the data only: no external grouping is used.
A variable whose values are tight inside the clusters gets a large weight;
a variable that is noisy inside the clusters gets a small weight; a
constant variable gets weight 0.
"""

import numpy as np
from sklearn.cluster import KMeans


def learn_weights(
    X: np.ndarray,
    k: int,
    beta: float = 2.0,
    max_iter: int = 50,
    tol: float = 1e-6,
    seed: int = 0,
    n_init: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted k-means: alternate clustering and weight updates.

    Parameters
    ----------
    X : np.ndarray
        Samples × variables, already scaled (e.g. min-max 0-1).
    k : int
        Number of clusters.
    beta : float
        Exponent of the weights (> 1). Larger beta -> more similar weights.
    max_iter, tol : int, float
        Stop after max_iter rounds or when no weight changes more than tol.
    seed, n_init : int
        Passed to KMeans (reproducible results).

    Returns
    -------
    weights : np.ndarray
        One weight per variable; they add up to 1.
    labels : np.ndarray
        Cluster of each sample with the final weights.
    """
    if beta <= 1:
        raise ValueError("beta must be greater than 1")
    n_variables = X.shape[1]
    weights = np.full(n_variables, 1 / n_variables)

    for _ in range(max_iter):
        # 1. k-means on the weighted variables
        model = KMeans(n_clusters=k, n_init=n_init, random_state=seed)
        labels = model.fit_predict(X * weights ** (beta / 2))

        # 2. Spread of each variable inside the clusters
        centers = np.array([X[labels == c].mean(axis=0) for c in range(k)])
        dispersion = ((X - centers[labels]) ** 2).sum(axis=0)

        # 3. New weights: small spread -> large weight; zero spread -> weight 0
        new_weights = np.zeros(n_variables)
        useful = dispersion > 0
        ratios = dispersion[useful][:, None] / dispersion[useful][None, :]
        new_weights[useful] = 1 / (ratios ** (1 / (beta - 1))).sum(axis=1)

        converged = np.abs(new_weights - weights).max() < tol
        weights = new_weights
        if converged:
            break

    return weights, labels


def column_multipliers(weights: np.ndarray, beta: float = 2.0) -> np.ndarray:
    """Factor that multiplies each scaled column so that plain k-means
    (Euclidean distance) uses the learned weights: weight ** (beta / 2)."""
    return weights ** (beta / 2)
