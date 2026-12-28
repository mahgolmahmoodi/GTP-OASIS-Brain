"""Morphometric similarity networks (MSN): Seidlitz et al. 2018, Neuron, doi:10.1016/j.neuron.2017.11.039.

For one scan: (1) z-score every feature across regions, (2) correlate the feature vectors of every
region pair (Pearson) -> region x region similarity matrix.  Edge weight = r (similarity).
"""
from __future__ import annotations

import numpy as np


def msn_stack(F: np.ndarray) -> np.ndarray:
    """F: [n_scans, n_regions, n_features] -> MSN matrices [n_scans, n_regions, n_regions].

    Zero-variance features/regions give correlation 0 (not NaN), diagonal = 1.
    """
    F = np.asarray(F, dtype=float)
    if F.ndim != 2 and F.ndim != 3:
        raise ValueError("F must be 2-D or 3-D")
    single = F.ndim == 2
    if single:
        F = F[None]
    mu = F.mean(axis=1, keepdims=True)
    sd = F.std(axis=1, keepdims=True)
    Z = np.divide(F - mu, sd, out=np.zeros_like(F), where=sd > 0)          # z across regions, per feature
    R = Z - Z.mean(axis=2, keepdims=True)                                   # centre each region profile
    nrm = np.sqrt((R ** 2).sum(axis=2, keepdims=True))
    R = np.divide(R, nrm, out=np.zeros_like(R), where=nrm > 0)
    C = np.einsum("sif,sjf->sij", R, R)
    C = np.clip(C, -1.0, 1.0)
    idx = np.arange(C.shape[1])
    C[:, idx, idx] = 1.0
    return C[0] if single else C


def upper_idx(n: int):
    return np.triu_indices(n, k=1)


def edge_vectors(C: np.ndarray) -> np.ndarray:
    """[n_scans, n, n] -> [n_scans, n(n-1)/2] upper-triangle edge weights."""
    iu = upper_idx(C.shape[-1])
    return C[..., iu[0], iu[1]]


def threshold_density(C: np.ndarray, density: float, mode: str = "positive") -> np.ndarray:
    """Proportional thresholding: keep the strongest `density` fraction of region pairs.

    mode='positive' ranks by r (similarity; negative r = dissimilar profiles are never edges),
    mode='abs' ranks by |r| (as in the instructor's example).  Ties are broken deterministically
    by pair order (stable sort over the upper triangle, row-major).  Returns a symmetric boolean
    adjacency (no loops).  A fixed density equalises the number of edges across subjects
    (van Wijk et al. 2010).
    """
    n = C.shape[0]
    iu = upper_idx(n)
    w = C[iu] if mode == "positive" else np.abs(C[iu])
    k = int(round(density * w.size))
    k = max(1, min(k, w.size))
    order = np.argsort(-w, kind="stable")[:k]
    A = np.zeros((n, n), dtype=bool)
    A[iu[0][order], iu[1][order]] = True
    return A | A.T


def fisher_mean(stack: np.ndarray) -> np.ndarray:
    """Group-average similarity matrix (average in Fisher-z space, diagonal = 1)."""
    off = ~np.eye(stack.shape[-1], dtype=bool)
    z = np.arctanh(np.clip(stack, -0.999999, 0.999999))
    m = np.tanh(z.mean(axis=0))
    m[~off] = 1.0
    return m


def threshold_has_tie(C: np.ndarray, density: float, mode: str = "positive") -> bool:
    """True if the k-th and (k+1)-th strongest weights are identical (tie-breaking rule then matters)."""
    iu = upper_idx(C.shape[0])
    w = np.sort(C[iu] if mode == "positive" else np.abs(C[iu]))[::-1]
    k = max(1, min(int(round(density * w.size)), w.size))
    return bool(k < w.size and w[k - 1] == w[k])


def adjust_for_covariates(F: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Remove the linear effect of covariates X [n_scans, k] from every (region, feature) across scans.

    F: [n_scans, n_regions, n_features].  Residuals are re-centred on the original mean so that the
    values keep their physical scale (z-scoring afterwards is unaffected).
    """
    n = F.shape[0]
    X = np.asarray(X, float)
    D = np.column_stack([np.ones(n), X])
    Y = F.reshape(n, -1)
    beta = np.linalg.lstsq(D, Y, rcond=None)[0]
    res = Y - D @ beta + Y.mean(axis=0, keepdims=True)
    return res.reshape(F.shape)
