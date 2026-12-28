"""Statistical helpers (rank-based, covariate-adjusted, with bootstrap CIs and FDR control)."""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from scipy import stats as sps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler


def partial_spearman(x, y, covars=None, n_perm: int = 0, rng: np.random.Generator | None = None) -> Dict[str, float]:
    """Spearman correlation of x,y after linearly removing (rank-transformed) covariates from both ranks.
    p-value from the t distribution with n-2-k dof (k = number of covariates).  If n_perm > 0 an additional
    permutation p-value is returned (permuting the covariate-adjusted ranks of y; an approximate
    Freedman-Lane-type test that does not rely on the t approximation)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    C = None
    if covars is not None:
        C = np.column_stack([np.asarray(c, float) for c in covars])
        ok &= np.isfinite(C).all(axis=1)
        C = C[ok]
    x, y = x[ok], y[ok]
    n = len(x)
    rx, ry = sps.rankdata(x), sps.rankdata(y)
    k = 0
    if C is not None and C.shape[1] > 0:
        k = C.shape[1]
        RC = np.column_stack([sps.rankdata(C[:, j]) for j in range(k)])
        D = np.column_stack([np.ones(n), RC])
        rx = rx - D @ np.linalg.lstsq(D, rx, rcond=None)[0]
        ry = ry - D @ np.linalg.lstsq(D, ry, rcond=None)[0]
    if rx.std() == 0 or ry.std() == 0:
        return {"r": np.nan, "p": np.nan, "n": n}
    r = float(np.corrcoef(rx, ry)[0, 1])
    dof = n - 2 - k
    t = r * np.sqrt(dof / max(1e-300, 1 - r * r))
    p = float(2 * sps.t.sf(abs(t), dof))
    out = {"r": r, "p": p, "n": int(n)}
    if n_perm > 0:
        rng = rng or np.random.default_rng(0)
        zx = (rx - rx.mean()) / rx.std(); zy = (ry - ry.mean()) / ry.std()
        perms = np.argsort(rng.random((n_perm, n)), axis=1)
        rp = (zy[perms] @ zx) / n
        out["p_perm"] = float((1 + np.sum(np.abs(rp) >= abs(r) - 1e-12)) / (n_perm + 1))
    return out


def auc_binary(score, label) -> float:
    """AUC = P(score_pos > score_neg) + 0.5 P(tie) (Mann-Whitney)."""
    return float(roc_auc_score(np.asarray(label).astype(int), np.asarray(score, float)))


def mann_whitney(score, label) -> Dict[str, float]:
    s, l = np.asarray(score, float), np.asarray(label).astype(int)
    pos, neg = s[l == 1], s[l == 0]
    u = sps.mannwhitneyu(pos, neg, alternative="two-sided")
    return {"U": float(u.statistic), "p": float(u.pvalue), "auc": float(u.statistic / (len(pos) * len(neg))),
            "median_pos": float(np.median(pos)), "median_neg": float(np.median(neg)),
            "mean_pos": float(pos.mean()), "mean_neg": float(neg.mean())}


def bootstrap_auc_ci(score, label, n_boot: int, rng: np.random.Generator, alpha: float = 0.05):
    s, l = np.asarray(score, float), np.asarray(label).astype(int)
    pos, neg = np.flatnonzero(l == 1), np.flatnonzero(l == 0)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals[b] = roc_auc_score(l[idx], s[idx])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def benjamini_hochberg(p: Sequence[float]) -> np.ndarray:
    """BH-FDR adjusted p-values (q-values); NaN-safe."""
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * m / (np.arange(m) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def _fit_logit(X, y):
    # C=1e10 == (numerically) unpenalised maximum likelihood; portable across scikit-learn versions
    return LogisticRegression(C=1e10, solver="lbfgs", max_iter=5000).fit(X, y)


def _loglik(model, X, y) -> float:
    p = np.clip(model.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def logistic_lr_test(X0, X1, y) -> Dict[str, float]:
    """Likelihood-ratio test of nested logistic models (X1 = X0 + extra columns) on standardised inputs."""
    y = np.asarray(y).astype(int)
    X0 = StandardScaler().fit_transform(np.asarray(X0, float))
    X1 = StandardScaler().fit_transform(np.asarray(X1, float))
    m0, m1 = _fit_logit(X0, y), _fit_logit(X1, y)
    ll0, ll1 = _loglik(m0, X0, y), _loglik(m1, X1, y)
    dfree = X1.shape[1] - X0.shape[1]
    chi2 = max(0.0, 2 * (ll1 - ll0))
    return {"chi2": chi2, "df": int(dfree), "p": float(sps.chi2.sf(chi2, dfree)), "ll0": ll0, "ll1": ll1,
            "coef_last": float(m1.coef_[0, -1])}


def cv_auc(X, y, n_repeats: int, seed: int, n_splits: int = 5) -> Tuple[float, float]:
    """Repeated stratified k-fold AUC of a standardised logistic regression (mean, sd over repeats)."""
    X, y = np.asarray(X, float), np.asarray(y).astype(int)
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    per = [[] for _ in range(n_repeats)]
    for k, (tr, te) in enumerate(rskf.split(X, y)):
        sc = StandardScaler().fit(X[tr])
        m = _fit_logit(sc.transform(X[tr]), y[tr])
        per[k // n_splits].append(roc_auc_score(y[te], m.predict_proba(sc.transform(X[te]))[:, 1]))
    rep = np.array([np.mean(v) for v in per])
    return float(rep.mean()), float(rep.std(ddof=1))


def icc_2_1(M: np.ndarray) -> float:
    """ICC(2,1): two-way random effects, absolute agreement, single measurement (Shrout & Fleiss 1979;
    Koo & Li 2016).  M: [n_subjects, k_sessions]."""
    M = np.asarray(M, float)
    n, k = M.shape
    gm = M.mean()
    msr = k * ((M.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((M.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    denom = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / denom) if denom > 0 else float("nan")


def bootstrap_icc(M: np.ndarray, n_boot: int, rng: np.random.Generator):
    M = np.asarray(M, float)
    n = len(M)
    vals = []
    for _ in range(n_boot):
        v = icc_2_1(M[rng.integers(0, n, n)])
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return float('nan'), float('nan')          # e.g. constant index: ICC undefined
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def bootstrap_partial_spearman(x, y, covars, n_boot: int, rng: np.random.Generator) -> Dict[str, float]:
    """Point estimate, t-based p-value and 95% percentile-bootstrap CI (resampling subjects) of the partial Spearman rho."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    cv = [np.asarray(c, float) for c in covars]
    est = partial_spearman(x, y, cv)
    n, vals = len(x), []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        v = partial_spearman(x[i], y[i], [c[i] for c in cv])["r"]
        if np.isfinite(v):
            vals.append(v)
    lo, hi = (np.quantile(vals, [0.025, 0.975]) if vals else (np.nan, np.nan))
    return {"r": est["r"], "p": est["p"], "lo": float(lo), "hi": float(hi), "n": est["n"]}
