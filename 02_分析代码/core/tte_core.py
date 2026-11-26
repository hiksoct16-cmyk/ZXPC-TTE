# -*- coding: utf-8 -*-
"""
tte_core.py —— 目标试验模拟分析的核心函数库
包括：logistic 倾向评分（IRLS，必要时岭惩罚）、各类权重、平衡诊断、Hájek/IPTW 估计、
AIPW 双稳健估计、加权比例优势模型、PS 卡钳匹配、bootstrap 引擎与 E 值。
"""
import numpy as np
import pandas as pd
from scipy import optimize, stats

# ----------------------------------------------------------------------------- 设计矩阵

def design(df, covs):
    """返回含截距的设计矩阵；自动剔除在该样本中无变异的列。"""
    X = df[covs].to_numpy(dtype=float)
    keep = X.std(axis=0) > 0
    used = [c for c, k in zip(covs, keep) if k]
    return np.column_stack([np.ones(len(df)), X[:, keep]]), used


# ----------------------------------------------------------------------------- logistic 回归

def _expit(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def logit_fit(X, y, w=None, ridge=0.0, maxit=200, tol=1e-9):
    """IRLS 求解（加权）logistic 回归；ridge>0 时对标准化后的非截距系数施加 L2 惩罚。
    返回 原始尺度系数, 是否收敛, 标准化系数最大绝对值。"""
    n, p = X.shape
    w = np.ones(n) if w is None else np.asarray(w, float)
    mu = X[:, 1:].mean(0)
    sd = X[:, 1:].std(0)
    sd[sd == 0] = 1.0
    Z = X.copy()
    Z[:, 1:] = (X[:, 1:] - mu) / sd
    beta = np.zeros(p)
    pen = np.full(p, float(ridge))
    pen[0] = 0.0
    conv = False
    for _ in range(maxit):
        pr = _expit(Z @ beta)
        W = w * pr * (1 - pr)
        g = Z.T @ (w * (y - pr)) - pen * beta
        H = (Z.T * W) @ Z + np.diag(pen)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        # 步长保护
        mx = np.max(np.abs(step))
        if mx > 5:
            step = step * (5 / mx)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            conv = True
            break
    b = beta.copy()
    b[1:] = beta[1:] / sd
    b[0] = beta[0] - np.sum(beta[1:] * mu / sd)
    maxstd = np.max(np.abs(beta[1:])) if p > 1 else 0.0
    return b, conv, maxstd


def logit_robust(X, y, w=None, ridge_fallback=1.0, sep_threshold=8.0):
    """先用 MLE；若不收敛或出现（准）完全分离迹象则改用轻度岭惩罚。"""
    b, conv, mx = logit_fit(X, y, w)
    flag = "mle"
    if (not conv) or (mx > sep_threshold) or (not np.all(np.isfinite(b))):
        b, conv, mx = logit_fit(X, y, w, ridge=ridge_fallback)
        flag = "ridge"
    return b, flag


def fit_ps(df, covs, treat="A"):
    X, used = design(df, covs)
    y = df[treat].to_numpy(dtype=float)
    b, flag = logit_robust(X, y)
    ps = _expit(X @ b)
    return ps, b, used, flag


def ps_model_table(df, covs, treat="A"):
    """PS 模型系数表（OR 与 Wald 95%CI，基于 MLE 的观测信息矩阵）。"""
    X, used = design(df, covs)
    y = df[treat].to_numpy(dtype=float)
    b, conv, _ = logit_fit(X, y)
    pr = _expit(X @ b)
    H = (X.T * (pr * (1 - pr))) @ X
    cov = np.linalg.inv(H)
    se = np.sqrt(np.diag(cov))
    z = b / se
    rows = []
    for i, name in enumerate(["(截距)"] + used):
        rows.append(dict(变量=name, 系数=b[i], 标准误=se[i], OR=np.exp(b[i]),
                         OR_下限=np.exp(b[i] - 1.96 * se[i]), OR_上限=np.exp(b[i] + 1.96 * se[i]),
                         P值=2 * stats.norm.sf(abs(z[i]))))
    # C 统计量
    from scipy.stats import rankdata
    r = rankdata(pr)
    n1 = y.sum(); n0 = len(y) - n1
    auc = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return pd.DataFrame(rows), conv, auc


# ----------------------------------------------------------------------------- 权重

def w_ate(A, ps, stabilized=True):
    if stabilized:
        pa = A.mean()
        return np.where(A == 1, pa / ps, (1 - pa) / (1 - ps))
    return np.where(A == 1, 1 / ps, 1 / (1 - ps))


def w_ato(A, ps):
    return np.where(A == 1, 1 - ps, ps)


def truncate(w, lo=1, hi=99):
    a, b = np.percentile(w, [lo, hi])
    return np.clip(w, a, b)


def ess(w):
    return w.sum() ** 2 / np.sum(w ** 2)


# ----------------------------------------------------------------------------- 加权汇总

def wmean(y, w):
    return np.sum(w * y) / np.sum(w)


def wvar(y, w):
    m = wmean(y, w)
    return np.sum(w * (y - m) ** 2) / np.sum(w)


def arm_means(y, A, w):
    m1 = wmean(y[A == 1], w[A == 1])
    m0 = wmean(y[A == 0], w[A == 0])
    return m1, m0


def smd(x, A, w=None, binary=None):
    """标准化均值差；分母固定使用未加权的两组合并标准差（Austin & Stuart 2015）。"""
    x = np.asarray(x, float)
    if w is None:
        w = np.ones(len(x))
    if binary is None:
        binary = set(np.unique(x)).issubset({0.0, 1.0})
    m1, m0 = arm_means(x, A, w)
    if binary:
        p1, p0 = x[A == 1].mean(), x[A == 0].mean()
        den = np.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2)
    else:
        den = np.sqrt((x[A == 1].var(ddof=1) + x[A == 0].var(ddof=1)) / 2)
    return (m1 - m0) / den if den > 0 else 0.0


def var_ratio(x, A, w=None):
    if w is None:
        w = np.ones(len(x))
    return wvar(x[A == 1], w[A == 1]) / wvar(x[A == 0], w[A == 0])


# ----------------------------------------------------------------------------- 结局模型 / 估计量

def ols_fit(X, y, w=None):
    if w is None:
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        return beta
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    return beta


def ols_robust(X, y, w=None, hc="HC3"):
    """（加权）最小二乘 + 三明治稳健标准误（HC0/HC3）。"""
    n, p = X.shape
    w = np.ones(n) if w is None else w
    beta = ols_fit(X, y, w)
    e = y - X @ beta
    XtWX_inv = np.linalg.pinv((X.T * w) @ X)
    if hc == "HC3":
        h = np.einsum("ij,jk,ik->i", X * w[:, None], XtWX_inv, X)
        u = (w * e / (1 - h)) [:, None] * X
    else:
        u = (w * e)[:, None] * X
    meat = u.T @ u
    cov = XtWX_inv @ meat @ XtWX_inv
    return beta, np.sqrt(np.diag(cov)), cov


def aipw(df, covs, ycol, ps, binary=False):
    """AIPW 双稳健估计：分组拟合结局模型（连续=OLS，二分类=logistic）。"""
    X, _ = design(df, covs)
    A = df["A"].to_numpy()
    Y = df[ycol].to_numpy(dtype=float)
    m = {}
    for a in (0, 1):
        idx = A == a
        if binary:
            b, _ = logit_robust(X[idx], Y[idx])
            m[a] = _expit(X @ b)
        else:
            b = ols_fit(X[idx], Y[idx])
            m[a] = X @ b
    mu1 = np.mean(m[1] + A * (Y - m[1]) / ps)
    mu0 = np.mean(m[0] + (1 - A) * (Y - m[0]) / (1 - ps))
    return mu1, mu0


def po_weighted(y, A, w, K=None):
    """加权比例优势模型（仅含处理变量）：logit P(Y>=k) = a_k + beta*A。返回 beta（log OR，>0 表示 A=1 结局更好）。"""
    y = np.asarray(y, int)
    K = int(y.max()) + 1 if K is None else K

    def unpack(th):
        a1 = th[0]
        rest = -np.exp(th[1:K - 1])
        alphas = np.concatenate([[a1], a1 + np.cumsum(rest)])
        return alphas, th[K - 1]

    def nll(th):
        alphas, beta = unpack(th)
        eta = alphas[None, :] + beta * A[:, None]          # n × (K-1)
        cge = _expit(eta)                                  # P(Y>=k), k=1..K-1
        full = np.column_stack([np.ones(len(y)), cge, np.zeros(len(y))])
        pj = full[np.arange(len(y)), y] - full[np.arange(len(y)), y + 1]
        return -np.sum(w * np.log(np.clip(pj, 1e-12, None)))

    # 初值：按加权累积比例
    cum = [wmean((y >= k).astype(float), w) for k in range(1, K)]
    cum = np.clip(cum, 1e-3, 1 - 1e-3)
    a = np.log(cum / (1 - cum))
    th0 = np.concatenate([[a[0]], np.log(np.maximum(-np.diff(a), 1e-3)), [0.0]])
    res = optimize.minimize(nll, th0, method="BFGS")
    return unpack(res.x)[1]


def threshold_ors(y, A, w, K):
    out = []
    for k in range(1, K):
        z = (y >= k).astype(float)
        p1, p0 = arm_means(z, A, w)
        with np.errstate(divide="ignore", invalid="ignore"):
            out.append(np.log(p1 / (1 - p1)) - np.log(p0 / (1 - p0)))
    return out


def ps_match(ps, A, caliper=0.2, seed=1):
    """1:1 最近邻、不放回、logit(PS) 卡钳匹配；处理组按随机顺序匹配。返回 (处理组下标, 对照组下标) 列表。"""
    lp = np.log(ps / (1 - ps))
    sd = np.sqrt((lp[A == 1].var(ddof=1) + lp[A == 0].var(ddof=1)) / 2)
    cal = caliper * sd
    rng = np.random.default_rng(seed)
    tr = np.where(A == 1)[0]
    rng.shuffle(tr)
    avail = np.where(A == 0)[0].tolist()
    pairs = []
    for t in tr:
        if not avail:
            break
        d = np.abs(lp[avail] - lp[t])
        j = int(np.argmin(d))
        if d[j] <= cal:
            pairs.append((t, avail[j]))
            avail.pop(j)
    return pairs, cal


# ----------------------------------------------------------------------------- bootstrap

def bootstrap(df, fn, B=2000, seed=20261028, n_jobs=2):
    """非参数 bootstrap；fn(df) -> dict；每次重抽样均重新执行 fn（含 PS 重估）。"""
    rng = np.random.default_rng(seed)
    n = len(df)
    idx = [rng.integers(0, n, n) for _ in range(B)]
    if n_jobs > 1 and B >= 500:
        import multiprocessing as mp
        global _BOOT_DF, _BOOT_FN
        _BOOT_DF, _BOOT_FN = df, fn
        with mp.get_context("fork").Pool(n_jobs) as pool:
            res = pool.map(_boot_worker, idx, chunksize=max(1, B // (n_jobs * 8)))
    else:
        res = [_safe(fn, df.iloc[i].reset_index(drop=True)) for i in idx]
    keys = sorted({k for r in res if r for k in r})
    return pd.DataFrame([{k: (r or {}).get(k, np.nan) for k in keys} for r in res])


_BOOT_DF = None
_BOOT_FN = None


def _safe(fn, d):
    try:
        return fn(d)
    except Exception:
        return None


def _boot_worker(i):
    return _safe(_BOOT_FN, _BOOT_DF.iloc[i].reset_index(drop=True))


def pct_ci(bs, null=0.0):
    """百分位 95%CI 与相应的双侧 bootstrap P 值。"""
    b = np.asarray(bs, float)
    b = b[np.isfinite(b)]
    lo, hi = np.percentile(b, [2.5, 97.5])
    p = 2 * min(np.mean(b <= null), np.mean(b >= null))
    p = min(1.0, p)
    return lo, hi, p, len(b)


# ----------------------------------------------------------------------------- E 值

def evalue_rr(rr, lo=None, hi=None):
    def ev(r):
        if r < 1:
            r = 1 / r
        return r + np.sqrt(r * (r - 1))
    e_point = ev(rr)
    e_ci = None
    if lo is not None and hi is not None:
        if rr >= 1:
            e_ci = 1.0 if lo <= 1 else ev(lo)
        else:
            e_ci = 1.0 if hi >= 1 else ev(hi)
    return e_point, e_ci


def evalue_md(md, lo, hi, sd):
    """连续结局：d = MD/SD，RR ≈ exp(0.91 d)（VanderWeele & Ding 2017）。按效应方向取绝对值。"""
    d, dl, dh = md / sd, lo / sd, hi / sd
    rr = np.exp(0.91 * abs(d))
    # 最靠近无效值的 CI 界
    if d < 0:
        near = dh
    else:
        near = dl
    if (d < 0 and near >= 0) or (d > 0 and near <= 0):
        e_ci = 1.0
    else:
        e_ci = evalue_rr(np.exp(0.91 * abs(near)))[0]
    return rr, evalue_rr(rr)[0], e_ci
