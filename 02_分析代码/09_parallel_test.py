# -*- coding: utf-8 -*-
"""
有序结局“整体应答”的比例优势（平行线）假设检验
用法：python 09_parallel_test.py <数据目录> [B] [输出目录]
      <数据目录> 为 01_prepare.py 的输出目录（含 analysis_7d.csv）
      B 为 bootstrap 次数，默认 2000
      [输出目录] 可选；给出时写入其中的 parallel_test_results.json，省略时仅打印

输出（同时写入 parallel_test_results.json）：
  1) IPTW 加权切点特异 OR（复现正文 1.19、1.79、2.47）及 bootstrap 95%CI
  2) 加权平行线 Wald 检验（堆叠估计方程稳健协方差，H0：各切点 log OR 相等）
  3) 加权伪似然 LR 检验（比例优势模型 vs 切点斜率自由估计的广义有序 logit）
  4) 未加权平行线 Wald/LR（对照用）
  5) 合并“加重/无变化”为“无改善”后的三分类敏感性检验
"""
import sys, os, json
import numpy as np
import pandas as pd
from scipy import optimize, stats

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(HERE, "core")
if CORE not in sys.path:
    sys.path.insert(0, CORE)
import tte_core as tc  # noqa: E402

if len(sys.argv) < 2:
    sys.exit("用法：python 09_parallel_test.py <数据目录> [B] [输出目录]")
DATA = sys.argv[1]
B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
OUT = sys.argv[3] if len(sys.argv) > 3 else None
SEED = 20261028
COV_MAIN = ["age", "male", "dept_ed", "dx_asthma", "dx_kechuan", "cough0", "wheeze0", "wsound0",
            "resp_inf", "allergy", "famhx", "selfpay", "per_covid", "per_2023", "neb", "abx", "otcm"]

d = pd.read_csv(os.path.join(DATA, "analysis_7d.csv"))
A = d["A"].to_numpy(int)
y4 = d["resp_ord"].to_numpy(int)
y3 = np.where(y4 <= 1, 0, y4 - 1)      # 0=无改善（加重+无变化/混合）,1=部分缓解,2=完全缓解
R = {"n": int(len(d)), "n_A1": int(A.sum()), "n_A0": int((1 - A).sum()),
     "counts_4cat": pd.crosstab(y4, A).to_dict()}


def weights(df):
    ps, _, _, _ = tc.fit_ps(df, COV_MAIN)
    return tc.w_ate(df["A"].to_numpy(int), ps)


def thresh_logors(y, A, w, K):
    out = []
    for k in range(1, K):
        z = (y >= k).astype(float)
        p1 = np.sum(w[A == 1] * z[A == 1]) / np.sum(w[A == 1])
        p0 = np.sum(w[A == 0] * z[A == 0]) / np.sum(w[A == 0])
        out.append(np.log(p1 / (1 - p1)) - np.log(p0 / (1 - p0)))
    return np.array(out, float)


def joint_cov(y, A, w, K):
    """堆叠 K-1 个加权二分类 logit 的稳健协方差（个体为聚类），返回 (系数, 协方差)。"""
    nb = K - 1
    b = np.zeros(2 * nb)
    S, bread = [], np.zeros((2 * nb, 2 * nb))
    for j, k in enumerate(range(1, K)):
        z = (y >= k).astype(float)
        p1 = np.sum(w[A == 1] * z[A == 1]) / np.sum(w[A == 1])
        p0 = np.sum(w[A == 0] * z[A == 0]) / np.sum(w[A == 0])
        b[2 * j] = np.log(p0 / (1 - p0))
        b[2 * j + 1] = np.log(p1 / (1 - p1)) - np.log(p0 / (1 - p0))
        p = np.where(A == 1, p1, p0)
        u = w * (z - p)
        S.append(np.column_stack([u, u * A]))
        W1, W0 = w[A == 1].sum(), w[A == 0].sum()
        I1, I0 = W1 * p1 * (1 - p1), W0 * p0 * (1 - p0)
        bread[2 * j:2 * j + 2, 2 * j:2 * j + 2] = [[I1 + I0, I1], [I1, I1]]
    S = np.column_stack(S)
    Binv = np.linalg.pinv(bread)
    return b, Binv @ (S.T @ S) @ Binv


def wald_equal(b, V, idx):
    m = len(idx)
    C = np.zeros((m - 1, m))
    for i in range(m - 1):
        C[i, i], C[i, i + 1] = 1.0, -1.0
    bb = b[idx]
    VC = C @ V[np.ix_(idx, idx)] @ C.T
    W = float(bb @ C.T @ np.linalg.pinv(VC) @ C @ bb)
    return W, m - 1, float(stats.chi2.sf(W, m - 1))


def _fit_ordinal(y, A, w, K, po):
    def unpack(th):
        alphas = th[0] - np.concatenate([[0.0], np.cumsum(np.exp(th[1:K - 1]))])
        betas = np.full(K - 1, th[K - 1]) if po else th[K - 1:]
        return alphas, betas

    def nll(th):
        alphas, betas = unpack(th)
        eta = alphas[None, :] + A[:, None] * betas[None, :]
        p = 1.0 / (1.0 + np.exp(-np.clip(eta, -35, 35)))
        full = np.column_stack([np.ones(len(A)), p, np.zeros(len(A))])
        q = full[:, :-1] - full[:, 1:]
        return -np.sum(w * np.log(np.clip(q[np.arange(len(y)), y], 1e-12, None)))

    cum = [np.sum(w * (y >= k).astype(float)) / w.sum() for k in range(1, K)]
    a = np.log(np.clip(cum, 1e-3, 1 - 1e-3) / (1 - np.clip(cum, 1e-3, 1 - 1e-3)))
    th0 = np.concatenate([[a[0]], np.log(np.maximum(-np.diff(a), 1e-2)),
                          np.zeros(K - 1) if not po else [0.0]])
    r = optimize.minimize(nll, th0, method="BFGS", options=dict(maxiter=2000, gtol=1e-10))
    return float(-r.fun)


def lr_parallel(y, A, w, K):
    LR = 2 * (_fit_ordinal(y, A, w, K, False) - _fit_ordinal(y, A, w, K, True))
    return {"LR": float(LR), "df": K - 2, "p": float(stats.chi2.sf(max(LR, 0), K - 2))}


w = weights(d)
bb4, V4 = joint_cov(y4, A, w, 4)
b4 = thresh_logors(y4, A, w, 4)
W4, df4, P4 = wald_equal(bb4, V4, [1, 3, 5])
R["weighted_4cat"] = {
    "ors": np.exp(b4).tolist(),
    "or_wald_ci": [[float(np.exp(b4[i] - 1.96 * np.sqrt(V4[2 * i + 1, 2 * i + 1]))),
                    float(np.exp(b4[i] + 1.96 * np.sqrt(V4[2 * i + 1, 2 * i + 1])))] for i in range(3)],
    "wald": W4, "df": df4, "p": P4, "lr": lr_parallel(y4, A, w, 4)}

bb3, V3 = joint_cov(y3, A, w, 3)
b3 = thresh_logors(y3, A, w, 3)
W3, df3, P3 = wald_equal(bb3, V3, [1, 3])
R["weighted_3cat"] = {"ors": np.exp(b3).tolist(),
                      "wald": W3, "df": df3, "p": P3, "lr": lr_parallel(y3, A, w, 3)}

w1 = np.ones(len(d))
bb4u, V4u = joint_cov(y4, A, w1, 4)
W4u, df4u, P4u = wald_equal(bb4u, V4u, [1, 3, 5])
R["unweighted_4cat"] = {"ors": np.exp(thresh_logors(y4, A, w1, 4)).tolist(),
                        "wald": W4u, "df": df4u, "p": P4u, "lr": lr_parallel(y4, A, w1, 4)}

# bootstrap（每次重估 PS）：切点 OR 的 CI 与协方差检验
rng = np.random.default_rng(SEED)
boot = np.full((B, 3), np.nan)
for i in range(B):
    idx = rng.integers(0, len(d), len(d))
    di = d.iloc[idx].reset_index(drop=True)
    try:
        wi = weights(di)
        boot[i] = thresh_logors(di["resp_ord"].to_numpy(int), di["A"].to_numpy(int), wi, 4)
    except Exception:
        pass
fin = np.isfinite(boot).all(1)
Vb = np.cov(boot[fin].T)
Wb, _, Pb = wald_equal(b4, Vb, [0, 1, 2])
R["bootstrap"] = {"B": B, "valid": int(fin.sum()),
                  "or_ci": [[float(np.exp(np.percentile(boot[fin, j], 2.5))),
                             float(np.exp(np.percentile(boot[fin, j], 97.5)))] for j in range(3)],
                  "wald": Wb, "df": 2, "p": Pb}

out = os.path.join(OUT, "parallel_test_results.json") if OUT else None
print(json.dumps(R, ensure_ascii=False, indent=1))
if out:
    os.makedirs(OUT, exist_ok=True)
    json.dump(R, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n已保存:", out)
