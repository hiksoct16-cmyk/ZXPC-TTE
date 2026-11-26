# -*- coding: utf-8 -*-
"""
02_分析（分阶段，可续跑）：按 SAP v1.0 执行全部分析。
用法：python 02_analysis.py <数据目录> <输出目录> <阶段> [B]
阶段：ps        倾向评分模型、权重、平衡、基线表、评估时间分布
      main      主分析（主要结局 + 次要结局）
      sa        主队列内的敏感性分析 SA1/2/5/6/9a + IPTW+回归；SA3 匹配、SA4 回归
      sa2       SA7/8/9b/10/11/12、14 天基线表、E 值
      sym       单项症状子集
      sub       亚组（主方法 + SAP 预设方法）
      final     汇总元信息
各阶段把结果合并写入 results.json，互不覆盖。
"""
import sys, os, json, time
import numpy as np
import pandas as pd
from scipy import stats

CORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "core")
if CORE not in sys.path:
    sys.path.insert(0, CORE)
import tte_core as tc  # noqa: E402

DATA, OUT = sys.argv[1], sys.argv[2]
STAGE = sys.argv[3]
B = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
SEED = 20261028
os.makedirs(OUT, exist_ok=True)
os.makedirs(os.path.join(OUT, "boot"), exist_ok=True)
t0 = time.time()

d7 = pd.read_csv(os.path.join(DATA, "analysis_7d.csv"))
d14 = pd.read_csv(os.path.join(DATA, "analysis_14d.csv"))
for d in (d7, d14):
    d["cough0_3"] = (d["cough0"] == 3).astype(int)

COV_BASE = ["age", "male", "dept_ed", "dx_asthma", "dx_kechuan", "cough0", "wheeze0", "wsound0",
            "resp_inf", "allergy", "famhx", "selfpay", "per_covid", "per_2023"]
COMED = ["neb", "abx", "otcm"]
COV_MAIN = COV_BASE + COMED
COV_EXT = ["age", "age2", "male", "dept_ed", "dx_asthma", "dx_kechuan",
           "cough0_ge2", "cough0_3", "wheeze0_pos", "wheeze0_ge2", "wsound0_pos", "wsound0_ge2",
           "resp_inf", "allergy", "famhx", "selfpay", "per_covid", "per_2023",
           "sea_夏", "sea_秋", "sea_冬", "eth_recorded"] + COMED

LABEL = {"age": "年龄（岁）", "age2": "年龄²（中心化）", "male": "男性", "dept_ed": "急诊就诊",
         "dx_asthma": "诊断：哮喘类", "dx_kechuan": "诊断：咳喘", "cough0": "基线咳嗽评分",
         "wheeze0": "基线喘息评分", "wsound0": "基线哮鸣音评分", "resp_inf": "合并呼吸道感染",
         "allergy": "合并过敏性疾病", "famhx": "哮喘/过敏家族史", "selfpay": "自费",
         "per_covid": "就诊时期：2020–2022年", "per_2023": "就诊时期：2023年", "neb": "雾化治疗",
         "abx": "抗生素", "otcm": "其他中药", "sea_夏": "季节：夏", "sea_秋": "季节：秋", "sea_冬": "季节：冬",
         "eth_recorded": "民族信息已记录", "cough0_ge2": "基线咳嗽≥2分", "cough0_3": "基线咳嗽=3分",
         "wheeze0_pos": "基线有喘息", "wheeze0_ge2": "基线喘息≥2分", "wsound0_pos": "基线有哮鸣音",
         "wsound0_ge2": "基线哮鸣音≥2分", "total0": "基线总积分"}


def load_r():
    p = os.path.join(OUT, "results.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {"meta": {"B": B, "seed": SEED, "n7": int(len(d7)), "n14": int(len(d14)),
                     "n7_A1": int(d7.A.sum()), "n7_A0": int((1 - d7.A).sum()),
                     "n14_A1": int(d14.A.sum()), "n14_A0": int((1 - d14.A).sum())}}


def save_r(R):
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1, default=float)


def lrr(r1, r0):
    return np.log(r1 / r0) if (r1 > 0 and r0 > 0) else np.nan


def summarize(point, boot, key, null=0.0, log=False):
    lo, hi, p, nb = tc.pct_ci(boot[key], null=null)
    est = point[key]
    if log:
        return dict(est=float(np.exp(est)), lo=float(np.exp(lo)), hi=float(np.exp(hi)), p=float(p), nboot=int(nb))
    return dict(est=float(est), lo=float(lo), hi=float(hi), p=float(p), nboot=int(nb))


def run(d, fn, name, seed_off=0):
    pt = fn(d)
    bs = tc.bootstrap(d, fn, B=B, seed=SEED + seed_off, n_jobs=1)
    bs.to_csv(os.path.join(OUT, "boot", f"{name}.csv"), index=False)
    return pt, bs


# ================================================================== 各分析函数
def main_stats(d):
    A = d["A"].to_numpy()
    ps, _, _, flag = tc.fit_ps(d, COV_MAIN)
    w = tc.w_ate(A, ps)
    o = {"ridge": float(flag == "ridge")}
    dT = d["dT"].to_numpy(float)
    m1, m0 = tc.arm_means(dT, A, w)
    o.update(dT_m1=m1, dT_m0=m0, dT_md=m1 - m0)
    m1, m0 = tc.arm_means(d["total1"].to_numpy(float), A, w)
    o.update(t1_m1=m1, t1_m0=m0, t1_md=m1 - m0)
    for y in ["cr", "eff_total", "eff_marked"]:
        r1, r0 = tc.arm_means(d[y].to_numpy(float), A, w)
        o.update({f"{y}_r1": r1, f"{y}_r0": r0, f"{y}_rd": r1 - r0, f"{y}_lrr": lrr(r1, r0)})
    yo = d["resp_ord"].to_numpy(int)
    o["ord_lor"] = tc.po_weighted(yo, A, w, K=4)
    return o


def sa_extra_stats(d):
    A = d["A"].to_numpy()
    ps, _, _, flag = tc.fit_ps(d, COV_MAIN)
    w = tc.w_ate(A, ps)
    dT = d["dT"].to_numpy(float)
    o = {"ridge": float(flag == "ridge")}
    mu1, mu0 = tc.aipw(d, COV_MAIN, "dT", ps)
    o["aipw_dT_md"] = mu1 - mu0
    r1, r0 = tc.aipw(d, COV_MAIN, "cr", ps, binary=True)
    o.update(aipw_cr_rd=r1 - r0, aipw_cr_lrr=lrr(r1, r0))
    wo = tc.w_ato(A, ps)
    m1, m0 = tc.arm_means(dT, A, wo)
    o["ato_dT_md"] = m1 - m0
    r1, r0 = tc.arm_means(d["cr"].to_numpy(float), A, wo)
    o.update(ato_cr_rd=r1 - r0, ato_cr_lrr=lrr(r1, r0))
    wt = tc.truncate(w, 1, 99)
    m1, m0 = tc.arm_means(dT, A, wt)
    o["trunc_dT_md"] = m1 - m0
    keep = (ps >= 0.1) & (ps <= 0.9)
    dt = d.loc[keep].reset_index(drop=True)
    ps2, _, _, _ = tc.fit_ps(dt, COV_MAIN)
    w2 = tc.w_ate(dt["A"].to_numpy(), ps2)
    m1, m0 = tc.arm_means(dt["dT"].to_numpy(float), dt["A"].to_numpy(), w2)
    o["trim_dT_md"] = m1 - m0
    o["trim_n"] = float(keep.sum())
    X, _ = tc.design(d, COV_MAIN)
    t = d["time"].to_numpy(float)
    Xm = np.column_stack([X, A, t, A * t])
    beta = tc.ols_fit(Xm, dT, w)
    o["time7_dT_md"] = beta[-3] + 7 * beta[-1]
    o["time_slope_ctrl"] = beta[-2]
    o["time_slope_int"] = beta[-2] + beta[-1]
    beta2 = tc.ols_fit(np.column_stack([X, A]), dT, w)
    o["wreg_dT_md"] = beta2[-1]
    o["crude_dT_md"] = dT[A == 1].mean() - dT[A == 0].mean()
    c1, c0 = d["cr"][A == 1].mean(), d["cr"][A == 0].mean()
    o.update(crude_cr_rd=c1 - c0, crude_cr_lrr=lrr(c1, c0))
    return o


def ipw_md_stats(covs, ycol="dT"):
    def f(d):
        A = d["A"].to_numpy()
        ps, _, _, flag = tc.fit_ps(d, covs)
        w = tc.w_ate(A, ps)
        m1, m0 = tc.arm_means(d[ycol].to_numpy(float), A, w)
        return {"md": m1 - m0, "m1": m1, "m0": m0, "ridge": float(flag == "ridge")}
    return f


def window14_stats(d):
    A = d["A"].to_numpy()
    ps, _, _, flag = tc.fit_ps(d, COV_MAIN)
    w = tc.w_ate(A, ps)
    o = {"ridge": float(flag == "ridge")}
    m1, m0 = tc.arm_means(d["dT"].to_numpy(float), A, w)
    o.update(dT_m1=m1, dT_m0=m0, dT_md=m1 - m0)
    for y in ["cr", "eff_total"]:
        r1, r0 = tc.arm_means(d[y].to_numpy(float), A, w)
        o.update({f"{y}_r1": r1, f"{y}_r0": r0, f"{y}_rd": r1 - r0, f"{y}_lrr": lrr(r1, r0)})
    return o


def ipcw_stats(d):
    A = d["A"].to_numpy()
    ps, _, _, _ = tc.fit_ps(d, COV_MAIN)
    wA = tc.w_ate(A, ps)
    Xc, _ = tc.design(d, COV_MAIN)
    Xc = np.column_stack([Xc, A])
    r = d["obs7"].to_numpy(float)
    b, _ = tc.logit_robust(Xc, r)
    pc = tc._expit(Xc @ b)
    wC = np.where(A == 1, r[A == 1].mean(), r[A == 0].mean()) / pc
    keep = r == 1
    w = (wA * wC)[keep]
    m1, m0 = tc.arm_means(d["dT7"].to_numpy(float)[keep], A[keep], w)
    return {"md": m1 - m0, "m1": m1, "m0": m0}


def sym_stats(ycol_res, ycol_chg):
    def f(d):
        A = d["A"].to_numpy()
        ps, _, _, flag = tc.fit_ps(d, COV_MAIN)
        o = {"ridge": float(flag == "ridge")}
        for tag, w in [("ipw", tc.w_ate(A, ps)), ("ato", tc.w_ato(A, ps))]:
            r1, r0 = tc.arm_means(d[ycol_res].to_numpy(float), A, w)
            o.update({f"{tag}_r1": r1, f"{tag}_r0": r0, f"{tag}_rd": r1 - r0, f"{tag}_lrr": lrr(r1, r0)})
            m1, m0 = tc.arm_means(d[ycol_chg].to_numpy(float), A, w)
            o.update({f"{tag}_chg_m1": m1, f"{tag}_chg_m0": m0, f"{tag}_chg_md": m1 - m0})
        return o
    return f


def subgroup_reg_fn(var, levels):
    def f(d):
        A = d["A"].to_numpy().astype(float)
        ps, _, _, flag = tc.fit_ps(d, COV_MAIN)
        w = tc.w_ate(A, ps)
        S = np.column_stack([(d[var] == lev).to_numpy(float) for lev in levels[1:]])
        drop = {"dx_cat": ["dx_asthma", "dx_kechuan"]}.get(var, [var])
        covs = [c for c in COV_MAIN if c not in drop]
        X, _ = tc.design(d, covs)
        Xm = np.column_stack([X, S, A, A[:, None] * S])
        beta = tc.ols_fit(Xm, d["dT"].to_numpy(float), w)
        k = S.shape[1]
        bA, bint = beta[-(k + 1)], beta[-k:]
        o = {"eff_0": bA, "ridge": float(flag == "ridge")}
        for j in range(k):
            o[f"eff_{j + 1}"] = bA + bint[j]
            o[f"int_{j + 1}"] = bint[j]
        for j, lev in enumerate(levels):
            idx = (d[var] == lev).to_numpy()
            m1, m0 = tc.arm_means(d["dT"].to_numpy(float)[idx], A[idx], w[idx])
            o[f"m1_{j}"], o[f"m0_{j}"] = m1, m0
        return o
    return f


def wsum(w, A):
    out = {}
    for a, nm in [(1, "A1"), (0, "A0")]:
        x = w[A == a]
        out[nm] = dict(min=float(x.min()), p1=float(np.percentile(x, 1)), median=float(np.median(x)),
                       p99=float(np.percentile(x, 99)), max=float(x.max()), sum=float(x.sum()), ess=float(tc.ess(x)),
                       n=int(len(x)))
    return out


def describe(d, w, A):
    rows = []
    d = d.copy()
    d["age35"] = (d["age"] <= 5).astype(int)
    d["dx_wheeze"] = (d["dx_cat"] == "喘息").astype(int)
    d["per_pre"] = (d["period"] == "≤2019").astype(int)

    def cont(v, lab):
        x = d[v].to_numpy(float)
        r = {"变量": lab, "类型": "连续"}
        for a, nm in [(1, "干预"), (0, "对照")]:
            xa, wa = x[A == a], w[A == a]
            r[f"{nm}_未加权"] = f"{xa.mean():.2f} ± {xa.std(ddof=1):.2f}"
            r[f"{nm}_加权"] = f"{tc.wmean(xa, wa):.2f} ± {np.sqrt(tc.wvar(xa, wa)):.2f}"
        r["SMD_未加权"] = tc.smd(x, A, None, False)
        r["SMD_加权"] = tc.smd(x, A, w, False)
        rows.append(r)

    def binv(v, lab):
        x = d[v].to_numpy(float)
        r = {"变量": lab, "类型": "分类"}
        for a, nm in [(1, "干预"), (0, "对照")]:
            xa, wa = x[A == a], w[A == a]
            r[f"{nm}_未加权"] = f"{int(xa.sum())} ({100 * xa.mean():.1f})"
            r[f"{nm}_加权"] = f"{100 * tc.wmean(xa, wa):.1f}"
        r["SMD_未加权"] = tc.smd(x, A, None, True)
        r["SMD_加权"] = tc.smd(x, A, w, True)
        rows.append(r)

    cont("age", "年龄（岁），均值±标准差")
    binv("age35", "  3–5岁，n(%)")
    binv("male", "男性，n(%)")
    binv("dept_ed", "急诊就诊，n(%)")
    for v, lab in [("dx_wheeze", "  喘息"), ("dx_asthma", "  哮喘类"), ("dx_kechuan", "  咳喘")]:
        binv(v, lab)
    cont("cough0", "基线咳嗽评分")
    cont("wheeze0", "基线喘息评分")
    cont("wsound0", "基线哮鸣音评分")
    cont("total0", "基线总积分")
    binv("wheeze0_pos", "  基线有喘息，n(%)")
    binv("wsound0_pos", "  基线有哮鸣音，n(%)")
    binv("resp_inf", "合并呼吸道感染，n(%)")
    binv("allergy", "合并过敏性疾病，n(%)")
    binv("famhx", "哮喘/过敏家族史，n(%)")
    binv("selfpay", "自费，n(%)")
    for v, lab in [("per_pre", "  ≤2019年"), ("per_covid", "  2020–2022年"), ("per_2023", "  2023年")]:
        binv(v, lab)
    binv("neb", "雾化治疗，n(%)")
    binv("abx", "抗生素，n(%)")
    binv("otcm", "其他中药，n(%)")
    return pd.DataFrame(rows)


# ================================================================== 阶段：ps
if STAGE == "ps":
    R = load_r()
    A7 = d7["A"].to_numpy()
    ps7, b7, used7, flag7 = tc.fit_ps(d7, COV_MAIN)
    w7, wo7 = tc.w_ate(A7, ps7), tc.w_ato(A7, ps7)
    d7["ps"], d7["w_iptw"], d7["w_ato"] = ps7, w7, wo7
    pstab, conv, auc = tc.ps_model_table(d7, COV_MAIN)
    pstab["变量"] = pstab["变量"].map(lambda v: LABEL.get(v, v))
    pstab.to_csv(os.path.join(OUT, "ps_model.csv"), index=False, encoding="utf-8-sig")
    R["ps"] = {"flag": flag7, "converged": bool(conv), "auc": float(auc),
               "ps_range_A1": [float(ps7[A7 == 1].min()), float(ps7[A7 == 1].max())],
               "ps_range_A0": [float(ps7[A7 == 0].min()), float(ps7[A7 == 0].max())],
               "n_outside_01_09": int(((ps7 < 0.1) | (ps7 > 0.9)).sum())}
    R["weights"] = {"iptw": wsum(w7, A7), "ato": wsum(wo7, A7)}
    d7["dx_wheeze"] = (d7["dx_cat"] == "喘息").astype(int)
    d7["per_pre"] = (d7["period"] == "≤2019").astype(int)
    d7["sea_春"] = (d7["season"] == "春").astype(int)
    BAL_VARS = COV_MAIN + ["total0", "sea_夏", "sea_秋", "sea_冬", "eth_recorded"]
    pairs, cal = tc.ps_match(ps7, A7, 0.2, seed=SEED)
    mi = np.array([i for p in pairs for i in p])
    dm = d7.iloc[mi].reset_index(drop=True)
    bal = []
    for v in BAL_VARS:
        x = d7[v].to_numpy(float)
        binary = set(np.unique(x)).issubset({0.0, 1.0})
        row = dict(变量=LABEL.get(v, v), 代码=v, 在PS中=v in COV_MAIN,
                   SMD_加权前=tc.smd(x, A7, None, binary), SMD_IPTW=tc.smd(x, A7, w7, binary),
                   SMD_重叠加权=tc.smd(x, A7, wo7, binary),
                   SMD_匹配后=tc.smd(dm[v].to_numpy(float), dm["A"].to_numpy(), None, binary))
        if not binary:
            row.update(方差比_加权前=tc.var_ratio(x, A7), 方差比_IPTW=tc.var_ratio(x, A7, w7))
        bal.append(row)
    bal = pd.DataFrame(bal)
    bal.to_csv(os.path.join(OUT, "balance.csv"), index=False, encoding="utf-8-sig")
    R["balance"] = {"max_abs_smd_before": float(bal.loc[bal.在PS中, "SMD_加权前"].abs().max()),
                    "max_abs_smd_iptw": float(bal.loc[bal.在PS中, "SMD_IPTW"].abs().max()),
                    "max_abs_smd_ato": float(bal.loc[bal.在PS中, "SMD_重叠加权"].abs().max()),
                    "max_abs_smd_matched": float(bal.loc[bal.在PS中, "SMD_匹配后"].abs().max()),
                    "n_smd_gt01_before": int((bal.loc[bal.在PS中, "SMD_加权前"].abs() > 0.1).sum()),
                    "n_smd_gt01_iptw": int((bal.loc[bal.在PS中, "SMD_IPTW"].abs() > 0.1).sum())}
    describe(d7, w7, A7).to_csv(os.path.join(OUT, "table2_baseline.csv"), index=False, encoding="utf-8-sig")
    tt = pd.crosstab(d7["time"], d7["A"])
    R["time"] = {"dist": {int(k): [int(v[1]), int(v[0])] for k, v in tt.iterrows()},
                 "median_A1": float(d7.time[A7 == 1].median()), "median_A0": float(d7.time[A7 == 0].median()),
                 "iqr_A1": [float(d7.time[A7 == 1].quantile(.25)), float(d7.time[A7 == 1].quantile(.75))],
                 "iqr_A0": [float(d7.time[A7 == 0].quantile(.25)), float(d7.time[A7 == 0].quantile(.75))],
                 "day7_A1": int((d7.time[A7 == 1] == 7).sum()), "day7_A0": int((d7.time[A7 == 0] == 7).sum()),
                 "mean_A1": float(d7.time[A7 == 1].mean()), "mean_A0": float(d7.time[A7 == 0].mean()),
                 "smd_iptw": float(tc.smd(d7.time.to_numpy(float), A7, w7, False)),
                 "smd_raw": float(tc.smd(d7.time.to_numpy(float), A7, None, False))}
    pd.DataFrame({"empi": d7.empi, "A": d7.A, "ps": ps7, "w_iptw": w7, "w_ato": wo7, "time": d7.time,
                  "dT": d7.dT, "total0": d7.total0, "total1": d7.total1}).to_csv(
        os.path.join(OUT, "ps_weights_7d.csv"), index=False, encoding="utf-8-sig")
    R["matching"] = {"pairs": [[int(t), int(c)] for t, c in pairs], "caliper": float(cal), "n_pairs": len(pairs)}
    save_r(R)
    print("ps 阶段完成", time.time() - t0)

# ================================================================== 阶段：main
elif STAGE == "main":
    R = load_r()
    pt, bs = run(d7, main_stats, "main", 0)
    M = {}
    for k in ["dT_md", "dT_m1", "dT_m0", "t1_md", "t1_m1", "t1_m0", "ord_lor"]:
        M[k] = summarize(pt, bs, k, log=(k == "ord_lor"))
    for y in ["cr", "eff_total", "eff_marked"]:
        for s in ["r1", "r0", "rd"]:
            M[f"{y}_{s}"] = summarize(pt, bs, f"{y}_{s}")
        M[f"{y}_rr"] = summarize(pt, bs, f"{y}_lrr", log=True)
    M["bonferroni_cr_rd_p"] = min(1.0, M["cr_rd"]["p"] * 3)
    M["bonferroni_eff_total_rd_p"] = min(1.0, M["eff_total_rd"]["p"] * 3)
    M["bonferroni_eff_marked_rd_p"] = min(1.0, M["eff_marked_rd"]["p"] * 3)
    M["boot_ridge_share"] = float(bs["ridge"].mean())
    R["main"] = M

    def wdist(col, levels, w, d=d7, A=d7["A"].to_numpy()):
        out = {}
        for a, nm in [(1, "A1"), (0, "A0")]:
            x = d[col].to_numpy()[A == a]
            wa = w[A == a]
            out[nm] = {str(l): float(np.sum(wa[x == l]) / wa.sum()) for l in levels}
            out[nm + "_n"] = {str(l): int(np.sum(x == l)) for l in levels}
        return out
    w7 = d7["w_iptw"].to_numpy() if "w_iptw" in d7 else tc.w_ate(d7.A.to_numpy(), tc.fit_ps(d7, COV_MAIN)[0])
    R["dist"] = {"total0": wdist("total0", list(range(0, 10)), w7), "total1": wdist("total1", list(range(0, 10)), w7),
                 "eff_cat": wdist("eff_cat", ["临床痊愈", "显效", "有效", "无效"], w7),
                 "resp_ord": wdist("resp_ord", [3, 2, 1, 0], w7),
                 "dT": wdist("dT", list(range(-9, 10)), w7)}
    # 比例优势假设的切点特异 OR（点估计，修改记录 M3）
    A7 = d7["A"].to_numpy()
    R["main"]["ord_thr_or_point"] = {str(k): float(np.exp(v)) for k, v in
                                     enumerate(tc.threshold_ors(d7.resp_ord.to_numpy(int), A7, w7, 4), start=1)}
    save_r(R)
    print("main 阶段完成", time.time() - t0)

# ================================================================== 阶段：sa
elif STAGE == "sa":
    R = load_r()
    pt, bs = run(d7, sa_extra_stats, "sa_extra", 0)
    SA = {}
    for k, nm in [("aipw_dT_md", "sa1_aipw"), ("ato_dT_md", "sa2_ato"), ("trunc_dT_md", "sa5_trunc"),
                  ("trim_dT_md", "sa6_trim"), ("time7_dT_md", "sa9a_time7"), ("crude_dT_md", "crude"),
                  ("wreg_dT_md", "wreg")]:
        SA[nm] = summarize(pt, bs, k)
    SA["sa6_trim"]["n"] = int(pt["trim_n"])
    for k in ["aipw_cr", "ato_cr", "crude_cr"]:
        SA[f"{k}_rd"] = summarize(pt, bs, f"{k}_rd")
        SA[f"{k}_rr"] = summarize(pt, bs, f"{k}_lrr", log=True)
    SA["time_slope"] = {"ctrl": summarize(pt, bs, "time_slope_ctrl"), "int": summarize(pt, bs, "time_slope_int")}
    # SA3 匹配、SA4 回归（基于点估计样本）
    A7 = d7["A"].to_numpy()
    ps7, _, _, _ = tc.fit_ps(d7, COV_MAIN)
    pairs, cal = tc.ps_match(ps7, A7, 0.2, seed=SEED)
    pd_ = np.array([d7.dT.iloc[t] - d7.dT.iloc[c] for t, c in pairs])
    tt_ = stats.ttest_1samp(pd_, 0.0)
    se_ = pd_.std(ddof=1) / np.sqrt(len(pd_))
    q = stats.t.ppf(0.975, len(pd_) - 1)
    SA["match"] = dict(est=float(pd_.mean()), lo=float(pd_.mean() - q * se_), hi=float(pd_.mean() + q * se_),
                       p=float(tt_.pvalue), n_pairs=int(len(pairs)), caliper=float(cal),
                       m1=float(d7.dT.iloc[[t for t, c in pairs]].mean()), m0=float(d7.dT.iloc[[c for t, c in pairs]].mean()))
    X, used = tc.design(d7, COV_MAIN)
    Xr = np.column_stack([X, A7])
    beta, se, _ = tc.ols_robust(Xr, d7.dT.to_numpy(float), hc="HC3")
    dfree = len(d7) - Xr.shape[1]
    qq = stats.t.ppf(0.975, dfree)
    SA["regression"] = dict(est=float(beta[-1]), lo=float(beta[-1] - qq * se[-1]), hi=float(beta[-1] + qq * se[-1]),
                            p=float(2 * stats.t.sf(abs(beta[-1] / se[-1]), dfree)))
    R["sens"] = SA
    save_r(R)
    print("sa 阶段完成", time.time() - t0)

# ================================================================== 阶段：sa2
elif STAGE == "sa2":
    R = load_r()
    SA = R.get("sens", {})
    jobs = [("sa7_nocomed", d7, ipw_md_stats(COV_BASE), 7, COV_BASE),
            ("sa8_extended", d7, ipw_md_stats(COV_EXT), 8, COV_EXT),
            ("sa9b_day5to7", d7[d7.time >= 5].reset_index(drop=True), ipw_md_stats(COV_MAIN), 9, COV_MAIN),
            ("sa12_otcm", d7[d7.otcm == 1].reset_index(drop=True),
             ipw_md_stats([c for c in COV_MAIN if c != "otcm"]), 12, [c for c in COV_MAIN if c != "otcm"])]
    for name, dd, fn, off, covs_ in jobs:
        pt, bs = run(dd, fn, name, off)
        SA[name] = summarize(pt, bs, "md")
        SA[name].update(n=int(len(dd)), n_A1=int(dd.A.sum()), n_A0=int((1 - dd.A).sum()),
                        m1=float(pt["m1"]), m0=float(pt["m0"]), ridge=float(pt["ridge"]))
        A_ = dd["A"].to_numpy()
        ps_, _, _, _ = tc.fit_ps(dd, covs_)
        w_ = tc.w_ate(A_, ps_)
        SA[name]["max_abs_smd_main_covs"] = float(max(abs(tc.smd(dd[v].to_numpy(float), A_, w_)) for v in COV_MAIN
                                                      if dd[v].std() > 0))
        print(name, SA[name]["est"], flush=True)
        save_r({**R, "sens": SA})
    # SA10 IPCW
    pt, bs = run(d14, ipcw_stats, "sa10_ipcw", 10)
    SA["sa10_ipcw"] = summarize(pt, bs, "md")
    SA["sa10_ipcw"].update(m1=float(pt["m1"]), m0=float(pt["m0"]), n=int(d14.obs7.sum()),
                           obs7_A1=[int(d14.obs7[d14.A == 1].sum()), int((d14.A == 1).sum())],
                           obs7_A0=[int(d14.obs7[d14.A == 0].sum()), int((d14.A == 0).sum())])
    Xc, _ = tc.design(d14, COV_MAIN)
    bc, _ = tc.logit_robust(np.column_stack([Xc, d14.A.to_numpy()]), d14.obs7.to_numpy(float))
    pc = tc._expit(np.column_stack([Xc, d14.A.to_numpy()]) @ bc)
    SA["sa10_ipcw"]["censor_model_auc"] = float(
        (stats.rankdata(pc)[d14.obs7 == 1].sum() - d14.obs7.sum() * (d14.obs7.sum() + 1) / 2) /
        (d14.obs7.sum() * (len(d14) - d14.obs7.sum())))
    save_r({**R, "sens": SA})
    print("sa10 完成", flush=True)
    # SA11 14 天窗口
    pt14, bs14 = run(d14, window14_stats, "sa11_window14", 11)
    W14 = {k: summarize(pt14, bs14, k) for k in ["dT_md", "dT_m1", "dT_m0"]}
    for y in ["cr", "eff_total"]:
        for s in ["r1", "r0", "rd"]:
            W14[f"{y}_{s}"] = summarize(pt14, bs14, f"{y}_{s}")
        W14[f"{y}_rr"] = summarize(pt14, bs14, f"{y}_lrr", log=True)
    A14 = d14["A"].to_numpy()
    ps14, _, _, _ = tc.fit_ps(d14, COV_MAIN)
    w14 = tc.w_ate(A14, ps14)
    W14["max_abs_smd_before"] = float(max(abs(tc.smd(d14[v].to_numpy(float), A14)) for v in COV_MAIN))
    W14["max_abs_smd_iptw"] = float(max(abs(tc.smd(d14[v].to_numpy(float), A14, w14)) for v in COV_MAIN))
    W14["weights"] = wsum(w14, A14)
    W14["time_median_A1"] = float(d14.time[A14 == 1].median())
    W14["time_median_A0"] = float(d14.time[A14 == 0].median())
    R["window14"] = W14
    SA["sa11_window14"] = dict(W14["dT_md"], n=int(len(d14)), m1=W14["dT_m1"]["est"], m0=W14["dT_m0"]["est"])
    describe(d14, w14, A14).to_csv(os.path.join(OUT, "table_s_baseline14.csv"), index=False, encoding="utf-8-sig")
    # SA13 E 值
    M = R["main"]
    sd_dT = float(np.sqrt((d7.dT[d7.A == 1].var(ddof=1) + d7.dT[d7.A == 0].var(ddof=1)) / 2))
    p = M["dT_md"]
    rr_c, ev_pt, ev_ci = tc.evalue_md(p["est"], p["lo"], p["hi"], sd_dT)
    cr = M["cr_rr"]
    ev2_pt, ev2_ci = tc.evalue_rr(cr["est"], cr["lo"], cr["hi"])
    SA["sa13_evalue"] = dict(sd_dT=sd_dT, d=p["est"] / sd_dT, rr_approx=float(rr_c), e_point=float(ev_pt),
                             e_ci=float(ev_ci), cr_e_point=float(ev2_pt), cr_e_ci=float(ev2_ci))
    R["sens"] = SA
    save_r(R)
    print("sa2 阶段完成", time.time() - t0)

# ================================================================== 阶段：sym
elif STAGE == "sym":
    R = load_r()
    SYM = {}
    for i, s in enumerate(["cough", "wheeze", "wsound"]):
        dd = d7[d7[f"{s}_pos"] == 1].reset_index(drop=True)
        pt, bs = run(dd, sym_stats(f"{s}_res", f"{s}_chg"), f"sym_{s}", 20 + i)
        A_ = dd["A"].to_numpy()
        ps_, _, _, flag_ = tc.fit_ps(dd, COV_MAIN)
        w_, wo_ = tc.w_ate(A_, ps_), tc.w_ato(A_, ps_)
        c0, c1 = dd[f"{s}0"].to_numpy(), dd[f"{s}1"].to_numpy()
        status = np.select([c1 == 0, c1 < c0, c1 == c0], ["完全缓解", "部分改善", "无变化"], "加重")
        dist = {}
        for a, nm in [(1, "A1"), (0, "A0")]:
            wa = w_[A_ == a]
            sa = status[A_ == a]
            dist[nm] = {k: float(wa[sa == k].sum() / wa.sum()) for k in ["完全缓解", "部分改善", "无变化", "加重"]}
            dist[nm + "_n"] = {k: int((sa == k).sum()) for k in ["完全缓解", "部分改善", "无变化", "加重"]}
        rec = dict(n=int(len(dd)), n_A1=int(A_.sum()), n_A0=int((1 - A_).sum()), ps_flag=flag_,
                   ps_range=[float(ps_.min()), float(ps_.max())],
                   ess_A1=float(tc.ess(w_[A_ == 1])), ess_A0=float(tc.ess(w_[A_ == 0])),
                   max_abs_smd_ipw=float(max(abs(tc.smd(dd[v].to_numpy(float), A_, w_)) for v in COV_MAIN if dd[v].std() > 0)),
                   max_abs_smd_ato=float(max(abs(tc.smd(dd[v].to_numpy(float), A_, wo_)) for v in COV_MAIN if dd[v].std() > 0)),
                   max_abs_smd_raw=float(max(abs(tc.smd(dd[v].to_numpy(float), A_)) for v in COV_MAIN if dd[v].std() > 0)),
                   raw_res=[int(dd[f"{s}_res"][A_ == 1].sum()), int(A_.sum()), int(dd[f"{s}_res"][A_ == 0].sum()), int((1 - A_).sum())],
                   dist=dist, boot_ridge_share=float(bs["ridge"].mean()))
        for tag in ["ipw", "ato"]:
            for k in ["r1", "r0", "rd", "chg_md"]:
                rec[f"{tag}_{k}"] = summarize(pt, bs, f"{tag}_{k}")
            rec[f"{tag}_rr"] = summarize(pt, bs, f"{tag}_lrr", log=True)
            rec[f"{tag}_chg_m1"] = float(pt[f"{tag}_chg_m1"])
            rec[f"{tag}_chg_m0"] = float(pt[f"{tag}_chg_m0"])
        SYM[s] = rec
        print(s, rec["ipw_rd"]["est"], rec["ato_rd"]["est"], flush=True)
        R["symptom"] = SYM
        save_r(R)

# ================================================================== 阶段：sub
elif STAGE == "sub":
    R = load_r()
    d7["ps"] = d7["ps"] if "ps" in d7 else tc.fit_ps(d7, COV_MAIN)[0]
    A7 = d7["A"].to_numpy()
    ps7, _, _, _ = tc.fit_ps(d7, COV_MAIN)
    w7 = tc.w_ate(A7, ps7)
    SUBG = [("age_grp", "年龄", ["3–5岁", "6–14岁"]),
            ("dx_cat", "诊断类别", ["喘息", "哮喘类", "咳喘"]),
            ("sev_grp", "基线严重度", ["基线总分≤2", "基线总分≥3"]),
            ("wsound0_pos", "基线哮鸣音", [1, 0]),
            ("resp_inf", "合并呼吸道感染", [1, 0]),
            ("neb", "雾化治疗", [1, 0]),
            ("abx", "抗生素", [1, 0])]
    # 支持续跑：只跑指定变量（用环境变量 SUB_ONLY 指定，逗号分隔）
    only = os.environ.get("SUB_ONLY", "")
    if only:
        SUBG = [t for t in SUBG if t[0] in only.split(",")]
    YESNO = ("wsound0_pos", "resp_inf", "neb", "abx")
    # 已有结果（若续跑）
    SG = R.get("subgroups", []) if only else []
    SG_SAP = R.get("subgroups_sap", []) if only else []
    done_vars = {e["变量"] for e in SG}
    SG = [e for e in SG if e["变量"] not in {l for _, l, _ in SUBG}]
    SG_SAP = [e for e in SG_SAP if e["变量"] not in {l for _, l, _ in SUBG}]
    off = 100
    for var, lab, levels in SUBG:
        off = 100 + 10 * [t[0] for t in SUBG].index(var)
        pt, bs = run(d7, subgroup_reg_fn(var, levels), f"subreg_{var}", off)
        k = len(levels) - 1
        if k == 1:
            p_int = tc.pct_ci(bs["int_1"])[2]
        else:
            bmat = bs[[f"int_{j + 1}" for j in range(k)]].dropna().to_numpy()
            V = np.cov(bmat, rowvar=False)
            bvec = np.array([pt[f"int_{j + 1}"] for j in range(k)])
            p_int = float(stats.chi2.sf(float(bvec @ np.linalg.solve(V, bvec)), k))
        for j, lev in enumerate(levels):
            idx = (d7[var] == lev).to_numpy()
            dd = d7.loc[idx]
            A_ = dd["A"].to_numpy()
            w_ = w7[idx]
            mx = float(max(abs(tc.smd(dd[v].to_numpy(float), A_, w_)) for v in COV_MAIN if dd[v].std() > 0))
            mx0 = float(max(abs(tc.smd(dd[v].to_numpy(float), A_)) for v in COV_MAIN if dd[v].std() > 0))
            s_ = summarize(pt, bs, f"eff_{j}")
            levlab = {1: "是", 0: "否"}.get(lev, lev) if var in YESNO else lev
            SG.append(dict(变量=lab, 亚组=str(levlab), n=int(len(dd)), n_A1=int(A_.sum()), n_A0=int((1 - A_).sum()),
                           m1=float(pt[f"m1_{j}"]), m0=float(pt[f"m0_{j}"]), md=s_["est"], lo=s_["lo"], hi=s_["hi"],
                           p=s_["p"], p_interaction=float(p_int), max_abs_smd_iptw_fullps=mx, max_abs_smd_raw=mx0))
        ests = []
        for lev in levels:
            dd = d7[d7[var] == lev].reset_index(drop=True)
            off2 = off + 1 + levels.index(lev)
            pt2, bs2 = run(dd, ipw_md_stats(COV_MAIN), f"sub_{var}_{lev}", off2)
            s_ = summarize(pt2, bs2, "md")
            A_ = dd["A"].to_numpy()
            ps_, _, _, flag_ = tc.fit_ps(dd, COV_MAIN)
            w_ = tc.w_ate(A_, ps_)
            mx = float(max(abs(tc.smd(dd[v].to_numpy(float), A_, w_)) for v in COV_MAIN if dd[v].std() > 0))
            levlab = {1: "是", 0: "否"}.get(lev, lev) if var in YESNO else lev
            ests.append(dict(变量=lab, 亚组=str(levlab), n=int(len(dd)), n_A1=int(A_.sum()), n_A0=int((1 - A_).sum()),
                             m1=float(pt2["m1"]), m0=float(pt2["m0"]), md=s_["est"], lo=s_["lo"], hi=s_["hi"], p=s_["p"],
                             se_boot=float(np.nanstd(bs2["md"], ddof=1)), ps_flag=flag_,
                             ps_min=float(ps_.min()), ps_max=float(ps_.max()), w_max=float(w_.max()),
                             boot_ridge_share=float(bs2["ridge"].mean()), max_abs_smd=mx))
        md_ = np.array([e["md"] for e in ests])
        se_ = np.array([e["se_boot"] for e in ests])
        wq = 1 / se_ ** 2
        pooled = np.sum(wq * md_) / np.sum(wq)
        Q = float(np.sum(wq * (md_ - pooled) ** 2))
        for e in ests:
            e["Q"] = Q
            e["p_interaction"] = float(stats.chi2.sf(Q, len(levels) - 1))
        SG_SAP.extend(ests)
        pd.DataFrame(SG).to_csv(os.path.join(OUT, "subgroups.csv"), index=False, encoding="utf-8-sig")
        pd.DataFrame(SG_SAP).to_csv(os.path.join(OUT, "subgroups_sap_refit.csv"), index=False, encoding="utf-8-sig")
        R["subgroups"], R["subgroups_sap"] = SG, SG_SAP
        save_r(R)
        print("亚组", var, "完成", flush=True)

# ================================================================== 阶段：final
elif STAGE == "final":
    R = load_r()
    R["meta"]["B"] = B
    R["meta"]["runtime_sec"] = round(time.time() - t0, 1)
    save_r(R)
    print("final 完成")
else:
    raise SystemExit("未知阶段：" + STAGE)

print("阶段", STAGE, "总用时", round(time.time() - t0, 1), "秒")
