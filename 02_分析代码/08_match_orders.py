# -*- coding: utf-8 -*-
"""
08_match_orders.py —— 1:1 倾向评分匹配的“200 种随机排序”补充分析

背景
----
SAP v1.0 的 SA3 预设为“处理组按固定随机种子排序后贪心匹配，报告单一结果”。
论文的方法与结果部分另外报告了“200 种随机排序”下匹配估计的均值、2.5%～97.5%
分位区间和配对数范围。原分析代码中没有单独保存这段补充分析，本脚本将其独立保存，
便于复核；它不改变 SA3 的单次预设结果。

用法
----
    python 08_match_orders.py <数据目录> [输出目录] [排序次数]

    <数据目录>：需包含 01_prepare.py 生成的 analysis_7d.csv。
                若同目录还有 02_analysis.py 的 ps 阶段生成的 ps_weights_7d.csv，
                则直接使用其中的 ps 列；否则按 COV_MAIN 重新拟合倾向评分。
    [输出目录]：可选；给出时写入 match_orders_<N>.csv 和
                match_orders_<N>_summary.json。省略或写 "-" 时只打印汇总。
    [排序次数]：可选，默认 200。

输出
----
- match_orders_<N>.csv：每次排序的 seed、配对数、匹配后两组 dT 均值、MD、卡钳。
- match_orders_<N>_summary.json：均值、标准差、最小值、最大值、2.5%/97.5% 分位、
  配对数范围，以及预设单次种子 20261028 的结果。

说明
----
- 匹配沿用 tte_core.ps_match：1:1 最近邻、不放回、卡钳为 0.2 × logit(PS) 的合并
  标准差；处理组按随机顺序贪心匹配。
- 默认排序种子为 1..N。用 N=200、种子 1..200 复算，结果与论文结果部分的
  “均值 −0.21、2.5%～97.5% 分位 −0.32～−0.10、70～73 对”一致；摘要中的
  “−0.20”应为四舍五入/笔误，以结果部分的 −0.21 为准。
- 预设单次种子 20261028 同时报告，便于与表 4 的 SA3（−0.20，71 对）对照。
"""
import sys
import os
import json
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(HERE, "core")
if CORE not in sys.path:
    sys.path.insert(0, CORE)

import tte_core as tc  # noqa: E402

# 与 02_analysis.py 的 COV_MAIN 保持一致（顺序也保持一致）
COV_MAIN = [
    "age", "male", "dept_ed", "dx_asthma", "dx_kechuan",
    "cough0", "wheeze0", "wsound0", "resp_inf", "allergy", "famhx",
    "selfpay", "per_covid", "per_2023", "neb", "abx", "otcm",
]

SEED_PRESET = 20261028   # 与 02_analysis.py 的 SEED 一致
CALIPER = 0.2            # 与 SA3 一致：0.2 × logit(PS) 的标准差


def read_data(data_dir):
    """读取 01_prepare.py 生成的分析数据集，并做最基本的完整性检查。"""
    path = os.path.join(data_dir, "analysis_7d.csv")
    if not os.path.exists(path):
        raise SystemExit(
            f"找不到 {path}。请先运行：\n"
            f"  python 01_prepare.py <原始数据目录> <数据目录>"
        )
    d = pd.read_csv(path, encoding="utf-8-sig")
    need = {"empi", "A", "dT"}
    miss = need - set(d.columns)
    if miss:
        raise SystemExit(f"analysis_7d.csv 缺少列：{sorted(miss)}")

    A = d["A"].to_numpy()
    if pd.isna(A).any() or not set(np.unique(A)).issubset({0, 1}):
        raise SystemExit("A 列应为 0/1，且不能有缺失。")
    if d["dT"].isna().any():
        raise SystemExit("dT 列存在缺失。")

    # 与 01_prepare.py 的派生规则核对；若 CSV 只保留了部分列则跳过
    if {"total0", "total1"}.issubset(d.columns):
        ok = np.allclose(
            d["dT"].to_numpy(float),
            d["total1"].to_numpy(float) - d["total0"].to_numpy(float),
        )
        if not ok:
            raise SystemExit("dT 与 total1 - total0 不一致，请检查数据准备步骤。")

    return d


def get_ps(d, data_dir):
    """优先复用 ps 阶段的 ps；没有可用文件时按 COV_MAIN 重新拟合。"""
    path = os.path.join(data_dir, "ps_weights_7d.csv")
    if os.path.exists(path):
        w = pd.read_csv(path, encoding="utf-8-sig")
        if {"empi", "ps"}.issubset(w.columns) and len(w) == len(d):
            m = d[["empi"]].merge(w[["empi", "ps"]], on="empi", how="left")
            if len(m) == len(d) and m["ps"].notna().all():
                ps = m["ps"].to_numpy(float)
                if np.all(np.isfinite(ps)) and ps.min() > 0 and ps.max() < 1:
                    print(f"使用 {path} 中的倾向评分（n={len(d)}）。")
                    return ps, "ps_weights_7d.csv"
            print("ps_weights_7d.csv 不完整或无法与 7 天队列对齐，改为重新拟合 PS。")
        else:
            print("ps_weights_7d.csv 行数或列不符合预期，改为重新拟合 PS。")
    else:
        print("未找到 ps_weights_7d.csv，按 COV_MAIN 重新拟合 PS。")

    ps, _, used, flag = tc.fit_ps(d, COV_MAIN)
    if not (np.all(np.isfinite(ps)) and ps.min() > 0 and ps.max() < 1):
        raise SystemExit("重新拟合的 PS 存在非有限值或超出 (0,1) 的值。")
    print(
        f"PS 重新拟合完成：{len(used)} 个协变量，flag={flag}，"
        f"范围 {ps.min():.3f}～{ps.max():.3f}。"
    )
    return ps, "refit"


def one_order(d, ps, A, seed, caliper=CALIPER):
    """按给定随机种子做一次 1:1 匹配，返回匹配样本的 MD 与两组均值。"""
    pairs, cal = tc.ps_match(ps, A, caliper=caliper, seed=seed)
    y = d["dT"].to_numpy(float)
    if not pairs:
        return dict(
            seed=int(seed), n_pairs=0,
            md=np.nan, m1=np.nan, m0=np.nan, caliper=float(cal),
        )
    ti = np.fromiter((t for t, _ in pairs), dtype=int, count=len(pairs))
    ci = np.fromiter((c for _, c in pairs), dtype=int, count=len(pairs))
    m1 = float(y[ti].mean())
    m0 = float(y[ci].mean())
    return dict(
        seed=int(seed), n_pairs=int(len(pairs)),
        md=m1 - m0, m1=m1, m0=m0, caliper=float(cal),
    )


def summarize(res):
    """汇总 200 次（或 N 次）匹配的 MD 分布与配对数。"""
    md = res["md"].to_numpy(float)
    ok = np.isfinite(md)
    md = md[ok]
    out = {
        "n_orders": int(len(res)),
        "n_valid": int(ok.sum()),
        "n_pairs_min": int(res["n_pairs"].min()),
        "n_pairs_max": int(res["n_pairs"].max()),
        "n_pairs_mean": float(res["n_pairs"].mean()),
    }
    if len(md) == 0:
        out.update(mean=None, sd=None, min=None, max=None, p2_5=None, p97_5=None, median=None)
        return out
    q = np.percentile(md, [2.5, 50.0, 97.5])
    out.update(
        mean=float(md.mean()),
        sd=float(md.std(ddof=1)) if len(md) > 1 else None,
        min=float(md.min()),
        max=float(md.max()),
        p2_5=float(q[0]),
        median=float(q[1]),
        p97_5=float(q[2]),
    )
    return out


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return

    data_dir = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) >= 3 and sys.argv[2] not in ("", "-") else None
    n_orders = int(sys.argv[3]) if len(sys.argv) >= 4 else 200
    if n_orders < 1:
        raise SystemExit("排序次数应为正整数。")

    t0 = time.time()
    d = read_data(data_dir)
    A = d["A"].to_numpy(int)
    ps, ps_source = get_ps(d, data_dir)

    rows = [one_order(d, ps, A, seed) for seed in range(1, n_orders + 1)]
    res = pd.DataFrame(rows)
    preset = one_order(d, ps, A, SEED_PRESET)

    sm = summarize(res)
    sm["preset"] = preset
    sm["settings"] = {
        "n_orders": int(n_orders),
        "seeds": f"1..{n_orders}",
        "caliper": float(CALIPER),
        "ps_source": ps_source,
        "seed_preset": int(SEED_PRESET),
        "n_patients": int(len(d)),
        "n_A1": int(A.sum()),
        "n_A0": int((1 - A).sum()),
        "data_file": os.path.abspath(os.path.join(data_dir, "analysis_7d.csv")),
        "runtime_sec": round(time.time() - t0, 2),
    }

    print()
    if sm["mean"] is None:
        print(f"{n_orders} 种随机排序：无有效匹配结果。")
    else:
        sd_txt = f"{sm['sd']:.4f}" if sm["sd"] is not None else "NA"
        print(
            f"{n_orders} 种随机排序：均值 {sm['mean']:+.4f}，"
            f"SD {sd_txt}，"
            f"2.5%～97.5% 分位 {sm['p2_5']:+.4f}～{sm['p97_5']:+.4f}"
        )
    print(
        f"配对数：{sm['n_pairs_min']}～{sm['n_pairs_max']}"
        f"（均值 {sm['n_pairs_mean']:.2f}）"
    )
    print(
        f"预设单次（seed={SEED_PRESET}）：MD {preset['md']:+.4f}，"
        f"{preset['n_pairs']} 对"
    )

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        csv_path = os.path.join(out_dir, f"match_orders_{n_orders}.csv")
        json_path = os.path.join(out_dir, f"match_orders_{n_orders}_summary.json")
        res.to_csv(csv_path, index=False, encoding="utf-8-sig")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(sm, f, ensure_ascii=False, indent=1, default=float)
        print(f"\n已写入：{csv_path}")
        print(f"已写入：{json_path}")


if __name__ == "__main__":
    main()
