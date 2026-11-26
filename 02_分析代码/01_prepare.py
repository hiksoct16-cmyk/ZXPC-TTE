# -*- coding: utf-8 -*-
"""
01_数据准备：读取 7d / 14d 原始表，统一变量名，构建协变量与结局变量，输出分析数据集。
用法：python 01_prepare.py <原始数据目录> <输出目录>
"""
import sys, os
import numpy as np
import pandas as pd

RAW = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else "."
os.makedirs(OUT, exist_ok=True)

f7 = os.path.join(RAW, "止哮平喘颗粒-7d.xlsx")
f14 = os.path.join(RAW, "止哮平喘颗粒-14d.xlsx")
d7 = pd.read_excel(f7)
d14 = pd.read_excel(f14)

# ---------- 统一列名 ----------
map7 = {"咳嗽_index": "cough0", "喘息_index": "wheeze0", "哮鸣音_index": "wsound0", "总分_index": "total0",
        "咳嗽_7d": "cough1", "喘息_7d": "wheeze1", "哮鸣音_7d": "wsound1", "总分_7d": "total1", "time_7d": "time"}
map14 = {"kesou_index": "cough0", "chuanxi_index": "wheeze0", "xiaoming_index": "wsound0", "总分_index": "total0",
         "kesou_14d": "cough1", "chuanxi_14d": "wheeze1", "xiaoming_14d": "wsound1", "总分_14d": "total1",
         "time_14d": "time", "kesou_7d": "cough7", "chuanxi_7d": "wheeze7", "xiaoming_7": "wsound7", "总分_7d": "total7"}


def dx_category(code: str) -> str:
    code = str(code)
    if "R06.202" in code:
        return "喘息"
    if code.startswith("J45") or code in ("A10.04.03", "BEZ030"):
        return "哮喘类"
    if code == "BNF052":
        return "咳喘"
    raise ValueError(f"未归类的诊断编码: {code}")


def season_of(m: int) -> str:
    return {3: "春", 4: "春", 5: "春", 6: "夏", 7: "夏", 8: "夏", 9: "秋", 10: "秋", 11: "秋"}.get(m, "冬")


def build(df: pd.DataFrame, cmap: dict) -> pd.DataFrame:
    x = df.rename(columns=cmap).copy()
    o = pd.DataFrame({"empi": x["empi"]})
    o["A"] = x["intervention"].astype(int)
    o["age"] = x["index_age"].astype(float)
    o["male"] = (x["sex"] == "男").astype(int)
    o["dept_ed"] = (x["index_department"] == "急诊儿科").astype(int)
    o["dx_cat"] = x["index_diagnosis_codes"].map(dx_category)
    o["dx_asthma"] = (o["dx_cat"] == "哮喘类").astype(int)
    o["dx_kechuan"] = (o["dx_cat"] == "咳喘").astype(int)
    for c in ["cough0", "wheeze0", "wsound0", "total0", "cough1", "wheeze1", "wsound1", "total1", "time"]:
        o[c] = x[c].astype(float)
    o["resp_inf"] = x["合并呼吸道感染"].astype(int)
    o["allergy"] = x["合并过敏"].astype(int)
    o["famhx"] = x["family_disease_history"].astype(int)
    o["selfpay"] = (x["insurance_type"] == "自费").astype(int)
    vt = pd.to_datetime(x["index_visit_time"])
    o["visit_date"] = vt.dt.strftime("%Y-%m-%d")
    o["year"] = vt.dt.year
    o["period"] = np.select([o["year"] <= 2019, o["year"] <= 2022], ["≤2019", "2020–2022"], "2023")
    o["per_covid"] = (o["period"] == "2020–2022").astype(int)
    o["per_2023"] = (o["period"] == "2023").astype(int)
    o["season"] = vt.dt.month.map(season_of)
    for s in ["夏", "秋", "冬"]:
        o[f"sea_{s}"] = (o["season"] == s).astype(int)
    o["eth_recorded"] = (x["ethnicity"] != "未知").astype(int)
    o["neb"] = x["使用雾化"].astype(int)
    o["abx"] = x["使用抗生素"].astype(int)
    o["otcm"] = x["使用相关中药"].astype(int)
    # 扩展模型用：年龄平方、基线症状分类编码
    o["age2"] = (o["age"] - o["age"].mean()) ** 2
    o["cough0_ge2"] = (o["cough0"] >= 2).astype(int)
    o["wheeze0_pos"] = (o["wheeze0"] > 0).astype(int)
    o["wheeze0_ge2"] = (o["wheeze0"] >= 2).astype(int)
    o["wsound0_pos"] = (o["wsound0"] > 0).astype(int)
    o["wsound0_ge2"] = (o["wsound0"] >= 2).astype(int)
    o["age_grp"] = np.where(o["age"] <= 5, "3–5岁", "6–14岁")
    o["sev_grp"] = np.where(o["total0"] <= 2, "基线总分≤2", "基线总分≥3")

    # ---------- 结局 ----------
    o["dT"] = o["total1"] - o["total0"]                     # 主要结局：总积分变化（负值=改善）
    o["cr"] = (o["total1"] == 0).astype(int)                # S1 症状完全缓解
    ei = (o["total0"] - o["total1"]) / o["total0"]           # S2 疗效指数
    o["eff_index"] = ei
    o["eff_cat"] = np.select([ei >= 0.95, ei >= 0.70, ei >= 0.30], ["临床痊愈", "显效", "有效"], "无效")
    o["eff_total"] = (ei >= 0.30).astype(int)               # 总有效率
    o["eff_marked"] = (ei >= 0.70).astype(int)              # 显效率（含痊愈）
    ch = np.column_stack([o["cough1"] - o["cough0"], o["wheeze1"] - o["wheeze0"], o["wsound1"] - o["wsound0"]])
    n_impr = (ch < 0).sum(1)
    n_worse = (ch > 0).sum(1)
    ordv = np.where(o["total1"] == 0, 3,
                    np.where((n_impr > 0) & (n_worse == 0), 2,
                             np.where((n_worse > 0) & (n_impr == 0), 0, 1)))
    o["resp_ord"] = ordv                                    # S3 0=加重,1=无变化/混合,2=部分缓解,3=完全缓解
    for s in ["cough", "wheeze", "wsound"]:                  # S4/S5 单项症状
        pos = o[f"{s}0"] > 0
        o[f"{s}_pos"] = pos.astype(int)
        o[f"{s}_res"] = np.where(pos, (o[f"{s}1"] == 0).astype(float), np.nan)
        o[f"{s}_chg"] = np.where(pos, o[f"{s}1"] - o[f"{s}0"], np.nan)
    # 与原表派生变量核对
    chk = x["overall_response"].map({"complete_response": 3, "partial_response": 2, "unchanged": 1,
                                     "mixed_or_discordant": 1, "worsened": 0})
    assert (chk.values == o["resp_ord"].values).all(), "整体应答派生不一致"
    assert (x["total_score_change"].values == o["dT"].values).all(), "总分变化不一致"
    assert (o["total0"] == o["cough0"] + o["wheeze0"] + o["wsound0"]).all()
    assert (o["total1"] == o["cough1"] + o["wheeze1"] + o["wsound1"]).all()
    assert o["total0"].min() >= 1, "存在基线无症状者"
    return o, x


a7, x7 = build(d7, map7)
a14, x14 = build(d14, map14)
# 14d 队列：7 天内是否有评分（IPCW 用）及 7 天结局
a14["obs7"] = x14["cough7"].notna().astype(int)
a14["dT7"] = x14["total7"] - x14["total0"]
assert a14["empi"].is_unique and a7["empi"].is_unique
# 核对：7d 队列应全部包含在 14d 队列中，且 7 天结局一致
m = a7.merge(a14[["empi", "obs7", "dT7"]], on="empi", how="left")
assert m["obs7"].eq(1).all() and (m["dT"] == m["dT7"]).all()
anom = a14.loc[(a14["obs7"] == 0) & (a14["time"] <= 7), "empi"].tolist()

a7.to_csv(os.path.join(OUT, "analysis_7d.csv"), index=False, encoding="utf-8-sig")
a14.to_csv(os.path.join(OUT, "analysis_14d.csv"), index=False, encoding="utf-8-sig")
print("7d:", a7.shape, a7.A.value_counts().to_dict())
print("14d:", a14.shape, a14.A.value_counts().to_dict(), "obs7:", a14.obs7.value_counts().to_dict())
print("14d 中 time≤7 但无 7 天评分者:", anom)
print("诊断类别(7d):", pd.crosstab(a7.dx_cat, a7.A).to_dict())
print("时期(7d):", pd.crosstab(a7.period, a7.A).to_dict())
