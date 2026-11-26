# 中药院内制剂小儿止哮平喘颗粒治疗儿童热性哮喘的疗效：基于电子病历数据的目标试验模拟研究——统计分析代码

本仓库收录该研究全部统计分析代码，用于复现论文中的主要分析、敏感性分析、亚组分析及比例优势（平行线）假设检验。原始病历数据不随代码公布。

## 目录结构

```
02_分析代码/
├── 01_prepare.py          数据准备：读取原始工作簿，统一变量名，派生结局变量，输出分析数据集
├── 02_analysis.py         主分析：按阶段执行倾向评分、主分析、敏感性分析、亚组分析等
├── 08_match_orders.py     1:1 倾向评分匹配"200 种随机排序"补充分析（对应 SA3 稳健性）
├── 09_parallel_test.py    比例优势（平行线）假设检验：加权 Wald + 伪似然 LR + bootstrap
├── 09_parallel_test_R.R   未加权平行线检验的 R 交叉验证（ordinal::nominal_test，可选）
└── core/
    └── tte_core.py        核心函数库：PS 模型、权重、平衡诊断、IPTW/AIPW、比例优势模型、
                           PS 匹配、bootstrap、E 值
```

## 环境依赖

Python 3.10 及以上，依赖 `pandas`、`numpy`、`scipy`：

```
pip install pandas numpy scipy
```

`09_parallel_test_R.R` 为可选的 R 交叉验证脚本，需要 R 与 `ordinal` 包。

## 运行方式

随机种子固定为 `20261028`，bootstrap 默认 2000 次（每次重估倾向评分）。

```
# 1. 数据准备（原始数据目录需包含 止哮平喘颗粒-7d.xlsx 与 止哮平喘颗粒-14d.xlsx）
python 02_分析代码/01_prepare.py <原始数据目录> <数据目录>

# 2. 主分析（分阶段执行，结果合并写入 <结果目录>/results.json）
cd 02_分析代码
python 02_analysis.py <数据目录> <结果目录> ps
python 02_analysis.py <数据目录> <结果目录> main
python 02_analysis.py <数据目录> <结果目录> sa
python 02_analysis.py <数据目录> <结果目录> sa2
python 02_analysis.py <数据目录> <结果目录> sym
SUB_ONLY=age_grp,dx_cat,sev_grp python 02_analysis.py <数据目录> <结果目录> sub
SUB_ONLY=wsound0_pos,resp_inf,neb,abx python 02_analysis.py <数据目录> <结果目录> sub
python 02_analysis.py <数据目录> <结果目录> final

# 3. 补充分析
python 08_match_orders.py <数据目录> <输出目录> 200
python 09_parallel_test.py <数据目录> 2000 <输出目录>
Rscript 09_parallel_test_R.R <数据目录>    # 可选
```

`01_prepare.py` 输出的 `analysis_7d.csv`、`analysis_14d.csv` 即后续脚本的 `<数据目录>`。

