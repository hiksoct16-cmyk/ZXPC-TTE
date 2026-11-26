#!/usr/bin/env Rscript
# 未加权平行线检验（R ordinal::nominal_test），用于与 Python 结果交叉验证
# 用法：Rscript 09_parallel_test_R.R <数据目录>
#       <数据目录> 为 01_prepare.py 的输出目录（含 analysis_7d.csv）

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) stop("用法：Rscript 09_parallel_test_R.R <数据目录>")
dir <- args[1]
d <- read.csv(file.path(dir, "analysis_7d.csv"))
d$resp_ord <- factor(d$resp_ord, ordered = TRUE)

suppressPackageStartupMessages(library(ordinal))
m <- clm(resp_ord ~ A, data = d)

cat("比例优势模型（未加权）：\n")
print(summary(m))
cat("\n平行线检验（nominal_test，H0：A 的效应在各切点相同）：\n")
print(nominal_test(m))
