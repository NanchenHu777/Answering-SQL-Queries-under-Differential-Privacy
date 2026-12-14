"""
论文实验设置常量（*Race to the Top*, SIGMOD'22）

集中管理论文中明确给出的公开参数与实验配置，
避免这些值散落在各处、且被数据相关的兜底逻辑悄悄覆盖。

出处（论文 R2T 原文）：

- Section 10.1 Setup:
  "The failure probability β in R2T is set to 0.1.
   The default DP parameter is ε = 0.8."

- Table 1 脚注 / Section 10.1:
  "...we set GS_Q = 10^6."  （对所有数据集统一取值）

- Section 10.3 Scalability:
  "we used TPC-H datasets with scale factors ranging from 2^-3 to 2^3"
  （论文的可扩展性实验用 2 的幂次 SF）

- Section 10.1:
  "...was repeated 100 times and we report the average running time."
  "we remove the best 20 and worst 20 runs, and report the average error
   of the remaining 60 runs."

因此本项目的正式实验默认值与论文一致。

⚠️ 两个不同的 GS 常量，不要混用
--------------------------------
- `PAPER_GS` = 10^6：论文 Section 10.1 的**事实**，用于复现/对照论文。
- `DEFAULT_GS` = 2^20：**本项目**主实验固定使用的公开参数，
  是代码里各处「默认 GS」的唯一来源。

两者都是**公开、与数据无关**的常量；差别只是公开上界的取值，
候选数 L = ceil(log2(GS)) 在 10^6 与 2^20 下同为 20。
"""

from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# 核心公开参数
# ---------------------------------------------------------------------------

#: 全局敏感度的公开上界 GS_Q。论文对所有数据集统一取 10^6。
#: 这是**公开参数**，不能由数据推出的 DS 代替（否则 τ 序列会泄露数据）。
PAPER_GS = 10 ** 6

#: 本项目**默认**使用的公开 GS = 2^20 = 1,048,576。
#:
#: ⚠️ 与论文参数严格区分：
#:    - `PAPER_GS` = 10^6 —— 论文 Section 10.1 的**事实**，**不得**修改；
#:    - `DEFAULT_GS` = 2^20 —— 本项目主实验固定使用的公开参数。
#:
#: 选 2^20 的原因：它是 2 的幂，τ 序列长度 L = ceil(log2(GS)) = 20，
#: 且相对本项目所有查询（Q3/Q5/Q10/Q12）上实测的 DS 足够保守；
#: 同时噪声尺度比 GS=2^30 的历史对照更小 —— R2T 的误差只随 log(GS) 增长。
#:
#: 与论文 10^6 的差别只在**公开上界的取值**：两者的候选数 L 都是 20
#: （ceil(log2(10^6)) = ceil(log2(2^20)) = 20），
#: 因此 τ 序列长度一致；噪声尺度与 Theorem 5.1 常数都按候选数 L 计算，
#: 在同一口径下二者自洽。
DEFAULT_GS = 2 ** 20

#: 失败概率上界 β（论文 Section 10.1）
PAPER_BETA = 0.1

#: 默认隐私预算 ε（论文 Section 10.1: "The default DP parameter is ε = 0.8"）
PAPER_EPSILON = 0.8

#: 论文用于可扩展性实验的 scale factor 序列（Section 10.3, 2^-3 .. 2^3）
PAPER_SCALE_FACTORS: Tuple[float, ...] = (
    0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0,
)

#: 论文 Figure 7 用来做可扩展性实验的三条查询
PAPER_SCALABILITY_QIDS: Tuple[int, ...] = (3, 12, 20)

#: 论文 Table 5 用于 SPJA 实验的 10 条 TPC-H 查询
PAPER_SPJA_QIDS: Tuple[int, ...] = (3, 12, 20, 5, 8, 21, 7, 11, 18, 10)

#: 论文 Table 5 中各查询的精确答案（用于校验我们的数据规模是否对得上）
#:
#: ⚠️ 关键：论文这一列报的是 **join 结果的行数**，不是金额聚合值。
#:    证据：Q10 = 1,500,000 恰是 SF=1 的 orders 行数；
#:          Q12/Q20/Q21 = 6,000,000 恰是 SF=1 的 lineitem 行数 (6,001,215)。
#:    所以论文 Table 5 报的是 **COUNT 语义**（ψ≡1）下的相对误差。
#:    要复现论文，请用 `--aggregation COUNT`。
PAPER_TABLE5_VALUES: Dict[int, float] = {
    3: 2_890_000,
    12: 6_000_000,
    20: 6_000_000,
    5: 240_000,
    8: 1_830_000,
    21: 6_000_000,
    7: 218_000_000,
    11: 2_000_000,
    18: 153_000_000,
    10: 1_500_000,
}

#: 论文 Table 5 用的聚合语义
PAPER_AGGREGATION = "COUNT"

#: 论文 Table 5 用的数据集规模（Section 10.1："datasets of scale 2^-3 ... 2^3"）
PAPER_TABLE5_SCALE_FACTOR = 1.0

#: 论文 Theorem 5.1 的常数 K = 4·log2(GS)·ln(log2(GS)/β)
#: 用于计算「相对误差理论上界」，也是尺度无关的正确性判据：
#:
#:     rel_err_bound = K · (DS/|Q|) / ε
#:
#: ⚠️ 实现细节：`log2(GS)` 一律使用**候选数** L = ceil(log2(GS))，
#:    与 `RaceToTop.num_tau` / `tau_count` 完全一致。
#:    GS 不是 2 的幂时（如论文的 10^6 → L = 20），
#:    若用 log2(10^6) ≈ 19.93 会与实际 τ 序列长度不一致，
#:    导致噪声尺度、偏移惩罚与理论上界三者不自洽。
def theorem51_constant(gs: float = PAPER_GS, beta: float = PAPER_BETA) -> float:
    """论文 Theorem 5.1 的常数 K = 4·L·ln(L/β)，其中 L = ceil(log2(GS))。

    Args:
        gs: 公开的全局敏感度上界（必须是正的有限数）
        beta: 失败概率上界（必须落在 (0, 1)）

    Returns:
        论文常数 K（有限正数）

    Raises:
        ValueError: gs 非有限/非正，或 beta 不在 (0, 1) 内。
    """
    import math

    if isinstance(gs, bool) or not isinstance(gs, (int, float)):
        raise ValueError(f"gs 必须是实数，得到 {gs!r}")
    if not math.isfinite(gs) or gs <= 0:
        raise ValueError(f"gs 必须是正的有限数，得到 {gs!r}")

    if isinstance(beta, bool) or not isinstance(beta, (int, float)):
        raise ValueError(f"beta 必须是实数，得到 {beta!r}")
    if not math.isfinite(beta) or not (0 < beta < 1):
        raise ValueError(f"beta 必须落在 (0, 1) 内，得到 {beta!r}")

    # 候选数 L = ceil(log2(GS))，与 RaceToTop.num_tau / tau_count 一致
    log_gs = float(tau_count(float(gs)))
    return 4.0 * log_gs * math.log(log_gs / float(beta))

#: 论文 Table 5 中 R2T 的相对误差（%），用于对照
PAPER_TABLE5_R2T_RELATIVE_ERROR: Dict[int, float] = {
    3: 0.254,
    12: 0.0229,
    20: 0.579,
    5: 1.626,
    8: 1.92,
    21: 0.654,
    7: 0.607,
    11: 1.82,
    18: 0.132,
    10: 0.174,
}

#: 噪声重采样统计的默认次数（论文重复 100 次）
PAPER_NUM_RESAMPLES = 100

#: 论文剔除最好 20 次 / 最差 20 次后，统计剩余 60 次
PAPER_TRIM_TOP = 20
PAPER_TRIM_BOTTOM = 20


def is_power_of_two_gs(gs: float) -> bool:
    """GS 是否是 2 的幂（τ 序列长度 = log2(GS) 需为整数）"""
    if gs < 1:
        return False
    import math
    lg = math.log2(gs)
    return abs(lg - round(lg)) < 1e-9


def tau_count(gs: float) -> int:
    """实现候选数 ceil(log2(GS))，向上覆盖公开上界，与 LPBuilder 一致。"""
    import math
    if gs <= 1:
        return 1
    return int(math.ceil(math.log2(gs)))


__all__ = [
    "PAPER_GS",
    "DEFAULT_GS",
    "PAPER_BETA",
    "PAPER_EPSILON",
    "PAPER_SCALE_FACTORS",
    "PAPER_SCALABILITY_QIDS",
    "PAPER_SPJA_QIDS",
    "PAPER_TABLE5_VALUES",
    "PAPER_TABLE5_R2T_RELATIVE_ERROR",
    "PAPER_AGGREGATION",
    "PAPER_TABLE5_SCALE_FACTOR",
    "PAPER_NUM_RESAMPLES",
    "PAPER_TRIM_TOP",
    "PAPER_TRIM_BOTTOM",
    "theorem51_constant",
    "is_power_of_two_gs",
    "tau_count",
]
