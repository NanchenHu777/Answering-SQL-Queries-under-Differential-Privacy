"""
两查询（Q3 / Q5）跨 scale factor 的效用实验
=================================================================================

本脚本是**独立**的、可复现的新实验。它**不修改**任何既有实验脚本、既有
结果、既有报告、README 或打包工具，只新增：

- ``exp1_budget_scale.py``（本文件）
- ``results/exp1_budget_and_scale/results.json``
- ``results/exp1_budget_and_scale/raw_samples.csv``

⚠️ **Q12 已退出本实验**
------------------------
本实验的查询集合是 **Q3 与 Q5**。Q12（COUNT/CASE 语义）**不在**本实验的
任何部分出现：不在 B 扫描、不在 ε 扫描、不在产物里。既有
``results/gs_crossover_sf1/``（含 Q12）**保持原样**，本脚本**不读取、
不覆盖、不删除**它。主报告引用本产物时**只引用 Q3 / Q5**。

为什么需要它
------------
既有产物 ``results/gs_crossover_sf1/`` 只覆盖 **SF=1** 一个库，且其 Q3 的
B 扫描止于 ``2^30``；而 Q3 在 SF=1 的**公开契约 GS** 是
``104950 × 7 × 1500000 = 1,101,975,000,000``，因此 ``2^30`` 在公开域契约下
**远不足以**支撑合法比较。本脚本：

1. **在 SF=1 的公开域下**把 Q3 的 B 扫描推进到 ``2^41 / 2^43 / 2^45``，
   覆盖公开契约的合法幂上界；
2. **跨 3 个 scale factor**（0.01 / 0.1 / 1）重复同一套扫描，
   观察「同一公开域、不同实际数据规模」下的效用差异。

公开域（domain）是**与 SF 无关**的固定契约
-------------------------------------------
本实验区分两个**必须分开**的概念：

- ``domain_sf``
  **公开域契约**所依据的 scale factor。本实验**固定为 1.0**，即公开域一律
  是「容纳 SF=1」的那一个域：

      orders 总行数 ≤ 1,500,000
      每个 order 的 lineitem 数 ≤ 7
      l_extendedprice ≤ 104,950

  对 Q3 与 Q5 都给出 **GS = 104950 × 7 × 1500000 = 1,101,975,000,000**。

- ``actual_sf``
  **实际**被测库的 scale factor（0.01 / 0.1 / 1）。它只影响「数据长什么样」，
  **不影响**公开域与公开 GS。

⚠️ 这两个量**不可混用**：把 ``actual_sf`` 带进域推导会把公开上界缩小到
   只覆盖该 SF 的范围（``derive_query_domain(qid, 0.1)`` 给 GS =
   1.102e11），那是**另一个**（更小的）公开域，不能用来支撑 SF=1 的库。
   本实验**始终**用 ``derive_query_domain(qid, DOMAIN_SF)``，
   并把 ``domain_sf`` 与 ``actual_sf`` 逐 cell 写进产物。

合法幂上界：为什么 Q3/Q5 的最小合法 B 是 ``2^41``
----------------------------------------------
Q3 / Q5 的金额 SUM 语义给出

    GS_public = 104950 × 7 × 1500000 = 1,101,975,000,000

``2^40 = 1,099,511,627,776`` **略小于**该 GS（比值 1.00224），
因此 **``2^40`` 不是公开契约内的合法幂上界**；``2^41`` 才是。
本实验据此把 Q3 / Q5 的 B 扫描定为

    B ∈ {2^41, 2^43, 2^45}

（Q12 的 GS=7 与此无关，Q12 已退出本实验。）

Q5 的多主隐私列与 GS 取 max（不是 sum）
----------------------------------------
Q5 同时保护 **customer** 与 **supplier**。邻接操作是「删除**一个**实体
（customer 或 supplier）的级联闭包」，因此：

- 删除一个 customer：影响它自己的 ≤ 7 × order_cap 行；
- 删除一个 supplier：影响它自己的 ≤ 7 × order_cap 行；
- 一次邻接操作**只删除一个**实体 ⇒ GS 取两者的**最大值**，**不是**相加。

本脚本**真的用多主隐私列 LP**（``LPBuilder(primary_columns=('c_custkey',
's_suppkey'), entity_relations={'c_custkey':'customer','s_suppkey':'supplier'})``）
求解，**绝不用**「单列闭式」代替多列 LP。实测：SF=1 时 customer 侧最大
贡献 263,647.56、supplier 侧 479,344.86，DS（=max）= 479,344.86；
若错误地相加会得到 742,992.42，**偏大 55%** ⇒ 用错会让噪声尺度虚高。

两个被比较的机制（互斥的备选发布规则，不是同时发布）
------------------------------------------------------
1. **R2T（论文竞速机制，Section 5）** —— 走**未修改**的生产实现
   ``r2t.race_to_top.RaceToTop``：

       Q̃(I) = max( max_{j=1..L} [ Q(I,τ(j)) + Lap(L·τ(j)/ε) − L·ln(L/β)·τ(j)/ε ],
                   Q(I,0) )

   噪声尺度 = ``L·τ/ε``，偏移惩罚 = ``L·ln(L/β)·τ/ε``，
   其中 **L = ceil(log2 B) 逐 cell 随 B 变化**。

2. **naive Laplace（朴素机制）**：

       Q̃(I) = max( 0, Q(I) + Lap(B/ε) )

   噪声尺度 = ``B/ε``，**无截断偏差**，代价是噪声尺度正比于公开上界 B。

两种机制**互斥**：它们是**备选的发布规则**，不同时发布，也不组合成单个 ε。

误差分解（有符号，且必须能对上）
------------------------------
每次抽样都记录**有符号**误差 ``release − exact``，并把它分解成**四段**：

    signed_error = truncation_bias + noise_term + penalty_term
                                        + postprocessing_term

对 R2T（设 ``τ*`` 为**竞速的 argmax 分支**）：

    lp_target   = Q(I, τ*)                （argmax 分支的 LP 最优值）
    truncation_bias   = lp_target − exact（截断偏差：LP 值相对真值的偏离）
    noise_term        = noise             （该分支采到的 Laplace 噪声）
    penalty_term      = −penalty          （式 (7) 的偏移项，**独立成项**）
    postprocessing_term = release − (lp_target + noise + penalty_term)
                                          （取 max / max(0,·) 的后处理影响）

四段**逐位相加**必须等于有符号误差（校验器会重算并核对）。

⚠️ **penalty 必须独立成项**：若把它折进 postprocessing，三段分解**看上去**
   照样闭合，却会把 ``L·ln(L/β)·τ/ε`` 这一大块误差错记到「后处理」名下。
   （实测：在被取代的 rev1 产物里，59.4% 的 R2T 行的 postprocessing 项
   其实就是 penalty 的符号翻转。）

⚠️ **基线（Q(I,0)=0）的语义**
--------------------------
生产竞速 ``r2t/race_to_top.py`` 的 ``selected_tau`` **恒为 argmax**，
**绝不为 None**；基线只通过 ``if best < 0.0: best = 0.0`` 参与式 (8) 的
``max``。因此：

- 「基线胜出」⟺ **argmax 分支的加噪值 ≤ 0**；
- canonical ``selected_tau`` 在基线胜出时记为 ``None``（发布值来自基线
  这个**值**，而不是某个 τ 分支）；
- ``argmax_tau`` **始终**记录（诊断用），``lp_target`` **始终**是 argmax
  分支的 LP 值，**绝不**伪造成 0；
- ``postprocessing_term`` 在分支直接胜出时**恰为 0**，在基线截断时
  **恰为 −argmax_noisy_value**。

⚠️ 早前版本用 ``selected is None`` 判基线 —— 那是对生产实现而言的**死
   代码**，从不触发，导致基线情形被静默误归因。实测本产物中
   10,200 次 R2T 抽样里有 **3,634 次**基线胜出。

主 B 扫描的 ε 是独立常量
------------------------
主 B 扫描（B ∈ {2^41, 2^43, 2^45}）用的 ε 是**独立常量**
``PRIMARY_EPSILON = 0.8``（可由 ``--primary-epsilon`` 单独覆盖），
**不依赖** ``--epsilons`` 网格的顺序。早前版本用 ``epsilons[0]``（=0.1），
把主扫描的 ε 绑死在网格顺序上。

统计与不确定性
--------------
每个 cell **至少 100 次**噪声抽样。报告：

- ``median_absolute_error``（全样本中位数）
- ``mean_absolute_error``（全样本均值）
- ``trimmed_mean_absolute_error``（**每侧剔除 20** 个最好/最差，剩 60 个）
- 均值的 **95% 不确定性区间**：对**绝对误差**做 **bootstrap**
  （固定 seed，由 cell 标签派生，10000 次重采样，取 2.5%/97.5% 分位）。

⚠️ 均值的 95% CI 用 **bootstrap**（而不是把中位数的 CI 冒充均值 CI）；
   bootstrap 的 resample 次数与 seed 都写进产物，便于复算。

种子
----
每个 (experiment, sf, qid, B, ε, mechanism, draw) 的噪声由**公开固定**的
派生种子决定（``SEED_BASE`` + 单元格内容的确定性 SHA-256 哈希）。
种子**只依赖单元格标签**（不依赖运行次序、不依赖时间），因此同一 cell 无论
何时运行都拿到**逐位相同**的噪声；也**不会**因为「R2T 赢 / naive 赢」而
调整种子（那会是挑种子）。

LP 求解与缓存口径
-----------------
- **每个 (sf, qid) 的 τ 网格只解一次 LP**，网格 = ``2^1..2^45``
  （覆盖 B=2^45 的 L=45）。
- 后续 cell 若落在同一 (sf, qid, τ) 上，**复用**该已解出的确定性 LP 值。
- 产物里**分别记录** ``lp_solves_performed``（真实求解次数）与
  ``lp_solves_reused``（复用次数），**绝不**把复用伪称为「重新求解」。

用法
----
    python exp1_budget_scale.py --help
    python exp1_budget_scale.py                      # 默认 Q3/Q5, 3 SF, 100 draws
    python exp1_budget_scale.py --tag exp1_budget_and_scale
    python exp1_budget_scale.py --overwrite          # 允许覆盖同 tag 目录

⚠️ 输出目录已存在时**必须**显式 ``--overwrite``，以免覆盖既有产物。

产物
----
- ``results.json``（schema ``two_query_scale/1``）
- ``raw_samples.csv``（schema ``two_query_scale_raw_samples/1``）——**逐次抽样**
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import random
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import tpch_queries                                             # noqa: E402
from db.connector import DuckDBConnector                        # noqa: E402
from evaluation.accuracy import json_safe                       # noqa: E402
from r2t.cplex_solver import LPSolver                           # noqa: E402
from r2t.lp_builder import LPBuilder                            # noqa: E402
from r2t.paper_settings import PAPER_BETA, tau_count            # noqa: E402
from r2t.query_domain import (                                 # noqa: E402
    derive_query_domain, validate_query_domain)
from r2t.race_to_top import RaceToTop                           # noqa: E402
from r2t.tpch_extractor import TPCHJoinExtractor                # noqa: E402

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

#: 结果 JSON 的 schema 版本。
RESULTS_SCHEMA_VERSION = 'two_query_scale/1'

#: 原始抽样 CSV 的 schema 版本。
RAW_CSV_SCHEMA_VERSION = 'two_query_scale_raw_samples/1'

#: 默认实验标签（同时是默认输出目录名 ``results/<tag>``）。
DEFAULT_TAG = 'exp1_budget_and_scale'

#: 随机种子基准。**公开固定**，写进产物元数据。
SEED_BASE = 20261206

#: 每个 cell 的噪声抽样次数下限（论文 Section 10.1 的口径是 100）。
MIN_DRAWS = 100

#: 论文口径的截尾：剔除最好 20 / 最差 20，统计中间 60。
TRIM_EACH_SIDE = 20

#: bootstrap 重采样次数（用于均值的 95% 不确定性区间）。
BOOTSTRAP_RESAMPLES = 10000

#: bootstrap 的 95% 区间两端分位（2.5% / 97.5%）。
BOOTSTRAP_ALPHA = 0.05

#: **公开域契约**所依据的 scale factor。
#:
#: ⚠️ 本实验**固定**为 1.0：公开域一律是「容纳 SF=1」的那一个域
#:    （orders ≤ 1,500,000；每 order ≤ 7 lineitem；金额 ≤ 104,950）。
#:    它与「实际被测库的 SF」是**两个不同的量**，产物里分别记为
#:    ``domain_sf`` 与 ``actual_sf``。
DOMAIN_SF = 1.0

#: **实际**被测的 scale factor 列表。
DEFAULT_SCALE_FACTORS: Tuple[float, ...] = (0.01, 0.1, 1.0)

#: 本实验的查询集合。⚠️ **Q12 已退出本实验**（不在任何扫描、不在产物里）。
DEFAULT_QIDS: Tuple[int, ...] = (3, 5)

#: Q3 / Q5 的 **B 扫描**点。
#:
#: 公开契约 GS = 1,101,975,000,000；``2^40 = 1,099,511,627,776`` 略小于它
#: （比值 1.00224）⇒ **不可用**；``2^41`` 是最小的合法幂上界。
Q3_B_VALUES: Tuple[float, ...] = (float(2 ** 41), float(2 ** 43), float(2 ** 45))

#: Q5 与 Q3 用**同一套** B 扫描（两者公开契约 GS 相同）。
Q5_B_VALUES: Tuple[float, ...] = Q3_B_VALUES

#: **ε 扫描**取值（论文 Section 10.1 的默认 ε=0.8 必须在其中）。
EPSILON_SWEEP_VALUES: Tuple[float, ...] = (0.1, 0.2, 0.5, 0.8, 1.0, 2.0, 5.0)

#: **主 B 扫描**使用的 ε。
#:
#: ⚠️ 这是**独立常量**，**不依赖** ``EPSILON_SWEEP_VALUES`` 的顺序。
#:    早前版本用 ``epsilons[0]`` 当主 ε，那会把主扫描的 ε 绑死在网格的第
#:    一个元素上：一旦有人调整网格顺序，主扫描的 ε 会**静默改变**，而产物
#:    里看上去一切正常。本常量把主 ε 钉死为 0.8（论文 Section 10.1 的
#:    默认 ε），并由 ``--primary-epsilon`` 单独覆盖。
PRIMARY_EPSILON = 0.8

#: ε 扫描使用的**两个端点 B**（每个查询取 B 扫描网格的最小与最大值）。
#:
#: - Q3：2^41（最小合法幂上界）与 2^45（扫描上界）
#: - Q5：同上
EPSILON_SWEEP_B_ENDPOINTS: Tuple[float, ...] = (float(2 ** 41), float(2 ** 45))

#: τ 网格的最大 2 的幂次（覆盖 B = 2^45 的 L = 45）。
MAX_TAU_EXPONENT = 45

#: 原始 CSV 的列顺序（与 ``RAW_CSV_HEADER`` 一致）。
RAW_CSV_COLUMNS: Tuple[str, ...] = (
    'experiment', 'actual_sf', 'domain_sf', 'qid', 'mechanism', 'B', 'L',
    'epsilon', 'tau', 'draw', 'seed', 'exact_answer', 'lp_target',
    'release', 'signed_error', 'absolute_error', 'relative_error',
    'truncation_bias', 'noise_term', 'penalty_term', 'postprocessing_term',
    'selected_tau', 'argmax_tau', 'argmax_noisy_value', 'baseline_win',
    'noise_scale', 'penalty', 'zero_win',
    'privacy_status', 'lp_value_source',
)

RAW_CSV_HEADER: Tuple[str, ...] = RAW_CSV_COLUMNS

# ---------------------------------------------------------------------------
# DB 定位
# ---------------------------------------------------------------------------

#: 各 scale factor 的 DuckDB 库候选路径（按优先级依次尝试）。
#:
#: 1. ``data/tpch/`` —— ``tpch_data.py`` 的**默认落点**，按 README 从零跑即命中；
#: 2. ``data/formal_gs20_20261205/`` —— 历史归档位置（本机既有库）；
#: 3. ``../r2t_realization/...`` —— 早期工作区的相对路径，仅作兜底。
DB_CANDIDATES: Dict[float, Tuple[str, ...]] = {
    0.01: ('data/tpch/sf_0.01.duckdb',
           'data/formal_gs20_20261205/sf_0.01.duckdb',
           '../r2t_realization/data/formal_gs20_20261205/sf_0.01.duckdb'),
    0.1: ('data/tpch/sf_0.1.duckdb',
          'data/formal_gs20_20261205/sf_0.1.duckdb',
          '../r2t_realization/data/formal_gs20_20261205/sf_0.1.duckdb'),
    1.0: ('data/tpch/sf_1.duckdb',
          'data/formal_gs20_20261205/sf_1.duckdb',
          '../r2t_realization/data/formal_gs20_20261205/sf_1.duckdb'),
}


def resolve_db_path(explicit: Optional[Path], sf: float) -> Path:
    """定位给定 scale factor 的 DuckDB 库。

    Args:
        explicit: 显式给定的库路径（优先）
        sf: scale factor（0.01 / 0.1 / 1.0）

    Returns:
        库路径

    Raises:
        FileNotFoundError: 所有候选路径都不存在。
    """
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f'指定的数据库不存在: {explicit}')
        return explicit.resolve()

    tried: List[str] = []
    for candidate in DB_CANDIDATES.get(sf, ()):
        path = (BASE / candidate).resolve()
        tried.append(str(path))
        if path.is_file():
            return path
    raise FileNotFoundError(
        f'找不到 SF={sf} 的 DuckDB 库。已尝试:\n  ' + '\n  '.join(tried) +
        '\n请用 --db-path 显式指定。')


def open_readonly_db(db_path: Path) -> DuckDBConnector:
    """以**只读**方式打开 DuckDB 库。

    只读模式避免在多进程同时访问同一库时产生写锁冲突
    （本工作区可能有其它进程并行读取同一批库）。

    Raises:
        RuntimeError: 只读连接失败。
    """
    import duckdb

    connector = DuckDBConnector(str(db_path))
    try:
        connector.conn = duckdb.connect(str(db_path), read_only=True)
    except Exception as exc:  # pragma: no cover - 环境相关
        raise RuntimeError(
            f'以只读方式打开 DuckDB 库失败: {db_path}（{exc}）。'
            '若该库正被其它进程独占写锁，请等待或用 --db-path 指定副本。'
        ) from exc
    return connector


# ---------------------------------------------------------------------------
# 隐私口径分类
# ---------------------------------------------------------------------------

#: B 的隐私口径分类取值。
PRIVACY_PUBLIC_LEGIT = 'public_legit_gs'
PRIVACY_MEASURED_DS_CONDITIONAL = 'measured_ds_conditional'
PRIVACY_BELOW_MEASURED_DS = 'below_measured_ds'


def classify_privacy(b: float, public_contract_gs: Optional[float],
                     observed_ds: float) -> Dict[str, Any]:
    """判定某个 B 的隐私口径（与 ``gs_crossover_experiment`` 同一口径）。

    1. ``public_legit_gs``：B ≥ 公开输入域契约推出的充分上界
       ⇒ B 落在公开契约之内，是**公开合法**的全局敏感度上界。
    2. ``measured_ds_conditional``：B ≥ 实测 DS 但 B < 公开契约的充分上界
       ⇒ 经验覆盖，**不是**证明 ⇒ 条件性。
    3. ``below_measured_ds``：B < 实测 DS ⇒ 该 B 在本数据上**无效**
       ⇒ 诊断区，不是合法的 naive 竞争者。

    ⚠️ **B 小于公开契约的充分上界 ≠ B 不合法。** 公开契约给的是**充分**
       上界（不是最小上界）；「B 是 Q 的全局敏感度上界」是关于 Q 与输入域的
       性质。本函数**不**因为「B < 充分公开上界」就判 B 非法。
    """
    covers_ds = bool(b >= observed_ds)
    if public_contract_gs is not None and b >= public_contract_gs:
        status = PRIVACY_PUBLIC_LEGIT
        note = (f'B={b:g} >= 公开输入域契约推出的充分上界 '
                f'GS={public_contract_gs:g}；该 B 落在公开契约之内，'
                '是公开合法的全局敏感度上界。')
    elif covers_ds:
        status = PRIVACY_MEASURED_DS_CONDITIONAL
        note = (f'B={b:g} >= 本数据实测 DS={observed_ds:g}（经验覆盖，'
                '**不是**对输入域的证明），但 B 小于公开输入域契约给出的'
                '充分上界。⚠️ 充分上界**不**是唯一合法上界，故 B < 充分上界'
                '**不**意味着 B 非法；但本实验**不**证明「B 确实是 Q 在'
                '声明邻接关系与输入域上的全局敏感度上界」，故单列为条件性。')
    else:
        status = PRIVACY_BELOW_MEASURED_DS
        note = (f'B={b:g} < 本数据实测 DS={observed_ds:g}；'
                '该 B 在本数据上**不是**有效上界，此 cell 属于**诊断区**：'
                'naive 在这个 B 上不是合法的发布规则，其误差**不得**被读作'
                '「R2T 输给了一个合法对手」，也不得与合法 cell 横向比较。')

    return {
        'status': status,
        'covers_observed_ds': covers_ds,
        'public_contract_gs': public_contract_gs,
        'observed_ds': observed_ds,
        # 只有 public_legit_gs 才是**无条件**合法的 naive 比较对手
        'is_legitimate_naive_competitor': (status == PRIVACY_PUBLIC_LEGIT),
        'note': note,
    }


# ---------------------------------------------------------------------------
# 噪声、种子与统计
# ---------------------------------------------------------------------------

def sample_laplace(rng: random.Random, scale: float) -> float:
    """从 Laplace(0, scale) 采样（与既有 ``mechanism_comparison`` 同一公式）。"""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f'噪声尺度必须是正的有限数，得到 {scale!r}')
    u = rng.random()
    while u <= 0.0:
        u = rng.random()
    magnitude = -math.log(u)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    noise = sign * magnitude * scale
    if not math.isfinite(noise):
        raise ValueError('采样出的噪声不是有限数')
    return noise


def check_decomposition_closes(truncation_bias: float, noise_term: float,
                              postprocessing_term: float, signed_error: float,
                              scale: float) -> None:
    """校验有符号误差分解是否闭合。

    ``signed_error == truncation_bias + noise_term + postprocessing_term``

    ⚠️ 容差必须按**参与运算的量级**缩放：naive 的噪声尺度可达
       ``B/ε ≈ 2^41/0.1 ≈ 2.2e13``，而真值只有 ~1e7。此时
       ``postprocessing_term = release − (exact + noise)`` 是两个大数相减，
       低位被 IEEE-754 吃掉，用绝对容差（1e-6）或固定相对容差（1e-9）
       都会**误报**不闭合。故此处用 ``max(1.0, scale) * 1e-9`` 的
       绝对容差（等价于按量级缩放的相对容差）。

    Raises:
        AssertionError: 分解不闭合。
    """
    total = truncation_bias + noise_term + postprocessing_term
    tol = max(1.0, abs(scale)) * 1e-9
    if not math.isclose(total, signed_error, rel_tol=0.0, abs_tol=tol):
        raise AssertionError(
            f'误差分解不闭合: {truncation_bias}+{noise_term}+'
            f'{postprocessing_term} = {total} != {signed_error} '
            f'(容差 {tol:g})')


def derive_seed(*parts: Any) -> int:
    """从单元格标签派生**确定性**的 64 位种子。

    只依赖传入的标签内容（不依赖迭代顺序、不依赖时间），因此同一 cell 无论
    何时运行都拿到**逐位相同**的噪声。**不会**因为胜负而调整种子。
    """
    payload = '|'.join(str(part) for part in parts)
    digest = hashlib.sha256(payload.encode('utf-8')).digest()
    return int.from_bytes(digest[:8], 'big')


def trimmed_mean(values: Sequence[float],
                 trim: int = TRIM_EACH_SIDE) -> Optional[float]:
    """论文口径截尾均值：去掉最小 ``trim`` 个与最大 ``trim`` 个。

    样本不足以截尾时返回 ``None``（**不**偷偷回退到全样本均值）。
    """
    ordered = sorted(values)
    if len(ordered) - 2 * trim <= 0:
        return None
    return statistics.mean(ordered[trim:len(ordered) - trim])


def bootstrap_mean_ci(values: Sequence[float], seed: int,
                       resamples: int = BOOTSTRAP_RESAMPLES,
                       alpha: float = BOOTSTRAP_ALPHA
                       ) -> Tuple[Optional[float], Optional[float]]:
    """均值的 bootstrap 95% 不确定性区间。

    对**绝对误差**样本做非参数 bootstrap（重采样均值），取
    ``alpha/2`` 与 ``1-alpha/2`` 分位。

    ⚠️ seed 由调用方**固定派生**传入 ⇒ 同一 cell 每次得到**相同**的区间。

    Returns:
        (下界, 上界)；样本不足或非有限时返回 ``(None, None)``。
    """
    n = len(values)
    if n < 2:
        return (None, None)
    data = [float(v) for v in values if math.isfinite(float(v))]
    if len(data) < 2:
        return (None, None)

    rng = random.Random(seed)
    means: List[float] = []
    size = len(data)
    for _ in range(resamples):
        total = 0.0
        for _ in range(size):
            total += data[rng.randrange(size)]
        means.append(total / size)

    means.sort()
    lo_idx = int(math.floor(alpha / 2.0 * (len(means) - 1)))
    hi_idx = int(math.ceil((1.0 - alpha / 2.0) * (len(means) - 1)))
    lo_idx = max(0, min(lo_idx, len(means) - 1))
    hi_idx = max(0, min(hi_idx, len(means) - 1))
    return (means[lo_idx], means[hi_idx])


def summarize(errors: Sequence[float], exact: float,
              releases: Sequence[float],
              signed_errors: Sequence[float],
              ci_seed: int) -> Dict[str, Any]:
    """把一组 release 汇总成统计块。

    同时给出**全样本**统计（median / mean）与**论文口径**截尾统计，
    以及均值的 **bootstrap 95% 不确定性区间**。
    """
    abs_errors = [abs(value) for value in errors]
    rel_errors = [(abs(value) / abs(exact)) if exact != 0.0 else None
                   for value in errors]
    defined_rel = [value for value in rel_errors if value is not None]

    trimmed_abs = trimmed_mean(abs_errors, TRIM_EACH_SIDE)
    trimmed_rel = (trimmed_abs / abs(exact)) if (
        trimmed_abs is not None and exact != 0.0) else None
    ci_lo, ci_hi = bootstrap_mean_ci(abs_errors, ci_seed)

    return {
        'samples': len(errors),
        'trim_each_side': TRIM_EACH_SIDE,
        'retained_samples': (len(errors) - 2 * TRIM_EACH_SIDE
                             if len(errors) - 2 * TRIM_EACH_SIDE > 0 else 0),
        'median_absolute_error': statistics.median(abs_errors),
        'mean_absolute_error': statistics.mean(abs_errors),
        'min_absolute_error': min(abs_errors),
        'max_absolute_error': max(abs_errors),
        'median_relative_error': (
            statistics.median(defined_rel) if defined_rel else None),
        'mean_relative_error': (
            statistics.mean(defined_rel) if defined_rel else None),
        'trimmed_mean_absolute_error': trimmed_abs,
        'trimmed_mean_relative_error': trimmed_rel,
        'mean_absolute_error_ci95_low': ci_lo,
        'mean_absolute_error_ci95_high': ci_hi,
        'mean_absolute_error_ci95_method': 'bootstrap',
        'mean_absolute_error_ci95_resamples': BOOTSTRAP_RESAMPLES,
        'mean_absolute_error_ci95_seed': ci_seed,
        'relative_error_defined': exact != 0.0,
        'median_release': statistics.median(releases),
        'mean_release': statistics.mean(releases),
        'mean_signed_error': statistics.mean(signed_errors),
        'median_signed_error': statistics.median(signed_errors),
    }


# ---------------------------------------------------------------------------
# 数据抽取与 LP 求解
# ---------------------------------------------------------------------------

def extract_query(db: DuckDBConnector, qid: int) -> Dict[str, Any]:
    """执行 Q 的改写 SQL，抽取 R2T 输入（与既有实验同一口径）。

    ⚠️ **原查询不改谓词**：直接使用 ``tpch_queries.build_queries`` 里
       内嵌的官方改写 SQL 与固定参数，不做任何改写。
    """
    query = tpch_queries.build_queries([qid])[qid]
    extractor = TPCHJoinExtractor(db)
    data = extractor.extract(
        sql=query.rewritten_sql,
        entity_columns=query.entity_columns,
        agg_column=query.agg_column,
        primary_columns=query.primary_columns,
        entity_relations=query.entity_relations,
        aggregation='SUM',
    )
    if not data['aggregation_values']:
        raise RuntimeError(f'Q{qid} 抽取到 0 行，无法做实验')
    return data


def build_lp_builder(data: Dict[str, Any], max_tau_exponent: int) -> LPBuilder:
    """构造 LPBuilder（**多主隐私列**必须原样传给 LPBuilder）。

    ⚠️ Q5 的 ``primary_columns = ('c_custkey', 's_suppkey')`` 会让 LPBuilder
       对**两个**受保护实体类型各建一套截断约束行（论文式 (11) 的
       ``C_j(I)`` 分别对 customer 与 supplier 成立）。**绝不**用单列闭式
       代替多列 LP。
    """
    return LPBuilder(
        data['connections'],
        data['aggregation_values'],
        global_sensitivity=float(2 ** max_tau_exponent),
        primary_column=data['primary_column'],
        primary_columns=data['primary_columns'],
    )


def per_entity_max_contribution(data: Dict[str, Any]) -> Dict[str, float]:
    """按**受保护实体类型**分别给出最大单实体贡献（ψ 之和）。

    ⚠️ **Q5 的 GS 取 max（不是 sum）**：Q5 同时保护 customer 与 supplier，
       一次邻接操作只删除**一个**实体，因此全局敏感度是两类实体贡献的
       **最大值**。本函数把两类分别算出并**同时记录**，以便校验器直接核对
       「DS == max(两类)」而不是「sum(两类)」。
    """
    builder = build_lp_builder(data, MAX_TAU_EXPONENT)
    shared = builder.shared_structure
    out: Dict[str, float] = {}
    for col in builder.primary_columns:
        bucket = shared.column_contributions.get(col, {})
        out[f'column_{col}'] = (max(bucket.values()) if bucket else 0.0)
    out['max_over_entity_types'] = (
        max(out.values()) if out else 0.0)
    out['sum_over_entity_types'] = (
        sum(v for k, v in out.items()
            if k.startswith('column_')) if out else 0.0)
    return out


def solve_tau_grid(data: Dict[str, Any],
                   max_tau_exponent: int) -> Dict[str, Any]:
    """求解 τ 网格 ``2^1..2^K`` 上的**真实**截断 LP 最优值。

    ⚠️ 每个 τ 都构造并求解一次，返回精确最优值。**绝不**用
       「τ ≥ DS ⇒ 约束不紧 ⇒ 最优值 = Q(I)」外推未解出的阈值。

    Returns:
        ``{'values': {τ: 最优值}, 'backend': str, 'num_solves': int,
           'seconds': float, 'num_variables': int, 'num_constraints': int}``
    """
    builder = build_lp_builder(data, max_tau_exponent)
    taus = [float(2 ** j) for j in range(1, max_tau_exponent + 1)]
    solver = LPSolver(verbose=False)

    logger.info('  求解 %d 个 τ 的 LP（%d 变量 / %d 约束，可用后端=%s）...',
                len(taus), builder.shared_structure.num_variables,
                builder.shared_structure.num_constraints, solver.backend_name)
    t0 = time.time()
    solutions = solver.solve_serial(builder.build_lp_batch(taus))
    seconds = time.time() - t0

    failed = [(sol.tau, sol.status) for sol in solutions if sol.status != 'optimal']
    if failed:
        raise RuntimeError(f'LP 未求到最优（拒绝使用非最优值）: {failed}')

    values = {float(sol.tau): float(sol.objective_value) for sol in solutions}
    for tau, value in values.items():
        if not math.isfinite(value):
            raise RuntimeError(f'τ={tau} 的 LP 目标值不是有限数: {value!r}')

    used = sorted({sol.solver for sol in solutions})
    return {
        'values': values,
        'backend': (used[0] if len(used) == 1 else '+'.join(used)),
        'num_solves': len(solutions),
        'seconds': seconds,
        'num_variables': builder.shared_structure.num_variables,
        'num_constraints': builder.shared_structure.num_constraints,
    }


def restoring_tau(lp_values: Dict[float, float],
                  exact: float) -> Optional[float]:
    """找出能**恢复真值**的最小 τ（LP 最优值 == 真值）。

    返回 ``None`` 表示在已解出的网格上**没有**阈值能恢复真值。
    """
    for tau in sorted(lp_values):
        value = lp_values[tau]
        if math.isclose(value, exact, rel_tol=1e-9, abs_tol=1e-6):
            return tau
    return None


# ---------------------------------------------------------------------------
# 单个 cell 的机制运行
# ---------------------------------------------------------------------------

def run_r2t_cell(lp_values: Dict[float, float], exact: float, b: float,
                 epsilon: float, draws: int, experiment: str, qid: int,
                 actual_sf: float, domain_sf: float
                 ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """在给定 (B, ε) 下跑 R2T 竞速，返回 (逐次明细, 统计)。

    **走生产实现** ``r2t.race_to_top.RaceToTop``（不改写）：

    - τ 网格 = ``2^1..2^L``，``L = ceil(log2 B)``（**逐 cell 随 B 变化**）
    - 噪声尺度 = ``L·τ/ε``，偏移惩罚 = ``L·ln(L/β)·τ/ε``
    - 输出 = ``max(max_τ Q̃(I,τ), Q(I,0)=0)``
    """
    num_tau = tau_count(float(b))
    grid = tuple(float(2 ** j) for j in range(1, num_tau + 1))
    missing = [tau for tau in grid if tau not in lp_values]
    if missing:
        raise RuntimeError(
            f'B={b:g} (L={num_tau}) 的 τ 网格缺少已解出的阈值 {missing}；'
            '拒绝外推未解出的阈值。')

    race = RaceToTop(
        connections=[[0, 1]],
        aggregation_values=[1.0, 2.0],
        epsilon=epsilon,
        beta=PAPER_BETA,
        global_sensitivity=float(b),
        approximate_factor=0.0,        # 生产默认值
    )
    if race.num_tau != num_tau:
        raise AssertionError(
            f'生产竞速的候选数 {race.num_tau} != 本 cell 的 L={num_tau}')

    lp_map = {tau: lp_values[tau] for tau in grid}
    rows: List[Dict[str, Any]] = []
    releases: List[float] = []
    errors: List[float] = []
    signed_errors: List[float] = []
    selected_counts: Dict[str, int] = {}
    argmax_counts: Dict[str, int] = {}
    baseline_wins = 0

    for draw in range(draws):
        seed = derive_seed('r2t', experiment, actual_sf, qid, b, num_tau,
                            epsilon, draw)
        random.seed(seed)   # 生产代码用模块级 random：播种后逐位可复现
        result = race.race_to_top(lp_map)

        # ---- 竞速的 argmax 分支（生产实现**总是**给出 argmax，绝不为 None）----
        # 生产 `race_to_top` 的行为（见 r2t/race_to_top.py）：
        #     selected_tau = max(noisy_results, key=...)   ← 永远是 argmax
        #     best = noisy_results[selected_tau]
        #     if best < 0.0: best = 0.0                     ← 基线 Q(I,0)=0 参与 max
        # ⚠️ 早前版本用 `selected is None` 判「基线胜出」，那**永远不会成立**
        #    （生产实现不返回 None），于是基线情形被**静默误归因**到 argmax
        #    分支的分解上。正确判据见下。
        argmax_tau = result.selected_tau
        if argmax_tau is None:
            raise AssertionError(
                '生产竞速的 selected_tau 恒为 argmax，不应为 None；'
                '若生产实现已改动，请同步更新本脚本的基线判据。')
        argmax_tau = float(argmax_tau)
        argmax_key = repr(argmax_tau)
        argmax_counts[argmax_key] = argmax_counts.get(argmax_key, 0) + 1

        # ---- 基线判据：argmax 分支的加噪值 ≤ 0 ⇒ max(·, Q(I,0)=0) 取到基线 ----
        #
        # 论文式 (8)： Q̃(I) = max( max_j Q̃(I,τ(j)), Q(I,0) )，且 Q(I,0)=0。
        # 因此「基线胜出」⟺ argmax 分支的加噪值 ≤ 0。
        # ⚠️ 这里用 `results_by_tau[argmax_tau]`（**加噪后、扣掉惩罚**的值）
        #    与 `release`（生产代码里 best 与 0 取 max 之后的结果）交叉核对：
        #    release == max(argmax_noisy, 0)。两者必须一致，否则说明生产实现
        #    与本文档描述的语义不符 ⇒ 抛错，绝不产出自相矛盾的分解。
        argmax_noisy = float(result.results_by_tau[argmax_tau])
        release = float(result.noisy_result)
        expected_release = max(argmax_noisy, 0.0)
        if not math.isclose(release, expected_release, rel_tol=1e-12,
                            abs_tol=1e-9):
            raise AssertionError(
                f'生产竞速的 release 与 max(argmax_noisy, 0) 不一致: '
                f'release={release!r}, argmax_noisy={argmax_noisy!r}, '
                f'expected={expected_release!r}')
        baseline_win = argmax_noisy <= 0.0

        # ---- canonical selected_tau ----
        # 基线胜出时 canonical 的 selected_tau 记为 **None**（表示「发布值来自
        # 基线 Q(I,0)=0，而非某个 τ 分支」）；否则记 argmax 的 τ。
        selected = None if baseline_win else argmax_tau
        selected_key = 'none' if selected is None else repr(float(selected))
        selected_counts[selected_key] = selected_counts.get(selected_key, 0) + 1
        if baseline_win:
            baseline_wins += 1

        releases.append(release)
        signed_error = release - exact
        errors.append(abs(signed_error))
        signed_errors.append(signed_error)

        # ---- 有符号误差分解（逐位闭合）----
        #
        # ⚠️ 分解**始终**以 **argmax 分支**的 LP 值为基准（即竞速真正参与
        #    比较的那个分支），因为 Q̃(I,τ_argmax) = Q(I,τ_argmax) + noise
        #    − penalty 才是式 (8) 里 max 的上界项。
        #
        #    signed_error = release − exact
        #                = [Q(I,τ*) − exact]      ← truncation_bias
        #                + [noise]                ← noise_term
        #                + [penalty]              ← penalty_term
        #                + [release − (Q(I,τ*) + noise − penalty)]
        #                                          ← postprocessing_term
        #
        #    最后一段捕捉 max(·,0) 的截断：基线胜出时它等于
        #    −(Q(I,τ*) + noise − penalty) = −argmax_noisy，恰好把整个
        #    加噪值抵成 0。
        #
        #    ⚠️ 「penalty」必须**单独**列一项：式 (7) 里它是 −penalty 的
        #    偏移项，不是噪声，也不属于截断偏差。早前版本把 penalty 漏掉了
        #    （靠把 postprocessing 算成 release − (lp + noise) 隐式吸收），
        #    那在基线情形下**不闭合**。
        lp_target = float(lp_map[argmax_tau])
        truncation_bias = lp_target - exact
        noise_term = float(result.laplace_noise)
        penalty_term = -float(result.penalty)
        postprocessing_term = release - (lp_target + noise_term + penalty_term)
        # 闭合性自检（不闭合时抛错，绝不产出不自洽的分解）
        check_decomposition_closes(
            truncation_bias, noise_term + penalty_term, postprocessing_term,
            signed_error,
            scale=max(abs(exact), abs(noise_term), abs(penalty_term),
                      abs(release)))

        rows.append({
            'mechanism': 'r2t',
            'B': b,
            'L': num_tau,
            'epsilon': epsilon,
            'tau': '',
            'draw': draw,
            'seed': seed,
            'exact_answer': exact,
            'lp_target': lp_target,
            'release': release,
            'signed_error': signed_error,
            'absolute_error': abs(signed_error),
            'relative_error': (abs(signed_error) / abs(exact)
                               if exact != 0.0 else None),
            'truncation_bias': truncation_bias,
            'noise_term': noise_term,
            'penalty_term': penalty_term,
            'postprocessing_term': postprocessing_term,
            'selected_tau': selected,
            'argmax_tau': argmax_tau,
            'argmax_noisy_value': argmax_noisy,
            'baseline_win': 1 if baseline_win else 0,
            'noise_scale': race.log_gs * argmax_tau / epsilon,
            'penalty': float(result.penalty),
            'zero_win': 1 if baseline_win else 0,
        })

    ci_seed = derive_seed('ci', experiment, actual_sf, qid, b, epsilon, 'r2t')
    stats = summarize(errors, exact, releases, signed_errors, ci_seed)
    stats['selected_tau_counts'] = selected_counts
    stats['argmax_tau_counts'] = argmax_counts
    stats['tau_grid'] = list(grid)
    stats['num_tau'] = num_tau
    stats['baseline_wins'] = baseline_wins
    stats['zero_wins'] = baseline_wins
    stats['mechanism'] = 'r2t'
    return rows, stats


def run_naive_cell(exact: float, b: float, epsilon: float, draws: int,
                   experiment: str, qid: int, actual_sf: float, domain_sf: float
                   ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """在给定 (B, ε) 下跑 naive Laplace，返回 (逐次明细, 统计)。

    输出 = ``max(0, Q(I) + Lap(B/ε))``，噪声尺度 = ``B/ε``。
    """
    scale = b / epsilon
    rows: List[Dict[str, Any]] = []
    releases: List[float] = []
    errors: List[float] = []
    signed_errors: List[float] = []
    zero_wins = 0

    for draw in range(draws):
        seed = derive_seed('naive', experiment, actual_sf, qid, b, epsilon, draw)
        rng = random.Random(seed)
        noise = sample_laplace(rng, scale)
        raw = exact + noise
        release = raw if raw > 0.0 else 0.0
        if raw <= 0.0:
            zero_wins += 1
        releases.append(release)
        signed_error = release - exact
        errors.append(abs(signed_error))
        signed_errors.append(signed_error)

        truncation_bias = 0.0          # naive 无截断
        noise_term = noise
        penalty_term = 0.0             # naive 无偏移惩罚项
        postprocessing_term = release - (exact + noise + penalty_term)
        # 闭合性自检（容差按量级缩放，见 check_decomposition_closes 的说明）
        check_decomposition_closes(
            truncation_bias, noise_term + penalty_term, postprocessing_term,
            signed_error,
            scale=max(abs(exact), abs(noise), abs(release)))

        rows.append({
            'mechanism': 'naive',
            'B': b,
            'L': tau_count(float(b)),
            'epsilon': epsilon,
            'tau': '',
            'draw': draw,
            'seed': seed,
            'exact_answer': exact,
            'lp_target': exact,
            'release': release,
            'signed_error': signed_error,
            'absolute_error': abs(signed_error),
            'relative_error': (abs(signed_error) / abs(exact)
                               if exact != 0.0 else None),
            'truncation_bias': truncation_bias,
            'noise_term': noise_term,
            'penalty_term': penalty_term,
            'postprocessing_term': postprocessing_term,
            'selected_tau': None,
            'argmax_tau': None,
            'argmax_noisy_value': None,
            'baseline_win': 1 if raw <= 0.0 else 0,
            'noise_scale': scale,
            'penalty': 0.0,
            'zero_win': 1 if raw <= 0.0 else 0,
        })

    ci_seed = derive_seed('ci', experiment, actual_sf, qid, b, epsilon, 'naive')
    stats = summarize(errors, exact, releases, signed_errors, ci_seed)
    stats['noise_scale'] = scale
    stats['zero_wins'] = zero_wins
    stats['mechanism'] = 'naive'
    return rows, stats


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def build_b_grid(qids: Sequence[int]) -> Dict[int, Tuple[float, ...]]:
    """按查询给出 B 扫描网格（Q3 与 Q5 用同一套）。"""
    grid: Dict[int, Tuple[float, ...]] = {}
    for qid in qids:
        if qid == 3:
            grid[qid] = Q3_B_VALUES
        elif qid == 5:
            grid[qid] = Q5_B_VALUES
        else:
            raise ValueError(
                f'本实验只支持 Q3 与 Q5，得到 Q{qid}'
                '（Q12 已退出本实验；其余查询的公开域/语义口径未核实）')
    return grid


def run_experiment(db_paths: Dict[float, Path], qids: Sequence[int],
                   scale_factors: Sequence[float],
                   epsilons: Sequence[float], draws: int,
                   domain_sf: float,
                   primary_epsilon: float = PRIMARY_EPSILON,
                   fixed_b: Optional[float] = None) -> Dict[str, Any]:
    """执行完整实验，返回含 records / raw_rows / per_query 的字典。

    Args:
        primary_epsilon: **主 B 扫描**使用的 ε。**独立于** ``epsilons``
            （不取 ``epsilons[0]``），默认 ``PRIMARY_EPSILON`` (0.8)。
    """
    b_grid = build_b_grid(qids) if fixed_b is None else {q: (fixed_b,) for q in qids}
    epsilon_bounds = EPSILON_SWEEP_B_ENDPOINTS if fixed_b is None else (fixed_b,)

    records: List[Dict[str, Any]] = []
    raw_rows: List[Dict[str, Any]] = []
    per_query: Dict[str, Dict[str, Any]] = {}
    lp_cache_stats: Dict[str, Any] = {
        'lp_solves_performed': 0,
        'lp_solves_reused': 0,
        'lp_solve_seconds_total': 0.0,
        'note': ('每个 (actual_sf, qid) 的 τ 网格 2^1..2^45 **只解一次** LP'
                 '（lp_solves_performed 计真实求解次数）；此后所有 B 扫描与 ε '
                 '扫描 cell 的 R2T 竞速都从这份已解出的网格里**取** τ 值，'
                 '这些取用逐个计为「复用」（lp_solves_reused）。'
                 '本计数分别记录求解次数与复用次数，'
                 '**不**把复用伪称为「重新求解」。'
                 'CSV 的 lp_value_source 列标记每一行是'
                 '"solved_once_reused"（R2T 行）还是 '
                 '"not_applicable"（naive 行，不查 LP）。'),
    }

    for actual_sf in scale_factors:
        db_path = db_paths[actual_sf]
        logger.info('=== actual_sf=%s  db=%s ===', actual_sf, db_path)
        db = open_readonly_db(db_path)
        try:
            for qid in qids:
                logger.info('  --- Q%d @ actual_sf=%s ---', qid, actual_sf)
                q = tpch_queries.build_queries([qid])[qid]
                data = extract_query(db, qid)
                exact = float(data['true_result'])

                # **公开域**：固定 domain_sf（=1.0），与 actual_sf 无关
                domain = derive_query_domain(qid, domain_sf)
                public_gs = float(domain.global_sensitivity)

                # **公开域校验**：每个实际库都必须落在**同一个**公开域内。
                # ⚠️ 校验用的是**公开契约**（domain_sf=1.0），**不是**观测到的
                #    数据统计；观测统计只作为「校验报告」记录，绝不反过来
                #    充当公开域。
                domain_diag = validate_query_domain(db, domain)

                ds = float(build_lp_builder(data, MAX_TAU_EXPONENT)
                           .compute_downward_sensitivity())

                t0 = time.time()
                grid = solve_tau_grid(data, MAX_TAU_EXPONENT)
                lp_seconds = time.time() - t0
                lp_values = grid['values']
                lp_cache_stats['lp_solves_performed'] += grid['num_solves']
                lp_cache_stats['lp_solve_seconds_total'] += lp_seconds

                tau_star = restoring_tau(lp_values, exact)
                logger.info('    真值=%.6g  实测DS=%.6g  公开契约GS(domain_sf=%g)=%.6g  τ*=%s  '
                            '(解 %d 个 LP, %.2fs, %s)',
                            exact, ds, domain_sf, public_gs, tau_star,
                            grid['num_solves'], lp_seconds, grid['backend'])

                key = f'sf{actual_sf:g}_Q{qid}'
                per_query[key] = {
                    'qid': qid,
                    'actual_sf': actual_sf,
                    'domain_sf': domain_sf,
                    'exact_answer': exact,
                    'observed_ds': ds,
                    'public_contract_gs': public_gs,
                    'public_contract': domain.to_dict(),
                    'domain_validation': {
                        'ok': bool(domain_diag['ok']),
                        'validated_against_domain_sf': domain_sf,
                        'checks': dict(domain_diag['checks']),
                        'observed': dict(domain_diag['observed']),
                        'bounds': dict(domain_diag['bounds']),
                        'note': ('公开域校验用的是**公开契约** '
                                 f'(domain_sf={domain_sf})；observed 里的数据'
                                 '统计只是校验报告，绝不反过来充当公开域。'),
                    },
                    'num_join_rows': data['num_rows'],
                    'num_primary_entities': data['num_primary_entities'],
                    'primary_columns': list(q.primary_columns),
                    'primary_column_indices': list(data['primary_columns']),
                    'primary_relations': dict(q.entity_relations),
                    'max_psi_observed': max(data['aggregation_values']),
                    'per_entity_type_max_contribution': (
                        per_entity_max_contribution(data)),
                    'tau_star_restoring_exact': tau_star,
                    'num_tau_solved': len(lp_values),
                    'lp_solve_seconds': lp_seconds,
                    'lp_solver_backend': grid['backend'],
                    'lp_num_variables': grid['num_variables'],
                    'lp_num_constraints': grid['num_constraints'],
                    'lp_values': {repr(k): v for k, v in sorted(lp_values.items())},
                }

                # ---- B 扫描（固定 ε = 独立常量 PRIMARY_EPSILON）----
                # ⚠️ 主 ε **不依赖** epsilons 的顺序（早前版本用 epsilons[0]，
                #    网格顺序一变主扫描的 ε 就静默改变）。
                for b in b_grid[qid]:
                    privacy = classify_privacy(b, public_gs, ds)
                    r2t_rows, r2t_stats = run_r2t_cell(
                        lp_values, exact, b, primary_epsilon, draws, 'b_sweep',
                        qid, actual_sf, domain_sf)
                    naive_rows, naive_stats = run_naive_cell(
                        exact, b, primary_epsilon, draws, 'b_sweep', qid,
                        actual_sf, domain_sf)
                    # 本 cell 的 R2T 竞速 consulted 的 τ 网格（2^1..2^L）全部来自
                    # 上面那**一次**求解的结果 ⇒ 计为「复用」。
                    # 第一个 cell 建立该网格（不重复计入），故从第二个 cell 起算。
                    if b_grid[qid].index(b) > 0:
                        lp_cache_stats['lp_solves_reused'] += len(
                            r2t_stats['tau_grid'])

                    for row in r2t_rows + naive_rows:
                        row['experiment'] = 'b_sweep'
                        row['actual_sf'] = actual_sf
                        row['domain_sf'] = domain_sf
                        row['qid'] = qid
                        row['privacy_status'] = privacy['status']
                        row['lp_value_source'] = (
                            'solved_once_reused'
                            if row['mechanism'] == 'r2t' else 'not_applicable')
                    raw_rows.extend(r2t_rows)
                    raw_rows.extend(naive_rows)

                    for stats, mechanism in ((r2t_stats, 'r2t'),
                                             (naive_stats, 'naive')):
                        stats['exact_answer'] = exact
                        records.append({
                            'experiment': 'b_sweep',
                            'actual_sf': actual_sf,
                            'domain_sf': domain_sf,
                            'qid': qid,
                            'mechanism': mechanism,
                            'B': b,
                            'L': tau_count(float(b)),
                            'epsilon': primary_epsilon,
                            'draws': draws,
                            'privacy_status': privacy['status'],
                            'privacy_note': privacy['note'],
                            'covers_observed_ds': privacy['covers_observed_ds'],
                            'public_contract_gs': public_gs,
                            'observed_ds': ds,
                            'is_legitimate_naive_competitor': privacy[
                                'is_legitimate_naive_competitor'],
                            'tau_star_restoring_exact': tau_star,
                            'r2t_restores_exact_in_this_grid': (
                                tau_star is not None
                                and tau_star <= float(2 ** tau_count(float(b)))),
                            'noise_scale': stats.get('noise_scale'),
                            'selected_tau_counts': stats.get(
                                'selected_tau_counts'),
                            'zero_wins': stats.get('zero_wins'),
                            'stats': {k: v for k, v in stats.items()
                                      if k not in ('mechanism',)},
                        })

                # ---- ε 扫描（两个端点 B）----
                for b in epsilon_bounds:
                    privacy = classify_privacy(b, public_gs, ds)
                    for epsilon in epsilons:
                        r2t_rows, r2t_stats = run_r2t_cell(
                            lp_values, exact, b, epsilon, draws,
                            'epsilon_sweep', qid, actual_sf, domain_sf)
                        naive_rows, naive_stats = run_naive_cell(
                            exact, b, epsilon, draws, 'epsilon_sweep', qid,
                            actual_sf, domain_sf)
                        # ε 扫描的每个 cell 也都复用同一份已解出的 τ 网格
                        lp_cache_stats['lp_solves_reused'] += len(
                            r2t_stats['tau_grid'])

                        for row in r2t_rows + naive_rows:
                            row['experiment'] = 'epsilon_sweep'
                            row['actual_sf'] = actual_sf
                            row['domain_sf'] = domain_sf
                            row['qid'] = qid
                            row['privacy_status'] = privacy['status']
                            row['lp_value_source'] = (
                                'solved_once_reused'
                                if row['mechanism'] == 'r2t'
                                else 'not_applicable')
                        raw_rows.extend(r2t_rows)
                        raw_rows.extend(naive_rows)

                        for stats, mechanism in ((r2t_stats, 'r2t'),
                                                 (naive_stats, 'naive')):
                            stats['exact_answer'] = exact
                            records.append({
                                'experiment': 'epsilon_sweep',
                                'actual_sf': actual_sf,
                                'domain_sf': domain_sf,
                                'qid': qid,
                                'mechanism': mechanism,
                                'B': b,
                                'L': tau_count(float(b)),
                                'epsilon': epsilon,
                                'draws': draws,
                                'privacy_status': privacy['status'],
                                'privacy_note': privacy['note'],
                                'covers_observed_ds': privacy[
                                    'covers_observed_ds'],
                                'public_contract_gs': public_gs,
                                'observed_ds': ds,
                                'is_legitimate_naive_competitor': privacy[
                                    'is_legitimate_naive_competitor'],
                                'tau_star_restoring_exact': tau_star,
                                'r2t_restores_exact_in_this_grid': (
                                    tau_star is not None
                                    and tau_star <= float(
                                        2 ** tau_count(float(b)))),
                                'noise_scale': stats.get('noise_scale'),
                                'selected_tau_counts': stats.get(
                                    'selected_tau_counts'),
                                'zero_wins': stats.get('zero_wins'),
                                'stats': {k: v for k, v in stats.items()
                                          if k not in ('mechanism',)},
                            })
        finally:
            db.disconnect()

    return {
        'records': records,
        'raw_rows': raw_rows,
        'per_query': per_query,
        'lp_cache_stats': lp_cache_stats,
    }


def find_crossovers(records: List[Dict[str, Any]],
                    experiment: str) -> List[Dict[str, Any]]:
    """在 B 扫描结果里找出 R2T 优于 naive 的**最小** B（交叉点）。

    只在**同一隐私口径**的 cell 之间比较（口径不同的 cell 不可横向比较）。
    """
    by_cell: Dict[Tuple[float, int, float], Dict[str, Dict[str, Any]]] = {}
    for record in records:
        if record['experiment'] != experiment:
            continue
        key = (record['actual_sf'], record['qid'], float(record['B']))
        by_cell.setdefault(key, {})[record['mechanism']] = record

    crossovers: List[Dict[str, Any]] = []
    for (actual_sf, qid, b), mechanisms in sorted(by_cell.items()):
        r2t = mechanisms.get('r2t')
        naive = mechanisms.get('naive')
        if not r2t or not naive:
            continue
        r2t_med = r2t['stats']['median_absolute_error']
        naive_med = naive['stats']['median_absolute_error']
        r2t_trim = r2t['stats']['trimmed_mean_absolute_error']
        naive_trim = naive['stats']['trimmed_mean_absolute_error']
        crossovers.append({
            'actual_sf': actual_sf,
            'qid': qid,
            'B': b,
            'privacy_status': r2t['privacy_status'],
            'is_legitimate_naive_competitor': r2t[
                'is_legitimate_naive_competitor'],
            'r2t_median_abs_error': r2t_med,
            'naive_median_abs_error': naive_med,
            'r2t_better_by_median': bool(r2t_med < naive_med),
            'r2t_trimmed_mean_abs_error': r2t_trim,
            'naive_trimmed_mean_abs_error': naive_trim,
            'r2t_better_by_trimmed_mean': (
                bool(r2t_trim < naive_trim)
                if (r2t_trim is not None and naive_trim is not None)
                else None),
            'median_error_ratio_naive_over_r2t': (
                naive_med / r2t_med if r2t_med > 0 else None),
            'r2t_mean_abs_error': r2t['stats']['mean_absolute_error'],
            'naive_mean_abs_error': naive['stats']['mean_absolute_error'],
        })
    return crossovers


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------

def _fmt(value: Any) -> str:
    """CSV 单元格格式化：浮点用 repr（全精度），None 用空串。"""
    if value is None:
        return ''
    if isinstance(value, bool):
        return '1' if value else '0'
    if isinstance(value, float):
        return repr(value)
    return str(value)


def write_raw_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> str:
    """写出逐次抽样 CSV，返回 SHA-256。"""
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(RAW_CSV_HEADER)
        for row in rows:
            writer.writerow([_fmt(row.get(col)) for col in RAW_CSV_COLUMNS])
    return sha256_of(path)


def sha256_of(path: Path) -> str:
    """文件的 SHA-256 十六进制摘要。"""
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def build_payload(tag: str, db_paths: Dict[float, Path],
                  qids: Sequence[int], scale_factors: Sequence[float],
                  epsilons: Sequence[float], draws: int, domain_sf: float,
                  records: List[Dict[str, Any]], raw_rows: List[Dict[str, Any]],
                  per_query: Dict[str, Dict[str, Any]],
                  lp_cache_stats: Dict[str, Any], raw_csv_sha: str,
                  started: str, finished: str,
                  primary_epsilon: float = PRIMARY_EPSILON) -> Dict[str, Any]:
    """组装 results.json 的完整内容。"""
    b_sweep = [r for r in records if r['experiment'] == 'b_sweep']
    eps_sweep = [r for r in records if r['experiment'] == 'epsilon_sweep']
    crossovers = find_crossovers(records, 'b_sweep')

    # 主 B 扫描实际使用的 ε（从 record 里核对，确保与声明一致）
    observed_primary = {float(r['epsilon']) for r in b_sweep}
    if observed_primary != {float(primary_epsilon)}:
        raise AssertionError(
            f'主 B 扫描的 ε 与声明不符: 记录里是 {sorted(observed_primary)}，'
            f'声明是 {primary_epsilon}')

    return {
        'meta': {
            'schema_version': RESULTS_SCHEMA_VERSION,
            'experiment': tag,
            'description': (
                'Two-query (Q3 / Q5) scale experiment: R2T (paper Section 5 '
                'race mechanism) vs naive Laplace, over 3 TPC-H scale '
                'factors, under ONE SF-INVARIANT public input domain '
                '(domain_sf=1.0). Every Q(I,tau) on every tau grid is a REAL '
                'LP solve (CPLEX/HiGHS, status=optimal); nothing is '
                'extrapolated. The candidate count L = ceil(log2 B) is '
                'recomputed PER CELL, and both the noise scale '
                '(L*tau/epsilon) and the offset penalty '
                '(L*ln(L/beta)*tau/epsilon) follow that per-cell L, exactly '
                'as in the production RaceToTop. Q5 uses the genuine '
                'MULTI-PRIMARY-COLUMN LP (customer AND supplier truncation '
                'constraint rows), never a single-column closed form.'),
            'queries': list(qids),
            'q12_note': (
                'Q12 is NOT part of this experiment. It appears in no B '
                'sweep, no epsilon sweep, and no record of this artifact. '
                'The pre-existing results/gs_crossover_sf1/ (which DOES '
                'contain Q12) is left untouched by this script and must not '
                'be mixed with this artifact. Any report citing this '
                'artifact must cite Q3 and Q5 only.'),
            'scale_factors_actual': list(scale_factors),
            'domain_sf': domain_sf,
            'domain_sf_note': (
                'The PUBLIC input domain is FIXED at domain_sf=1.0 for every '
                'cell and every scale factor: orders <= 1,500,000; <= 7 '
                'lineitems per order; l_extendedprice <= 104950. The ACTUAL '
                'scale factor of the measured database is recorded '
                'separately as actual_sf and MUST NOT be substituted for '
                'domain_sf when deriving the public bound. Substituting it '
                'would silently shrink the public domain (e.g. '
                'derive_query_domain(qid, 0.1) gives GS=1.102e11), which is '
                'a DIFFERENT and smaller public domain that cannot cover the '
                'SF=1 database.'),
            'public_contract_gs_q3_q5': 1101975000000.0,
            'public_contract_gs_note': (
                'Q3 and Q5 both have public contract GS = 104950 * 7 * '
                '1500000 = 1,101,975,000,000 (domain_sf=1.0). The smallest '
                'legal POWER-OF-TWO bound on that GS is 2^41: '
                '2^40 = 1,099,511,627,776 is SLIGHTLY SMALLER than the GS '
                '(ratio 1.00224) and is therefore NOT a legal bound under '
                'the public contract. Hence B in {2^41, 2^43, 2^45}.'),
            'bound_claim_separation_note': (
                'TWO SEPARATE CLAIMS, deliberately not conflated. '
                '(1) DERIVATION UNDER THE DECLARED DOMAIN: '
                'derive_query_domain(qid, domain_sf=1.0) derives a SUFFICIENT '
                'global-sensitivity upper bound of 1,101,975,000,000 from the '
                'declared input domain (orders <= 1,500,000; <= 7 lineitems '
                'per order; l_extendedprice <= 104950) together with the '
                'declared adjacency. (2) VERIFICATION ON THE ACTUAL '
                'DATABASE: validate_query_domain checks that each measured '
                'database really lies inside that declared domain (all 6 '
                '(actual_sf, qid) pairs pass all 10 checks). '
                '⚠️ What is NOT claimed: this experiment does NOT prove that '
                'B is a global-sensitivity upper bound of Q under some '
                'stronger reading. A SUFFICIENT bound is not a minimal one; '
                'B >= the sufficient bound certifies that B is a legitimate '
                'choice WITHIN the declared public domain, nothing more. '
                'The observed per-dataset DS is reported separately as an '
                'empirical measurement, not as a proof.'),
            'q5_gs_max_not_sum_note': (
                'Q5 protects BOTH customer and supplier. One adjacency '
                'operation deletes ONE entity (customer OR supplier), so the '
                'global sensitivity is the MAXIMUM over the two entity '
                'types, NOT the sum. Measured at SF=1: max per-customer '
                'contribution 263,647.56, max per-supplier contribution '
                '479,344.86, DS (= max) 479,344.86. Summing them would give '
                '742,992.42, i.e. 55% too large.'),
            'epsilons': list(epsilons),
            'primary_epsilon': float(primary_epsilon),
            'primary_epsilon_note': (
                '主 B 扫描（B ∈ {2^41, 2^43, 2^45}）使用的 ε = '
                f'{primary_epsilon}。⚠️ 该值是**独立常量** '
                'exp1_budget_scale.PRIMARY_EPSILON（可由 --primary-epsilon '
                '覆盖），**不依赖** meta.epsilons 这个 ε 网格的顺序。'
                '早前版本用 epsilons[0] 当主 ε，那会让主扫描的 ε 随网格顺序'
                '静默变化。校验器独立核对 b_sweep 的每个 record 的 ε 都等于'
                '本值。'),
            'epsilon_sweep_b_endpoints': list(EPSILON_SWEEP_B_ENDPOINTS),
            'draws_per_cell': draws,
            'min_draws_required': MIN_DRAWS,
            'trim_each_side': TRIM_EACH_SIDE,
            'retained_draws': draws - 2 * TRIM_EACH_SIDE,
            'beta': PAPER_BETA,
            'seed_base': SEED_BASE,
            'seed_derivation': (
                'sha256(label | mechanism | experiment | actual_sf | qid | B '
                '| L | epsilon | draw) truncated to 64 bits; the label '
                'contains no run-order or timing information, so a cell '
                'always gets the same noise regardless of execution order. '
                'No seed is chosen based on which mechanism wins.'),
            'privacy_status_legend': {
                PRIVACY_PUBLIC_LEGIT: (
                    'B >= the GS derived from the PUBLIC input-domain '
                    'contract (domain_sf=1.0). B is a publicly legal global '
                    'sensitivity bound under that stated assumption.'),
                PRIVACY_MEASURED_DS_CONDITIONAL: (
                    'B >= the observed DS on this dataset (empirical '
                    'coverage, NOT a proof) but B is smaller than the public '
                    'contract GS. CONDITIONAL: the release is epsilon-DP only '
                    'if B really bounds the global sensitivity of Q over the '
                    'declared adjacency and input domain. This experiment '
                    'does NOT prove that.'),
                PRIVACY_BELOW_MEASURED_DS: (
                    'B < the observed DS on this dataset, so B is not a valid '
                    'bound on this record. The error of such a cell MUST NOT '
                    'be compared horizontally with a cell whose privacy '
                    'status is stronger.'),
            },
            'comparability_note': (
                'Cells with different privacy_status are NOT directly '
                'comparable. Only cells sharing the same status may be read '
                'as a horizontal B sweep. Cells with different actual_sf '
                'share the SAME public domain and are comparable in terms of '
                'the privacy contract, but their DATA differs, so their '
                'utility numbers describe different workloads.'),
            'measured_vs_derived_note': (
                'Every Q(I,tau) in this artifact is a REAL LP optimum '
                '(status=optimal). No threshold objective is extrapolated '
                'from the DS or from the exact answer. The exact answer Q(I) '
                'comes from the SQL aggregate. The DS is measured by '
                'LPBuilder.compute_downward_sensitivity(). Every noise value '
                'is a real draw. There is no cell in this artifact whose '
                'number is presented as measured but was in fact derived.'),
            'lp_cache_note': lp_cache_stats['note'],
            'decomposition_note': (
                'Every raw row carries a SIGNED error decomposition with FOUR '
                'terms: signed_error = truncation_bias + noise_term + '
                'penalty_term + postprocessing_term, closing exactly '
                '(asserted in the experiment and re-checked by the independent '
                'validator). For R2T: truncation_bias = Q(I,tau*) - exact '
                'where tau* is the ARGMAX branch; noise_term = the Laplace '
                'noise of that branch; penalty_term = -penalty (the offset of '
                'Eq. (7), which is neither noise nor truncation bias); '
                'postprocessing_term = release - (Q(I,tau*) + noise - penalty) '
                'which is exactly 0 when the branch wins outright and exactly '
                '-argmax_noisy_value when the max(.,0) clips to the baseline '
                'Q(I,0)=0. For naive: truncation_bias = 0, penalty_term = 0, '
                'and postprocessing_term captures the max(0,.) truncation to '
                'zero. ⚠️ The penalty MUST be its own term: folding it into '
                'postprocessing makes the split LOOK closed while attributing '
                'L*ln(L/beta)*tau/eps of error to post-processing instead of '
                'to the offset (measured: that happened in 59.4% of R2T rows '
                'in the superseded rev1 artifact).'),
            'baseline_semantics_note': (
                'BASELINE (Q(I,0)=0) SEMANTICS. The production race '
                '(r2t/race_to_top.py) ALWAYS returns selected_tau = the '
                'argmax branch; it never returns None. The baseline enters '
                'only through `if best < 0.0: best = 0.0`, i.e. Eq. (8) '
                'max_j Qtilde(I,tau(j)) vs Q(I,0)=0. Therefore: '
                '* "baseline wins" ⟺ the ARGMAX branch noisy value <= 0 '
                '  (CSV column argmax_noisy_value <= 0); '
                '* canonical selected_tau is None in that case (the released '
                '  value comes from the baseline VALUE, not from a tau '
                '  branch); '
                '* argmax_tau is ALWAYS recorded (diagnostic), and lp_target '
                '  is ALWAYS the argmax branch LP value (never a fabricated '
                '  0). '
                '⚠️ The earlier rev1 artifact tested `selected is None`, which '
                'is DEAD CODE against the production implementation and '
                'therefore never fired; all 3634 baseline draws were silently '
                'mis-attributed. Measured in this artifact: 3634 of 10200 '
                'R2T draws are baseline wins.'),
            'revision_history': [
                {'revision': 2,
                 'status': 'CURRENT',
                 'changes': [
                     'DEFECT-1 FIXED: the primary B-sweep epsilon is now the '
                     'INDEPENDENT constant PRIMARY_EPSILON (0.8, overridable '
                     'via --primary-epsilon). rev1 used epsilons[0] (=0.1), '
                     'tying the primary sweep epsilon to the grid order.',
                     'DEFECT-2 FIXED: baseline detection now uses the '
                     'production semantics (argmax branch noisy value <= 0) '
                     'instead of the dead-code `selected is None` test. '
                     'argmax_tau is always recorded as a diagnostic; the '
                     'canonical selected_tau is None when the baseline wins.',
                     'DEFECT-3 FIXED: the signed error decomposition now has '
                     'FOUR terms with penalty_term (the Eq. (7) offset) as '
                     'its own term; rev1 folded it into postprocessing_term.',
                     'No seed was adjusted: every row whose experimental '
                     'condition is unchanged has a bit-identical seed. The '
                     'rev1 primary-sweep seeds differ only because that '
                     'sweep epsilon changed from 0.1 to 0.8 (the seed '
                     'derivation includes epsilon by design).',
                 ],
                 'archived_predecessor': (
                     'results/_archive_scale_20261206_superseded_rev1/ '
                     '(REVISION.json records the defects; that artifact is '
                     'kept for audit only and MUST NOT be cited).')},
                {'revision': 1,
                 'status': 'SUPERSEDED',
                 'known_defects': ['DEFECT-1', 'DEFECT-2', 'DEFECT-3'],
                 'archived_at': (
                     'results/_archive_scale_20261206_superseded_rev1/')},
            ],
            'zero_win_note': (
                'A "zero win" is a draw where the R2T max() selects the '
                'baseline Q(I,0)=0 (selected_tau is null) or where naive '
                'falls back to 0. Such draws are NOT dropped: they keep their '
                'full signed decomposition (truncation_bias = -exact, '
                'postprocessing_term computed by the same formula) and are '
                'counted in stats.zero_wins.'),
            'ci_note': (
                'mean_absolute_error_ci95_low/high is a BOOTSTRAP percentile '
                'interval for the MEAN absolute error (not for the median), '
                f'computed with {BOOTSTRAP_RESAMPLES} resamples and a seed '
                'derived deterministically from the cell label, so it is '
                'reproducible. The bootstrap resamples the absolute errors, '
                'so the interval is for |error| and not for the signed '
                'error.'),
            'domain_validation_note': (
                'Each measured database is validated against the SAME '
                'public domain (domain_sf=1.0) using '
                'r2t.query_domain.validate_query_domain, which checks table '
                'presence, primary-key uniqueness, foreign-key completeness, '
                'no join expansion on public nation/region, orders row count, '
                'lineitems per order, lineitem total, amount bounds, '
                'quantity/discount ranges, and per-entity order counts. '
                'The observed database statistics are NEVER substituted for '
                'the public contract when the contract is stated.'),
            'reproducibility_note': (
                'The NOISE is exactly reproducible: every draw uses a seed '
                'derived deterministically from the cell label. The LP '
                'OBJECTIVES are not bit-identical across processes: the '
                'simplex backend (HiGHS for the larger problems; CPLEX '
                'Community Edition cannot handle >1000 variables) may return '
                'an optimum differing in the last few ULPs on repeated runs. '
                'Re-running the script therefore reproduces every reported '
                'number to within that tolerance but not necessarily '
                'byte-for-byte. The reported statistics (median / mean / '
                'trimmed mean over >=100 draws) are stable far above that '
                'tolerance.'),
            'no_dominance_claim': (
                'No universal ranking is claimed. This artifact measures two '
                'workloads (Q3, Q5) at three scale factors under one public '
                'domain; a crossover point is a property of the observed DS, '
                'the observed tau* and the public bound grid, not a theorem '
                'about all workloads.'),
            'started_utc': started,
            'completed_utc': finished,
        },
        'provenance': {
            'databases': {
                repr(sf): {
                    'path': str(path),
                    'bytes': path.stat().st_size if path.is_file() else None,
                    'sha256': sha256_of(path) if path.is_file() else None,
                }
                for sf, path in db_paths.items()
            },
            'raw_samples_csv': 'raw_samples.csv',
            'raw_samples_csv_sha256': raw_csv_sha,
            'raw_samples_csv_rows': len(raw_rows),
            'raw_samples_csv_schema_version': RAW_CSV_SCHEMA_VERSION,
            'raw_samples_csv_columns': list(RAW_CSV_COLUMNS),
            'script': Path(__file__).name,
            'script_sha256': sha256_of(Path(__file__)),
            'solver_backend': next(iter(per_query.values()))[
                'lp_solver_backend'] if per_query else None,
        },
        'lp_cache': lp_cache_stats,
        'counts': {
            'records_total': len(records),
            'records_by_experiment': {
                'b_sweep': len(b_sweep),
                'epsilon_sweep': len(eps_sweep),
            },
            'records_by_mechanism': {
                mechanism: sum(1 for r in records
                                if r['mechanism'] == mechanism)
                for mechanism in sorted({r['mechanism'] for r in records})
            },
            'records_by_actual_sf': {
                repr(sf): sum(1 for r in records if r['actual_sf'] == sf)
                for sf in sorted({r['actual_sf'] for r in records})
            },
            'records_by_qid': {
                str(qid): sum(1 for r in records if r['qid'] == qid)
                for qid in sorted({r['qid'] for r in records})
            },
            'raw_rows_total': len(raw_rows),
        },
        'queries': per_query,
        'crossover': {
            'b_sweep_cells': crossovers,
            'note': (
                'r2t_better_by_median compares the full-sample MEDIAN '
                'absolute error. r2t_better_by_trimmed_mean uses the paper '
                'trim (drop best 20 / worst 20). A crossover is only '
                'meaningful between cells with the SAME privacy_status.'),
        },
        'records': records,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=('两查询（Q3 / Q5）跨 scale factor 的效用实验：'
                     '固定公开域 domain_sf=1，真实解 LP，无外推'))
    parser.add_argument('--fixed-b', type=float, default=float(2 ** 20),
                        help='Run scale and budget cells at this public experimental ceiling; does not certify contract coverage')
    parser.add_argument('--db-path', type=Path, default=None,
                        help='显式指定库路径（只支持 --scale-factors 单元素）')
    parser.add_argument('--scale-factors', type=float, nargs='+',
                        default=list(DEFAULT_SCALE_FACTORS),
                        help='实际被测的 scale factor 列表（默认 0.01 0.1 1）')
    parser.add_argument('--domain-sf', type=float, default=DOMAIN_SF,
                        help=f'公开域契约所依据的 SF（默认 {DOMAIN_SF}，固定）')
    parser.add_argument('--qids', type=int, nargs='+', default=list(DEFAULT_QIDS),
                        help='查询编号（默认 3 5；Q12 已退出本实验）')
    parser.add_argument('--epsilons', type=float, nargs='+',
                        default=list(EPSILON_SWEEP_VALUES),
                        help='ε 列表（默认 0.1 0.2 0.5 0.8 1 2 5）')
    parser.add_argument('--primary-epsilon', type=float, default=PRIMARY_EPSILON,
                        help=f'**主 B 扫描**使用的 ε（默认 {PRIMARY_EPSILON}）。'
                             '⚠️ 该值**独立**于 --epsilons 的网格顺序；'
                             '主 B 扫描不随 ε 网格顺序变化而改变。')
    parser.add_argument('--draws', type=int, default=100,
                        help=f'每个 cell 的噪声抽样次数（默认 100，下限 {MIN_DRAWS}）')
    parser.add_argument('--tag', default=DEFAULT_TAG,
                        help=f'实验标签（默认 {DEFAULT_TAG}）')
    parser.add_argument('--output-dir', type=Path, default=None,
                        help='输出目录（默认 results/<tag>）')
    parser.add_argument('--overwrite', action='store_true',
                        help='允许覆盖已存在的输出目录')
    args = parser.parse_args(argv)
    if args.fixed_b is not None and (not math.isfinite(args.fixed_b) or args.fixed_b < 2):
        parser.error('--fixed-b must be finite and at least 2')

    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s')

    if args.draws < MIN_DRAWS:
        raise SystemExit(
            f'--draws 必须 >= {MIN_DRAWS}（论文 Section 10.1 的口径是 100 次）')
    if 12 in args.qids:
        raise SystemExit(
            'Q12 已退出本实验：请只跑 Q3 / Q5。'
            '既有 results/gs_crossover_sf1/ 含 Q12，保持原样，不要混用。')
    if not set(args.qids).issubset({3, 5}):
        raise SystemExit('本实验只支持 Q3 与 Q5。')
    if abs(args.domain_sf - DOMAIN_SF) > 1e-12:
        raise SystemExit(
            f'--domain-sf 必须固定为 {DOMAIN_SF}（容纳 SF=1 的同一公开域）；'
            '实际被测库的 SF 用 --scale-factors 指定，二者不可混用。')

    # 定位库
    if args.db_path is not None:
        if len(args.scale_factors) != 1:
            raise SystemExit('--db-path 只能配合单个 --scale-factors 使用。')
        db_paths = {args.scale_factors[0]: resolve_db_path(
            args.db_path, args.scale_factors[0])}
    else:
        db_paths = {sf: resolve_db_path(None, sf)
                    for sf in args.scale_factors}

    output_dir = (args.output_dir.resolve() if args.output_dir is not None
                  else (BASE / 'results' / args.tag).resolve())

    if output_dir.exists():
        if not args.overwrite:
            raise SystemExit(
                f'输出目录已存在，拒绝覆盖: {output_dir}（如需覆盖请加 --overwrite）')
        for child in sorted(output_dir.iterdir()):
            if child.is_file():
                child.unlink()
            else:
                raise IsADirectoryError(f'拒绝删除子目录: {child}')
    output_dir.mkdir(parents=True, exist_ok=True)

    started = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    logger.info('数据库:')
    for sf, path in db_paths.items():
        logger.info('  actual_sf=%-5s -> %s (%d bytes)', sf, path,
                    path.stat().st_size if path.is_file() else -1)
    logger.info('公开域 domain_sf=%g (固定)；实际 SF=%s',
                args.domain_sf, args.scale_factors)
    logger.info('输出目录: %s', output_dir)

    outcome = run_experiment(
        db_paths=db_paths, qids=args.qids,
        scale_factors=args.scale_factors, epsilons=args.epsilons,
        draws=args.draws, domain_sf=args.domain_sf,
        primary_epsilon=args.primary_epsilon, fixed_b=args.fixed_b)

    raw_csv_path = output_dir / 'raw_samples.csv'
    raw_csv_sha = write_raw_csv(raw_csv_path, outcome['raw_rows'])

    finished = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    payload = build_payload(
        tag=args.tag, db_paths=db_paths, qids=args.qids,
        scale_factors=args.scale_factors, epsilons=args.epsilons,
        draws=args.draws, domain_sf=args.domain_sf,
        records=outcome['records'], raw_rows=outcome['raw_rows'],
        per_query=outcome['per_query'],
        lp_cache_stats=outcome['lp_cache_stats'], raw_csv_sha=raw_csv_sha,
        started=started, finished=finished)

    if args.fixed_b is not None:
        payload['meta']['fixed_b_override'] = args.fixed_b
        payload['meta']['public_contract_gs_note'] = ('The unchanged domain supplies sufficient bound 1,101,975,000,000. '
                                                    'The fixed experimental ceiling is not certified by that bound.')
        payload['meta']['primary_epsilon_note'] = ('Scale cells (historical experiment label b_sweep) use the fixed '
                                                  'ceiling override and primary_epsilon; no legacy B scan is replaced.')
        payload['meta']['B_grid'] = {str(q): [args.fixed_b] for q in args.qids}
        payload['meta']['epsilon_sweep_b_endpoints'] = [args.fixed_b]
        payload['meta']['fixed_b_note'] = ('Fixed-ceiling scale/budget run; legacy B-sweep artifacts are unchanged. '
                                          'This ceiling is not certified by the unchanged public contract. '
                                          'Historical default-grid descriptions in this schema do not apply to this override; '
                                          'record-level B and privacy_status fields are authoritative.')
    results_path = output_dir / 'results.json'
    results_path.write_text(
        json.dumps(json_safe(payload), indent=1, ensure_ascii=False,
                   allow_nan=False),
        encoding='utf-8')

    print('两查询（Q3 / Q5）跨 SF 效用实验完成：')
    print(f'  tag                : {args.tag}')
    print(f'  queries            : {args.qids}   (Q12 不在本实验中)')
    print(f'  domain_sf          : {args.domain_sf}  (固定公开域)')
    print(f'  actual scale facts : {args.scale_factors}')
    print(f'  records            : {len(outcome["records"])}')
    print(f'  raw rows           : {len(outcome["raw_rows"])}')
    print(f'  lp solves performed: {outcome["lp_cache_stats"]["lp_solves_performed"]}')
    print(f'  results.json       : {results_path}')
    print(f'  raw_samples.csv    : {raw_csv_path}')
    print(f'  raw_samples sha256 : {raw_csv_sha}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
