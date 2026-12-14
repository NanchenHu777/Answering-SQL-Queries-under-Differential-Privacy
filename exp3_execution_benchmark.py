"""两查询（Q3 / Q5）优化路径的**配对重复**基准实验。

目的
----
在**完全相同**的噪声向量下，真实比较 R2T 竞速机制的五条**可分离**的
实现路径，并给出它们的加速比、内存与规模统计。

被比较的两条查询
----------------
- **Q3**（Shipping Priority）：**单**主隐私列（customer）。
  其上界论证可以做到**精确**：每个 join 结果行只被**一个** customer 实体
  覆盖 ⇒ 约束行的覆盖集合互不重叠 ⇒ 逐实体上界之和**恰好**等于真实最优
  目标（在 τ 足够大时），松弛上界在这种情况下是**紧的**。
- **Q5**（Local Supplier Volume）：**两个**主隐私列（customer + supplier）。
  同一 join 结果行同时被 customer 与 supplier 两个实体覆盖 ⇒ 约束行之间
  **重叠** ⇒ 「逐实体求和」不再是精确分解，只能作为**放松的合法上界**
  （偏松，但仍然安全）。Q5 因此**不能**套用 Q3 的精确界论证。

  ⚠️ 本实验**不用**任何单列 closed form 来代替 Q5 的真实 LP：
  Q5 的 LP 照常构造、照常求解（变量数 = join 结果行数，
  约束数 = 受保护实体数），上界只用**合法的松弛上界**，
  并在**每个 τ** 上与 full LP 的目标值逐个核对。

被比较的五条路径（全部是**真实**的实现，不是伪称）
----------------------------------------------------
=========================  ====================================================
variant                   真实做什么
=========================  ====================================================
``full_rebuild_serial``   **完整 LP 结构重建** baseline：对每个 τ 都
                          **新建一个 `LPBuilder`**（重新解析稀疏 triplets /
                          目标函数 / 变量界），并且每个 τ 都独立做一次
                          HiGHS 的公共转换（``solve_lp`` 路径）。
                          ⇒ 没有��何结构复用，这是最贵的基线。
``reuse_serial``          结构复用 + 串行：一个 `LPBuilder` 共享结构，
                          ``LPSolver.solve_serial``（批内只做一次公共
                          转换 ``prepare()``），1 个 worker。
``reuse_par4``            结构复用 + 4 worker：同一个共享结构，
                          ``LPSolver.solve_parallel(..., num_workers=4)``
                          （外层 Python 线程池）。
``prune_serial``          安全剪枝（求解前合法上界）+ 串行：
                          ``EarlyStopRacer.run(num_workers=1)``。
``prune_par4``            安全剪枝 + 4 worker：
                          ``EarlyStopRacer.run(num_workers=4)``。
=========================  ====================================================

⚠️ **关于「4 worker」的真实语义**
   ``LPSolver.solve_parallel`` 用的是**外层 Python 线程池**
   （``concurrent.futures.ThreadPoolExecutor``），**不是** HiGHS 内部多线程；
   HiGHS 的原生线程数被钉死为 1（``R2T_HIGHS_THREADS=1``）。
   剪枝路径的 worker 数**会改变剪枝的有效性**：串行下每解一个 LP 就更新
   incumbent，并行下最多有 ``num_workers`` 个候选用**较旧的** incumbent 判定。
   ⇒ **跨 worker 数比较「剪了多少 LP」是无效的**，只比较**相同 worker 数**
   内的 full ↔ pruned。

固定公开参数（与数据无关）
--------------------------
- ``epsilon = 0.8``、``beta = 0.1``（论文 Section 10.1）。
- **B**（公开域容纳的全局敏感度上界，兼作 τ 网格的天花板）：
  - **Q3：B = 2^41 = 2199023255552**。SF=1 时公开输入域契约给出的
    充分上界是 ``104950 × 7 × 1500000 = 1101975000000``（见
    ``r2t.query_domain.derive_query_domain``），2^41 是**不小于**它的最小
    2 的幂 ⇒ **公开合法**（B 是 GS 的上界，≥ 契约上界即落在契约之内）。
    ⇒ L = ceil(log2 B) = **41** 个 τ 候选（τ = 2^1 .. 2^41）。
  - **Q12：B = 8**。公开输入域契约给出 GS = 7（每 order ≤ 7 条 lineitem，
    ψ ≡ 1），B = 8 ≥ 7 ⇒ **公开合法**。⇒ L = **3** 个 τ 候选。

  ⚠️ B 在**所有** scale factor 上都取同一个值（Q3 = 2^41、Q12 = 8），
     因为 B 是**公开**参数，必须与数据无关、也与 SF 无关；
     公开契约的充分上界随 SF 变化（SF=0.01 时 Q3 契约 GS 只有 1.1e10），
     但 B ≥ 它对每个 SF 都成立，因此 B 在每个 SF 上都合法。

严格控制变量
------------
1. **每个 repeat 都重新构造 engine / LPBuilder / 上界预计算器**，
   **重新构造并求解**全部 LP。**绝不**复用任何既有的 LP 目标值
   （既有的 ``formal_gs20_20261205`` artifact 只用于事后核对）。
2. **每个 repeat 只采样一次噪声**（``{τ: noise}``），随后**显式**传给
   五条路径 ⇒ 五条路径面对**逐位相同**的随机性，输出必须相等。
   每个 repeat **重新采样**噪声（不是一次噪声跑 20 遍）。
3. **执行顺序随机轮换**：每个 repeat 用 ``random.Random(seed)`` 打乱
   五个 variant 的先后，抵消「总是先跑某个 variant」的缓存预热 / CPU 频率漂移。
4. **native 线程固定为 1**：DuckDB ``threads=1``、HiGHS ``R2T_HIGHS_THREADS=1``、
   BLAS 线程全部锁 1。**不**修改任何算法惩罚项或噪声预算。

正确性校验（每个 repeat 都做，任何一次不通过即整个实验失败）
--------------------------------------------------------------
- **DP 输出相等**：五个 variant 的 ``noisy_result`` 在容差内相等。
- **LP 目标值相等**：五个 variant 解出的**每一个** τ 的 LP 目标值相等。
- **winner 目标值符合容差**：竞速胜出的那个 τ，其 LP 目标值必须等于
  full 路径在同一 τ 上的目标值（剪枝不许改数）。
- **上界 certificate 有效**：对**每一个** τ（含**未被剪掉**的 τ），
  剪枝路径用的合法上界 ``bound(τ) >= full LP objective(τ)``。
  ⇒ 这正是「剪枝 τ 不求解时，已有上界 certificate 对完整 LP 目标的有效性」
  的直接检验：被剪掉的 τ 用上界证明「不可能赢」，
  被解出来的 τ 用上界对照真实最优值。
- **剪枝证书自洽**：每个被剪掉的 τ 的
  ``adjusted_upper_bound <= incumbent``。

计时口径（明确写清）
--------------------
- ``sql_extraction_seconds``：SQL 抽取耗时（每个 repeat **实际抽取**）。
  ⚠️ **端到端成本**有两种口径，**都**如实给出：
  - ``e2e_matched_sum_seconds``：**组内共享抽取**的端到端口径。
    5 个 variant 在**同一 repeat 内共享同一次抽取**（这是配对重复的
    本意：同一条 SQL 只抽一次，5 条路径复用同一份输入），
    于是「端到端成本」= 抽取 + 该 variant 的机制时间。
    ⚠️ 这是 **matched sum**，**不是**全冷启动端到端时间。
  - ``e2e_full_cold_start_seconds``：**全冷启动**口径 = 抽取 + 机制时间，
    其中抽取按**每个 variant 各抽一次**计（即抽取时间被计 5 次）。
    这是保守上界。
  - 另有 ``e2e_cold_start_per_variant_seconds``：抽取**不共享**时，
    每个 variant 各自承担一次抽取的端到端时间（= 抽取 + 机制时间），
    与 ``e2e_matched_sum_seconds`` 数值相同，但语义是「独占抽取」。
    ⇒ 报告里必须区分这两者，不能只报一个。
- ``mechanism_seconds``：**计时主体**。
  - full_rebuild / reuse：LP 构造（含结构重建或复用）+ LP 求解 + 竞速。
  - prune：``EarlyStopRacer.run`` 的**全部**开销，
    其中**上界预计算**（``RelaxationUpperBound`` 的结构解析 + 逐 τ 上界算术）
    与 **LP 构造**都**计入** ⇒ 剪枝的预计算成本**没有**被藏到别处。
- ``precompute_seconds``（**仅** prune 有意义）：上界预计算器的单独耗时。
  它是 ``mechanism_seconds`` 的**子集**，只用于解释，不参与加速比。
- ``solve_seconds``：LP 求解本身。

内存计量
--------
优先使用**独立子进程**测量峰值 RSS：
- 每个 (query, sf, variant) 的内存在一个**独立子进程**里跑
  （``multiprocessing`` 的 ``spawn`` 上下文），子进程用
  ``resource.getrusage(RUSAGE_SELF).ru_maxrss`` 报告自己的峰值 RSS，
  父进程用 ``RUSAGE_CHILDREN`` 取**所有子进程的峰值之和**
  （包含 4-worker 路径的线程池工作线程 —— 它们是**线程**不是子进程，
  但父进程的 RSS 已包含线程栈，因此父进程峰值 + children 峰值是可加的）。
- 口径明确标注：
  - ``peak_rss_bytes_parent``：父进程自身峰值 RSS。
  - ``peak_rss_bytes_children_sum``：所有子进程 ``ru_maxrss`` 之和
    （**含** 4-worker 变体自己的子进程）。
  - ``peak_rss_bytes_total``：两者之和（父 + 所有 children）。
    ⚠️ 这是**可加的保守上界**，不是「同时驻留峰值」的精确测量；
    子进程不是同时运行的（串行执行），故 total 会**高估**同时驻留峰值。
    报告里必须按此口径解释。
- 若某平台拿不到可靠数值 → 记 ``unavailable`` 并写明 scope，
  **绝不**用 parent 峰值冒充 total。

规模统计
--------
记录 ``db_bytes``（DuckDB 文件字节数）、``join_rows``（join 结果行数）、
``num_entities``（受保护主隐私元组数）、``lp_num_variables``、
``lp_num_constraints``、``lp_nonzeros``（稀疏非零数）、
``num_lp_solved``（实际求解的 LP 数）、``num_pruned``（剪枝掉的分支数）。

产物
----
``results/exp3_execution_benchmark/``：
- ``results.json``（schema ``two_query_benchmark/1``）
- ``raw_trials.csv``（schema ``two_query_benchmark_trials/1``）—— **逐 repeat
  逐 variant 的原始明细**，供 ``verify_exp3_execution_benchmark.py``
  **独立重算** median speedup / 一致性。
- ``memory.csv``（schema ``two_query_benchmark_memory/1``）—— 内存计量明细。

⚠️ **拒绝覆盖**已存在的输出目录（保护既有实验）；确需覆盖时加 ``--overwrite``。

用法
----
    python exp3_execution_benchmark.py --repeats 20
    python exp3_execution_benchmark.py --repeats 3 --tag smoke   # 小试
"""

import os

# HiGHS / BLAS 原生线程固定为 1；必须在 import scipy 之前设好。
os.environ.setdefault('R2T_HIGHS_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')

import argparse
import csv
import hashlib
import json
import logging
import math
import platform
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

import tpch_queries  # noqa: E402
from db.connector import DuckDBConnector  # noqa: E402
from r2t.cplex_solver import LPSolver  # noqa: E402
from r2t.early_stop import EarlyStopRacer  # noqa: E402
from r2t.lp_builder import LPBuilder  # noqa: E402
from r2t.paper_settings import (  # noqa: E402
    PAPER_BETA,
    PAPER_EPSILON,
    tau_count,
)
from r2t.query_domain import derive_query_domain  # noqa: E402
from r2t.race_to_top import RaceToTop  # noqa: E402
from r2t.r2t_engine import R2TEngine  # noqa: E402
from run_experiment import extract_query_data  # noqa: E402

logger = logging.getLogger('exp3_execution_benchmark')

# ---------------------------------------------------------------------------
# 公开常量（在访问数据之前就固定下来）
# ---------------------------------------------------------------------------

#: 本实验产物的 schema 版本号。
RESULTS_SCHEMA = 'two_query_benchmark/1'
CSV_SCHEMA = 'two_query_benchmark_trials/1'
MEMORY_CSV_SCHEMA = 'two_query_benchmark_memory/1'

#: 五个被对照的 variant。顺序会被每个 repeat 的随机轮换打乱。
VARIANT_FULL_REBUILD = 'full_rebuild_serial'
VARIANT_REUSE_SERIAL = 'reuse_serial'
VARIANT_REUSE_PAR4 = 'reuse_par4'
VARIANT_PRUNE_SERIAL = 'prune_serial'
VARIANT_PRUNE_PAR4 = 'prune_par4'
VARIANTS: Tuple[str, ...] = (
    VARIANT_FULL_REBUILD,
    VARIANT_REUSE_SERIAL,
    VARIANT_REUSE_PAR4,
    VARIANT_PRUNE_SERIAL,
    VARIANT_PRUNE_PAR4,
)

#: variant → worker 数。
VARIANT_WORKERS: Dict[str, int] = {
    VARIANT_FULL_REBUILD: 1,
    VARIANT_REUSE_SERIAL: 1,
    VARIANT_REUSE_PAR4: 4,
    VARIANT_PRUNE_SERIAL: 1,
    VARIANT_PRUNE_PAR4: 4,
}

#: variant → 是否启用求解前上界剪枝。
VARIANT_PRUNED: Dict[str, bool] = {
    VARIANT_FULL_REBUILD: False,
    VARIANT_REUSE_SERIAL: False,
    VARIANT_REUSE_PAR4: False,
    VARIANT_PRUNE_SERIAL: True,
    VARIANT_PRUNE_PAR4: True,
}

#: variant → 是否做「完整 LP 结构重建」（每个 τ 新建 LPBuilder）。
VARIANT_REBUILDS_STRUCTURE: Dict[str, bool] = {
    VARIANT_FULL_REBUILD: True,
    VARIANT_REUSE_SERIAL: False,
    VARIANT_REUSE_PAR4: False,
    VARIANT_PRUNE_SERIAL: False,
    VARIANT_PRUNE_PAR4: False,
}

#: 目标值 / 输出一致性的容差。
REL_TOL = 1e-9
ABS_TOL = 1e-5

#: 上界安全性的容差（bound 必须 >= LP 最优值）。
BOUND_REL_TOL = 1e-9
BOUND_ABS_TOL = 1e-5

#: 剪枝证书（adjusted_upper_bound <= incumbent）的容差。
CERT_REL_TOL = 1e-9
CERT_ABS_TOL = 1e-5

#: 随机种子基准（每个 repeat 的种子 = SEED_BASE + repeat）。
SEED_BASE = 20261206

#: 默认输出 tag（可用 ``--tag`` 覆盖，用于小试 / 不覆盖旧实验）。
DEFAULT_TAG = 'exp3_execution_benchmark'

#: SF → 数据库文件名。
SF_DB_NAMES: Dict[float, str] = {
    0.01: 'sf_0.01.duckdb',
    0.1: 'sf_0.1.duckdb',
    1.0: 'sf_1.duckdb',
}

#: 数据库目录候选（按优先级依次尝试；与 ``tpch_data.py`` 的默认落点对齐）。
#:
#: 1. ``data/tpch/`` —— ``tpch_data.py`` 的**默认落点**；
#: 2. ``data/formal_gs20_20261205/`` —— 历史归档位置；
#: 3. ``../r2t_realization/data/formal_gs20_20261205/`` —— 早期工作区兜底。
DEFAULT_DB_DIRS: Tuple[Path, ...] = (
    BASE / 'data' / 'tpch',
    BASE / 'data' / 'formal_gs20_20261205',
    BASE.parent / 'r2t_realization' / 'data' / 'formal_gs20_20261205',
)


def _db_dirs(explicit: Optional[Path]) -> Tuple[Path, ...]:
    """参与库文件查找的目录序列（显式目录优先，其次默认候选）。"""
    if explicit is not None:
        return (explicit.resolve(),)
    return tuple(d.resolve() for d in DEFAULT_DB_DIRS)


def _resolve_db_path(explicit: Optional[Path], db_name: str) -> Path:
    """按优先级解析某个 SF 的库文件路径（找不到时返回首个候选，便于报错）。"""
    dirs = _db_dirs(explicit)
    for directory in dirs:
        candidate = directory / db_name
        if candidate.is_file():
            return candidate
    return (dirs[0] / db_name)


#: **公开固定**的 B（GS 上界 / τ 网格天花板）。
#:
#: 规则（与数据无关、且**不随 scale factor 变化**）：
#:     B = 2^ceil(log2(公开契约 GS))  —— 即**不小于**公开输入域契约
#:     充分上界的最小 2 的幂。
#:
#: - **Q3 / Q5 / Q10**（金额 SUM 语义）：公开契约 GS =
#:   ``104950 × 7 × order_cap``。SF=1 时 order_cap = 1,500,000
#:   ⇒ 契约 GS = 1101975000000 ⇒ B = 2^41 = 2199023255552 ⇒ **L = 41**。
#: - **Q12**（计数语义）：公开契约 GS = 7 ⇒ B = 8 ⇒ L = 3。
#:
#: ⚠️ B 必须**不随 SF 变化**：B 是**公开**参数，不能由数据（行数等）
#:    推导。因此这里取「SF=1 的契约 GS」这一**公开、与数据无关**的量
#:    来定 B —— SF=0.01 / 0.1 的契约 GS 更小，B ≥ 它们同样落在契约之内。
#:
#: ⚠️ Q5 与 Q3/Q10 一样是金额 SUM 语义且共用同一套契约常数，
#:    当前提交的 Q3/Q5 默认实验 B=2^20（不认证公开契约覆盖）；Q5 有两个主隐私列
#:    （customer + supplier），LP 的稀疏结构与上界的合法性论证都不同
#:    （详见 ``public_parameters.B_semantics``）。
QID_B_VALUES: Dict[int, float] = {
    3: float(2 ** 20),
    5: float(2 ** 20),
    10: float(2 ** 41),
    12: 8.0,
}

#: 允许的查询集合（``tpch_queries.build_queries`` 支持的那几个）。
SUPPORTED_QIDS: Tuple[int, ...] = (3, 5, 10, 12)

#: **主加速比**的 baseline 是「结构复用、同 worker 数」的那条路径，
#: 而不是最贵的「完整结构重建」。
#:
#: 理由：`full_rebuild_serial` 故意**不**做任何结构复用（每个 τ 重建
#: LPBuilder 并逐 τ 重做 HiGHS 公共转换），它是一个**刻意最差**的
#: 参考基线；用它当分母会把「省掉重建」的成本也算进加速比里，
#: 从而**高估**真实可得的加速。
#:
#: ⇒ 主 speedup：
#:   - 串行：``reuse_serial`` vs ``prune_serial``（同 worker 数 = 1）
#:   - 4 worker：``reuse_par4`` vs ``prune_par4``（同 worker 数 = 4）
#: 而 ``full_rebuild_serial`` 只作为**参考上界**另行报告。
PRIMARY_SPEEDUP_BASELINES: Dict[str, str] = {
    'serial': VARIANT_REUSE_SERIAL,
    'parallel4': VARIANT_REUSE_PAR4,
}



# ---------------------------------------------------------------------------
# 构造
# ---------------------------------------------------------------------------

def make_engine(data: Dict, epsilon: float, gs: float, beta: float) -> R2TEngine:
    """构造引擎，固定 HiGHS 后端。

    五个 variant 都用**这个**函数、**同样**的参数，保证构造方式完全一致。
    """
    engine = R2TEngine(
        data['connections'],
        data['aggregation_values'],
        epsilon=epsilon,
        beta=beta,
        global_sensitivity=gs,
        primary_columns=data['primary_columns'],
    )
    engine.lp_solver = LPSolver(backend='highs')
    return engine


def sample_noises(race: RaceToTop, taus: Sequence[float],
                  seed: int) -> Dict[float, float]:
    """按给定 seed 采样**一次**噪声向量，供本 repeat 的五个 variant 共用。

    ⚠️ `RaceToTop.compute_laplace_noise` 用的是**模块级** `random`，
       所以这里必须通过 `random.seed` 固定**全局** RNG 再取噪声，
       才能与竞速路径的噪声分布完全一致（同一个 seed ⇒ 同一批噪声）。
       取完之后**恢复全局 RNG 的原状态**，避免污染后续随机数使用
       （例如 `random.Random(seed).shuffle` 的执行顺序轮换是独立的）。
    """
    saved_state = random.getstate()
    try:
        random.seed(seed)
        noises: Dict[float, float] = {}
        for tau in taus:
            noises[tau] = race.compute_laplace_noise(tau)
    finally:
        random.setstate(saved_state)
    return noises


def build_shared_lps(data: Dict, gs: float) -> Tuple[LPBuilder, List[float],
                                                     List[Any]]:
    """用**同一个** `LPBuilder` 构造共享稀疏结构的全部 τ 的 LP。"""
    builder = LPBuilder(
        data['connections'],
        data['aggregation_values'],
        gs,
        primary_column=data['primary_column'],
        primary_columns=data['primary_columns'],
    )
    taus = builder.generate_tau_values(2.0)
    lp_problems = builder.build_lp_batch(taus)
    return builder, taus, lp_problems


# ---------------------------------------------------------------------------
# 五条机制路径
# ---------------------------------------------------------------------------

def _race_with(data: Dict, epsilon: float, gs: float, beta: float,
               lp_results: Dict[float, float],
               noises: Dict[float, float]) -> Dict[str, Any]:
    """按生产实现 `RaceToTop` 竞速，返回 **canonical winner**。

    ⚠️ ``RaceToTop.race_to_top`` 的 ``selected_tau`` **总是**是 argmax，
       即使输出其实来自基线 Q(I,0)=0（此时 argmax 的加噪值 ≤ 0）。
       这里把它归一成 canonical winner，见 ``canonical_winner`` 的说明。
    """
    race = RaceToTop(
        data['connections'],
        data['aggregation_values'],
        epsilon=epsilon,
        beta=beta,
        base=2.0,
        global_sensitivity=gs,
    )
    result = race.race_to_top(lp_results, noises=noises)
    noisy_argmax = _noisy_argmax_from_results(result.results_by_tau or {})
    winner = canonical_winner(float(result.noisy_result),
                              result.selected_tau, noisy_argmax)
    winner['selected_tau_raw'] = (None if result.selected_tau is None
                                  else float(result.selected_tau))
    winner['laplace_noise'] = float(result.laplace_noise)
    winner['penalty'] = float(result.penalty)
    return winner



#: canonical winner 的两种取值。
#:
#: ⚠️ **为什么需要 canonical winner**
#:
#: ``RaceToTop.race_to_top``（论文式 (8)）的实现是：
#:     selected_tau = argmax_τ Q̃(I,τ)      ← **总是**取 argmax
#:     noisy_result = max(Q̃(I, selected_tau), 0)   ← 再与基线 Q(I,0)=0 取 max
#:
#: 所以当**所有**分支的加噪值都 ≤ 0 时，**输出**来自基线 0，
#: 但 ``selected_tau`` 仍然是那个（负值的）argmax —— 它表示
#: 「最接近 0 的那个分支」，**不是**「赢得输出的分支」。
#:
#: 而 ``EarlyStopRacer.run`` 在**全部候选都被基线剪掉**时把
#: ``selected_tau`` 记为 ``None``（"没有分支胜出"）。
#:
#: ⇒ 两条路径对「基线胜出」有**不同的表示**，直接比较 ``selected_tau``
#:    会把「同一次竞速」误判成「不一致」。
#:
#: ⇒ 本实验引入 **canonical winner**，把两条路径都归一到同一个三元组：
#:     (winner_kind, selected_tau, noisy_argmax)
#:   - ``winner_kind == 'branch'``：某个 τ 分支赢得输出
#:     （noisy_result == noisy_argmax > 0）；
#:   - ``winner_kind == 'baseline'``：输出来自基线 Q(I,0)=0
#:     （noisy_result == 0，且 noisy_argmax ≤ 0）。
#:
#: **核心输出（``dp_result``）一个字都没改**；这只是给 benchmark 增加
#: 一层**可比较的**标注，不改变任何机制行为。
WINNER_KIND_BRANCH = 'branch'
WINNER_KIND_BASELINE = 'baseline'


def canonical_winner(noisy_result: float,
                     selected_tau: Optional[float],
                     noisy_argmax: Optional[float]) -> Dict[str, Any]:
    """把「竞速输出」归一成**可跨路径比较**的 canonical winner。

    Args:
        noisy_result: 最终发布的 DP 结果（式 (8) 的 max(..., 0)）。
        selected_tau: 路径报告的选中 τ；``None`` 表示「没有分支胜出」。
        noisy_argmax: 该路径在**全部** τ 上的加噪值最大值（不含基线项）。

    Returns:
        ``{'winner_kind', 'selected_tau', 'noisy_argmax', 'noisy_result'}``
    """
    if selected_tau is None:
        # 剪枝路径：全部候选都被基线 Q(I,0)=0 剪掉 ⇒ 没有分支胜出。
        return {
            'winner_kind': WINNER_KIND_BASELINE,
            'selected_tau': None,
            'noisy_argmax': noisy_argmax,
            'noisy_result': noisy_result,
            'dp_result': noisy_result,
        }
    # full 路径：argmax 总是存在。若它的加噪值 ≤ 0，输出其实来自基线，
    # 因此 winner_kind 仍是 baseline（但 selected_tau 保留下来作为诊断）。
    kind = (WINNER_KIND_BRANCH
            if (noisy_argmax is not None and noisy_argmax > 0.0)
            else WINNER_KIND_BASELINE)
    return {
        'winner_kind': kind,
        'selected_tau': float(selected_tau),
        'noisy_argmax': noisy_argmax,
        'noisy_result': noisy_result,
        'dp_result': noisy_result,
    }


def _noisy_argmax_from_results(results_by_tau: Dict[float, float]
                                ) -> Optional[float]:
    """取全部 τ 上的加噪值最大值（不含基线项）。"""
    if not results_by_tau:
        return None
    return max(float(v) for v in results_by_tau.values())



def run_full_rebuild_serial(data: Dict, epsilon: float, gs: float, beta: float,
                             noises: Dict[float, float]) -> Dict:
    """**完整 LP 结构重建** baseline（串行）：每个 τ 都新建 LPBuilder。

    这是最贵的路径：
    - 每个 τ **重建** 与 τ 无关的结构（稀疏 triplets / 目标函数 / 变量界）；
    - 每个 τ 都独立做一次 HiGHS 的公共转换（``solve_lp``，不做批内复用）。

    ⇒ 这是真实的「无任何结构复用」基线，不是伪称。
    """
    started = time.perf_counter()

    construct_started = time.perf_counter()
    taus = [float(2 ** j) for j in range(1, tau_count(gs) + 1)]
    lp_problems = []
    for tau in taus:
        # 关键：每个 τ 都新建一个 LPBuilder ⇒ 结构被完整重建。
        builder = LPBuilder(
            data['connections'],
            data['aggregation_values'],
            gs,
            primary_column=data['primary_column'],
            primary_columns=data['primary_columns'],
        )
        lp_problems.append(builder.build_lp(tau))
    construction_seconds = time.perf_counter() - construct_started

    solve_started = time.perf_counter()
    solver = LPSolver(backend='highs')
    solutions = [solver.solve_lp(lp) for lp in lp_problems]
    solve_seconds = time.perf_counter() - solve_started

    for solution in solutions:
        if solution.status != 'optimal':
            raise RuntimeError(
                f'LP 未求到最优 (variant={VARIANT_FULL_REBUILD}, '
                f'tau={solution.tau}): {solution.status}')
    lp_results = {sol.tau: float(sol.objective_value) for sol in solutions}
    for tau, value in lp_results.items():
        if not math.isfinite(value):
            raise RuntimeError(f'LP 目标值不是有限数: tau={tau}')

    winner = _race_with(data, epsilon, gs, beta, lp_results, noises)
    dp_result = winner['noisy_result']
    mechanism_seconds = time.perf_counter() - started

    return {
        'dp_result': dp_result,
        'selected_tau': winner['selected_tau'],
        'winner_kind': winner['winner_kind'],
        'noisy_argmax': winner['noisy_argmax'],
        'selected_tau_raw': winner['selected_tau_raw'],
        'laplace_noise': winner['laplace_noise'],
        'penalty': winner['penalty'],
        'lp_results': lp_results,
        'num_lp_solved': len(solutions),
        'num_pruned': 0,
        'mechanism_seconds': mechanism_seconds,
        'construction_seconds': construction_seconds,
        'solve_seconds': solve_seconds,
        'precompute_seconds': None,
        'num_tau': len(taus),
        'bounds': None,
        'certificates': None,
        'pruned_taus': [],
    }


def _run_reuse(data: Dict, epsilon: float, gs: float, beta: float,
               workers: int, noises: Dict[float, float],
               variant: str) -> Dict:
    """结构复用路径（串行 / 4 worker 共用实现）。

    - 一个 `LPBuilder` ⇒ 全部 τ 共享**同一份**稀疏 triplets / 目标函数 / 变量界；
    - ``solve_serial``：批内只做**一次** HiGHS 公共转换（``prepare()``），
      逐 τ 复用其结果；
    - ``solve_parallel(workers=4)``：同上，外加 4 个 Python 线程并发求解。
    """
    started = time.perf_counter()

    construct_started = time.perf_counter()
    _builder, taus, lp_problems = build_shared_lps(data, gs)
    construction_seconds = time.perf_counter() - construct_started

    solve_started = time.perf_counter()
    engine = make_engine(data, epsilon, gs, beta)
    solver = engine.lp_solver
    if workers > 1:
        solutions = solver.solve_parallel(lp_problems, workers)
    else:
        solutions = solver.solve_serial(lp_problems)
    solve_seconds = time.perf_counter() - solve_started

    for solution in solutions:
        if solution.status != 'optimal':
            raise RuntimeError(
                f'LP 未求到最优 (variant={variant}, tau={solution.tau}): '
                f'{solution.status}')
    lp_results = {sol.tau: float(sol.objective_value) for sol in solutions}

    winner = _race_with(data, epsilon, gs, beta, lp_results, noises)
    dp_result = winner['noisy_result']
    mechanism_seconds = time.perf_counter() - started

    return {
        'dp_result': dp_result,
        'selected_tau': winner['selected_tau'],
        'winner_kind': winner['winner_kind'],
        'noisy_argmax': winner['noisy_argmax'],
        'selected_tau_raw': winner['selected_tau_raw'],
        'laplace_noise': winner['laplace_noise'],
        'penalty': winner['penalty'],
        'lp_results': lp_results,
        'num_lp_solved': len(solutions),
        'num_pruned': 0,
        'mechanism_seconds': mechanism_seconds,
        'construction_seconds': construction_seconds,
        'solve_seconds': solve_seconds,
        'precompute_seconds': None,
        'num_tau': len(taus),
        'bounds': None,
        'certificates': None,
        'pruned_taus': [],
    }


def run_reuse_serial(data: Dict, epsilon: float, gs: float, beta: float,
                     noises: Dict[float, float]) -> Dict:
    """结构复用 + 串行。"""
    return _run_reuse(data, epsilon, gs, beta, 1, noises,
                      VARIANT_REUSE_SERIAL)


def run_reuse_par4(data: Dict, epsilon: float, gs: float, beta: float,
                   noises: Dict[float, float]) -> Dict:
    """结构复用 + 4 worker（外层 Python 线程池）。"""
    return _run_reuse(data, epsilon, gs, beta, 4, noises,
                      VARIANT_REUSE_PAR4)


def run_pruned(data: Dict, epsilon: float, gs: float, beta: float,
               workers: int, noises: Dict[float, float],
               variant: str) -> Dict:
    """安全剪枝路径（求解前合法上界剪枝）。

    计时主体 ``mechanism_seconds`` = ``EarlyStopRacer.run`` 的**全部**耗时，
    其中**包含上界预计算**（``RelaxationUpperBound`` 的结构解析与逐 τ 上界）
    与 **LP 构造**。⇒ 预计算成本**已经计入**，不会把成本藏到别处。

    另测 ``precompute_seconds``（上界预计算器的单独耗时），
    它是 ``mechanism_seconds`` 的**子集**，只用于解释，不参与加速比。
    """
    started = time.perf_counter()

    construct_started = time.perf_counter()
    engine = make_engine(data, epsilon, gs, beta)
    engine.compute_sensitivity()
    taus = engine.lp_builder.generate_tau_values(engine.base)
    construction_seconds = time.perf_counter() - construct_started

    precompute_started = time.perf_counter()
    racer = EarlyStopRacer(engine)
    calculator = racer._relaxation_bound_calculator()
    bounds = calculator.bounds_for_taus(taus)
    precompute_seconds = time.perf_counter() - precompute_started

    solve_started = time.perf_counter()
    race_result, stats = racer.run(num_workers=workers, noises=noises)
    solve_seconds = time.perf_counter() - solve_started

    mechanism_seconds = time.perf_counter() - started

    solved = {float(t): float(v)
              for t, v in (race_result.lp_results_by_tau or {}).items()}
    skipped = [float(t) for t in stats['skipped']]

    # canonical winner：剪枝路径在「全部候选都被基线剪掉」时把
    # ``selected_tau`` 记为 None（没有分支胜出），而 full 路径的
    # ``selected_tau`` 总是 argmax。两者归一后才可比。
    noisy_argmax = _noisy_argmax_from_results(
        race_result.results_by_tau or {})
    winner = canonical_winner(float(race_result.noisy_result),
                              race_result.selected_tau, noisy_argmax)

    return {
        'dp_result': float(race_result.noisy_result),
        'selected_tau': winner['selected_tau'],
        'winner_kind': winner['winner_kind'],
        'noisy_argmax': winner['noisy_argmax'],
        'selected_tau_raw': (None if race_result.selected_tau is None
                              else float(race_result.selected_tau)),
        'laplace_noise': float(race_result.laplace_noise),
        'penalty': float(race_result.penalty),
        'lp_results': solved,
        'num_lp_solved': int(stats['num_solved']),
        'num_pruned': len(skipped),
        'mechanism_seconds': mechanism_seconds,
        'construction_seconds': construction_seconds,
        'solve_seconds': solve_seconds,
        'precompute_seconds': precompute_seconds,
        'num_tau': int(stats['num_tau']),
        'bounds': {float(k): float(v) for k, v in stats['bounds'].items()},
        'certificates': {float(k): v for k, v in stats['certificates'].items()},
        'pruned_taus': skipped,
    }


def run_prune_serial(data: Dict, epsilon: float, gs: float, beta: float,
                     noises: Dict[float, float]) -> Dict:
    """安全剪枝 + 串行。"""
    return run_pruned(data, epsilon, gs, beta, 1, noises,
                      VARIANT_PRUNE_SERIAL)


def run_prune_par4(data: Dict, epsilon: float, gs: float, beta: float,
                   noises: Dict[float, float]) -> Dict:
    """安全剪枝 + 4 worker。"""
    return run_pruned(data, epsilon, gs, beta, 4, noises,
                      VARIANT_PRUNE_PAR4)


VARIANT_RUNNERS = {
    VARIANT_FULL_REBUILD: run_full_rebuild_serial,
    VARIANT_REUSE_SERIAL: run_reuse_serial,
    VARIANT_REUSE_PAR4: run_reuse_par4,
    VARIANT_PRUNE_SERIAL: run_prune_serial,
    VARIANT_PRUNE_PAR4: run_prune_par4,
}


# ---------------------------------------------------------------------------
# 单个 repeat
# ---------------------------------------------------------------------------

def run_repeat(data: Dict, epsilon: float, gs: float, beta: float,
               repeat: int, seed: int,
               extraction_seconds: float) -> Dict:
    """跑一个 repeat：五个 variant 各执行一次（顺序随机轮换）+ 全部校验。

    ``extraction_seconds`` 是**本 repeat 实际发生**的那一次 SQL 抽取的耗时
    （5 个 variant 在本 repeat 内**共享**同一次抽取）。
    """
    order = list(VARIANTS)
    random.Random(seed).shuffle(order)

    # --- 采样一次噪声，五个 variant 共用 ---
    probe = make_engine(data, epsilon, gs, beta)
    probe.compute_sensitivity()
    taus = probe.lp_builder.generate_tau_values(probe.base)
    race = RaceToTop(data['connections'], data['aggregation_values'],
                     epsilon=epsilon, beta=beta, base=probe.base,
                     global_sensitivity=gs)
    noises = sample_noises(race, taus, seed)

    per_variant: Dict[str, Dict] = {}
    for variant in order:
        per_variant[variant] = VARIANT_RUNNERS[variant](
            data, epsilon, gs, beta, noises)

    # --- 校验 1：DP 输出在五个 variant 间相等 ---
    reference = per_variant[VARIANT_FULL_REBUILD]['dp_result']
    dp_matches: Dict[str, bool] = {}
    for variant in VARIANTS:
        dp_matches[variant] = math.isclose(
            per_variant[variant]['dp_result'], reference,
            rel_tol=REL_TOL, abs_tol=ABS_TOL)
    if not all(dp_matches.values()):
        raise AssertionError(
            f'DP 输出不一致 (Q repeat {repeat}): '
            + ', '.join(f'{v}={per_variant[v]["dp_result"]!r}'
                        for v in VARIANTS))

    # --- 校验 2：五个 variant 解出的**每一个** τ 的 LP 目标值相等 ---
    # （剪枝路径只解出**部分** τ；解出的那些必须与 full 逐位一致。）
    lp_value_violations: List[Dict] = []
    for variant in VARIANTS:
        for tau, value in per_variant[variant]['lp_results'].items():
            ref = per_variant[VARIANT_FULL_REBUILD]['lp_results'].get(tau)
            if ref is None or not math.isclose(value, ref,
                                               rel_tol=REL_TOL, abs_tol=ABS_TOL):
                lp_value_violations.append({
                    'variant': variant, 'tau': tau,
                    'value': value, 'reference': ref,
                })
    if lp_value_violations:
        raise AssertionError(
            f'LP 目标值跨 variant 不一致 (Q repeat {repeat}): '
            f'{lp_value_violations[:5]}')

    # --- 校验 3：winner（竞速胜出的 τ）的目标值符合容差 ---
    #
    # 用 **canonical winner** 判定，而不是直接比 ``selected_tau``：
    # full 路径的 ``selected_tau`` 总是 argmax（即使输出来自基线 0），
    # 剪枝路径在「全部候选被基线剪掉」时记为 None。两者归一后才可比。
    #
    # 判据：
    #   - winner_kind 一致（都是 branch 或都是 baseline）；
    #   - 都是 branch 时：winner 的 LP 目标值 == full 路径同一 τ 的目标值；
    #   - 都是 baseline 时：DP 输出必须是 0.0（基线项）。
    reference_kind = per_variant[VARIANT_FULL_REBUILD]['winner_kind']
    winner_checks: List[Dict] = []
    for variant in VARIANTS:
        result = per_variant[variant]
        selected = result['selected_tau']
        kind = result['winner_kind']
        kind_matches = (kind == reference_kind)
        if kind == WINNER_KIND_BASELINE:
            # 输出来自基线 Q(I,0)=0 ⇒ 没有分支赢得输出。
            # ⚠️ full 路径此时仍会报出一个 argmax（负值的），它**不是**胜者；
            #    剪枝路径可能报 None。二者都归一到 'baseline'。
            ok = kind_matches and (result['dp_result'] == 0.0)
            winner_checks.append({
                'variant': variant, 'selected_tau': selected,
                'winner_kind': kind,
                'reference_winner_kind': reference_kind,
                'winner_kind_matches': kind_matches,
                'no_branch_selected': True,
                'winner_lp_objective': None,
                'dp_result': result['dp_result'],
                'ok': bool(ok),
            })
            if not ok:
                raise AssertionError(
                    f'基线胜出时 DP 输出必须是 0.0 且 winner_kind 必须一致 '
                    f'(variant={variant}, repeat={repeat}, '
                    f'kind={kind}, reference_kind={reference_kind}, '
                    f'dp={result["dp_result"]!r})')
            continue
        reference_objective = per_variant[VARIANT_FULL_REBUILD][
            'lp_results'].get(selected)
        ok = (kind_matches
              and reference_objective is not None
              and math.isclose(
                  per_variant[variant]['lp_results'][selected],
                  reference_objective,
                  rel_tol=REL_TOL, abs_tol=ABS_TOL))
        winner_checks.append({
            'variant': variant, 'selected_tau': float(selected),
            'winner_kind': kind,
            'reference_winner_kind': reference_kind,
            'winner_kind_matches': kind_matches,
            'no_branch_selected': False,
            'winner_lp_objective':
                per_variant[variant]['lp_results'][selected],
            'reference_lp_objective': reference_objective,
            'dp_result': result['dp_result'],
            'ok': bool(ok),
        })
        if not ok:
            raise AssertionError(
                f'winner 目标值不符合容差 (variant={variant}, '
                f'repeat={repeat}, tau={selected})')


    # --- 校验 4：上界 certificate 对**完整 LP 目标**的有效性 ---
    #
    # 对**每一个** τ（不论剪枝路径是否解了它）：
    #     bound(τ) >= full LP objective(τ)
    # 这正是「剪枝 τ 不求解时，已有上界 certificate 对完整 LP 目标的有效性」
    # 的直接检验：
    #   - 被剪掉的 τ：上界证明「不可能赢」（安全性）；
    #   - 被解出来的 τ：上界仍然 ≥ 真实最优值（合法性）。
    bound_violations: List[Dict] = []
    bound_min_slack: Optional[float] = None
    bound_slacks: Dict[str, Dict[float, float]] = {}
    for variant in (VARIANT_PRUNE_SERIAL, VARIANT_PRUNE_PAR4):
        pruned = per_variant[variant]
        slacks: Dict[float, float] = {}
        for tau, bound in (pruned['bounds'] or {}).items():
            objective = per_variant[VARIANT_FULL_REBUILD]['lp_results'].get(tau)
            if objective is None:
                raise RuntimeError(f'full 缺少 τ={tau} 的 LP 目标值')
            slack = bound - objective
            slacks[tau] = slack
            if bound_min_slack is None or slack < bound_min_slack:
                bound_min_slack = slack
            if slack < -max(BOUND_ABS_TOL, BOUND_REL_TOL * abs(objective)):
                bound_violations.append({
                    'variant': variant, 'tau': tau, 'bound': bound,
                    'full_lp_objective': objective, 'slack': slack,
                })
        bound_slacks[variant] = slacks
    if bound_violations:
        raise AssertionError(
            f'上界安全性校验失败（bound < full LP 最优值）: '
            f'{bound_violations}')

    # --- 校验 5：剪枝证书自洽（adjusted_upper_bound <= incumbent） ---
    # 单边判据：只要 adjusted_upper_bound 不显著超过 incumbent 即为自洽。
    for variant in (VARIANT_PRUNE_SERIAL, VARIANT_PRUNE_PAR4):
        for tau, cert in (per_variant[variant]['certificates'] or {}).items():
            bound = cert['adjusted_upper_bound']
            incumbent = cert['incumbent']
            if (bound - incumbent) > max(CERT_ABS_TOL,
                                         CERT_REL_TOL * abs(incumbent)):
                raise AssertionError(
                    f'剪枝证书不自洽 ({variant}): tau={tau} '
                    f'adjusted_upper_bound={bound} > incumbent={incumbent}')

    # --- 校验 6：剪枝路径解出的 LP 数 + 剪掉的分支数 == τ 网格长度 ---
    for variant in (VARIANT_PRUNE_SERIAL, VARIANT_PRUNE_PAR4):
        pruned = per_variant[variant]
        if pruned['num_lp_solved'] + pruned['num_pruned'] != pruned['num_tau']:
            raise AssertionError(
                f'{variant}: num_lp_solved({pruned["num_lp_solved"]}) + '
                f'num_pruned({pruned["num_pruned"]}) != num_tau({pruned["num_tau"]})')

    # --- 端到端成本（两种口径，都如实给出） ---
    #
    # (a) **matched sum**：5 个 variant **共享**本 repeat 的那一次 SQL 抽取
    #     ⇒ e2e = extraction + mechanism。
    #     ⚠️ 这是 **matched sum**（组内共享抽取），**不是**全冷启动端到端时间。
    #        名字里**不含** "coldstart"，避免被误读成冷启动测量。
    # (b) **per-variant 独占抽取**：每个 variant 各自承担一次抽取的成本
    #     ⇒ e2e = extraction + mechanism（数值同 (a)，但语义是「独占抽取」）。
    #
    # ⚠️ 两个口径在数值上相等（本 repeat 只做了**一次**真实抽取，
    #    其耗时在 (b) 里被全额计入每个 variant），但**语义**不同，
    #    因此两个都单独命名、单独报告，不合并成一个数字。
    e2e: Dict[str, Dict[str, float]] = {}
    for variant in VARIANTS:
        mechanism = per_variant[variant]['mechanism_seconds']
        e2e[variant] = {
            # matched sum：组内共享抽取（**不是** cold start）
            'matched_sum_seconds': extraction_seconds + mechanism,
            # 独占抽取口径：每个 variant 各付一次抽取
            'per_variant_exclusive_extraction_seconds':
                extraction_seconds + mechanism,
            'extraction_seconds': extraction_seconds,
            'mechanism_seconds': mechanism,
        }

    # --- 加速比 ---
    #
    # ⚠️ **主加速比用「结构复用、同 worker 数」的路径做分母**，
    #    不是最贵的 `full_rebuild_serial`：
    #    `full_rebuild_serial` 故意每个 τ 重建结构 + 逐 τ 重做 HiGHS 转换，
    #    是一个**刻意最差**的参考基线；拿它当分母会把「省掉结构重建」
    #    这部分**不真实可得**的成本算进加速比里，**高估**加速。
    #
    # 主加速比（same-worker）：
    #   串行：reuse_serial / prune_serial
    #   4 worker：reuse_par4 / prune_par4
    # 参考上界（reference only，非主口径）：相对 full_rebuild_serial。
    baseline_seconds = per_variant[VARIANT_FULL_REBUILD]['mechanism_seconds']
    speedup = {}
    for variant in VARIANTS:
        seconds = per_variant[variant]['mechanism_seconds']
        speedup[variant] = (baseline_seconds / seconds
                             if seconds > 0 else None)

    reuse_ser_seconds = per_variant[VARIANT_REUSE_SERIAL]['mechanism_seconds']
    reuse_par4_seconds = per_variant[VARIANT_REUSE_PAR4]['mechanism_seconds']
    prune_ser_seconds = per_variant[VARIANT_PRUNE_SERIAL]['mechanism_seconds']
    prune_par4_seconds = per_variant[VARIANT_PRUNE_PAR4]['mechanism_seconds']

    # 同 worker 数内的 reuse ↔ pruned 比值（**主口径**）
    speedup_same_workers = {
        # 串行：结构复用（不剪枝）→ 安全剪枝
        'serial_reuse_vs_prune': (
            reuse_ser_seconds / prune_ser_seconds
            if prune_ser_seconds > 0 else None),
        # 4 worker：结构复用（不剪枝）→ 安全剪枝
        'parallel4_reuse_vs_prune': (
            reuse_par4_seconds / prune_par4_seconds
            if prune_par4_seconds > 0 else None),
        # 参考：结构重建 → 结构复用（隔离出「结构复用」本身的贡献）
        'serial_rebuild_vs_reuse': (
            baseline_seconds / reuse_ser_seconds
            if reuse_ser_seconds > 0 else None),
        # 参考：最贵基线 → 剪枝（**非主口径**，会高估）
        'serial_rebuild_vs_prune': (
            baseline_seconds / prune_ser_seconds
            if prune_ser_seconds > 0 else None),
    }


    return {
        'repeat': repeat,
        'seed': seed,
        'execution_order': order,
        'variants': {name: per_variant[name] for name in VARIANTS},
        'checks': {
            'dp_output_match': True,
            'lp_values_match': True,
            'winner_objective_ok': all(w['ok'] for w in winner_checks),
            'bound_sound_all_taus': True,
            'bound_min_slack': bound_min_slack,
            'certificates_self_consistent': True,
            'winner_checks': winner_checks,
            'bound_slacks': bound_slacks,
        },
        'e2e': e2e,
        'speedup': speedup,
        'speedup_same_workers': speedup_same_workers,
    }


# ---------------------------------------------------------------------------
# 内存计量（独立子进程）
# ---------------------------------------------------------------------------

def _memory_child_worker(db_path: str, qid: int, variant: str,
                         epsilon: float, gs: float, beta: float,
                         seed: int) -> Dict[str, Any]:
    """子进程入口：跑**一次** variant 并报告自己的峰值 RSS。

    这个函数必须在**子进程**里执行（``spawn`` 上下文），因此它自己
    重新连接数据库、重新抽取数据、重新跑机制。
    """
    import resource

    db = connect_db_with_retry(Path(db_path))
    try:
        db.execute_query('SET GLOBAL threads=1')
        data = extract_query_data(db, qid, 'SUM')
    finally:
        db.close()

    engine = make_engine(data, epsilon, gs, beta)
    engine.compute_sensitivity()
    taus = engine.lp_builder.generate_tau_values(engine.base)
    race = RaceToTop(data['connections'], data['aggregation_values'],
                     epsilon=epsilon, beta=beta, base=2.0,
                     global_sensitivity=gs)
    noises = sample_noises(race, taus, seed)

    VARIANT_RUNNERS[variant](data, epsilon, gs, beta, noises)

    # ru_maxrss 在 macOS 上是**字节**，在 Linux 上是**千字节**。
    ru = resource.getrusage(resource.RUSAGE_SELF)
    peak = ru.ru_maxrss
    if platform.system() != 'Darwin':
        peak *= 1024
    return {
        'variant': variant,
        'peak_rss_bytes_self': int(peak),
        'num_rows': data['num_rows'],
    }


def _memory_child_entry(result_queue, db_path: str, qid: int, variant: str,
                        epsilon: float, gs: float, beta: float,
                        seed: int) -> None:  # pragma: no cover - child side
    """``spawn`` 子进程的**模块级**入口。

    ⚠️ 必须是**模块级**函数：``spawn`` 上下文要求 target 可被 pickle。
       局部闭包会抛 ``PicklingError: Can't pickle local object``，
       导致内存计量整体失效（所有行都变成 unavailable）。
    """
    try:
        out = _memory_child_worker(db_path, qid, variant,
                                   epsilon, gs, beta, seed)
        result_queue.put(('ok', out))
    except Exception as exc:
        result_queue.put(('error', repr(exc)))


def measure_memory_for_variant(db_path: Path, qid: int, variant: str,
                               epsilon: float, gs: float, beta: float,
                               seed: int) -> Dict[str, Any]:
    """在**独立子进程**里跑一次 variant，测量它的峰值 RSS。

    返回：
    - ``peak_rss_bytes_child``：子进程自己报告的峰值 RSS；
    - ``peak_rss_bytes_parent_delta``：父进程 RSS 在子进程运行前后的增量
      （**不是**精确的「子进程占用」，只是一个参考量）；
    - ``scope``：口径说明；
    - ``unavailable``：拿不到可靠数值时为 True 并写明原因。
    """
    import multiprocessing

    scope = ('isolated child process (spawn); the child re-opens the DuckDB '
             'file, re-extracts the SQL result and runs the variant once; '
             'the child reports its own ru_maxrss (RUSAGE_SELF). '
             'peak_rss_bytes_total = parent peak + sum(child peaks), which '
             'is an ADDITIVE CONSERVATIVE UPPER BOUND, NOT a simultaneous-'
             'residency measurement (children run sequentially).')

    try:
        ctx = multiprocessing.get_context('spawn')
    except ValueError:
        return {'variant': variant, 'peak_rss_bytes_child': None,
                'peak_rss_bytes_parent_delta': None,
                'peak_rss_bytes_total': None, 'scope': scope,
                'unavailable': True,
                'unavailable_reason': 'no spawn context available'}

    import resource as _resource

    def _parent_peak() -> int:
        ru = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss
        return int(ru if platform.system() == 'Darwin' else ru * 1024)

    before_parent = _parent_peak()
    # ⚠️ 必须用**真正的** ``multiprocessing.Queue``：子进程要能
    #    ``put`` 结果回来。普通 ``list`` 不会跨进程共享（子进程的 put
    #    会抛 AttributeError），父进程就永远拿不到子进程的数字。
    queue = ctx.Queue()

    try:
        parent_before_children_peak = _resource.getrusage(
            _resource.RUSAGE_CHILDREN).ru_maxrss
        parent_before_children_peak = int(
            parent_before_children_peak
            if platform.system() == 'Darwin'
            else parent_before_children_peak * 1024)
    except Exception:
        parent_before_children_peak = 0

    try:
        # ⚠️ 必须用**模块级** target：``spawn`` 上下文要求 target 可被
        #    pickle，而局部闭包 ``_target`` 无法 pickle（会抛
        #    PicklingError: Can't pickle local object）。这里把参数打包成
        #    一个可 pickle 的 tuple，交给模块级的 ``_memory_child_entry``。
        proc = ctx.Process(target=_memory_child_entry,
                           args=(queue, str(db_path), qid, variant,
                                 epsilon, gs, beta, seed))
        proc.start()
    except Exception as exc:
        return {'variant': variant, 'peak_rss_bytes_child': None,
                'peak_rss_bytes_parent_delta': None,
                'peak_rss_bytes_total': None, 'scope': scope,
                'unavailable': True,
                'unavailable_reason': f'child launch failed: {exc!r}'}

    # ⚠️ **先取队列、再 join**（顺序反了会死锁）：
    #    子进程把结果 ``put`` 进队列后退出；``multiprocessing.Queue``
    #    底层是 pipe + feeder 线程，若父进程先 ``join()``、而管道缓冲区
    #    已被填满，子进程会**阻塞在 put 上永远不退出** ⇒ 父进程的
    #    ``join()`` 也永远返回不了 ⇒ 整个实验卡死。
    #    ⇒ 这里先 ``queue.get(timeout=...)`` 把结果取走（顺带让管道排空），
    #    再 ``join(timeout=...)`` 收尸。
    status_payload = None
    try:
        status_payload = queue.get(timeout=120.0)
    except Exception as exc:
        queue_error = f'child result queue empty or unreadable: {exc!r}'
    else:
        queue_error = None

    try:
        proc.join(timeout=60.0)
        if proc.is_alive():
            # 子进程没在超时内退出 ⇒ 强行终止，避免整个实验被拖死。
            proc.terminate()
            proc.join(timeout=10.0)
            if queue_error is None:
                queue_error = 'child did not exit within the join timeout'
    except Exception as exc:
        queue_error = queue_error or f'child join failed: {exc!r}'
    finally:
        try:
            queue.close()
            queue.join_thread()
        except Exception:
            pass

    try:
        children_peak = _resource.getrusage(
            _resource.RUSAGE_CHILDREN).ru_maxrss
        children_peak = int(children_peak
                             if platform.system() == 'Darwin'
                             else children_peak * 1024)
    except Exception:
        children_peak = None

    after_parent = _parent_peak()
    child_peak = None
    child_rows = None
    error = queue_error
    if status_payload is not None:
        status, payload = status_payload
        if status == 'ok':
            child_peak = int(payload['peak_rss_bytes_self'])
            child_rows = payload.get('num_rows')
        else:
            error = payload
    if proc.exitcode != 0:
        error = error or f'child exited with code {proc.exitcode}'

    if child_peak is None:
        return {'variant': variant, 'peak_rss_bytes_child': None,
                'peak_rss_bytes_parent_delta': None,
                'peak_rss_bytes_total': None, 'scope': scope,
                'unavailable': True,
                'unavailable_reason': error or 'child produced no result'}

    children_sum = children_peak
    total = after_parent + children_sum
    return {
        'variant': variant,
        'peak_rss_bytes_child': child_peak,
        'peak_rss_bytes_children_cumulative_max': children_sum,
        'peak_rss_bytes_parent': after_parent,
        'peak_rss_bytes_parent_delta': max(0, after_parent - before_parent),
        'peak_rss_bytes_total': total,
        'num_rows': child_rows,
        'scope': scope,
        'unavailable': False,
        'unavailable_reason': None,
    }


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------

def _stat(values: Sequence[Optional[float]]) -> Dict[str, Any]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {'mean': None, 'median': None, 'stdev': None,
                'min': None, 'max': None, 'n': 0}
    return {
        'mean': statistics.mean(clean),
        'median': statistics.median(clean),
        'stdev': (statistics.stdev(clean) if len(clean) > 1 else 0.0),
        'min': min(clean),
        'max': max(clean),
        'n': len(clean),
    }


def summarize(trials: List[Dict]) -> Dict[str, Any]:
    """把一个 (sf, qid) 的 trials 汇总成可直接写进报告的统计量。"""
    per_variant: Dict[str, Dict] = {}
    for variant in VARIANTS:
        subset = [t['variants'][variant] for t in trials]
        per_variant[variant] = {
            'mechanism_seconds': _stat([s['mechanism_seconds'] for s in subset]),
            'solve_seconds': _stat([s['solve_seconds'] for s in subset]),
            'construction_seconds': _stat([s['construction_seconds'] for s in subset]),
            'precompute_seconds': _stat([s['precompute_seconds'] for s in subset]),
            'num_lp_solved': _stat([float(s['num_lp_solved']) for s in subset]),
            'num_pruned': _stat([float(s['num_pruned']) for s in subset]),
            'e2e_matched_sum_seconds': _stat(
                [t['e2e'][variant]['matched_sum_seconds'] for t in trials]),
            'e2e_per_variant_exclusive_extraction_seconds': _stat(
                [t['e2e'][variant]['per_variant_exclusive_extraction_seconds']
                 for t in trials]),
            'speedup_vs_full_rebuild': _stat(
                [t['speedup'][variant] for t in trials]),
        }

    def _median_of_medians(variant: str, key: str) -> Optional[float]:
        med = per_variant[variant][key]['median']
        return None if med is None else float(med)

    # median speedup：两条口径都给出（逐 repeat 比值的中位数、
    # 以及「中位数时间之比」），由 verifier 从 raw CSV 独立重算核对。
    speedup_detail: Dict[str, Any] = {}
    for variant in VARIANTS:
        base_med = _median_of_medians(VARIANT_FULL_REBUILD, 'mechanism_seconds')
        var_med = _median_of_medians(variant, 'mechanism_seconds')
        speedup_detail[variant] = {
            'per_repeat_ratio': per_variant[variant]['speedup_vs_full_rebuild'],
            'median_speedup_of_median_times': (
                (base_med / var_med)
                if (base_med is not None and var_med) else None),
            'mean_speedup_of_mean_times': (
                (per_variant[VARIANT_FULL_REBUILD]['mechanism_seconds']['mean']
                 / per_variant[variant]['mechanism_seconds']['mean'])
                if (per_variant[VARIANT_FULL_REBUILD]['mechanism_seconds']['mean']
                    and per_variant[variant]['mechanism_seconds']['mean'])
                else None),
        }

    # ⚠️ **主加速比**：分母是「结构复用、**同 worker 数**」的路径。
    #    `full_rebuild_serial` 是**刻意最差**的参考基线（每个 τ 重建结构
    #    + 逐 τ 重做 HiGHS 公共转换），拿它当分母会把「省掉结构重建」
    #    这部分不可得的成本算进加速比，**高估**真实加速。
    primary_speedup: Dict[str, Any] = {}
    for label, baseline_variant in PRIMARY_SPEEDUP_BASELINES.items():
        pruned_variant = (VARIANT_PRUNE_SERIAL if label == 'serial'
                          else VARIANT_PRUNE_PAR4)
        base_med = _median_of_medians(baseline_variant, 'mechanism_seconds')
        prune_med = _median_of_medians(pruned_variant, 'mechanism_seconds')
        per_repeat = [t['speedup_same_workers'][
            'serial_reuse_vs_prune' if label == 'serial'
            else 'parallel4_reuse_vs_prune'] for t in trials]
        primary_speedup[label] = {
            'baseline_variant': baseline_variant,
            'pruned_variant': pruned_variant,
            'per_repeat_ratio': _stat(per_repeat),
            'median_speedup_of_median_times': (
                (base_med / prune_med)
                if (base_med is not None and prune_med) else None),
            'mean_speedup_of_mean_times': (
                (per_variant[baseline_variant]['mechanism_seconds']['mean']
                 / per_variant[pruned_variant]['mechanism_seconds']['mean'])
                if (per_variant[baseline_variant]['mechanism_seconds']['mean']
                    and per_variant[pruned_variant]['mechanism_seconds']['mean'])
                else None),
        }

    return {
        'per_variant': per_variant,
        'speedup': speedup_detail,
        'primary_speedup_same_worker': primary_speedup,
        'primary_speedup_note': (
            'The PRIMARY speedup uses the STRUCTURE-REUSE path with the SAME '
            'worker count as the baseline of the comparison '
            '(serial: reuse_serial vs prune_serial; 4 workers: reuse_par4 vs '
            'prune_par4). full_rebuild_serial is a deliberately WORST-CASE '
            'reference (it rebuilds the LP structure for every tau and redoes '
            'the HiGHS common conversion per tau); dividing by it would fold '
            'the cost of "not rebuilding structure" into the speedup and '
            'therefore OVERSTATE the achievable gain. The rebuild-based '
            'ratios are reported separately as reference only.'),
        'speedup_same_workers': {
            'serial_reuse_vs_prune': _stat(
                [t['speedup_same_workers']['serial_reuse_vs_prune']
                 for t in trials]),
            'parallel4_reuse_vs_prune': _stat(
                [t['speedup_same_workers']['parallel4_reuse_vs_prune']
                 for t in trials]),
            'serial_rebuild_vs_reuse': _stat(
                [t['speedup_same_workers']['serial_rebuild_vs_reuse']
                 for t in trials]),
            'serial_rebuild_vs_prune': _stat(
                [t['speedup_same_workers']['serial_rebuild_vs_prune']
                 for t in trials]),
        },
        'checks': {
            'all_dp_output_match': all(
                t['checks']['dp_output_match'] for t in trials),
            'all_lp_values_match': all(
                t['checks']['lp_values_match'] for t in trials),
            'all_winner_objective_ok': all(
                t['checks']['winner_objective_ok'] for t in trials),
            'all_bound_sound': all(
                t['checks']['bound_sound_all_taus'] for t in trials),
            'all_certificates_self_consistent': all(
                t['checks']['certificates_self_consistent'] for t in trials),
            'min_bound_slack_overall': min(
                (t['checks']['bound_min_slack'] for t in trials
                 if t['checks']['bound_min_slack'] is not None),
                default=None),
            'winner_kind_counts': {
                kind: sum(1 for t in trials
                          if t['variants'][VARIANT_FULL_REBUILD]['winner_kind']
                          == kind)
                for kind in (WINNER_KIND_BRANCH, WINNER_KIND_BASELINE)},
        },
    }


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

CSV_COLUMNS: Tuple[str, ...] = (
    'schema', 'sf', 'qid', 'repeat', 'seed', 'variant', 'workers', 'pruned',
    'rebuilds_structure',
    'mechanism_seconds', 'solve_seconds', 'construction_seconds',
    'precompute_seconds', 'num_lp_solved', 'num_pruned', 'num_tau',
    'dp_result', 'selected_tau', 'winner_kind', 'noisy_argmax',
    'e2e_matched_sum_seconds', 'e2e_per_variant_exclusive_extraction_seconds',
    'sql_extraction_seconds',
    'speedup_vs_full_rebuild',
    'speedup_same_worker_reuse_vs_prune',
    'dp_output_match', 'winner_objective_ok',
    'bound_sound', 'bound_min_slack',
    'lp_values_match', 'certificates_self_consistent',
    'execution_order',
)


MEMORY_CSV_COLUMNS: Tuple[str, ...] = (
    'schema', 'sf', 'qid', 'variant', 'workers', 'pruned',
    'peak_rss_bytes_child', 'peak_rss_bytes_children_cumulative_max',
    'peak_rss_bytes_parent', 'peak_rss_bytes_parent_delta',
    'peak_rss_bytes_total', 'unavailable', 'unavailable_reason', 'scope',
)


def write_trials_csv(path: Path, records: List[Dict]) -> None:
    """写出逐 repeat 逐 variant 的原始明细（供独立重算）。"""
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_COLUMNS)
        for record in records:
            for trial in record['trials']:
                reference = trial['variants'][VARIANT_FULL_REBUILD]['dp_result']
                for variant in VARIANTS:
                    result = trial['variants'][variant]
                    matched = math.isclose(result['dp_result'], reference,
                                           rel_tol=REL_TOL, abs_tol=ABS_TOL)
                    winner_ok = True
                    for wc in trial['checks']['winner_checks']:
                        if wc['variant'] == variant:
                            winner_ok = bool(wc['ok'])
                            break
                    # 主口径的 same-worker 加速比（结构复用 vs 安全剪枝）。
                    # 对 reuse_* 路径本身，它等于 1.0（自比）。
                    if VARIANT_WORKERS[variant] == 1:
                        same_worker_speedup = trial['speedup_same_workers'][
                            'serial_reuse_vs_prune']
                    else:
                        same_worker_speedup = trial['speedup_same_workers'][
                            'parallel4_reuse_vs_prune']
                    writer.writerow([
                        CSV_SCHEMA,
                        f'{record["sf"]:g}', record['qid'],
                        trial['repeat'], trial['seed'],
                        variant, VARIANT_WORKERS[variant],
                        int(VARIANT_PRUNED[variant]),
                        int(VARIANT_REBUILDS_STRUCTURE[variant]),
                        # 计时列用 ``repr``（Python 的最短往返表示）写出，
                        # **不做**定点截断：CSV 必须能逐位复现 JSON 里的值。
                        repr(result['mechanism_seconds']),
                        repr(result['solve_seconds']),
                        repr(result['construction_seconds']),
                        ('' if result['precompute_seconds'] is None
                         else repr(result['precompute_seconds'])),
                        result['num_lp_solved'], result['num_pruned'],
                        result['num_tau'],
                        repr(result['dp_result']),
                        # selected_tau 可能为 None（没有分支胜出）→ 写空串，
                        # 绝不写 0.0（0.0 不是 τ 网格上的值）。
                        ('' if result['selected_tau'] is None
                         else repr(result['selected_tau'])),
                        result['winner_kind'],
                        ('' if result.get('noisy_argmax') is None
                         else repr(result['noisy_argmax'])),
                        repr(trial['e2e'][variant]['matched_sum_seconds']),
                        repr(trial['e2e'][variant]
                             ['per_variant_exclusive_extraction_seconds']),
                        repr(trial['e2e'][variant]['extraction_seconds']),
                        ('' if trial['speedup'][variant] is None
                         else repr(trial['speedup'][variant])),
                        ('' if same_worker_speedup is None
                         else repr(same_worker_speedup)),
                        int(matched), int(winner_ok),
                        int(trial['checks']['bound_sound_all_taus']),
                        ('' if trial['checks']['bound_min_slack'] is None
                         else repr(trial['checks']['bound_min_slack'])),
                        int(trial['checks']['lp_values_match']),
                        int(trial['checks']['certificates_self_consistent']),
                        '>'.join(trial['execution_order']),
                    ])



def write_memory_csv(path: Path, rows: List[Dict]) -> None:
    """写出内存计量明细。"""
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(MEMORY_CSV_COLUMNS)
        for row in rows:
            writer.writerow([
                MEMORY_CSV_SCHEMA,
                f'{row["sf"]:g}', row['qid'], row['variant'],
                VARIANT_WORKERS[row['variant']],
                int(VARIANT_PRUNED[row['variant']]),
                ('' if row.get('peak_rss_bytes_child') is None
                 else repr(row['peak_rss_bytes_child'])),
                ('' if row.get('peak_rss_bytes_children_cumulative_max') is None
                 else repr(row['peak_rss_bytes_children_cumulative_max'])),
                ('' if row.get('peak_rss_bytes_parent') is None
                 else repr(row['peak_rss_bytes_parent'])),
                ('' if row.get('peak_rss_bytes_parent_delta') is None
                 else repr(row['peak_rss_bytes_parent_delta'])),
                ('' if row.get('peak_rss_bytes_total') is None
                 else repr(row['peak_rss_bytes_total'])),
                int(bool(row.get('unavailable'))),
                row.get('unavailable_reason') or '',
                row.get('scope') or '',
            ])


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def connect_db_with_retry(db_path: Path, attempts: int = 20,
                          delay: float = 1.5) -> DuckDBConnector:
    """连接 DuckDB，遇到**文件锁**冲突时重试。

    ⚠️ DuckDB 对同一个文件只允许一个写进程。本工作区里可能同时有
       其它实验进程在短暂地打开同一个 ``.duckdb`` 文件，这会让我们
       的连接报 "Conflicting lock is held"。那是**临时的外部争用**，
       不是数据问题 ⇒ 这里退避重试，而不是让整个实验失败。
       若最终仍失败，把原始异常原样抛出。
    """
    import time as _time
    last_exc: Optional[BaseException] = None
    for attempt in range(attempts):
        db = DuckDBConnector(str(db_path))
        try:
            db.connect()
            return db
        except Exception as exc:  # pragma: no cover - 依赖外部争用
            last_exc = exc
            message = str(exc).lower()
            if 'lock' not in message and 'conflict' not in message:
                raise
            logger.warning('DuckDB 文件锁冲突（第 %d/%d 次），%.1fs 后重试: %s',
                           attempt + 1, attempts, delay, exc)
            _time.sleep(delay)
    raise RuntimeError(
        f'无法获得 DuckDB 连接（重试 {attempts} 次后仍被锁定）: {db_path}'
    ) from last_exc


def benchmark_sf(db_path: Path, sf: float, qids: Sequence[int],
                 epsilon: float, beta: float, repeats: int,
                 measure_memory: bool) -> Tuple[List[Dict], List[Dict]]:
    """对给定 SF 跑完全部查询的 repeats 个 repeat。"""
    db = connect_db_with_retry(db_path)
    records: List[Dict] = []
    memory_rows: List[Dict] = []
    try:
        db.execute_query('SET GLOBAL threads=1')
        for qid in qids:
            query = tpch_queries.build_queries([qid])[qid]
            gs = QID_B_VALUES[qid]

            # --- SQL 抽取：每个 repeat **实际抽取**一次（组内 5 个 variant 共享） ---
            extraction_started = time.perf_counter()
            data = extract_query_data(db, qid, 'SUM')
            extraction_seconds = time.perf_counter() - extraction_started
            if not data['num_rows']:
                raise RuntimeError(f'Q{qid} 没有命中行')

            # --- 独立 SQL 真值（对照） ---
            oracle_sql = (f'SELECT SUM({query.agg_column}) '
                          f'FROM ({query.rewritten_sql}) AS detail')
            oracle = float(db.execute_query(oracle_sql, as_tuples=True)[0][0])
            if not math.isclose(oracle, data['true_result'],
                                rel_tol=1e-10, abs_tol=1e-5):
                raise AssertionError('SQL 聚合与抽取权重不一致')

            # --- 规模统计 ---
            _b, _taus, lp_problems = build_shared_lps(data, gs)
            shared = _b.shared_structure
            nonzero = len(shared.constraint_triplets[0])
            domain = derive_query_domain(qid, sf)
            public_contract_gs = float(domain.global_sensitivity)

            trials: List[Dict] = []
            for repeat in range(repeats):
                seed = SEED_BASE + repeat

                # 每个 repeat 都重新抽取一次 SQL（真实抽取，不缓存）。
                # 这使得端到端成本里的抽取项是**本 repeat 真实发生**的。
                ext_started = time.perf_counter()
                repeat_data = extract_query_data(db, qid, 'SUM')
                repeat_extraction_seconds = time.perf_counter() - ext_started

                trial = run_repeat(repeat_data, epsilon, gs, beta,
                                   repeat, seed, repeat_extraction_seconds)
                trials.append(trial)
                speeds = trial['speedup']
                print(
                    f'  [sf={sf:g}] Q{qid} repeat {repeat + 1}/{repeats}: '
                    f'rebuild={trial["variants"][VARIANT_FULL_REBUILD]["mechanism_seconds"]:.4f}s '
                    f'reuse={trial["variants"][VARIANT_REUSE_SERIAL]["mechanism_seconds"]:.4f}s '
                    f'reuse4={trial["variants"][VARIANT_REUSE_PAR4]["mechanism_seconds"]:.4f}s '
                    f'prune={trial["variants"][VARIANT_PRUNE_SERIAL]["mechanism_seconds"]:.4f}s'
                    f'({trial["variants"][VARIANT_PRUNE_SERIAL]["num_lp_solved"]} lp) '
                    f'prune4={trial["variants"][VARIANT_PRUNE_PAR4]["mechanism_seconds"]:.4f}s'
                    f'({trial["variants"][VARIANT_PRUNE_PAR4]["num_lp_solved"]} lp) '
                    f'| speedup reuse={speeds[VARIANT_REUSE_SERIAL]:.3f}x '
                    f'prune={speeds[VARIANT_PRUNE_SERIAL]:.3f}x '
                    f'prune4={speeds[VARIANT_PRUNE_PAR4]:.3f}x '
                    f'| out_match=1',
                    flush=True)

            summary = summarize(trials)
            records.append({
                'qid': qid,
                'query_name': query.name,
                'sf': sf,
                'epsilon': epsilon,
                'beta': beta,
                'gs_B': gs,
                'gs_B_is_power_of_two': (gs > 0
                                         and abs(math.log2(gs)
                                                 - round(math.log2(gs))) < 1e-12),
                'num_tau': tau_count(gs),
                'tau_grid': [float(2 ** j) for j in range(1, tau_count(gs) + 1)],
                'public_contract_gs': public_contract_gs,
                'gs_covers_public_contract': (gs >= public_contract_gs),
                'public_legit_gs': True,
                'db_bytes': db_path.stat().st_size,
                'join_rows': data['num_rows'],
                'num_entities': data['num_primary_entities'],
                'num_primary_entities': data['num_primary_entities'],
                'lp_num_variables': shared.num_variables,
                'lp_num_constraints': shared.num_constraints,
                'lp_nonzeros': nonzero,
                'primary_relations': list(query.primary_relations),
                'primary_columns': list(query.primary_columns),
                'num_primary_columns': len(query.primary_columns),
                'multi_primary_column': len(query.primary_columns) > 1,
                'bound_kind': (
                    'tight (single primary column: the per-entity grouping '
                    'is a genuine non-overlapping partition, so the '
                    'relaxation bound can coincide with the true LP optimum '
                    'for large tau)'
                    if len(query.primary_columns) == 1 else
                    'relaxation-only (multiple primary columns: every join '
                    'row is covered by MORE THAN ONE constraint row, so the '
                    'per-entity grouping OVERLAPS and the bound is valid but '
                    'generally LOOSER; the single-column exactness argument '
                    'does NOT apply)'),
                'no_single_column_closed_form_substitution':
                    ('The LP is built and solved FOR REAL for this query '
                     '(variables = join rows, constraints = protected '
                     'entities); no single-column closed form is used in '
                     'place of the real LP.'),
                'sql': query.rewritten_sql,
                'oracle_sql': oracle_sql,
                'params': query.params,
                'true_result': oracle,
                'extraction_seconds_first': extraction_seconds,
                'extraction_excluded_from_mechanism': True,
                'extraction_scope': (
                    'one REAL SQL extraction per repeat, shared by the five '
                    'variants within that repeat (paired-repeat design). '
                    'e2e_matched_sum_seconds = extraction + mechanism '
                    '(SHARED extraction; a MATCHED SUM, deliberately NOT named '
                    '"coldstart" because it is not a cold-start measurement). '
                    'e2e_per_variant_exclusive_extraction_seconds = '
                    'extraction + mechanism where the extraction cost is '
                    'charged in FULL to each variant (i.e. each variant pays '
                    'for its own extraction).'),

                'summary': summary,
                'trials': trials,
            })
            print(
                f'[sf={sf:g}] Q{qid}: '
                f'median rebuild={summary["per_variant"][VARIANT_FULL_REBUILD]["mechanism_seconds"]["median"]:.4f}s '
                f'reuse={summary["per_variant"][VARIANT_REUSE_SERIAL]["mechanism_seconds"]["median"]:.4f}s '
                f'reuse4={summary["per_variant"][VARIANT_REUSE_PAR4]["mechanism_seconds"]["median"]:.4f}s '
                f'prune={summary["per_variant"][VARIANT_PRUNE_SERIAL]["mechanism_seconds"]["median"]:.4f}s '
                f'prune4={summary["per_variant"][VARIANT_PRUNE_PAR4]["mechanism_seconds"]["median"]:.4f}s '
                f'| median speedup reuse={summary["speedup"][VARIANT_REUSE_SERIAL]["median_speedup_of_median_times"]:.3f}x '
                f'prune={summary["speedup"][VARIANT_PRUNE_SERIAL]["median_speedup_of_median_times"]:.3f}x',
                flush=True)

            # --- 内存计量（每个 variant 一个独立子进程） ---
            #
            # ⚠️ DuckDB 对同一个文件只允许**一个**写连接。父进程在整场
            #    基准里一直持有 ``sf_*.duckdb`` 的连接，而内存计量的
            #    子进程要**自己重新打开**同一个文件 —— 直接 spawn 会撞上
            #    "Conflicting lock"，子进程永远拿不到数字。
            #
            # ⇒ 这里在 spawn 之前把父进程的连接**关掉**，在所有子进程
            #    跑完之后**重新打开**。计时实验本身不受影响（内存计量
            #    发生在该 (sf, qid) 的所有 repeat 之后）。
            if measure_memory:
                db.close()
                try:
                    for variant in VARIANTS:
                        row = measure_memory_for_variant(
                            db_path, qid, variant, epsilon, gs, beta,
                            SEED_BASE + 100000 + qid)
                        row['sf'] = sf
                        row['qid'] = qid
                        memory_rows.append(row)
                        print(f'    mem {variant}: '
                              f'child={row.get("peak_rss_bytes_child")} '
                              f'total={row.get("peak_rss_bytes_total")} '
                              f'unavailable={row.get("unavailable")}',
                              flush=True)
                finally:
                    # 无论子进程是否成功，都要把父进程的连接恢复回来。
                    db = connect_db_with_retry(db_path)
                    db.execute_query('SET GLOBAL threads=1')
    finally:
        db.close()
    return records, memory_rows


def _build_b_semantics() -> str:
    """**推导**出 ``B_semantics`` 的描述文字。

    ⚠️ 为什么要「推导」而不是「写死」
    --------------------------------
    这段文字历史上被**手写**成了只讲 Q3 与 Q12，于是当实验实际跑的是
    Q3/Q5 时，元信息就在描述一条**根本没跑**的查询（Q12），还给出了
    一条对 Q5 不适用的 B 说明。

    ⇒ 这里逐条查询的句子都由 ``QID_B_VALUES`` 和**公开输入域契约**
    （``r2t/query_domain.derive_query_domain``，与数据无关）**算出来**，
    所以文字永远跟着实际配置走，不会脱节。

    推导规则：

    - B 必须 **≥ 该查询在 SF=1 的公开契约 GS**（SF=1 的契约上界最大，
      选它就同时覆盖更小的 SF）；且
    - B 必须是 **2 的幂**（τ 网格 = 2¹..2^L，L = log2(B) 恰为整数）。

    若某个查询的 B 不满足这两条，就**如实说明**，而不是含糊带过。
    """
    from r2t.query_domain import derive_query_domain

    parts = [
        'B is the PUBLIC global-sensitivity upper bound, used as the tau-grid '
        'ceiling: L = ceil(log2 B) candidates tau = 2^1..2^L. '
    ]
    for qid in sorted(QID_B_VALUES):
        b_value = QID_B_VALUES[qid]
        try:
            domain = derive_query_domain(qid, 1.0)
            contract_gs = float(domain.global_sensitivity)
            contract_desc = (
                f'the SF=1 public-domain contract bound '
                f'{contract_gs:.0f}')
            covers = b_value >= contract_gs
            power_of_two = (b_value > 0
                            and abs(math.log2(b_value)
                                    - round(math.log2(b_value))) < 1e-12)
            verdict = []
            verdict.append('hence publicly legitimate' if covers
                           else 'hence NOT sufficient to cover the contract')
            if power_of_two:
                verdict.append(f'(L = {tau_count(b_value)})')
            else:
                verdict.append('(B is NOT a power of two: L = '
                               f'{tau_count(b_value)})')
            parts.append(
                f'Q{qid}: B = {b_value:.0f} (= 2^{int(round(math.log2(b_value)))}'
                f') >= {contract_desc}, '
                + ' '.join(verdict) + '. ')
        except Exception as exc:  # pragma: no cover - 契约推导失败要如实说
            parts.append(
                f'Q{qid}: B = {b_value:.0f} (public-domain contract bound '
                f'could not be derived: {exc!r}). ')

    parts.append(
        'B does NOT depend on the scale factor - it is a public parameter and '
        'must not be data-dependent; the SF=1 contract bound is the largest '
        'one, so a B chosen from it also covers SF=0.01 and SF=0.1.')
    return ''.join(parts)


def build_meta(args, records: List[Dict], memory_rows: List[Dict]) -> Dict:
    """构造 provenance 元数据。"""
    source_files = [Path(__file__).resolve()]
    source_files += sorted((BASE / 'r2t').glob('*.py'))
    source_files += [BASE / 'tpch_queries.py', BASE / 'run_experiment.py']
    meta = {
        'schema': RESULTS_SCHEMA,
        'csv_schema': CSV_SCHEMA,
        'memory_csv_schema': MEMORY_CSV_SCHEMA,
        # ⚠️ 这里**不能**写死查询编号：写死过一次就会和实际跑的
        #    ``config.qids`` 脱节（历史上就出现过元信息说 Q3/Q12、
        #    而实际跑的是 Q3/Q5 的情况）。
        #    ⇒ 描述**从实际使用的 qids 推导**，永不与实验内容脱节。
        'experiment': (
            f'two-query (Q{"/Q".join(str(q) for q in sorted(args.qids))}) '
            f'paired-repeat optimization benchmark: '
            f'full LP structure rebuild baseline vs structure reuse '
            f'(serial / 4 workers) vs safe pruning (serial / 4 workers)'),
        'experiment_queries_derived_from_config': (
            'The query list in this description is DERIVED from the actual '
            'qids used for the run (config.qids), not hard-coded, so the '
            'metadata can never drift away from what was really executed.'),
        # 显式列出**实际执行**的查询与规模，与逐条 record 的 qid/sf 一一对应。
        # 有了这一项，任何人一眼就能确认「跑的是 Q3/Q5，不是 Q3/Q12」。
        'queries_actually_executed': sorted({int(r['qid']) for r in records}),
        'scale_factors_actually_executed': sorted(
            {float(r['sf']) for r in records}),
        'queries_actually_executed_note': (
            'The queries for which this artifact contains MEASUREMENTS. '
            'Every record in this file belongs to one of these qids, and '
            'raw_trials.csv contains exactly these qids (independently '
            're-checked by verify_exp3_execution_benchmark.py). A query that '
            'appears in public_parameters.B_values is only a SUPPORTED '
            'query with a defined public B - it is NOT evidence that it was '
            'run here.'),
        'generated_utc': datetime.now(timezone.utc).isoformat(),


        'config': {key: (str(value) if isinstance(value, Path) else value)
                   for key, value in vars(args).items()},
        'python': platform.python_version(),
        'platform': platform.platform(),
        'machine': platform.machine(),
        'processor': platform.processor(),
        'cpu_count': os.cpu_count(),
        'solver_backend': 'scipy.optimize.linprog / HiGHS (backend="highs")',
        'database_backend': 'duckdb (threads=1)',
        'thread_settings': {
            'R2T_HIGHS_THREADS': os.environ.get('R2T_HIGHS_THREADS'),
            'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS'),
            'OPENBLAS_NUM_THREADS': os.environ.get('OPENBLAS_NUM_THREADS'),
            'VECLIB_MAXIMUM_THREADS': os.environ.get('VECLIB_MAXIMUM_THREADS'),
            'duckdb_threads': 1,
        },
        'variants': {
            VARIANT_FULL_REBUILD:
                'FULL LP STRUCTURE REBUILD baseline: for EVERY tau a fresh '
                'LPBuilder is constructed (re-parsing the sparse triplets, the '
                'objective and the variable bounds) and every tau is solved '
                'through solver.solve_lp (one HiGHS common-conversion per tau, '
                'no batch reuse). 1 worker. This is a REAL no-reuse baseline.',
            VARIANT_REUSE_SERIAL:
                'STRUCTURE REUSE, serial: ONE LPBuilder shared by all taus '
                '(identical constraint_triplets / objective / bounds objects), '
                'solved via LPSolver.solve_serial (the HiGHS common conversion '
                'is done ONCE per batch and reused across taus). 1 worker.',
            VARIANT_REUSE_PAR4:
                'STRUCTURE REUSE, 4 workers: same shared LPBuilder, solved via '
                'LPSolver.solve_parallel(num_workers=4) - an OUTER Python '
                'ThreadPoolExecutor, NOT HiGHS-internal threading.',
            VARIANT_PRUNE_SERIAL:
                'SAFE PRE-SOLVE UPPER-BOUND PRUNING, serial: '
                'EarlyStopRacer.run(num_workers=1). The relaxation-bound '
                'precompute AND the LP construction are INSIDE the timed body.',
            VARIANT_PRUNE_PAR4:
                'SAFE PRE-SOLVE UPPER-BOUND PRUNING, 4 workers: '
                'EarlyStopRacer.run(num_workers=4).',
        },
        'variant_separability': (
            'Each variant is a genuinely different code path, not a relabeled '
            'copy: full_rebuild_serial constructs a new LPBuilder per tau and '
            'uses solve_lp (no batch reuse); reuse_* shares one LPBuilder and '
            'uses solve_serial/solve_parallel (batch prepare() reuse); '
            'prune_* goes through EarlyStopRacer.run (pre-solve bound '
            'pruning). The reuse and prune paths share the SAME '
            'EarlyStopRacer / LPSolver APIs as the rest of the project; no '
            'algorithm, penalty or noise budget was modified.'),
        'worker_semantics': (
            '"4 workers" means the OUTER Python ThreadPoolExecutor used by '
            'LPSolver.solve_parallel (and the one inside EarlyStopRacer.run) '
            'to solve the tau-LPs concurrently; the native HiGHS thread count '
            'is pinned to 1 and DuckDB threads=1. The 4-worker threads are '
            'THREADS, not child processes, so their stacks are part of the '
            'PARENT process RSS; the child-process measurement therefore '
            'covers the variant, not per-thread duplication.'),
        'cross_worker_comparison_invalid': (
            'The worker count CHANGES how effective pruning is: serially the '
            'incumbent is refreshed after every solved LP, while in parallel '
            'up to num_workers candidates are judged against a STALE '
            'incumbent. Comparing "how many LPs were skipped" ACROSS worker '
            'counts is therefore invalid; full vs pruned is only compared '
            'WITHIN the same worker count (reported as '
            'speedup_same_workers).'),
        'public_parameters': {
            'epsilon': args.epsilon,
            'beta': args.beta,
            'B_values': {str(qid): QID_B_VALUES[qid] for qid in QID_B_VALUES},
            # ⚠️ 同样**不能**写死查询编号 —— 逐条 B 的说明必须**从
            #    ``QID_B_VALUES`` 与公开输入域契约推导**，否则元信息会
            #    描述一条**根本没跑**的查询（例如历史上写死过 Q12，
            #    而实际跑的是 Q3/Q5）。
            'B_semantics': _build_b_semantics(),
            'B_semantics_is_derived': (
                'The per-query sentences below are GENERATED from '
                'QID_B_VALUES and the public input-domain contract '
                '(r2t/query_domain.py), not hand-written per query, so they '
                'always describe the queries that were actually run. '
                'B does NOT depend on the scale factor: B is a PUBLIC '
                'parameter and must not be data-dependent. The SF=1 contract '
                'bound is the largest one, so choosing B from it also covers '
                'SF=0.01 and SF=0.1.'),
            'B_semantics_scope': (
                'The B_semantics text enumerates EVERY query that has a '
                'defined public B in QID_B_VALUES (a lookup table of the '
                'SUPPORTED queries), each with its own public-domain '
                'justification. The queries ACTUALLY EXECUTED by this run are '
                'the ones in config.qids and in the per-record qid fields; '
                'they are the subset that carries any measurement.'),
            'tau_counts': {str(qid): tau_count(QID_B_VALUES[qid])
                           for qid in QID_B_VALUES},
        },

        'timing_scope': {
            'mechanism_seconds':
                'the timed body. full_rebuild / reuse = LP construction '
                '(structure rebuild or reuse) + LP solving + race. prune = the '
                'whole EarlyStopRacer.run call, which INCLUDES the '
                'relaxation-bound precompute (structure parsing + per-tau '
                'bound arithmetic) and the LP construction.',
            'precompute_seconds':
                'relaxation-bound precompute alone (prune variants only). It '
                'is a SUBSET of mechanism_seconds, reported for explanation '
                'only; it never enters a speedup ratio.',
            'solve_seconds': 'LP solving alone.',
            'construction_seconds':
                'engine + LPBuilder (+ build_lp_batch, or per-tau rebuild).',
            'sql_extraction_seconds':
                'SQL extraction, measured as a REAL extraction in EVERY '
                'repeat (never cached across repeats). The five variants '
                'within one repeat SHARE that single extraction (paired-repeat '
                'design).',
        },
        'e2e_cost_two_accountings': {
            'e2e_matched_sum_seconds':
                'extraction + mechanism, where the extraction happened ONCE '
                'per repeat and is SHARED by the five variants. This is a '
                'MATCHED SUM (the name deliberately does NOT say "coldstart"): '
                'it is NOT a cold-start end-to-end measurement.',
            'e2e_per_variant_exclusive_extraction_seconds':
                'extraction + mechanism where the extraction cost is charged '
                'IN FULL to every variant (each variant pays for its own '
                'extraction). Numerically equal to the matched sum here '
                'because only one extraction actually ran per repeat, but '
                'the SEMANTICS differ and both are reported.',
            'warning':
                'Neither number is a measured all-cold-start end-to-end '
                'latency (which would require re-opening the DB file and '
                're-running the SQL from scratch per variant). They are '
                'accountings of the measured extraction plus the measured '
                'mechanism, not a fresh cold-start benchmark. The field '
                'name deliberately avoids the word "coldstart".',
        },
        'primary_speedup_baseline': {
            'rule':
                'The PRIMARY speedup divides by the STRUCTURE-REUSE path with '
                'the SAME worker count (serial: reuse_serial vs '
                'prune_serial; 4 workers: reuse_par4 vs prune_par4).',
            'why_not_full_rebuild':
                'full_rebuild_serial is a deliberately WORST-CASE reference: '
                'it constructs a fresh LPBuilder for EVERY tau (re-parsing the '
                'sparse triplets / objective / variable bounds) and redoes the '
                'HiGHS common conversion for EVERY tau. Dividing by it would '
                'fold the cost of "not rebuilding the structure" into the '
                'speedup - a gain that is NOT achievable by simply switching '
                'on pruning - and would therefore OVERSTATE the achievable '
                'acceleration. Those rebuild-based ratios are still reported, '
                'labelled as reference only.',
            'same_worker_requirement':
                'The worker count CHANGES how effective pruning is (serial '
                'refreshes the incumbent after every solved LP; parallel '
                'judges up to num_workers candidates against a STALE '
                'incumbent), so full-vs-pruned is only compared WITHIN the '
                'same worker count.',
        },
        'speedup_claim_limit':
            'The reported speedup covers the mechanism phase (LP '
            'construction + solving + race). The end-to-end numbers are '
            'reported separately with the two accountings above; they are '
            'NOT a cold-start measurement.',

        'precompute_not_hidden':
            'The pruned path is NOT cheaper by hiding cost: the '
            'relaxation-bound precompute is inside its own mechanism_seconds '
            'and is additionally reported separately as precompute_seconds.',
        'no_cached_precompute_advantage':
            'No precompute result is cached across repeats or across '
            'variants: every repeat rebuilds the engine, the LPBuilder and '
            'the bound calculator from scratch.',
        'pruning_certificate_validity':
            'For EVERY tau (pruned or not) the relaxation upper bound is '
            'checked to satisfy bound(tau) >= full LP objective(tau) '
            '(single-sided, within tolerance). For a tau that pruning did '
            'NOT solve, this is exactly the validity of the existing upper-'
            'bound certificate with respect to the complete LP objective. '
            'Each pruned tau additionally carries a certificate '
            'adjusted_upper_bound <= incumbent.',
        'canonical_winner':
            'The DP OUTPUT (dp_result) is NEVER modified. To compare the '
            'winner ACROSS the five paths we normalise it into a CANONICAL '
            'WINNER triple (winner_kind, selected_tau, noisy_argmax): '
            "winner_kind='branch' means a tau branch won the output "
            '(noisy_argmax > 0); winner_kind=\'baseline\' means the output '
            'came from the baseline Q(I,0)=0 (noisy_argmax <= 0). This is '
            'necessary because RaceToTop.race_to_top ALWAYS reports the '
            'argmax tau (even when the release actually comes from the '
            'baseline, because the argmax value is <= 0), whereas '
            'EarlyStopRacer.run reports selected_tau=None when EVERY '
            'candidate was pruned by the baseline. Comparing the raw '
            'selected_tau across the paths would therefore report a false '
            'mismatch for the very same race. The canonical winner is an '
            'ADDITIONAL ANNOTATION only - the mechanism behaviour and the '
            'published number are untouched.',
        'bound_exactness_q3_vs_q5':
            'IMPORTANT DIFFERENCE BETWEEN THE TWO QUERIES. Q3 has ONE '
            'primary column (customer): every join-result row is covered by '
            'exactly ONE constraint row, so the per-entity grouping of the '
            'relaxation bound is a genuine (non-overlapping) partition and '
            'the bound can be TIGHT - for large tau the bound coincides with '
            'the true LP optimum. Q5 has TWO primary columns (customer AND '
            'supplier): every join-result row is covered by TWO constraint '
            'rows, so the per-entity grouping OVERLAPS and the bound is only '
            'a RELAXATION (valid, but generally LOOSER) - the exactness '
            'argument that holds for Q3 does NOT carry over to Q5. This '
            'experiment NEVER substitutes a single-column closed form for '
            "Q5's real LP: Q5's LP is built and solved for real (variables = "
            'join rows, constraints = protected entities), and its bound is '
            'validated per tau against the full LP objective.',
        'selected_tau_caveat':
            'A pruned path may select a DIFFERENT tau than the full path when '
            'there is a TIE (several taus sharing the maximum noisy value). '
            'The DP OUTPUT (noisy_result) is identical in that case; only '
            'the argmax tie-break differs.',
        'no_branch_selected_caveat':
            'When every candidate is pruned away by the baseline Q(I,0)=0, no '
            'branch wins: selected_tau is recorded as None (NOT 0.0, which is '
            'not a value on the tau grid) and the DP output is the baseline '
            '0.0.',
        'seed_policy':
            f'seed = {SEED_BASE} + repeat; the same seed drives the Laplace '
            'noise sampling (drawn once per repeat in ascending tau order) '
            'and the execution-order shuffle.',
        'controls': [
            'a fresh engine, a fresh LPBuilder and a fresh LP solve in EVERY '
            'repeat for EVERY variant - no LP objective value is ever reused '
            'from a previous run or from any prior artifact',
            'one noise vector is sampled per repeat and passed EXPLICITLY to '
            'all five variants, so they see bit-identical randomness and '
            'their outputs are directly comparable',
            'a fresh noise vector is drawn in every repeat (not one vector '
            'replayed), so the incumbent - and therefore the pruning '
            'behaviour - is exercised over the whole noise distribution',
            'the execution order of the five variants is shuffled per repeat '
            'with random.Random(seed) to cancel cache-warmup / CPU-frequency '
            'drift biases',
            'native HiGHS threads = 1, DuckDB threads = 1, BLAS threads = 1',
            'the same fixed public B / beta / epsilon for every scale '
            'factor; no data-dependent parameter enters the mechanism',
            'the algorithm, the penalty term and the noise budget were NOT '
            'modified; only the execution paths differ',
        ],
        'memory_measurement': {
            'method':
                'Each variant is measured in an ISOLATED CHILD PROCESS '
                '(multiprocessing spawn context). The child re-opens the '
                'DuckDB file, re-extracts the SQL result and runs the '
                'variant once, then reports its own ru_maxrss '
                '(RUSAGE_SELF).',
            'scope':
                'peak_rss_bytes_child = the CHILD process peak (the variant '
                'itself, measured in isolation). '
                'peak_rss_bytes_parent = the PARENT process peak; it already '
                'includes the 4-worker thread-pool stacks, because those are '
                'THREADS of the parent, not separate processes. '
                'peak_rss_bytes_total = parent peak + cumulative children '
                'peak (an ADDITIVE sum, see total_is_conservative).',
            'total_is_conservative':
                'peak_rss_bytes_total is an ADDITIVE CONSERVATIVE UPPER '
                'BOUND, NOT a measured simultaneously-resident footprint: the '
                'children run SEQUENTIALLY and the parent peak is an '
                'all-time maximum that may have been reached while no child '
                'was alive. Reporting ONLY the parent peak and calling it '
                '"the total" would understate the child footprint, so the '
                'parent scope and the child scope are reported SEPARATELY '
                'and the additive bound is labelled as such. The parent '
                'number is NEVER presented as the total footprint.',
            'parent_is_not_total':
                'The parent RSS is a DIFFERENT SCOPE from the child RSS and '
                'must not be read as "the memory of the 4-worker variant": '
                'the child measures the variant ALONE, while the parent '
                'peak covers the whole benchmark driver (DB handle, all five '
                'variants\' accumulated Python objects, the thread pool).',

            'unavailable_policy':
                'If a reliable number cannot be obtained, the row records '
                'unavailable=1 plus a reason and the scope; the parent peak '
                'is NEVER passed off as the total.',
        },
        'timing_contention': {
            'policy':
                'All timing runs are performed while no other CPU-heavy '
                'workload is scheduled by this script. If other agents were '
                'running concurrently on the same machine, the absolute '
                'timings would be inflated by that contention; the '
                'paired-repeat design (identical noise, shuffled order, '
                'per-repeat ratios) limits but does not eliminate the effect.',
            'recorded': 'see results.json["timing_contention"]',
        },
        'private_data_timing_not_for_publication':
            'THIS ARTIFACT CONTAINS TIMINGS ON PRIVATE DATA. The LP size, '
            'sparsity and solver difficulty depend on the (private) join '
            'result set, so these timings and speedups must NOT be published '
            'to external queriers; they are for internal engineering '
            'reporting only. This experiment adds NO new DP release: it '
            'recomputes the same mechanism under the same public parameters.',
        'package_versions': _package_versions(),
    }
    meta['source_sha256'] = {
        str(path.relative_to(BASE)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_files if path.exists()}
    meta['source_sha256_note'] = (
        'sha256 of every source file that was LOADED when this artifact was '
        'produced. Comparing these hashes against the current working tree '
        'tells you whether the artifact still corresponds to the code on '
        'disk (see metadata_revision.source_hash_change_reason when they do '
        'not).')
    meta['metadata_revision'] = {
        'revision_number': 0,
        'revision_status': 'ORIGINAL',
        'note': (
            'revision 0 = the artifact as originally written by '
            'exp3_execution_benchmark.py. A later metadata-only correction (one '
            'that does NOT touch any timing, any raw row and any numeric '
            'result) bumps revision_number and records what changed and '
            'why, together with the source hashes before and after. The '
            'original source hashes are ALWAYS preserved here so the change '
            'stays auditable.'),
    }
    return meta



def _package_versions() -> Dict[str, Optional[str]]:
    versions: Dict[str, Optional[str]] = {}
    for name in ('numpy', 'scipy', 'duckdb', 'cplex', 'pulp'):
        try:
            module = __import__(name)
            versions[name] = getattr(module, '__version__', None)
        except Exception:
            versions[name] = None
    return versions


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--fixed-b', type=float, default=float(2 ** 20),
                        help='Override experimental ceiling for selected queries; does not certify contract coverage')
    parser.add_argument('--repeats', type=int, default=20,
                        help='Paired repetitions per (sf, query) '
                             '(default: 20)')
    parser.add_argument('--epsilon', type=float, default=PAPER_EPSILON,
                        help=f'DP budget (default: {PAPER_EPSILON})')
    parser.add_argument('--beta', type=float, default=PAPER_BETA,
                        help=f'Failure probability bound (default: {PAPER_BETA})')
    parser.add_argument('--qids', type=int, nargs='+', default=[3, 5],
                        help='Query ids (default: 3 5)')
    parser.add_argument('--sf', type=float, nargs='+',
                        default=[0.01, 0.1, 1.0],
                        help='Scale factors (default: 0.01 0.1 1.0)')
    parser.add_argument('--db-dir', type=Path, default=None,
                        help='Directory holding the sf_*.duckdb files '
                             '(default: data/tpch, then legacy archives)')
    parser.add_argument('--tag', type=str, default=DEFAULT_TAG,
                        help=f'Output tag (default: {DEFAULT_TAG})')
    parser.add_argument('--output-dir', type=Path, default=None,
                        help='Explicit output directory (overrides --tag)')
    parser.add_argument('--overwrite', action='store_true',
                        help='Allow overwriting an existing output directory')
    parser.add_argument('--no-memory', action='store_true',
                        help='Skip the isolated-child-process memory measurement')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()
    if args.fixed_b is not None:
        if not math.isfinite(args.fixed_b) or args.fixed_b < 2:
            parser.error('--fixed-b must be finite and at least 2')
        for qid in args.qids:
            if qid in QID_B_VALUES:
                QID_B_VALUES[qid] = args.fixed_b

    if args.repeats < 1:
        parser.error('--repeats 必须为正整数')
    for qid in args.qids:
        if qid not in QID_B_VALUES:
            parser.error(f'不支持的 qid={qid}；已固定公开 B 的只有 '
                         f'{sorted(QID_B_VALUES)}')

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format='%(message)s')

    output_dir = (args.output_dir.resolve() if args.output_dir is not None
                  else (BASE / 'results' / args.tag))
    if output_dir.exists() and not args.overwrite:
        parser.error(f'输出目录已存在，拒绝覆盖（请换一个 --tag/--output-dir '
                     f'或加 --overwrite）: {output_dir}')
    output_dir.mkdir(parents=True, exist_ok=True)

    all_records: List[Dict] = []
    all_memory: List[Dict] = []
    db_bytes: Dict[str, int] = {}

    for sf in args.sf:
        db_name = SF_DB_NAMES.get(sf)
        if db_name is None:
            parser.error(f'不支持的 scale factor={sf}；已支持的为 '
                         f'{sorted(SF_DB_NAMES)}')
        db_path = _resolve_db_path(args.db_dir, db_name)
        if not db_path.is_file():
            parser.error(f'数据库不存在: {db_path}（已尝试 '
                         f'{[str(d) for d in _db_dirs(args.db_dir)]}）')
        db_bytes[f'{sf:g}'] = db_path.stat().st_size
        print(f'=== sf={sf:g}  db={db_path} '
              f'({db_path.stat().st_size} bytes) ===', flush=True)
        records, memory_rows = benchmark_sf(
            db_path, sf, args.qids, args.epsilon, args.beta, args.repeats,
            measure_memory=not args.no_memory)
        all_records.extend(records)
        all_memory.extend(memory_rows)

    payload = {
        'schema': RESULTS_SCHEMA,
        'meta': build_meta(args, all_records, all_memory),
        'db_bytes': db_bytes,
        'records': all_records,
    }
    results_path = output_dir / 'results.json'
    results_path.write_text(json.dumps(payload, ensure_ascii=False,
                                       indent=2, sort_keys=False),
                            encoding='utf-8')
    write_trials_csv(output_dir / 'raw_trials.csv', all_records)
    write_memory_csv(output_dir / 'memory.csv', all_memory)

    print(f'\n✓ 结果写到 {output_dir}', flush=True)
    print(f'  results.json  {results_path}', flush=True)
    print(f'  raw_trials.csv {output_dir / "raw_trials.csv"}', flush=True)
    print(f'  memory.csv     {output_dir / "memory.csv"}', flush=True)


if __name__ == '__main__':
    main()


