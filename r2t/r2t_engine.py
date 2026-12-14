"""
R2T 完整引擎 (R2T Engine)

对应论文 R2T (SIGMOD'22) Section 5 与 Section 9。

流程
----
1. 确定公开参数 GS（全局敏感度上界，**不能由数据算出**）
2. 生成 τ 序列 τ(j) = 2^j, j = 1..log2(GS)
3. 对每个 τ 构造并求解截断 LP（Section 6）
4. 对每个 τ 的 LP 结果加噪并减去偏移（式 (7)）
5. 取最大值输出（式 (8)）

效率
----
- `num_workers > 1` 时并行求解这 log2(GS) 个互相独立的 LP。
- Section 9 的 early-stop（对偶 LP + 迭代上界剪枝）见 `early_stop.py`。

关于 GS
-------
论文中 GS 是**事先给定的公开参数**（论文实验取 10^6），
它决定 τ 序列的长度与噪声尺度。不能用 DS（数据相关）推导 GS，
否则 τ 的取值会泄露数据，破坏 DP 保证。

本实现提供三种来源，优先级从高到低：

1. **显式传入** `global_sensitivity`：调用方自己保证的公开上界。
2. **公开输入域契约** `contribution_bounds`：`PublicContributionBounds`
   用公开假设（每行权重上界 × 每个受保护实体关联行数上界）推出 GS。
   未显式给 GS 时采用契约推出的 GS；显式给 GS 时不得低于契约 GS。
3. **未给契约**：退回**本项目固定公开参数** `paper_settings.DEFAULT_GS`
   （2^20），与旧实验保持兼容。

⚠️ `paper_settings.PAPER_GS`（论文的 10^6）是**论文事实**，
   仅用于复现/对照论文；复现时请显式传 `global_sensitivity=PAPER_GS`。

⚠️ 契约推出的 GS 仍然是**调用方的假设**：本引擎只做形状与取值校验，
   并不验证该假设在业务上是否真的成立。
"""

import time
import math
import random
import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

try:
    from .lp_builder import LPBuilder, LPProblem
    from .cplex_solver import LPSolver, CPLEXSolver, LPSolutionResult
    from .race_to_top import RaceToTop, RaceResult, RaceToTopAnalytics
    from .paper_settings import DEFAULT_GS, PAPER_GS, tau_count
    from .privacy import PublicContributionBounds
except ImportError:
    # Fallback for direct module loading
    import importlib.util
    import sys
    from pathlib import Path

    spec = importlib.util.spec_from_file_location('lp_builder', Path(__file__).parent / 'lp_builder.py')
    lp_builder_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lp_builder_module)
    LPBuilder = lp_builder_module.LPBuilder
    LPProblem = lp_builder_module.LPProblem

    spec = importlib.util.spec_from_file_location('cplex_solver', Path(__file__).parent / 'cplex_solver.py')
    cplex_solver_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cplex_solver_module)
    CPLEXSolver = cplex_solver_module.CPLEXSolver
    LPSolver = cplex_solver_module.LPSolver
    LPSolutionResult = cplex_solver_module.LPSolutionResult

    spec = importlib.util.spec_from_file_location('race_to_top', Path(__file__).parent / 'race_to_top.py')
    race_to_top_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(race_to_top_module)
    RaceToTop = race_to_top_module.RaceToTop
    RaceResult = race_to_top_module.RaceResult
    RaceToTopAnalytics = race_to_top_module.RaceToTopAnalytics

    spec = importlib.util.spec_from_file_location('paper_settings', Path(__file__).parent / 'paper_settings.py')
    paper_settings_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paper_settings_module)
    DEFAULT_GS = paper_settings_module.DEFAULT_GS
    PAPER_GS = paper_settings_module.PAPER_GS
    tau_count = paper_settings_module.tau_count

    spec = importlib.util.spec_from_file_location('privacy', Path(__file__).parent / 'privacy.py')
    privacy_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(privacy_module)
    PublicContributionBounds = privacy_module.PublicContributionBounds

logger = logging.getLogger(__name__)


@dataclass
class R2TEngineResult:
    """R2T引擎的完整输出"""
    true_result: float              # 真实查询结果 (Σ aggregation_values)
    dp_result: float                # 差分隐私答案
    downward_sensitivity: float     # DS = D_S_Q(I)（数据相关，仅用于事后分析）
    global_sensitivity: float       # GS（公开参数）
    epsilon: float                  # 隐私预算
    beta: float                     # 失败概率上界
    selected_tau: float             # 竞速选中的τ
    num_lp_solved: int              # 求解的LP数量
    total_execution_time: float     # 总执行时间
    lp_solving_time: float          # LP求解耗时
    noise_added: float              # 添加的Laplace噪声
    penalty_subtracted: float       # 减去的惩罚项
    error: float = 0.0              # |DP - true|
    relative_error: float = 0.0     # |DP - true| / |true|
    all_lp_results: Dict[float, float] = None  # 所有LP的结果 {tau: value}
    all_race_results: Dict[float, float] = None  # 所有τ的竞速结果
    solver: str = ""                # 实际使用的 LP 求解后端
    tau_values: List[float] = None  # 本次使用的 τ 序列
    error_bound: float = 0.0        # Theorem 5.1 的误差上界
    # 论文 Theorem 5.1 的常数是否适用（仅 base = 2 时为 True）。
    # base ≠ 2 时 error_bound 只是一般形式的界，不能当成论文常数解读。
    paper_constant_applies: bool = True


@dataclass
class BoundedTargetResult:
    """**有界目标（bounded target）**机制的输出。

    机制概述
    --------
    对给定的公开阈值 τ，求截断 LP 的最优值 Q(I, τ)（论文 Section 6），
    再对其加 Laplace 噪声（尺度 = τ / ε），即

        dp_result = Q(I, τ) + Lap(τ / ε)

    该机制与论文 Section 5 的竞速机制**不同**，因此：

    - **不加 R2T 偏移惩罚项**（不减去 log(GS)·ln(log(GS)/β)·τ/ε）；
    - **不做 clip / 后处理**（不对结果取 max(·, 0) 或任何截断）；
    - **不消耗 R2T 的隐私预算**：本机制用整条 ε 预算，只跑**一个** τ，
      因此不涉及 GS 的 τ 序列，也不涉及竞速的组合论证。
      `global_sensitivity` 仍然用于公开域校验，但**不决定**本机制的预算。

    噪声说明
    --------
    Laplace 噪声用标准的「随机指数符号」方式采样：

        b = -ln(U),  U ~ Uniform(0, 1)
        noise = ±b · scale,   符号由独立随机位决定

    这是 Laplace(0, scale) 的正确采样方式。

    ⚠️ `RaceToTop.compute_laplace_noise` **不可**直接复用：它的尺度是
       `log2(GS)·τ/ε`（论文式 (7) 的竞速分支），而不是本机制的 `τ/ε`；
       且它绑定了 GS 的竞速语义。此处采用**独立采样**，尺度显式为 `τ/ε`。

    字段
    ----
    - `tau`               : 本次使用的公开阈值 τ
    - `original_result`   : 原始查询真值 Q(I)，未截断
    - `bounded_result`    : 有界目标 Q(I, τ)，截断 LP 最优值
    - `dp_result`         : **唯一对外的 DP 输出** = bounded_result + noise
    - `truncation_bias`   : 截断偏差 = original_result − bounded_result
                            （真实保留截断造成的下偏，不与噪声混淆）
    - `noise_added`       : 实际采样的 Laplace 噪声值
    - `noise_scale`       : 噪声尺度 τ / ε
    - `epsilon`           : 本机制消耗的隐私预算
    - `solve_time`        : LP 求解耗时（秒）
    - `total_execution_time`: 总耗时（秒，含构造 LP 与采样）

    ⚠️ 除 `dp_result` 外的字段都属于**内部诊断信息**，不是 DP 输出：
       它们依赖数据，不具备差分隐私保证，不得发布给查询者。
    """

    tau: float                        # 公开阈值 τ
    original_result: float            # Q(I)：原始查询真值
    bounded_result: float             # 有界目标 Q(I, τ)
    dp_result: float                  # ★ 唯一的 DP 输出
    truncation_bias: float            # 截断偏差 = original_result − bounded_result
    noise_added: float                # 采样的 Laplace 噪声
    noise_scale: float                # 噪声尺度 τ / ε
    epsilon: float                    # 本机制消耗的隐私预算
    solve_time: float                 # LP 求解耗时
    total_execution_time: float       # 总耗时
    # ---- 以下为诊断字段，不属于 DP 输出 ----
    solver: str = ""                  # 实际使用的 LP 求解后端
    true_result: float = 0.0          # 真实（未截断）查询结果，诊断用
    downward_sensitivity: float = 0.0 # 数据相关的 DS，诊断用
    global_sensitivity: float = 0.0   # 公开 GS，诊断用
    num_lp_solved: int = 0            # 求解的 LP 数（本机制恒为 1）

    @property
    def error(self) -> float:
        """|dp_result − true_result|，诊断用。"""
        return abs(self.dp_result - self.true_result)

    @property
    def relative_error(self) -> float:
        """相对误差，诊断用；真实结果为 0 时定义为 0。"""
        if self.true_result == 0:
            return 0.0
        return self.error / abs(self.true_result)


class R2TEngine:
    """R2T算法完整引擎"""

    def __init__(self,
                 connections: List[List[int]],
                 aggregation_values: List[float],
                 epsilon: float = 0.8,
                 beta: float = 0.1,
                 base: float = 2.0,
                 global_sensitivity: Optional[float] = None,
                 primary_column: int = 0,
                 max_psi: Optional[float] = None,
                 primary_columns: Optional[List[int]] = None,
                 contribution_bounds: Optional['PublicContributionBounds'] = None):
        """
        初始化R2T引擎

        Args:
            connections: JOIN关系 [[e1, e2, ...], ...]
            aggregation_values: 聚合值 [v1, v2, ...]（即 ψ(q_k)）
            epsilon: 差分隐私预算
            beta: 失败概率上界
            base: τ 序列的底数（论文取 2）
            global_sensitivity: **公开参数** GS；默认取**本项目固定公开值**
                `paper_settings.DEFAULT_GS`（2^20）。复现论文请显式传
                `paper_settings.PAPER_GS`（10^6）。
                若给出了 `contribution_bounds`，GS 不得低于契约推出的 GS。
            primary_column: 单列主隐私元组的兼容参数
            primary_columns: 所有主隐私元组的列下标；同一物理元组共用 id，
                不同物理表使用不同 id（优先于 primary_column）
            max_psi: ψ 的**已知上界**（公开信息）。若给出，则逐行校验
                每行权重不超过它，且 GS ≥ max_psi。
            contribution_bounds: 公开输入域契约（`PublicContributionBounds`）。
                用公开假设推出 GS，并在求解前校验数据落在契约声明的域内。
                也接受任何提供 `max_psi` 与 `max_join_rows_per_entity`
                的公开域对象（例如 `r2t.query_domain.QueryDomain`）。
        """
        if len(connections) != len(aggregation_values):
            raise ValueError("connections和aggregation_values长度不匹配")

        self.connections = connections
        self.aggregation_values = aggregation_values
        self.epsilon = epsilon
        self.beta = beta
        self.base = base
        self.primary_column = primary_column
        self.primary_columns = primary_columns
        self.max_psi = max_psi
        # 归一化为 PublicContributionBounds（鸭子类型对象会被转换）
        self.contribution_bounds: Optional[PublicContributionBounds] = None

        # ---- 求解前的输入校验 ------------------------------------------
        # 隐私参数不合法时必须在求解前报错，否则会得到「看似有 DP
        # 保证、实际没有」的答案。
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon 必须为正的有限数")
        if not math.isfinite(beta) or not 0 < beta < 1:
            raise ValueError("beta 必须在 (0, 1) 内")
        if not math.isfinite(base) or base <= 1:
            raise ValueError("base 必须大于 1 的有限数")

        # 真实结果（同时校验每行权重非负且有限）
        self.true_result = self._validated_true_result()

        # ---- GS 的确定 --------------------------------------------------
        # 公开参数。优先级：显式 GS > 公开输入域契约 > 论文固定值。
        contract_gs: Optional[float] = None
        if contribution_bounds is not None:
            # 接受 PublicContributionBounds，或任何提供
            # max_psi / max_join_rows_per_entity 的公开域对象
            # （例如 r2t.query_domain.QueryDomain）。
            self.contribution_bounds = PublicContributionBounds.from_public_domain(
                contribution_bounds)
            contract_gs = self.contribution_bounds.global_sensitivity

        if global_sensitivity is not None:
            if not math.isfinite(global_sensitivity) or global_sensitivity <= 0:
                raise ValueError("global_sensitivity 必须是正的有限数")
            self.global_sensitivity = float(global_sensitivity)
            if contract_gs is not None and self.global_sensitivity < contract_gs:
                raise ValueError(
                    f"显式 GS={self.global_sensitivity} 低于公开输入域契约推出的 "
                    f"GS={contract_gs}；显式 GS 不得低于契约 GS")
        elif contract_gs is not None:
            # 全零权重域的数学 GS=0；机制用公开正上界 1 生成候选。
            self.global_sensitivity = max(1.0, contract_gs)
        else:
            # 未给契约：保持旧实验的公开 GS 兼容（本项目固定公开值 2^20）。
            self.global_sensitivity = float(DEFAULT_GS)

        # ---- 公开域校验（求解前） ---------------------------------------
        self._validate_public_domain()

        self.lp_builder: Optional[LPBuilder] = None
        self.downward_sensitivity: Optional[float] = None

        # 求解器（自动在 CPLEX / HiGHS 之间选择）
        self.lp_solver = LPSolver(verbose=False)
        self.cplex_solver = self.lp_solver  # 向后兼容别名

        # 竞速机制
        self.race_to_top: Optional[RaceToTop] = None

    # ------------------------------------------------------------------
    # 公开输入域校验
    # ------------------------------------------------------------------
    def _effective_primary_columns(self) -> List[int]:
        """实际生效的主隐私列下标（去重且保序）。"""
        columns = (self.primary_columns if self.primary_columns is not None
                   else [self.primary_column])
        return list(dict.fromkeys(columns))

    def _validated_true_result(self) -> float:
        """求和前校验每行权重：必须是有限且非负的实数。"""
        total = 0.0
        for idx, value in enumerate(self.aggregation_values):
            try:
                weight = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"第 {idx} 行的聚合值不是数值: {value!r}")
            if not math.isfinite(weight):
                raise ValueError(f"第 {idx} 行的聚合值必须是有限数: {value!r}")
            if weight < 0:
                raise ValueError(f"第 {idx} 行的聚合值必须非负: {value!r}")
            total += weight
        return total

    def _validate_public_domain(self) -> None:
        """在求解前校验数据落在声明的公开输入域内。

        三项检查：

        1. `max_psi`（若给出）：逐行权重不得超过该公开上界；
        2. `contribution_bounds`（若给出）：逐行权重与每个受保护实体的
           关联明细数（别名重复实体去重后只计一次）都不得超过契约上界；
        3. GS 必须 ≥ 公开的 max_psi（否则噪声尺度不足以覆盖真实贡献）。

        未给公开域契约时，不依据当前 DS 拒绝或调整 GS；
        GS 的全局有效性仍是调用方的公开假设。拒绝信息也不属于 DP 输出。
        """
        primary_columns = self._effective_primary_columns()
        for idx, connection in enumerate(self.connections):
            if any(col >= len(connection) or col < 0 for col in primary_columns):
                raise ValueError(
                    f"第 {idx} 行缺少有效的主隐私列 {primary_columns}")

        # 1) max_psi：公开的每行权重上界
        if self.max_psi is not None:
            if not math.isfinite(self.max_psi) or self.max_psi < 0:
                raise ValueError("max_psi 必须是非负有限数")
            for idx, value in enumerate(self.aggregation_values):
                if float(value) > self.max_psi:
                    raise ValueError(
                        f"第 {idx} 行的权重 {value} 超过公开上界 "
                        f"max_psi={self.max_psi}")

        # 2) 公开输入域契约
        if self.contribution_bounds is not None:
            self.contribution_bounds.validate_dataset(
                self.connections, self.aggregation_values, primary_columns)

        # 3) GS 必须覆盖公开的 max_psi
        effective_max_psi = self.max_psi
        if effective_max_psi is None and self.contribution_bounds is not None:
            effective_max_psi = self.contribution_bounds.max_psi
        if effective_max_psi is not None and self.global_sensitivity < effective_max_psi:
            raise ValueError(
                f"GS={self.global_sensitivity} 小于公开的每行权重上界 "
                f"max_psi={effective_max_psi}；GS 必须覆盖单行贡献")

    def _default_global_sensitivity(self) -> float:
        """
        GS 的**数据相关**兜底估计（**已弃用**，仅供调试与敏感性分析）。

        ⚠️ 这个值是从当前数据算出来的，因此**不能**作为正式实验的 GS：
           τ 序列的长度与噪声尺度会随数据变化，等价于泄露数据。

        正式实验请用以下方式之一取得公开 GS：

        - 本项目固定公开参数 GS = 2^20（`paper_settings.DEFAULT_GS`，本引擎默认）；
        - 论文的固定公开参数 GS = 10^6（`paper_settings.PAPER_GS`，复现论文时用）；
        - 显式传入 `global_sensitivity`（与数据无关的上界）；
        - 传入 `contribution_bounds` 公开输入域契约，由公开假设推出 GS。

        保留此方法仅供调试与「GS 该取多大」的敏感性分析，
        **不参与** `__init__` 的 GS 选取。

        GS 必须满足 GS >= DS（否则 τ 序列达不到 τ*，精度无法保证），
        且 GS 越大噪声越大，所以这里取一个向上取整到 2 的幂的界。
        """
        if not self.aggregation_values:
            return 1.0

        # 单个主表元组的贡献上界 = 引用它的所有 join 结果的 ψ 之和的最大值
        ds = self._compute_primary_contribution_bound()
        gs = max(ds, max(self.aggregation_values))
        return float(2 ** math.ceil(math.log2(max(2.0, gs))))

    def _compute_primary_contribution_bound(self) -> float:
        """主隐私表中单个元组的贡献上界（数据相关，仅作兜底用）"""
        builder = LPBuilder(self.connections, self.aggregation_values,
                            self.global_sensitivity,
                            primary_column=self.primary_column,
                            primary_columns=self.primary_columns)
        return builder.compute_downward_sensitivity()

    def compute_sensitivity(self) -> Tuple[float, float]:
        """
        构造 LPBuilder 并计算 DS。

        注意：DS 是**数据相关**的（D_S_Q(I)），只用于事后分析误差，
        **不参与** τ 序列或噪声尺度的计算。

        Returns:
            (downward_sensitivity, global_sensitivity)
        """
        if self.lp_builder is None:
            self.lp_builder = LPBuilder(
                self.connections,
                self.aggregation_values,
                self.global_sensitivity,
                primary_column=self.primary_column,
                primary_columns=self.primary_columns,
            )
            self.downward_sensitivity = self.lp_builder.compute_downward_sensitivity()

        return self.downward_sensitivity, self.global_sensitivity

    def theoretical_error_bound(self, tau_star: Optional[float] = None) -> float:
        """
        Theorem 5.1 的误差上界。

        论文（**base = 2**）给出的形式是：

            |Q̃(I) − Q(I)| ≤ 4 · log₂(GS) · ln(log₂(GS)/β) · τ*(I) / ε

        其中 τ*(I) = D_S_Q(I)。默认用 DS 代入（DS 是 τ* 的上界估计）。

        底数不是 2 时的适用范围
        ----------------------
        论文的常数 **4·log₂(GS)·ln(log₂(GS)/β)** 是针对 τ 序列
        τ(j) = 2^j 推导的，其中因子 4 来自 base-2 序列的证明。

        本实现支持任意 base > 1。此时候选数变为 L = ⌈log_base(GS)⌉，
        同样的组合论证只保证**一般形式**成立：

            |Q̃(I) − Q(I)| ≤ L · ln(L/β) · τ*(I) / ε

        ⚠️ **base ≠ 2 时不能宣称「论文常数适用」**：论文常数里的因子 4
           不在非 2 的底数下被证明。此时本方法返回一般形式的上界，
           且 `paper_constant_applies` 为 False，调用方不得用论文常数
           做结论（例如「误差一定落在论文上界内」）。

        Args:
            tau_star: τ*(I) 的上界估计；默认用 DS

        Returns:
            误差上界（base = 2 时与论文常数一致）
        """
        ds = self.downward_sensitivity if self.downward_sensitivity is not None \
            else self.compute_sensitivity()[0]
        tau_star = ds if tau_star is None else tau_star

        if not math.isfinite(tau_star) or tau_star < 0:
            raise ValueError("tau_star 必须是非负有限数")
        if ds > max(self.lp_builder.generate_tau_values(self.base)):
            return float('inf')
        if self.base == 2.0:
            # 论文 Theorem 5.1 的常数由 paper_settings.theorem51_constant
            # **统一提供**（L = ceil(log2(GS))，与 RaceToTop.num_tau 一致），
            # 这样引擎、误差界估计与论文对照三者的常数完全相同，
            # 不会因口径差异给出「误差落在上界内 / 外」的错误结论。
            from .paper_settings import theorem51_constant
            return theorem51_constant(self.global_sensitivity, self.beta) * tau_star / self.epsilon

        # 一般底数：只保证 L·ln(L/β) 的组合形式成立
        # （L = ⌈log_base(GS)⌉ 为候选数，与 RaceToTop.log_gs 一致）
        log_gs = max(self.race_to_top.log_gs if self.race_to_top
                     else int(math.ceil(math.log(self.global_sensitivity,
                                                 self.base))), 2.0)
        # 非 base-2 未给出同等理论界证明，不能把量级表达式冒充保证。
        return float('inf')

    @property
    def paper_constant_applies(self) -> bool:
        """论文 Theorem 5.1 的常数是否适用。

        仅当 τ 序列的底数为 2（论文设置）时成立；非 2 的底数只保证
        一般形式 `L·ln(L/β)·τ*/ε` 的上界，不能引用论文常数做结论。
        """
        ds, _ = self.compute_sensitivity()
        return self.base == 2.0 and ds <= max(self.lp_builder.generate_tau_values(self.base))

    def run(self,
            num_workers: int = 1,
            verbose: bool = False) -> R2TEngineResult:
        """
        运行R2T算法完整流程（论文 Section 5）

        步骤：
        1. 构造 LPBuilder，计算 DS（仅用于分析）
        2. 生成 τ 序列 τ(j) = 2^j
        3. 构造全部 log2(GS) 个 LP
        4. 求解 LP（串行或并行）
        5. 竞速机制：加噪 + 偏移 + 取 max

        Args:
            num_workers: 并行求解的worker数 (1=串行)
            verbose: 是否输出详细日志

        Returns:
            R2TEngineResult对象
        """
        start_time = time.time()

        # 1. 计算 DS
        ds, gs = self.compute_sensitivity()

        if verbose:
            logger.info("Step 1: 公开参数 GS = %.2f, 数据相关 DS = %.2f", gs, ds)

        # 2. 生成 τ 序列（论文：τ(j) = 2^j, j = 1..log2(GS)）
        tau_values = self.lp_builder.generate_tau_values(self.base)

        if verbose:
            logger.info("Step 2: 生成 %d 个 τ 值，范围 [%.2f, %.2f]",
                        len(tau_values), tau_values[0], tau_values[-1])

        # 3. 构造全部 LP（论文的做法：每个 τ 都求解，不用数据相关的捷径）
        lp_problems = self.lp_builder.build_lp_batch(tau_values)

        if verbose:
            logger.info("Step 3: 构造 %d 个 LP（每个 %d 变量 / %d 约束）",
                        len(lp_problems),
                        lp_problems[0].num_variables if lp_problems else 0,
                        lp_problems[0].num_constraints if lp_problems else 0)

        # 4. 求解 LP
        lp_solving_start = time.time()

        if num_workers > 1:
            lp_solutions = self.lp_solver.solve_parallel(lp_problems, num_workers)
        else:
            lp_solutions = self.lp_solver.solve_serial(lp_problems)

        lp_solving_time = time.time() - lp_solving_start

        if verbose:
            logger.info("Step 4: %d 个 LP 求解完成，耗时 %.3fs (solver=%s)",
                        len(lp_solutions), lp_solving_time,
                        self.lp_solver.backend_name)
            optimal_count = sum(1 for sol in lp_solutions if sol.status == 'optimal')
            logger.info("  %d/%d 求解到最优", optimal_count, len(lp_solutions))
            for sol in lp_solutions:
                if sol.status != 'optimal':
                    logger.warning("  ⚠ τ=%.2f 求解状态 = %s", sol.tau, sol.status)

        failed = [sol for sol in lp_solutions if sol.status != 'optimal']
        if failed:
            raise RuntimeError(f"LP 未求到最优: {[(s.tau, s.status) for s in failed]}")

        # LP 目标值必须是有限数：非有限值会让加噪/取 max 的结果失去意义。
        non_finite = [(sol.tau, sol.objective_value) for sol in lp_solutions
                      if not math.isfinite(sol.objective_value)]
        if non_finite:
            raise RuntimeError(f"LP 目标值不是有限数: {non_finite}")
        lp_results = {sol.tau: sol.objective_value for sol in lp_solutions}

        # 5. 竞速机制
        if self.race_to_top is None:
            self.race_to_top = RaceToTop(
                self.connections,
                self.aggregation_values,
                epsilon=self.epsilon,
                beta=self.beta,
                base=self.base,
                global_sensitivity=gs,
            )

        race_result = self.race_to_top.race_to_top(lp_results)

        if verbose:
            logger.info("Step 5: 竞速完成，选中 τ = %.2f，DP 结果 = %.2f",
                        race_result.selected_tau, race_result.noisy_result)

        # 汇总
        total_time = time.time() - start_time
        error = abs(race_result.noisy_result - self.true_result)
        relative_error = (error / abs(self.true_result)) if self.true_result != 0 else 0

        result = R2TEngineResult(
            true_result=self.true_result,
            dp_result=race_result.noisy_result,
            downward_sensitivity=ds,
            global_sensitivity=gs,
            epsilon=self.epsilon,
            beta=self.beta,
            selected_tau=race_result.selected_tau,
            num_lp_solved=len(lp_solutions),
            total_execution_time=total_time,
            lp_solving_time=lp_solving_time,
            noise_added=race_result.laplace_noise,
            penalty_subtracted=race_result.penalty,
            error=error,
            relative_error=relative_error,
            all_lp_results=lp_results,
            all_race_results=race_result.results_by_tau,
            solver=self.lp_solver.backend_name,
            tau_values=list(tau_values),
            error_bound=self.theoretical_error_bound(),
            paper_constant_applies=self.paper_constant_applies,
        )

        if verbose:
            logger.info("\n%s", "=" * 60)
            logger.info("R2T Engine Results")
            logger.info("%s", "=" * 60)
            logger.info("True result:        %.2f", result.true_result)
            logger.info("DP result:          %.2f", result.dp_result)
            logger.info("Error:              %.2f (%.2f%%)",
                        result.error, result.relative_error * 100)
            logger.info("Noise added:        %.2f", result.noise_added)
            logger.info("Penalty:            %.2f", result.penalty_subtracted)
            logger.info("LPs solved:         %d (solver: %s)",
                        result.num_lp_solved, result.solver)
            logger.info("Execution time:     %.3fs", result.total_execution_time)
            logger.info("%s", "=" * 60)

        return result

    def run_monte_carlo(self,
                        num_runs: int = 100,
                        num_workers: int = 1,
                        verbose: bool = False) -> Dict:
        """
        运行蒙特卡洛实验（多次运行以获得统计结果）

        每次运行重新采样 Laplace 噪声，但复用同一组 LP 解，
        这与 R2T 的随机性来源一致（噪声只依赖公开参数与随机数）。

        Args:
            num_runs: 运行次数
            num_workers: 并行worker数
            verbose: 是否输出详细日志

        Returns:
            包含统计结果的字典
        """
        import statistics

        results = []
        for i in range(num_runs):
            results.append(self.run(num_workers=num_workers, verbose=False))
            if verbose and (i + 1) % 10 == 0:
                logger.info("Completed %d/%d runs", i + 1, num_runs)

        dp_results = [r.dp_result for r in results]
        errors = [r.error for r in results]

        return {
            'num_runs': num_runs,
            'true_result': results[0].true_result,
            'mean_dp_result': statistics.mean(dp_results),
            'median_dp_result': statistics.median(dp_results),
            'stdev_dp_result': statistics.stdev(dp_results) if len(dp_results) > 1 else 0,
            'mean_error': statistics.mean(errors),
            'median_error': statistics.median(errors),
            'stdev_error': statistics.stdev(errors) if len(errors) > 1 else 0,
            'min_dp_result': min(dp_results),
            'max_dp_result': max(dp_results),
            'min_error': min(errors),
            'max_error': max(errors),
            'relative_error_mean': (statistics.mean(errors) / abs(results[0].true_result)
                                    if results[0].true_result else 0),
            'epsilon': self.epsilon,
            'beta': self.beta,
            'global_sensitivity': self.global_sensitivity,
            'downward_sensitivity': self.downward_sensitivity,
            'error_bound': results[0].error_bound,
            'paper_constant_applies': results[0].paper_constant_applies,
        }

    # ------------------------------------------------------------------
    # 有界目标（bounded target）机制
    # ------------------------------------------------------------------
    def run_bounded(self,
                    tau: float,
                    noise: Optional[float] = None,
                    verbose: bool = False) -> BoundedTargetResult:
        """
        有界目标机制：对单个公开阈值 τ 求 Q(I, τ) 并加 Laplace 噪声。

        与 `run()`（论文 Section 5 竞速机制）的区别
        -------------------------------------------
        本机制**不是**论文的竞速机制，因此：

        - 只求解**一个** τ，不生成 τ 序列、不做竞速；
        - **不减** R2T 偏移惩罚项
          （不减 `log(GS)·ln(log(GS)/β)·τ/ε`）；
        - **不 clip**、不做任何后处理（结果可能为负，如实返回）；
        - **不占用 R2T 的隐私预算**：本机制用整条 ε（噪声尺度 = τ/ε），
          与竞速的「每分支 ε/log(GS)」预算机制彼此独立。
          换言之，本方法与 `run()` **不应**在同一份 ε 上叠加使用，
          除非调用方自行按组合定理分配预算。
          GS 在这里只用于公开输入域校验，**不参与**本机制的预算计算。

        噪声
        ----
        `noise` 为 `None` 时按标准 Laplace(0, τ/ε) 采样：

            b = -ln(U),  U ~ Uniform(0, 1)；noise = ±b · (τ/ε)

        （符号由独立的随机位决定。）

        ⚠️ 这里**不**复用 `RaceToTop.compute_laplace_noise`：那个方法的
           尺度是 `log2(GS)·τ/ε`（竞速分支语义），与本机制的
           `τ/ε` 不同；强行复用会得到错误的噪声尺度并破坏 DP 保证。

        敏感度论证
        ----------
        截断 LP 的约束是「每个主隐私元组的贡献份额 ≤ τ」。删除一个主实体
        `t` 时：

        - 受影响的是 `C_t(I)` 中那些**引用了 t** 的 join 结果；
        - 在**删除前**的 LP 最优解里，这些变量满足
          `Σ_{k ∈ C_t(I)} u_k ≤ τ`；
        - 删除 t 之后，`C_t(I)` 中的行不再存在（它们要么整行消失，
          要么失去与 t 的关联），这只会**放松**其余约束，
          同时把目标里对应的 `u_k` 项移除。

        因此最优值的变化量至多为被移除的那部分权重之和，而被移除部分
        受 `Σ_{k ∈ C_t(I)} u_k ≤ τ` 控制，故

            |Q(I, τ) − Q(I \\ {t}, τ)| ≤ τ

        即删除主实体对 LP 最优值的影响 **≤ τ**。因此在最优解上加
        `Lap(τ/ε)` 即得 ε-差分隐私的输出。

        参数校验
        --------
        `tau` 必须是正的有限数，且在**求解前**校验；`noise` 若显式给出，
        必须是有限数（显式噪声仅供测试与可复现性使用）。

        Args:
            tau: 公开阈值 τ（正的有限数）
            noise: 显式指定的噪声值（可选，仅供测试/复现）；
                为 None 时自行采样
            verbose: 是否输出详细日志

        Returns:
            BoundedTargetResult 对象；其中 `dp_result` 是唯一的 DP 输出，
            其余字段是内部诊断信息。

        Raises:
            ValueError: τ 非正/非有限、noise 非有限，或 LP 未求到最优
        """
        start_time = time.time()

        # ---- 1. 求解前的参数校验 --------------------------------------
        # 必须在构造/求解 LP 之前报错，避免输出「看似有 DP 保证」的结果。
        if isinstance(tau, bool) or not isinstance(tau, (int, float)):
            raise ValueError(f"tau 必须是实数，得到 {tau!r}")
        tau = float(tau)
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError(f"tau 必须为正的有限数，得到 {tau!r}")

        if noise is not None:
            if isinstance(noise, bool) or not isinstance(noise, (int, float)):
                raise ValueError(f"noise 必须是实数，得到 {noise!r}")
            noise = float(noise)
            if not math.isfinite(noise):
                raise ValueError(f"noise 必须是有限数，得到 {noise!r}")

        # ---- 2. 构造 LPBuilder 并求 Q(I, τ) ---------------------------
        # 复用已有的 LPBuilder（与 `run()` 共用同一套主实体/别名去重逻辑），
        # 但只构造这一个 τ 的 LP。
        if self.lp_builder is None:
            self.lp_builder = LPBuilder(
                self.connections,
                self.aggregation_values,
                self.global_sensitivity,
                primary_column=self.primary_column,
                primary_columns=self.primary_columns,
            )

        # DS 只作诊断（数据相关，不参与噪声尺度或 τ 的选择）。
        if self.downward_sensitivity is None:
            self.downward_sensitivity = self.lp_builder.compute_downward_sensitivity()

        lp_problem = self.lp_builder.build_lp(tau)

        solve_start = time.time()
        solution = self.lp_solver.solve_lp(lp_problem)
        solve_time = time.time() - solve_start

        if solution.status != 'optimal':
            raise RuntimeError(
                f"LP 未求到最优 (τ={tau}): status={solution.status}")

        bounded_result = float(solution.objective_value)
        original_result = self.true_result
        if not math.isfinite(bounded_result):
            raise RuntimeError(
                f"LP 目标值不是有限数 (τ={tau}): {original_result!r}")

        # ---- 3. 采样 Laplace 噪声（独立采样，尺度 τ/ε） --------------
        # 噪声尺度 = τ / ε：删除一个主实体对 LP 最优值的影响 ≤ τ，
        # 因此该尺度即为敏感度上界。
        noise_scale = tau / self.epsilon
        if not math.isfinite(noise_scale):
            raise ValueError("噪声尺度不是有限数（检查 tau 与 epsilon）")

        if noise is None:
            noise = self._sample_laplace(noise_scale)

        # ---- 4. 组装结果 ----------------------------------------------
        # 不减 R2T 惩罚项，不做 clip / 后处理。
        dp_result = bounded_result + noise
        if not math.isfinite(dp_result):
            raise ValueError("有界机制输出不是有限数")

        total_time = time.time() - start_time

        result = BoundedTargetResult(
            tau=tau,
            original_result=original_result,
            bounded_result=bounded_result,
            dp_result=dp_result,
            truncation_bias=original_result - bounded_result,
            noise_added=noise,
            noise_scale=noise_scale,
            epsilon=self.epsilon,
            solve_time=solve_time,
            total_execution_time=total_time,
            solver=self.lp_solver.backend_name,
            true_result=self.true_result,
            downward_sensitivity=self.downward_sensitivity,
            global_sensitivity=self.global_sensitivity,
            num_lp_solved=1,
        )

        if verbose:
            logger.info("有界目标机制: τ=%.4f, Q(I,τ)=%.4f, 尺度=%.4f, "
                        "噪声=%.4f, DP=%.4f (耗时 %.3fs)",
                        tau, original_result, noise_scale,
                        noise, dp_result, total_time)

        return result

    @staticmethod
    def _sample_laplace(scale: float) -> float:
        """采样 Laplace(0, scale)。

        标准做法：b = -ln(U)，U ~ Uniform(0,1)；再乘一个随机符号。

        这里**独立实现**，不复用 `RaceToTop.compute_laplace_noise`：
        后者的尺度是 `log2(GS)·τ/ε`（竞速分支），与本机制的 `τ/ε`
        语义不同，误用会破坏 DP 保证。

        Args:
            scale: Laplace 的尺度参数（必须为正的有限数）

        Returns:
            噪声值（有限数）
        """
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("噪声尺度必须为正的有限数")

        # U ∈ (0, 1)：random() 返回 [0, 1)，但仍需排除 0（-ln(0) = inf）
        u = random.random()
        while u <= 0.0:
            u = random.random()
        b = -math.log(u)

        sign = 1.0 if random.random() < 0.5 else -1.0
        noise = sign * b * scale
        if not math.isfinite(noise):
            raise ValueError("采样出的噪声不是有限数")
        return noise


if __name__ == "__main__":
    connections = [[0, 1], [0, 2], [1, 2]]
    agg_values = [100.0, 150.0, 200.0]

    engine = R2TEngine(connections, agg_values, epsilon=0.8, beta=0.1,
                        global_sensitivity=400.0)
    print("✓ R2TEngine initialized")
    result = engine.run(verbose=True)
    print(f"\n✓ R2TEngine.run() completed: DP={result.dp_result:.2f} "
          f"(true={result.true_result:.2f})")
