"""R2T 的安全上界剪枝。

先固定每个候选的 noise - penalty，再以合法 LP 上界判断是否可能获胜。
这是求解前剪枝与分批并行；不是论文 Section 9 的求解器迭代回调实现。
所有返回的候选值均来自已求到最优的 LP，剪掉的分支不冒充精确解。

返回值约定
----------
- ``RaceResult.noisy_result``：论文式 (8) 的输出（与不剪枝时**一致**）。
- ``RaceResult.selected_tau``：胜出的分支阈值。**全部候选都被基线
  ``Q(I, 0) = 0`` 剪掉时**没有分支胜出，此时它是 ``None``，
  **不是** ``0.0`` —— ``0.0`` 不是 τ 网格上的值（τ 序列是 2^1..2^L），
  把它当成「选中了 τ=0」会让下游按 τ 索引时凭空多出一个不存在的分支
  （例如噪声尺度 L·τ/ε 变成 0，与真实语义不符）。
- ``stats['num_solved']`` / ``stats['skipped']``：解出的 / 剪掉的分支数。

上界策略
--------
`relaxation_bound`（默认，快）：用与 τ 无关的共享结构预计算紧的合法上界。
`dual_bound`：解对偶 LP 得到精确最优值，慢，仅用于校验。

上界的合法性
------------
LP 形如 maximize Σ u_k s.t. 对每个主隐私元组 j 有 Σ_{k∈C_j} u_k ≤ τ。
放松掉变量界以外的耦合后，任意"分组"求和都是**上界**：
若一组约束行覆盖了变量集合 S 的全部成员，且 |S| 的每个变量在这些行里
最多被计入一次，则该组给出的 Σ_{k∈S} u_k ≤ Σ_{rows} min(τ, Σ_{k∈row} ψ_k)
是合法上界。取各组上界的最小值仍然合法（每个都是真实最优值的上界）。
"""

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

from .lp_builder import LPProblem, SharedLPStructure
from .race_to_top import RaceToTop


def solve_dual_upper_bound(lp: LPProblem) -> Optional[float]:
    """稀疏求解 SJA LP 的对偶；用于验证上界，不是性能优化的默认路径。"""
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix, eye, hstack

    if lp.num_variables == 0:
        return 0.0
    rows, cols, vals = lp.to_sparse_format()
    transpose = coo_matrix((vals, (cols, rows)),
                           shape=(lp.num_variables, lp.num_constraints)).tocsr()
    matrix = -hstack([transpose, eye(lp.num_variables)], format="csr")
    cost = np.r_[lp.constraint_rhs, [ub for _, ub in lp.variable_bounds]]
    result = linprog(cost, A_ub=matrix, b_ub=-np.ones(lp.num_variables),
                     bounds=(0, None), method="highs")
    return float(result.fun) if result.success else None


class RelaxationUpperBound:
    """基于放松的合法上界预计算器。

    所有与 τ 无关的部分（每个实体的贡献、按主隐私列的分组贡献、
    变量是否被约束完全覆盖）只算一次；随后每个 τ 的上界是纯算术。

    上界的构造
    ----------
    LP 形如 maximize Σ u_k s.t. 对每个主隐私元组 j 有 Σ_{k∈C_j} u_k ≤ τ。

    取任意一个**实体分组的划分** P（把实体分成若干组，每组内的约束行
    互不重叠地覆盖了全部变量），则对每组 g：
        Σ_{k∈C_g} u_k ≤ Σ_{j∈g} min(τ, contrib_j)
    这里 contrib_j 是实体 j 覆盖到的全部变量的 ψ 之和；因为组内各行
    覆盖的变量互不相交，真实解在这些行上的权重和不超过 Σ min(τ, contrib_j)。
    不同的组覆盖全部变量，故把各组上界相加就是总目标的上界。

    合法性要点
    ----------
    1. **覆盖性**：一个分组只有在"其所有行的并集覆盖全部变量"时才可用；
       否则未覆盖的变量权重不受该组约束，求和会低估 → 不可用。
    2. **不重叠性**：同组内两条约束行若覆盖了同一个变量，该变量会被
       重复计入（只会让上界偏松，仍然合法，但会削弱紧度）。
       跨别名时同一物理元组共享 entity id，只建一行，因此不会重复。
    3. **松弛**：按主隐私列分组时，一个变量在多列上出现会被计入多组，
       属于放松（上界偏大），永远安全。

    单列情形（论文默认）退化为 Σ_j min(τ, contrib_j)，与原实现一致。
    多列情形下，只要某一列覆盖了全部变量，用该列的分组可以得到
    与原实现相同或更紧（因为按列分组的行数可能少于全局实体数，
    但变量可能跨列重复计入而偏松）——两种界都取 min，结果仍然合法。
    """

    def __init__(self, shared: SharedLPStructure):
        self.shared = shared
        self.total_weight = shared.total_weight

        rows, cols, _vals = shared.constraint_triplets

        # 每个变量被哪些行覆盖
        var_rows: Dict[int, List[int]] = {}
        for row, col in zip(rows, cols):
            var_rows.setdefault(col, []).append(row)

        # 变量是否被至少一条约束行覆盖。
        # 未被完全覆盖时，任何"按行分组求和"都不再是上界（变量的权重
        # 可能完全不受约束限制），必须退回到总权重上界。
        self.all_covered = len(var_rows) == shared.num_variables

        # 全局分组：每个物理主隐私元组一行（跨所有主隐私列）。
        # 这是原实现的分组方式。
        self.global_groups: List[Tuple[int, float]] = list(
            shared.entity_contributions.items())

        # 按主隐私列分组：{column: {entity: contribution}}
        # 只有当该列覆盖了全部变量时，这一分组才是合法的上界。
        #
        # 合法性检查用该列**自己的**变量集合（column_variables），
        # 而不是通过全局 entity_to_row 反查——不同主隐私表可能使用
        # 相同的数字 id（不同物理表必须用不同 id，但列内 id 各自独立），
        # 反查会张冠李戴。
        self.column_groups: List[List[Tuple[int, float]]] = []
        for col, bucket in shared.column_contributions.items():
            if len(shared.column_variables.get(col, ())) == shared.num_variables:
                self.column_groups.append(list(bucket.items()))

    # -- 各 τ 的上界 ----------------------------------------------------
    def bound_for_tau(self, tau: float) -> float:
        """计算给定 τ 的合法上界。"""
        if not self.all_covered:
            # 有变量未被任何约束覆盖 → 其权重不受 τ 限制，
            # 只能用"总权重"这个平凡上界。
            return self.total_weight

        best = self.total_weight
        # 全局分组（跨所有主隐私列的物理实体）
        global_bound = math.fsum(min(tau, weight)
                                  for _entity, weight in self.global_groups)
        if global_bound < best:
            best = global_bound

        # 按列分组：每列独立放松，取最小值。
        # 只纳入"覆盖全部变量"的列分组，保证每个候选都是总目标的合法上界。
        for group in self.column_groups:
            if not group:
                continue
            column_bound = math.fsum(min(tau, weight)
                                      for _entity, weight in group)
            if column_bound < best:
                best = column_bound

        return min(best, self.total_weight)

    def bounds_for_taus(self, taus: Sequence[float]) -> Dict[float, float]:
        """一次性算出多个 τ 的上界（结构只解析一次）。"""
        return {tau: self.bound_for_tau(tau) for tau in taus}


class EarlyStopRacer:
    """以固定噪声和合法上界剔除不可能超过已确认结果的候选。"""

    def __init__(self, engine, bound_strategy="relaxation_bound"):
        if bound_strategy not in ("relaxation_bound", "dual_bound"):
            raise ValueError("未知上界策略")
        self.engine = engine
        self.lp_solver = engine.lp_solver
        self.bound_strategy = bound_strategy
        # 上界预计算器：与 τ 无关的结构只解析一次（按 builder 缓存）
        self._bound_cache = {}

    def _relaxation_bound_calculator(self) -> RelaxationUpperBound:
        """取得（并缓存）上界预计算器。

        上界预计算器依赖 LPBuilder 的共享结构，与 τ 无关，因此在同一个
        builder 上复用，避免每个阈值重复解析稀疏矩阵。
        """
        builder = self.engine.lp_builder
        key = id(builder)
        calc = self._bound_cache.get(key)
        if calc is None or calc.shared is not builder.shared_structure:
            calc = RelaxationUpperBound(builder.shared_structure)
            self._bound_cache = {key: calc}
        return calc

    def _relaxation_upper_bound(self, lp: LPProblem) -> float:
        """min(全部权重, sum_j min(tau, 实体贡献)) 是合法上界。

        每个变量必须至少被一条实体约束覆盖。若未覆盖，退化到全部权重上界。
        多主隐私列时额外按列分组取更紧的界（取 min，仍然合法）。
        """
        builder = self.engine.lp_builder
        shared = getattr(builder, "shared_structure", None)
        if shared is not None and shared.num_variables == lp.num_variables:
            return self._relaxation_bound_calculator().bound_for_tau(lp.tau)
        # 回退：不依赖 builder 的通用路径
        total_weight = math.fsum(ub for _, ub in lp.variable_bounds)
        rows, cols, _ = lp.to_sparse_format()
        contributions: Dict[int, float] = {}
        covered = set()
        for row, col in zip(rows, cols):
            contributions[row] = contributions.get(row, 0.0) + lp.variable_bounds[col][1]
            covered.add(col)
        if len(covered) != lp.num_variables:
            return total_weight
        entity_bound = math.fsum(min(lp.constraint_rhs[j], weight)
                                for j, weight in contributions.items())
        return min(total_weight, entity_bound)

    def _upper_bound(self, lp):
        if self.bound_strategy == "dual_bound":
            bound = solve_dual_upper_bound(lp)
            if bound is not None:
                return bound
        return self._relaxation_upper_bound(lp)

    def run(self, num_workers=1, verbose=False, noises=None):
        """一次机制调用：噪声只采样一次；每批最多 num_workers 个 LP。

        noises 可显式传入，用于与完整求解在完全相同随机性下做回归比较。
        若要再次抽样，必须重新运行本方法；不能复用被剪枝后的不完整 LP 集合。
        """
        start = time.perf_counter()
        engine = self.engine
        engine.compute_sensitivity()
        taus = engine.lp_builder.generate_tau_values(engine.base)
        race = RaceToTop(engine.connections, engine.aggregation_values,
                         epsilon=engine.epsilon, beta=engine.beta,
                         base=engine.base, global_sensitivity=engine.global_sensitivity)
        engine.race_to_top = race
        if noises is None:
            noises = {tau: race.compute_laplace_noise(tau) for tau in taus}
        else:
            if set(noises) != set(taus):
                raise ValueError("noises 必须覆盖全部公开阈值")
            noises = dict(noises)
        if any(not math.isfinite(noise) for noise in noises.values()):
            raise ValueError("noises 必须全部为有限数")
        offsets = {tau: noises[tau] - race.compute_penalty(tau) for tau in taus}
        lps = engine.lp_builder.build_lp_batch(taus)
        by_tau = {lp.tau: lp for lp in lps}
        if self.bound_strategy == "dual_bound":
            bounds = {lp.tau: self._upper_bound(lp) for lp in lps}
        else:
            # 松弛上界：结构只解析一次，逐 τ 做纯算术。
            bounds = self._relaxation_bound_calculator().bounds_for_taus(taus)
        # 浮点保守裕量：临界相等时继续求解，避免数值误差导致错误剪枝。
        margins = {tau: 1e-7 * max(1.0, abs(bounds[tau])) for tau in taus}
        order = sorted(taus, key=lambda tau: bounds[tau] + offsets[tau], reverse=True)
        best = 0.0  # Q(I, 0)
        skipped, certificates, exact = [], {}, {}
        workers = max(1, int(num_workers))
        pending = []

        def solve_batch(batch):
            nonlocal best
            problems = [by_tau[tau] for tau in batch]
            solutions = (self.lp_solver.solve_parallel(problems, workers)
                         if workers > 1 else self.lp_solver.solve_serial(problems))
            for solution in solutions:
                if solution.status != "optimal":
                    raise RuntimeError(f"tau={solution.tau}: LP 未求到最优 ({solution.status})")
                exact[solution.tau] = solution.objective_value
                best = max(best, solution.objective_value + offsets[solution.tau])

        for tau in order:
            adjusted_bound = bounds[tau] + margins[tau] + offsets[tau]
            if adjusted_bound <= best:
                skipped.append(tau)
                certificates[tau] = {"adjusted_upper_bound": adjusted_bound,
                                     "incumbent": best}
            elif not exact:
                # 先确认最有希望的一个候选，建立 incumbent，再并行剩余分支。
                # 避免首批盲目求解 workers 个最终本可剪掉的 LP。
                solve_batch([tau])
            else:
                pending.append(tau)
                if len(pending) == workers:
                    solve_batch(pending)
                    pending = []
        if pending:
            solve_batch(pending)
        # 所有分支被基线 0 剪掉时，不虚构 LP 值。
        if exact:
            result = race.race_to_top(exact, noises=noises)
        else:
            # ⚠️ 全部候选都被基线 Q(I, 0) = 0 剪掉时：
            #    - 输出是论文式 (8) 的基线项 0（**正确**，不是伪造的解）；
            #    - `selected_tau` 必须记为 **None**（"没有分支胜出"），
            #      而**不能**记成 0.0 —— 0.0 **不是** τ 网格上的值，
            #      把它当成"选中了 τ=0"会让下游按 τ 索引时凭空多出一个
            #      不存在的分支（例如噪声尺度 L·τ/ε = 0，与真实语义不符）。
            from .race_to_top import RaceResult
            result = RaceResult(0.0, 0.0, 0.0, 0.0, 0.0, {}, {})
            result.selected_tau = None
        stats = {"num_tau": len(taus), "num_solved": len(exact),
                 "skipped": skipped, "bounds": bounds, "offsets": offsets,
                 "noises": noises, "certificates": certificates,
                 "num_workers": workers, "strategy": self.bound_strategy,
                 "total_execution_time": time.perf_counter() - start}
        return result, stats
