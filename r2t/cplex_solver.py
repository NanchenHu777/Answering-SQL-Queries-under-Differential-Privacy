"""
LP 求解器模块（CPLEX / CBC / HiGHS 三后端）

功能：
- 统一的 LP 求解接口，自动选择可用的求解器后端
- CPLEX 后端：精度最高，但 IBM CPLEX Community Edition 限制
  LP 规模不超过 1000 个变量 / 1000 个约束
- CBC 后端（通过 PuLP，开源、性能较好、无规模限制）
- HiGHS 后端（scipy.optimize.linprog，开源、无规模限制）
- 支持单个 LP 求解和批量并行求解

后端选择规则（backend="auto"）：
1. 如果 CPLEX 可用，且问题规模在 Community Edition 限制内 → 用 CPLEX
2. 否则如果 PuLP+CBC 可用 → 用 CBC（速度需以具体模型实测为准）
3. 否则如果 scipy(HiGHS) 可用 → 用 HiGHS
4. 否则返回 error 结果

可用环境变量 R2T_SOLVER=cplex|cbc|highs|auto 强制指定后端。
"""

import os
import time
import logging
import warnings
from typing import List, Optional
from dataclasses import dataclass
from multiprocessing import cpu_count

logger = logging.getLogger(__name__)

# CPLEX Community Edition 的规模上限（变量数 / 约束数）
CPLEX_COMMUNITY_LIMIT = 1000


@dataclass
class LPSolutionResult:
    """LP求解结果"""
    status: str                 # 'optimal' | 'infeasible' | 'unbounded' | 'error'
    objective_value: float      # 最优目标函数值
    solution_values: List[float]  # 决策变量值
    tau: float                  # 对应的τ值
    solve_time: float = 0.0     # 求解时间(秒)
    status_code: int = 0        # 求解器状态码
    solver: str = ""            # 实际使用的后端（cplex / highs / none）


class _CPLEXBackend:
    """CPLEX 后端"""

    name = "cplex"

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.cplex = None
        try:
            import cplex
            self.cplex = cplex
            if self.verbose:
                logger.info("✓ CPLEX 后端可用")
        except Exception as e:  # ImportError / 动态库缺失
            logger.debug(f"CPLEX 不可用: {e}")
            self.cplex = None

    @property
    def available(self) -> bool:
        return self.cplex is not None

    def can_handle(self, lp_problem) -> bool:
        """CPLEX Community Edition 有规模上限"""
        if not self.available:
            return False
        return (lp_problem.num_variables <= CPLEX_COMMUNITY_LIMIT
                and lp_problem.num_constraints <= CPLEX_COMMUNITY_LIMIT)

    def solve(self, lp_problem) -> LPSolutionResult:
        start = time.time()
        try:
            cpx = self.cplex.Cplex()
            cpx.objective.set_sense(cpx.objective.sense.maximize)

            cpx.variables.add(
                obj=list(lp_problem.objective_coefficients),
                ub=[ub for _, ub in lp_problem.variable_bounds],
                lb=[lb for lb, _ in lp_problem.variable_bounds],
            )

            rows, cols, vals = lp_problem.to_sparse_format()
            cpx.linear_constraints.add(
                rhs=list(lp_problem.constraint_rhs),
                senses=lp_problem.constraint_senses,
            )
            if rows:
                cpx.linear_constraints.set_coefficients(zip(rows, cols, vals))

            if not self.verbose:
                cpx.set_log_stream(None)
                cpx.set_error_stream(None)
                cpx.set_warning_stream(None)
                cpx.set_results_stream(None)

            cpx.solve()

            status = cpx.solution.get_status()
            status_str = self._status_string(cpx, status)

            if status_str == "optimal":
                obj_value = float(cpx.solution.get_objective_value())
                sol_values = list(cpx.solution.get_values())
            else:
                obj_value = 0.0
                sol_values = [0.0] * lp_problem.num_variables

            return LPSolutionResult(
                status=status_str,
                objective_value=obj_value,
                solution_values=sol_values,
                tau=lp_problem.tau,
                solve_time=time.time() - start,
                status_code=int(status),
                solver=self.name,
            )
        except Exception as e:
            logger.warning(f"CPLEX 求解失败 (τ={lp_problem.tau}): {e}")
            return LPSolutionResult(
                status="error",
                objective_value=0.0,
                solution_values=[0.0] * lp_problem.num_variables,
                tau=lp_problem.tau,
                solve_time=time.time() - start,
                status_code=-1,
                solver=self.name,
            )

    def _status_string(self, cpx, status) -> str:
        try:
            if status == cpx.solution.status.optimal:
                return "optimal"
            if status == cpx.solution.status.infeasible:
                return "infeasible"
            if status == cpx.solution.status.unbounded:
                return "unbounded"
            return "unknown"
        except Exception:
            return "unknown"


class _CBCBackend:
    """CBC 后端（通过 PuLP，开源、性能较好、无规模限制）

    注：需要 `pip install pulp` 以及底层 CBC 求解器（如 coin-or）
    """

    name = "cbc"

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.pulp = None
        self.cbc_available = False
        try:
            import pulp
            self.pulp = pulp

            # 新版 PuLP (4.x) 的 API
            if hasattr(pulp, 'listSolvers'):
                available_solvers = pulp.listSolvers(onlyAvailable=True)
                if 'CBC' in available_solvers or 'PULP_CBC_CMD' in available_solvers:
                    self.cbc_available = True

            # 旧版 PuLP (3.x) 的 API
            elif hasattr(pulp, 'PULP_CBC_CMD'):
                try:
                    solver = pulp.PULP_CBC_CMD(msg=0)
                    if solver.available():
                        self.cbc_available = True
                except Exception:
                    pass

            if self.cbc_available and self.verbose:
                logger.info("✓ CBC 后端可用 (PuLP)")
            elif self.verbose:
                logger.debug("CBC 求解器未安装或不可用")

        except ImportError:
            logger.debug("PuLP 未安装，CBC 后端不可用")
            self.pulp = None

    @property
    def available(self) -> bool:
        return self.cbc_available and self.pulp is not None

    def can_handle(self, lp_problem) -> bool:
        return self.available

    def solve(self, lp_problem) -> LPSolutionResult:
        start = time.time()
        try:
            if not self.available:
                raise RuntimeError("CBC 求解器不可用")

            # 创建 PuLP 问题（最大化）
            prob = self.pulp.LpProblem(f"R2T_tau_{lp_problem.tau}", self.pulp.LpMaximize)

            # 创建决策变量
            vars_dict = {}
            for i in range(lp_problem.num_variables):
                lb, ub = lp_problem.variable_bounds[i]
                vars_dict[i] = self.pulp.LpVariable(f"x_{i}", lowBound=lb, upBound=ub)

            # 添加目标函数
            objective = sum(
                lp_problem.objective_coefficients[i] * vars_dict[i]
                for i in range(lp_problem.num_variables)
            )
            prob += objective

            # 添加约束
            rows, cols, vals = lp_problem.to_sparse_format()
            constraint_dict = {i: 0 for i in range(lp_problem.num_constraints)}

            for row, col, val in zip(rows, cols, vals):
                constraint_dict[row] += val * vars_dict[col]

            for constraint_idx in range(lp_problem.num_constraints):
                expr = constraint_dict[constraint_idx]
                rhs = lp_problem.constraint_rhs[constraint_idx]
                sense = lp_problem.constraint_senses[constraint_idx]

                if sense == "L":
                    prob += expr <= rhs, f"c_{constraint_idx}"
                elif sense == "G":
                    prob += expr >= rhs, f"c_{constraint_idx}"
                elif sense == "E":
                    prob += expr == rhs, f"c_{constraint_idx}"
                else:
                    raise ValueError(f"未知约束方向: {sense}")

            # 求解（尽量使用 CBC，降级到其他可用求解器）
            try:
                # 新版 PuLP API
                if hasattr(self.pulp, 'get_solver'):
                    solver = self.pulp.get_solver('CBC')
                # 旧版 PuLP API
                elif hasattr(self.pulp, 'PULP_CBC_CMD'):
                    solver = self.pulp.PULP_CBC_CMD(msg=1 if self.verbose else 0)
                else:
                    solver = None

                if solver:
                    prob.solve(solver, msg=1 if self.verbose else 0)
                else:
                    # 降级到默认求解器
                    prob.solve(msg=1 if self.verbose else 0)
            except Exception:
                # 最后降级尝试
                prob.solve(msg=1 if self.verbose else 0)

            # 解析结果
            if prob.status == 1:  # Optimal
                status_str = "optimal"
                obj_value = float(self.pulp.value(prob.objective))
                sol_values = [float(vars_dict[i].varValue or 0.0) for i in range(lp_problem.num_variables)]
            elif prob.status == -1:  # Infeasible
                status_str = "infeasible"
                obj_value = 0.0
                sol_values = [0.0] * lp_problem.num_variables
            elif prob.status == -3:  # Unbounded
                status_str = "unbounded"
                obj_value = 0.0
                sol_values = [0.0] * lp_problem.num_variables
            else:
                status_str = "error"
                obj_value = 0.0
                sol_values = [0.0] * lp_problem.num_variables

            return LPSolutionResult(
                status=status_str,
                objective_value=obj_value,
                solution_values=sol_values,
                tau=lp_problem.tau,
                solve_time=time.time() - start,
                status_code=int(prob.status),
                solver=self.name,
            )
        except Exception as e:
            logger.warning(f"CBC 求解失败 (τ={lp_problem.tau}): {e}")
            return LPSolutionResult(
                status="error",
                objective_value=0.0,
                solution_values=[0.0] * lp_problem.num_variables,
                tau=lp_problem.tau,
                solve_time=time.time() - start,
                status_code=-1,
                solver=self.name,
            )


class _HighsBackend:

    name = "highs"

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.np = None
        self.linprog = None
        self.coo_matrix = None
        try:
            import numpy as np
            from scipy.optimize import linprog
            from scipy.sparse import coo_matrix
            self.np = np
            self.linprog = linprog
            self.coo_matrix = coo_matrix
            if self.verbose:
                logger.info("✓ HiGHS 后端可用 (scipy.optimize.linprog)")
        except Exception as e:
            logger.debug(f"HiGHS 不可用: {e}")
            self.np = None

    @property
    def available(self) -> bool:
        return self.np is not None

    def can_handle(self, lp_problem) -> bool:
        return self.available

    def prepare(self, lp_problem):
        """转换阈值之间不变的矩阵、目标和变量界；批内只转换一次。"""
        np = self.np
        rows, cols, vals = lp_problem.to_sparse_format()
        matrix = (self.coo_matrix(
            (np.asarray(vals, dtype=float),
             (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64))),
            shape=(lp_problem.num_constraints, lp_problem.num_variables),
        ).tocsr() if rows else None)
        return (-np.asarray(lp_problem.objective_coefficients, dtype=float),
                matrix, np.asarray(lp_problem.variable_bounds, dtype=float).reshape(-1, 2))

    def solve(self, lp_problem, prepared=None) -> LPSolutionResult:
        start = time.time()
        np = self.np
        try:
            # linprog 只做最小化，最大化取负号
            c, A_ub, bounds = prepared if prepared is not None else self.prepare(lp_problem)
            b_ub = np.asarray(lp_problem.constraint_rhs, dtype=float)

            # 所有约束都是 <=；若有其它方向需显式处理
            if set(lp_problem.constraint_senses) - {"L"}:
                raise NotImplementedError(
                    f"HiGHS 后端只支持 <= 约束，收到 {set(lp_problem.constraint_senses)}"
                )

            # 外层线程池并行时避免每个 LP 再占满全部原生线程。
            options = {"disp": bool(self.verbose), "threads": 1}
            # Optional experiment control: HiGHS accepts this native option via SciPy.
            if os.environ.get("R2T_HIGHS_THREADS"):
                threads = int(os.environ["R2T_HIGHS_THREADS"])
                if threads < 1:
                    raise ValueError("R2T_HIGHS_THREADS must be positive")
                options["threads"] = threads
            from scipy.optimize import OptimizeWarning
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    'ignore', message=r"Unrecognized options detected:.*'threads'.*",
                    category=OptimizeWarning)
                res = self.linprog(
                    c, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                    method="highs",
                    options=options,
                )

            if res.status == 0:
                status_str = "optimal"
                obj_value = float(-res.fun)
                sol_values = [float(v) for v in res.x]
            elif res.status == 2:
                status_str = "infeasible"
                obj_value = 0.0
                sol_values = [0.0] * lp_problem.num_variables
            elif res.status == 3:
                status_str = "unbounded"
                obj_value = 0.0
                sol_values = [0.0] * lp_problem.num_variables
            else:
                status_str = "error"
                obj_value = 0.0
                sol_values = [0.0] * lp_problem.num_variables

            return LPSolutionResult(
                status=status_str,
                objective_value=obj_value,
                solution_values=sol_values,
                tau=lp_problem.tau,
                solve_time=time.time() - start,
                status_code=int(res.status),
                solver=self.name,
            )
        except Exception as e:
            logger.error(f"HiGHS 求解失败 (τ={lp_problem.tau}): {e}")
            return LPSolutionResult(
                status="error",
                objective_value=0.0,
                solution_values=[0.0] * lp_problem.num_variables,
                tau=lp_problem.tau,
                solve_time=time.time() - start,
                status_code=-1,
                solver=self.name,
            )


class LPSolver:
    """统一 LP 求解器（自动选择 CPLEX / CBC / HiGHS 后端）"""

    def __init__(self, verbose: bool = False, backend: Optional[str] = None):
        """
        Args:
            verbose: 是否输出详细日志
            backend: 'auto' | 'cplex' | 'cbc' | 'highs'（默认读环境变量 R2T_SOLVER，再默认 auto）
        """
        self.verbose = verbose
        backend = (backend or os.environ.get("R2T_SOLVER") or "auto").lower()

        self._cplex = _CPLEXBackend(verbose=verbose)
        self._cbc = _CBCBackend(verbose=verbose)
        self._highs = _HighsBackend(verbose=verbose)

        if backend == "cplex":
            self._chain = [self._cplex]
        elif backend == "cbc":
            self._chain = [self._cbc]
        elif backend == "highs":
            self._chain = [self._highs]
        else:
            # auto：按优先级排列
            self._chain = [self._cplex, self._cbc, self._highs]

        if self.verbose:
            names = [b.name for b in self._chain if b.available]
            logger.info(f"LP 求解后端候选: {names or '无'}")

    @property
    def available(self) -> bool:
        return any(b.available for b in self._chain)

    @property
    def cplex(self):
        """向后兼容：旧代码通过 solver.cplex 判断 CPLEX 是否可用"""
        return self._cplex.cplex

    @property
    def backend_name(self) -> str:
        for b in self._chain:
            if b.available:
                return b.name
        return "none"

    def _pick_backend(self, lp_problem):
        for b in self._chain:
            if b.can_handle(lp_problem):
                return b
        return None

    def solve_lp(self, lp_problem) -> LPSolutionResult:
        """求解单个 LP 问题"""
        if lp_problem.num_variables == 0:
            # 空 JOIN 的可行零维 LP；HiGHS 不接受空目标向量。
            feasible = all((sense == 'L' and rhs >= 0) or
                           (sense == 'G' and rhs <= 0) or
                           (sense == 'E' and rhs == 0)
                           for sense, rhs in zip(lp_problem.constraint_senses,
                                                 lp_problem.constraint_rhs))
            return LPSolutionResult('optimal' if feasible else 'infeasible',
                                    0.0, [], lp_problem.tau, solver=self.backend_name)
        backend = self._pick_backend(lp_problem)
        if backend is None:
            logger.error(
                f"没有可用的 LP 求解器能处理该问题 "
                f"(变量={lp_problem.num_variables}, 约束={lp_problem.num_constraints})"
            )
            return LPSolutionResult(
                status="error",
                objective_value=0.0,
                solution_values=[0.0] * lp_problem.num_variables,
                tau=lp_problem.tau,
                status_code=-1,
                solver="none",
            )

        result = backend.solve(lp_problem)

        # 当前后端失败且还有后备后端时，自动降级重试
        if result.status in ("error", "unknown"):
            idx = self._chain.index(backend)
            for fallback in self._chain[idx + 1:]:
                if fallback.available:
                    if self.verbose:
                        logger.info(f"{backend.name} 失败，降级到 {fallback.name} 重试")
                    result = fallback.solve(lp_problem)
                    if result.status not in ("error", "unknown"):
                        break

        if self.verbose:
            logger.info(
                f"LP 求解 τ={lp_problem.tau}: solver={result.solver}, "
                f"status={result.status}, obj={result.objective_value:.2f}, "
                f"time={result.solve_time:.3f}s"
            )
        return result

    def _batch_runner(self, lp_problems):
        """仅当模型对象共享不变结构时复用转换，缓存局限于本次调用。"""
        prepared = {}
        for lp in lp_problems:
            backend = self._pick_backend(lp)
            if backend is self._highs and lp.num_variables:
                key = (id(lp.constraint_triplets) if lp.constraint_triplets is not None
                       else id(lp.constraint_matrix), id(lp.variable_bounds),
                       id(lp.objective_coefficients), lp.num_constraints, lp.num_variables)
                if key not in prepared:
                    prepared[key] = self._highs.prepare(lp)
        def solve(lp):
            key = (id(lp.constraint_triplets) if lp.constraint_triplets is not None
                   else id(lp.constraint_matrix), id(lp.variable_bounds),
                   id(lp.objective_coefficients), lp.num_constraints, lp.num_variables)
            if key in prepared and self._pick_backend(lp) is self._highs:
                result = self._highs.solve(lp, prepared=prepared[key])
                if result.status not in ('error', 'unknown'):
                    return result
            return self.solve_lp(lp)
        return solve

    def solve_serial(self, lp_problems: List) -> List[LPSolutionResult]:
        """串行求解，复用同一批阈值的不变稀疏矩阵。"""
        solve = self._batch_runner(lp_problems)
        return [solve(lp) for lp in lp_problems]

    def solve_parallel(self, lp_problems: List,
                       num_workers: Optional[int] = None) -> List[LPSolutionResult]:
        """
        并行求解多个 LP 问题

        注：多进程会重复加载求解器动态库，通常不划算；
        这里默认串行，num_workers>1 时用线程池（HiGHS/CPLEX 都释放 GIL 之外的 C 计算）。
        """
        if not lp_problems:
            return []

        if num_workers is None:
            num_workers = cpu_count()
        num_workers = max(1, min(num_workers, len(lp_problems)))

        if num_workers <= 1 or len(lp_problems) == 1:
            return self.solve_serial(lp_problems)

        try:
            from concurrent.futures import ThreadPoolExecutor
            solve = self._batch_runner(lp_problems)
            with ThreadPoolExecutor(max_workers=num_workers) as pool:
                return list(pool.map(solve, lp_problems))
        except Exception as e:
            logger.warning(f"并行求解失败: {e}，降级为串行")
            return self.solve_serial(lp_problems)


# 向后兼容：旧代码使用 CPLEXSolver 这个名字
CPLEXSolver = LPSolver


if __name__ == "__main__":
    solver = LPSolver(verbose=True)
    print(f"可用后端: {solver.backend_name}")
