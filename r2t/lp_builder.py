"""
LP (Linear Programming) 构造模块

对应论文 R2T (SIGMOD'22) Section 6, Lemma 6.1。

LP 形式（对 SJA 查询，即 SELECT-JOIN-AGGREGATE）
---------------------------------------------------
给定实例 I、连接结果 J(I) = {q_1, ..., q_|J(I)|}，以及主隐私表 R_P
（primary private relation），对每个阈值 τ 定义：

    maximize   Q(I, τ) = Σ_{k ∈ [|J(I)|]} u_k
    subject to Σ_{k ∈ C_j(I)} u_k ≤ τ,   j ∈ [|I(R_P)|]      (截断约束)
               0 ≤ u_k ≤ ψ(q_k),          k ∈ [|J(I)|]         (变量界)

其中：
- `u_k`     分配给第 k 个连接结果的权重；
- `ψ(q_k)`  第 k 个连接结果对聚合值的贡献（SUM 时为该行的聚合值；
             COUNT 时为 1.0）；
- `C_j(I)`  引用了主表第 j 个元组的所有连接结果的下标集合。

关键点
------
1. 约束 **只针对主隐私表 R_P**（论文式 (11) 与 Lemma 6.1）。
   必须覆盖每个连接结果引用的所有主隐私元组，包括同表的不同别名，
   以及 Section 8 中不同主隐私表的元组。公共表和次级隐私表的元组
   不单独产生约束行。
2. `ψ(q_k)` 必须有已知上界，且非负。这是敏感度分析的前提。
3. 当 τ ≥ τ*(I) 时，LP 的最优值等于真实答案 Q(I)。

结构复用
--------
不同 τ 之间的 LP **只有约束右侧值 (rhs) 不同**，目标函数、变量界、稀疏约束
矩阵（triplets）完全相同。本模块把这些与 τ 无关的部分在构造时算一次
（`_shared_structure`），每个 τ 只生成一份轻量的 `LPProblem` 视图，
避免为每个阈值重复重建 triplets / objective / bounds。
"""

import math
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class LPProblem:
    """LP问题的数据结构"""
    num_variables: int              # 变量数（对应JOIN结果数）
    num_constraints: int            # 约束数（对应主隐私表的元组数）
    objective_coefficients: List[float]  # 目标函数系数
    variable_bounds: List[Tuple[float, float]]  # 变量上下界
    constraint_matrix: Optional[List[List[float]]]  # 约束矩阵（稠密，可空）
    constraint_rhs: List[float]     # 约束右侧值
    constraint_senses: str          # 约束方向 ('L'=<=, 'E'==, 'G'>=)
    tau: float                      # 阈值参数
    # 稀疏格式 (row_indices, col_indices, values)，大规模问题用这个避免稠密矩阵爆内存
    constraint_triplets: Optional[Tuple[List[int], List[int], List[float]]] = None

    def to_sparse_format(self) -> Tuple[List[int], List[int], List[float]]:
        """
        将约束矩阵转换为稀疏格式 (row_indices, col_indices, values)

        Returns:
            (row_indices, col_indices, values) - CPLEX接受的稀疏格式
        """
        if self.constraint_triplets is not None:
            return self.constraint_triplets

        rows, cols, vals = [], [], []
        for i, row in enumerate(self.constraint_matrix or []):
            for j, val in enumerate(row):
                if val != 0:
                    rows.append(i)
                    cols.append(j)
                    vals.append(val)
        return rows, cols, vals


@dataclass
class SharedLPStructure:
    """与 τ 无关的 LP 结构（跨阈值共享，只构造一次）。

    包含：
    - `objective_coefficients` : 目标函数系数（max Σ u_k，全 1）
    - `variable_bounds`        : 变量上下界 [0, ψ(q_k)]
    - `constraint_triplets`    : 稀疏约束矩阵 (rows, cols, vals)
    - `row_entities`           : 每条约束行对应的主隐私元组 id
    - `entity_to_row`          : 主隐私元组 id -> 约束行下标
    - `column_entities`        : 每个变量覆盖到的主隐私元组 id 列表
    - `entity_contributions`   : 每个主隐私元组的 ψ 总贡献 {entity: Σψ}
    - `column_contributions`   : 按主隐私列分组的贡献 {column: {entity: Σψ}}
    - `column_row_of`          : {column: {列内实体 id: 约束行下标}}
    - `column_variables`       : {column: 该列触及的变量下标集合}
    """
    objective_coefficients: List[float]
    variable_bounds: List[Tuple[float, float]]
    constraint_triplets: Tuple[List[int], List[int], List[float]]
    row_entities: List[int]
    entity_to_row: Dict[int, int]
    column_entities: List[Tuple[int, ...]]
    entity_contributions: Dict[int, float]
    column_contributions: Dict[int, Dict[int, float]]
    column_row_of: Dict[int, Dict[int, int]]
    column_variables: Dict[int, set]
    num_variables: int
    num_constraints: int

    @property
    def total_weight(self) -> float:
        """所有变量上界之和（最平凡的上界）。"""
        return math.fsum(ub for _, ub in self.variable_bounds)


class LPBuilder:
    """LP问题构造器"""

    def __init__(self,
                 connections: List[List[int]],
                 aggregation_values: List[float],
                 global_sensitivity: float,
                 primary_column: int = 0,
                 primary_columns: Optional[List[int]] = None):
        """
        初始化LP构造器

        Args:
            connections: JOIN关系 [[e1, e2, ...], ...]
                每个元素是该 join 结果引用到的 entity id。
                **每个元素的第 `primary_column` 列必须是主隐私表的主键**，
                约束只加在这些列上（论文式 (11) 的 C_j(I)）。
            aggregation_values: 聚合值 [v1, v2, ...]（即 ψ(q_k)）
            global_sensitivity: 全局敏感度 GS（公开参数，不是从数据算出来的）
            primary_column: 单列调用的兼容参数，默认第 0 列
            primary_columns: 所有主隐私元组的列下标（优先于 primary_column）。
                同一物理元组在不同别名列中必须使用相同 entity id；
                不同物理表的元组必须使用不同 id。同一行内重复 id 只计一次。
        """
        self.connections = connections
        self.aggregation_values = aggregation_values
        self.global_sensitivity = global_sensitivity
        self.primary_column = primary_column
        self.primary_columns = tuple(dict.fromkeys(
            [primary_column] if primary_columns is None else primary_columns))
        if not self.primary_columns or any(
                not isinstance(col, int) or col < 0 for col in self.primary_columns):
            raise ValueError("primary_columns 必须包含非负整数列下标")
        if any(col >= len(conn) for conn in connections
               for col in self.primary_columns):
            raise ValueError("连接结果缺少指定的主隐私列")

        # 验证输入
        if len(connections) != len(aggregation_values):
            raise ValueError("connections和aggregation_values长度不匹配")

        # 主隐私表的元组数（= 约束行数）
        self.num_primary_tuples = self._count_primary_tuples()
        self.num_variables = len(connections)

        # 与 τ 无关的 LP 结构：只构造一次，所有 τ 共享
        self._shared = self._build_shared_structure()

        # 缓存已构造的LP问题
        self._lp_cache: Dict[float, LPProblem] = {}

    def _count_primary_tuples(self) -> int:
        """统计主隐私表中不同元组的数量（约束行数）"""
        if not self.connections:
            return 0
        return len({entity for conn in self.connections
                    for entity in self.primary_entities(conn)})

    def primary_entities(self, connection):
        """同一物理元组经多个别名出现时，每个连接结果只计入一次。"""
        return dict.fromkeys(connection[col] for col in self.primary_columns)

    def _build_shared_structure(self) -> SharedLPStructure:
        """构造与 τ 无关的 LP 结构（目标 / 变量界 / 稀疏约束）。

        该结果对所有 τ 完全相同，因此在 `__init__` 里算一次即可；
        `build_lp` 只按 τ 填入 rhs，共享同一份 triplets / objective / bounds。
        """
        # 1. 目标函数系数全为 1（max Σ u_k）
        obj_coeffs = [1.0] * self.num_variables

        # 2. 变量界 [0, ψ(q_k)]
        var_bounds = [(0.0, agg_val) for agg_val in self.aggregation_values]

        # 3. 构造稀疏约束
        #    行 = 主隐私表元组的稠密下标，列 = 变量下标
        #    对所有指定主隐私列的物理元组建行（论文 C_j(I)）
        primary_index: Dict[int, int] = {}
        rows, cols, vals = [], [], []
        row_entities: List[int] = []
        column_entities: List[Tuple[int, ...]] = []
        entity_contributions: Dict[int, float] = {}
        column_contributions: Dict[int, Dict[int, float]] = {
            col: {} for col in self.primary_columns}
        # 每列的分组 → 约束行下标的映射。
        # 列内出现的是该列的局部实体 id；同一物理元组经多别名出现时
        # 各别名列共享同一个 id，因此必须记录"该列的这个 id 对应哪一行"，
        # 不能用全局 entity_to_row 反查（不同表的同名 id 会混淆）。
        column_row_of: Dict[int, Dict[int, int]] = {
            col: {} for col in self.primary_columns}
        # 每列覆盖的变量集合（该列的实体行所触及的变量）
        column_vars: Dict[int, set] = {col: set() for col in self.primary_columns}

        for var_idx, connection in enumerate(self.connections):
            agg_value = self.aggregation_values[var_idx]
            seen = set()
            per_column: List[Tuple[int, ...]] = []
            for col in self.primary_columns:
                entity = connection[col]
                # 同一物理元组经多个别名出现时只建一次约束行；
                # 但按列分组的贡献仍按列分别累计（分组上界是放松的合法上界）。
                if entity not in seen:
                    if entity not in primary_index:
                        primary_index[entity] = len(primary_index)
                        row_entities.append(entity)
                    rows.append(primary_index[entity])
                    cols.append(var_idx)
                    vals.append(1.0)
                    seen.add(entity)
                    entity_contributions[entity] = (
                        entity_contributions.get(entity, 0.0) + agg_value
                    )
                per_column.append(entity)
                bucket = column_contributions[col]
                bucket[entity] = bucket.get(entity, 0.0) + agg_value
                # 该列的这个 id 映射到哪一行（别名共享同一 id → 同一行）
                column_row_of[col][entity] = primary_index[entity]
                column_vars[col].add(var_idx)
            column_entities.append(tuple(per_column))

        return SharedLPStructure(
            objective_coefficients=obj_coeffs,
            variable_bounds=var_bounds,
            constraint_triplets=(rows, cols, vals),
            row_entities=row_entities,
            entity_to_row={entity: idx for entity, idx in primary_index.items()},
            column_entities=column_entities,
            entity_contributions=entity_contributions,
            column_contributions=column_contributions,
            column_row_of=column_row_of,
            column_variables=column_vars,
            num_variables=self.num_variables,
            num_constraints=len(primary_index),
        )

    @property
    def shared_structure(self) -> SharedLPStructure:
        """与 τ 无关的 LP 结构（跨阈值共享）。

        上界预计算等只读场景可直接复用，避免重复解析稀疏矩阵。
        """
        return self._shared

    def _compute_num_entities(self) -> int:
        """所有列上的不同 entity 总数（诊断用）"""
        if not self.connections:
            return 0
        all_entities = set()
        for conn in self.connections:
            all_entities.update(conn)
        return max(all_entities) + 1 if all_entities else 0

    def compute_downward_sensitivity(self) -> float:
        """
        计算向下敏感性 (DS)

        DS = max_{t ∈ I(R_P)} S_Q(I, t)
          = max_{t ∈ I(R_P)} Σ_{k : q_k 引用 t} ψ(q_k)

        即：删除主隐私表中贡献最大的一个元组时，查询答案的最大变化量。
        这是论文中 D_S_Q(I)，用于事后分析误差（不参与 τ 的选择）。

        Returns:
            DS值
        """
        primary_sensitivity: Dict[int, float] = {}

        for conn_idx, connection in enumerate(self.connections):
            agg_value = self.aggregation_values[conn_idx]
            for entity in self.primary_entities(connection):
                primary_sensitivity[entity] = (
                    primary_sensitivity.get(entity, 0.0) + agg_value
                )

        if not primary_sensitivity:
            return 1.0

        return max(primary_sensitivity.values())

    def generate_tau_values(self, base: float = 2.0) -> List[float]:
        """
        生成 τ 列表（论文式 (4)/(5)）

        论文取 τ(j) = 2^j, j = 1, ..., log2(GS)，
        非 2 的幂上界向上取整：最后一个阈值 >= GS，候选数 L=ceil(log2(GS))。

        Args:
            base: 底数（论文用 2）

        Returns:
            τ值列表
        """
        if self.global_sensitivity <= 0:
            return [1.0]

        if not math.isfinite(base) or base <= 1:
            raise ValueError("base 必须是大于 1 的有限数")
        max_i = max(1, int(math.ceil(math.log(self.global_sensitivity, base))))
        tau_values = [math.pow(base, j) for j in range(1, max_i + 1)]

        return tau_values

    def build_lp(self, tau: float) -> LPProblem:
        """
        构造单个LP问题（论文 Section 6）

        maximize: Σ u_k
        subject to:
            Σ_{k ∈ C_j} u_k ≤ τ   （j 遍历主隐私表的元组）
            0 ≤ u_k ≤ ψ(q_k)

        Args:
            tau: 阈值参数

        Returns:
            LPProblem对象
        """
        # 检查缓存
        if tau in self._lp_cache:
            return self._lp_cache[tau]

        # 与 τ 无关的部分直接复用共享结构（不重建 triplets / objective / bounds）
        shared = self._shared
        num_constraints = shared.num_constraints

        # 约束右侧值 (每个主表元组的阈值都是 τ)
        constraint_rhs = [tau] * num_constraints

        # 约束方向 (所有约束都是 <=)
        constraint_senses = "L" * num_constraints

        lp_problem = LPProblem(
            num_variables=shared.num_variables,
            num_constraints=num_constraints,
            objective_coefficients=shared.objective_coefficients,
            variable_bounds=shared.variable_bounds,
            constraint_matrix=None,
            constraint_rhs=constraint_rhs,
            constraint_senses=constraint_senses,
            tau=tau,
            constraint_triplets=shared.constraint_triplets,
        )

        # 缓存
        self._lp_cache[tau] = lp_problem

        return lp_problem

    def build_lp_batch(self, tau_values: List[float]) -> List[LPProblem]:
        """
        批量构造多个LP问题

        Args:
            tau_values: τ值列表

        Returns:
            LPProblem对象列表
        """
        return [self.build_lp(tau) for tau in tau_values]


if __name__ == "__main__":
    # 测试
    connections = [[0, 1], [0, 2], [1, 2]]
    agg_values = [100.0, 150.0, 200.0]
    gs = 400.0

    builder = LPBuilder(connections, agg_values, gs)

    print("✓ LP Builder initialized")
    print(f"  Primary tuples: {builder.num_primary_tuples}")
    print(f"  DS: {builder.compute_downward_sensitivity()}")
    print(f"  τ values: {builder.generate_tau_values()}")

    lp = builder.build_lp(2.0)
    print(f"✓ LP constructed for τ=2.0")
    print(f"  Variables: {lp.num_variables}, Constraints: {lp.num_constraints}")
