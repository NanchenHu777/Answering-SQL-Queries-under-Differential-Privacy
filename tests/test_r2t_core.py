"""R2T 核心算法单元测试。

按算法流水线分层，每个类对应一个组件：

1. `LPBuilder`  —— 敏感度与 τ 网格、LP 构造（目标函数 / 变量界 / 稀疏约束）
2. `LPSolver`   —— CPLEX / HiGHS 后端选择与求解结果
3. `RaceToTop`  —— Laplace 噪声尺度、截断惩罚、竞速选择
4. `R2TEngine`  —— 端到端编排（DS/GS → τ → LP → 竞速）

公式与论文 R2T (SIGMOD'22) 对应：
- τ 序列：τ(j) = 2^j, j = 1..log2(GS)          （式 (4)）
- 噪声尺度：log(GS) · τ / ε                      （式 (7)）
- 偏移项：log(GS) · ln(log(GS)/β) · τ / ε        （式 (7)）
- 输出：max( max_τ Q̃(I,τ), Q(I,0) )              （式 (8)）

这些用例全部走真实实现（不 mock 求解器），在没有任何外部数据库的情况下
即可验证算法正确性。
"""

import math
import itertools

import pytest

from r2t.lp_builder import LPBuilder, LPProblem
from r2t.race_to_top import RaceToTop, RaceToTopAnalytics
from r2t.r2t_engine import R2TEngine, R2TEngineResult
from r2t.cplex_solver import LPSolver


# ---------------------------------------------------------------------------
# 1. LP 构造
# ---------------------------------------------------------------------------
class TestLPBuilder:
    """LPBuilder：敏感度计算与 LP 构造。"""

    def test_lp_structure_and_bounds(self, triangle_connections, triangle_values):
        """LP 目标函数全为 1，变量上界等于对应聚合值。

        约束行数 = 主隐私表（元组集合 {0, 1, 2}）的元组数，
        这里第 0 列是主表，出现在三行中，故有 2 个不同主表元组。
        """
        builder = LPBuilder(triangle_connections, triangle_values, 400.0,
                            primary_column=0)

        assert builder.num_variables == 3
        assert builder.num_primary_tuples == 2

        lp = builder.build_lp(100.0)

        assert lp.num_variables == 3
        assert lp.num_constraints == 2
        assert lp.objective_coefficients == [1.0, 1.0, 1.0]
        assert lp.variable_bounds == [(0.0, 100.0), (0.0, 150.0), (0.0, 200.0)]
        assert lp.constraint_rhs == [100.0, 100.0]
        assert lp.constraint_senses == "LL"
        assert lp.tau == 100.0

    def test_sparse_constraints_match_connections(self, triangle_connections,
                                                  triangle_values):
        """稀疏约束的 (行, 列) 与 connections 一一对应。

        主表为第 0 列：第 0、1 行引用主键 0，第 2 行引用主键 1，
        所以有两行约束，变量 0、1 属于第 0 行，变量 2 属于第 1 行。
        """
        builder = LPBuilder(triangle_connections, triangle_values, 400.0,
                            primary_column=0)
        rows, cols, vals = builder.build_lp(10.0).to_sparse_format()

        assert len(rows) == len(cols) == len(vals) == 3
        assert set(zip(rows, cols)) == {(0, 0), (0, 1), (1, 2)}
        assert all(v == 1.0 for v in vals)

    def test_constraints_only_on_primary_relation(self):
        """论文式 (11)：约束只加在主隐私表 R_P 的元组上。

        三角连接的每一行都引用了主表元组 0，所以主表只有 1 个元组，
        约束行数应为 1（而不是所有 entity 的数量 3）。
        """
        connections = [[0, 1], [0, 2], [0, 3]]
        values = [10.0, 20.0, 30.0]

        builder = LPBuilder(connections, values, 128.0, primary_column=0)
        lp = builder.build_lp(5.0)

        assert builder.num_primary_tuples == 1
        assert lp.num_constraints == 1
        assert lp.constraint_rhs == [5.0]
        assert lp.constraint_senses == "L"

        rows, cols, _ = lp.to_sparse_format()
        assert set(zip(rows, cols)) == {(0, 0), (0, 1), (0, 2)}

    def test_downward_sensitivity_is_max_primary_entity_weight(
            self, triangle_connections, triangle_values):
        """DS = 主表中单个元组参与的所有记录权重之和的最大值。

        主表为第 0 列时，entity 0 出现在第 0、1 行 → 100+150 = 250。
        """
        builder = LPBuilder(triangle_connections, triangle_values, 400.0,
                            primary_column=0)

        assert builder.compute_downward_sensitivity() == 250.0

    def test_tau_grid_is_powers_of_two(self, triangle_connections,
                                       triangle_values):
        """论文 τ(j) = 2^j, j = 1..log2(GS)。"""
        builder = LPBuilder(triangle_connections, triangle_values, 400.0)
        taus = builder.generate_tau_values()

        assert taus == pytest.approx([2.0, 4.0, 8.0, 16.0, 32.0, 64.0,
                                      128.0, 256.0, 512.0])
        assert all(taus[i] < taus[i + 1] for i in range(len(taus) - 1))
        assert all(abs(math.log2(t) - round(math.log2(t))) < 1e-9 for t in taus)

    def test_lp_cache_reuses_object(self, triangle_connections, triangle_values):
        """同一 τ 重复构造应命中缓存（避免重复建模）。"""
        builder = LPBuilder(triangle_connections, triangle_values, 400.0)

        assert builder.build_lp(30.25) is builder.build_lp(30.25)

    def test_length_mismatch_raises(self, triangle_connections):
        """connections 与聚合值长度不一致必须报错。"""
        with pytest.raises(ValueError):
            LPBuilder(triangle_connections, [1.0], 400.0)


class TestMultiplePrimaryTuples:
    """论文 Section 6：约束必须覆盖每个被引用的物理主隐私元组。"""

    def solve(self, edges, tau, weights=None):
        builder = LPBuilder(edges, weights or [1.0] * len(edges), 256.0,
                            primary_columns=[0, 1])
        result = LPSolver(backend="highs").solve_lp(builder.build_lp(tau))
        assert result.status == "optimal"
        return result.objective_value

    def test_four_clique_caps_both_endpoints(self):
        edges = list(itertools.combinations(range(4), 2))
        builder = LPBuilder(edges, [1.0] * 6, 256, primary_columns=[0, 1])
        lp = builder.build_lp(2)
        assert lp.num_constraints == 4
        assert len(lp.to_sparse_format()[0]) == 12
        assert self.solve(edges, 2) == pytest.approx(4)

    def test_repeated_physical_tuple_is_counted_once(self):
        builder = LPBuilder([[7, 7], [7, 8]], [2.0, 3.0], 256,
                            primary_columns=[0, 1])
        assert builder.num_primary_tuples == 2
        assert builder.compute_downward_sensitivity() == 5
        assert len(builder.build_lp(2).to_sparse_format()[0]) == 3
        assert self.solve([[7, 7]], 2, [3.0]) == pytest.approx(2)

    def test_missing_primary_column_is_rejected(self):
        with pytest.raises(ValueError, match="缺少"):
            LPBuilder([[1]], [1.0], 256, primary_columns=[0, 1])

    def test_paper_example_6_2(self):
        edges = []
        next_node = 0
        for size in (3, 4):
            for _ in range(1000):
                nodes = range(next_node, next_node + size)
                edges.extend(itertools.combinations(nodes, 2))
                next_node += size
        for degree, count in ((8, 100), (16, 10), (32, 1)):
            for _ in range(count):
                center = next_node
                edges.extend((center, leaf) for leaf in
                             range(center + 1, center + degree + 1))
                next_node += degree + 1
        assert next_node == 8103
        assert len(edges) == 9992
        for tau, expected in ((2, 7222), (4, 9444), (8, 9888),
                              (16, 9976), (32, 9992)):
            assert self.solve(edges, tau) == pytest.approx(expected)

    @pytest.mark.parametrize("tau", [0.5, 1.0, 2.0])
    def test_all_four_node_graphs_and_down_neighbors(self, tau):
        possible = list(itertools.combinations(range(4), 2))
        # 穷举 63 个非空图，逐个删除节点及其所有关联边。
        for mask in range(1, 1 << len(possible)):
            edges = [edge for i, edge in enumerate(possible) if mask & (1 << i)]
            original = self.solve(edges, tau)
            for node in range(4):
                remaining = [edge for edge in edges if node not in edge]
                neighbor = self.solve(remaining, tau) if remaining else 0.0
                assert 0 <= original - neighbor + 1e-8
                assert original - neighbor <= tau + 1e-8


# ---------------------------------------------------------------------------
# 2. LP 求解
# ---------------------------------------------------------------------------
class TestLPSolver:
    """LPSolver：后端解析与求解正确性。"""

    @pytest.fixture
    def solver(self):
        solver = LPSolver(verbose=False)
        if not solver.available:
            pytest.skip("没有可用的 LP 求解后端（cplex / scipy）")
        return solver

    def test_backend_name_is_known(self, solver):
        """后端名必须是 cplex / highs 之一。"""
        assert solver.backend_name in ("cplex", "highs")

    def test_empty_join_is_zero_dimensional_optimum(self):
        solver = LPSolver(backend="highs")
        problems = LPBuilder([], [], 8.).build_lp_batch([2., 4., 8.])
        for result in solver.solve_parallel(problems, 2):
            assert result.status == 'optimal'
            assert result.objective_value == 0.
            assert result.solution_values == []

    def test_solve_small_lp(self, solver):
        """求解一个手写 LP：max x+2y, x+y<=15, 2x+y<=20 → 最优值 25。"""
        lp = LPProblem(
            num_variables=2,
            num_constraints=2,
            objective_coefficients=[1.0, 2.0],
            variable_bounds=[(0.0, 10.0), (0.0, 10.0)],
            constraint_matrix=[[1.0, 1.0], [2.0, 1.0]],
            constraint_rhs=[15.0, 20.0],
            constraint_senses="LL",
            tau=1.0,
        )

        result = solver.solve_lp(lp)

        assert result.status == "optimal"
        assert result.objective_value == pytest.approx(25.0, rel=1e-6)
        assert result.solution_values == pytest.approx([5.0, 10.0], rel=1e-6)

    def test_highs_shared_matrix_parallel_matches_independent_solves(self, monkeypatch):
        solver = LPSolver(backend="highs")
        builder = LPBuilder([[0, 10], [0, 11], [1, 10]],
                            [9., 5., 7.], 32., primary_columns=[0, 1])
        problems = builder.build_lp_batch([2., 4., 8., 16.])
        expected = [solver.solve_lp(lp).objective_value for lp in problems]
        calls = []
        original = solver._highs.prepare
        def prepare(lp):
            calls.append(lp.tau)
            return original(lp)
        monkeypatch.setattr(solver._highs, "prepare", prepare)
        results = solver.solve_parallel(problems, 2)
        assert all(result.status == "optimal" for result in results)
        assert [r.objective_value for r in results] == pytest.approx(expected)
        assert len(calls) == 1
        # RHS may change between calls; only immutable model structure is reused.
        problems[0].constraint_rhs = [0.] * problems[0].num_constraints
        assert solver.solve_serial(problems)[0].objective_value == pytest.approx(0.)

    def test_large_tau_is_not_truncated(self, solver, triangle_connections,
                                        triangle_values):
        """τ ≥ DS 时约束不起作用，LP 值等于真实结果 450。"""
        builder = LPBuilder(triangle_connections, triangle_values, 400.0)

        result = solver.solve_lp(builder.build_lp(1000.0))

        assert result.status == "optimal"
        assert result.objective_value == pytest.approx(450.0, rel=1e-6)

    def test_small_tau_truncates_to_tau(self, solver, triangle_connections,
                                        triangle_values):
        """τ 很小时每个主表元组的份额被压到 τ，LP 值随 τ 单调。"""
        builder = LPBuilder(triangle_connections, triangle_values, 400.0)

        small = solver.solve_lp(builder.build_lp(10.0)).objective_value
        large = solver.solve_lp(builder.build_lp(1000.0)).objective_value

        assert small <= 3 * 10.0 + 1e-6  # 3 个主表元组，每个最多 τ
        assert small < large

    def test_solve_serial_batch(self, solver, triangle_connections, triangle_values):
        """批量串行求解返回与输入一一对应的结果。"""
        builder = LPBuilder(triangle_connections, triangle_values, 400.0)
        taus = builder.generate_tau_values()
        problems = builder.build_lp_batch(taus)

        results = solver.solve_serial(problems)

        assert len(results) == len(problems)
        assert [r.tau for r in results] == taus
        assert all(r.status == "optimal" for r in results)


# ---------------------------------------------------------------------------
# 3. 竞速机制
# ---------------------------------------------------------------------------
class TestRaceToTop:
    """RaceToTop：噪声尺度、惩罚项与选择逻辑。"""

    def test_noise_scale_matches_paper_formula(self, triangle_connections,
                                                triangle_values):
        """噪声尺度 = log(GS) · τ / ε（Laplace 的平均绝对偏差等于尺度）。

        这是 DP 保证的关键：若尺度退化成常数，机制不再满足 ε-差分隐私。
        """
        race = RaceToTop(triangle_connections, triangle_values,
                         epsilon=0.8, beta=0.1, global_sensitivity=256.0)

        assert race.log_gs == 8.0  # log2(256)

        tau = 100.0
        expected = race.log_gs * tau / 0.8
        samples = [race.compute_laplace_noise(tau=tau, epsilon=0.8)
                   for _ in range(4000)]
        empirical = sum(abs(s) for s in samples) / len(samples)

        assert abs(empirical - expected) / expected < 0.1

    def test_penalty_formula_matches_paper(self, triangle_connections,
                                           triangle_values):
        """偏移项 = log(GS) · ln(log(GS)/β) · τ / ε，且随 τ 线性增长。"""
        race = RaceToTop(triangle_connections, triangle_values,
                         epsilon=0.8, beta=0.1, global_sensitivity=256.0)

        log_gs = race.log_gs
        expected = log_gs * math.log(log_gs / 0.1) * 100.0 / 0.8
        assert race.compute_penalty(tau=100.0) == pytest.approx(expected)

        assert (race.compute_penalty(tau=200.0)
                > race.compute_penalty(tau=100.0))

    def test_output_is_clipped_at_zero(self, triangle_connections,
                                       triangle_values):
        """论文式 (8)：输出包含 Q(I, 0) = 0，因此结果不会小于 0。"""
        race = RaceToTop(triangle_connections, triangle_values,
                         epsilon=0.8, beta=0.1, global_sensitivity=256.0)

        result = race.race_to_top({2.0: 0.0})

        assert result.noisy_result >= 0.0

    def test_selects_highest_adjusted_result(self, triangle_connections,
                                             triangle_values, monkeypatch):
        """去掉噪声后，竞速应选择「LP 值 − 偏移」最大的 τ。"""
        race = RaceToTop(triangle_connections, triangle_values,
                         epsilon=0.8, beta=0.1, global_sensitivity=256.0)
        monkeypatch.setattr(race, "compute_laplace_noise", lambda *a, **k: 0.0)

        lp_results = {2.0: 200.0, 4.0: 350.0, 8.0: 400.0, 16.0: 450.0}
        result = race.race_to_top(lp_results)

        expected_tau = max(lp_results, key=lambda t: lp_results[t]
                           - race.compute_penalty(t))
        assert result.selected_tau == expected_tau
        assert result.noisy_result == pytest.approx(
            lp_results[expected_tau] - race.compute_penalty(expected_tau))

    def test_empty_lp_results_raises(self, triangle_connections, triangle_values):
        """没有 LP 结果时竞速必须报错，而不是返回静默值。"""
        race = RaceToTop(triangle_connections, triangle_values)

        with pytest.raises(ValueError):
            race.race_to_top({})

    def test_analytics_summary(self, triangle_connections, triangle_values):
        """统计分析工具输出均值等汇总字段。"""
        race = RaceToTop(triangle_connections, triangle_values)
        result = race.race_to_top({2.0: 200.0, 4.0: 350.0})

        stats = RaceToTopAnalytics.analyze_race_results([result])

        assert "mean_noisy_result" in stats


# ---------------------------------------------------------------------------
# 4. 引擎编排
# ---------------------------------------------------------------------------
class TestR2TEngine:
    """R2TEngine：从敏感度到 DP 答案的完整编排。"""

    def test_gs_is_public_parameter_not_derived_from_data(
            self, triangle_connections, triangle_values):
        """GS 必须是外部给定的公开参数，不能由数据推出。

        论文中 GS 决定 τ 序列长度与噪声尺度；若由数据推出，τ 的取值
        就会泄露数据，破坏 DP 保证。
        """
        gs = 256.0
        engine = R2TEngine(triangle_connections, triangle_values,
                           epsilon=0.8, beta=0.1, global_sensitivity=gs)

        ds, computed_gs = engine.compute_sensitivity()

        assert computed_gs == gs
        assert ds == 250.0
        # τ 的个数只由 GS 决定
        assert len(engine.lp_builder.generate_tau_values()) == 8

    def test_run_returns_structured_result(self, triangle_connections,
                                           triangle_values):
        """单次运行返回完整结果对象，且 DP 值非负。"""
        engine = R2TEngine(triangle_connections, triangle_values,
                           epsilon=0.8, beta=0.1, global_sensitivity=256.0)

        result = engine.run(verbose=False)

        assert isinstance(result, R2TEngineResult)
        assert result.true_result == pytest.approx(450.0)
        assert result.num_lp_solved == 8
        assert result.dp_result >= 0
        assert result.total_execution_time > 0
        assert result.solver in ("cplex", "highs")
        assert len(result.tau_values) == 8

    def test_more_epsilon_means_smaller_penalty(self, triangle_connections,
                                                triangle_values):
        """ε 越大，同等 τ 的噪声与惩罚越小（隐私越弱、精度越高）。"""
        strict = RaceToTop(triangle_connections, triangle_values, epsilon=0.8,
                           global_sensitivity=256.0)
        loose = RaceToTop(triangle_connections, triangle_values, epsilon=5.0,
                          global_sensitivity=256.0)

        assert loose.compute_penalty(100.0) < strict.compute_penalty(100.0)

    def test_invalid_input_raises(self, triangle_connections):
        """connections 与聚合值长度不一致必须报错。"""
        with pytest.raises(ValueError):
            R2TEngine(triangle_connections, [1.0, 2.0])
