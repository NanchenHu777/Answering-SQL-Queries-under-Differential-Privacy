"""有界目标（bounded target）机制的单元测试。

覆盖 `R2TEngine.run_bounded` 与 `BoundedTargetResult`：

1. **空 JOIN**          —— 零维 LP 的最优值必须为 0
2. **参数校验**         —— 非法 τ / noise 必须在求解前报错
3. **单实体闭式**       —— 单一主实体时 Q(I, τ) = min(Q(I), τ)
4. **敏感度枚举**       —— 删除任一主实体后 LP 最优值的变化 ≤ τ
5. **噪声尺度校验**     —— 尺度 = τ/ε（不是 log2(GS)·τ/ε）
6. **无偏恢复**         —— 无噪声时 dp_result 精确等于 Q(I, τ)
7. **别名去重 / 多主实体** —— 自连接别名只计一次；Q5 多主实体保持
8. **字段语义**         —— original/bounded/bias 三者的确切含义

字段语义（务必与实现一致）
------------------------
- `original_result`   = **原始（未截断）查询真值** Q(I) = Σ ψ(q_k)，
                        与 τ 无关，**不是** LP 值；
- `bounded_result`    = **有界目标** Q(I, τ)，即截断 LP 的最优值；
- `truncation_bias`   = original_result − bounded_result
                        （真实反映截断造成的下偏；τ 足够大时为 0）；
- `dp_result`         = bounded_result + noise，是**唯一的 DP 输出**。

⚠️ 断言 LP 值时必须用 `bounded_result`，用 `original_result` 会把
   「未截断真值」误当成「截断 LP 值」而掩盖真实的截断偏差。

机制与论文竞速机制的关键差异（用例显式断言）：
- 不减 R2T 偏移惩罚项；
- 不 clip（结果可以为负）；
- 不消耗 R2T 的 τ 序列预算（GS 不参与噪声尺度）。
"""

import math

import pytest

from r2t import BoundedTargetResult, R2TEngine
from r2t.lp_builder import LPBuilder
from r2t.cplex_solver import LPSolver


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------
def solve_lp(connections, values, tau, primary_columns=None, gs=1024.0):
    """直接求 Q(I, τ)：与 run_bounded 使用同一套 LPBuilder 逻辑。

    这是**截断 LP 的最优值**，对应结果对象的 `bounded_result`，
    不是未截断的原始真值 Q(I)。
    """
    builder = LPBuilder(connections, values, gs,
                        primary_columns=primary_columns)
    result = LPSolver(backend="highs").solve_lp(builder.build_lp(tau))
    assert result.status == "optimal"
    return result.objective_value


def true_total(values):
    """未截断的原始真值 Q(I) = Σ ψ(q_k)，对应 `original_result`。"""
    return sum(values)


# ---------------------------------------------------------------------------
# 1. 空 JOIN
# ---------------------------------------------------------------------------
class TestEmptyJoin:
    """空 JOIN 结果集：真值与 LP 最优值都是 0。"""

    def test_empty_join_returns_zero_target(self):
        engine = R2TEngine([], [], epsilon=1.0, global_sensitivity=8.0)

        result = engine.run_bounded(tau=4.0, noise=0.0)

        assert isinstance(result, BoundedTargetResult)
        assert result.original_result == pytest.approx(0.0)
        assert result.bounded_result == pytest.approx(0.0)
        assert result.dp_result == pytest.approx(0.0)
        assert result.truncation_bias == pytest.approx(0.0)

    def test_empty_join_with_noise_is_pure_noise(self):
        engine = R2TEngine([], [], epsilon=1.0, global_sensitivity=8.0)

        result = engine.run_bounded(tau=4.0, noise=1.5)

        assert result.original_result == pytest.approx(0.0)
        assert result.bounded_result == pytest.approx(0.0)
        assert result.dp_result == pytest.approx(1.5)
        assert result.noise_added == pytest.approx(1.5)
        assert result.noise_scale == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# 2. 参数校验（必须在求解前）
# ---------------------------------------------------------------------------
class TestParameterValidation:
    """τ 与 noise 的合法性必须在求解前校验。"""

    @pytest.mark.parametrize("bad_tau", [0.0, -1.0, float("nan"),
                                        float("inf"), float("-inf")])
    def test_invalid_tau_raises_before_solving(self, bad_tau):
        engine = R2TEngine([[0, 1]], [10.0], epsilon=1.0,
                            global_sensitivity=32.0)

        with pytest.raises(ValueError, match="tau"):
            engine.run_bounded(tau=bad_tau)

    def test_non_numeric_tau_raises(self):
        engine = R2TEngine([[0, 1]], [10.0], epsilon=1.0,
                            global_sensitivity=32.0)

        with pytest.raises(ValueError, match="tau"):
            engine.run_bounded(tau="4.0")

    @pytest.mark.parametrize("bad_noise", [float("nan"), float("inf"),
                                           float("-inf")])
    def test_non_finite_noise_raises(self, bad_noise):
        engine = R2TEngine([[0, 1]], [10.0], epsilon=1.0,
                            global_sensitivity=32.0)

        with pytest.raises(ValueError, match="noise"):
            engine.run_bounded(tau=4.0, noise=bad_noise)

    def test_invalid_tau_does_not_build_lp(self):
        """参数非法时不得留下已构造的 LPBuilder（未进入求解阶段）。"""
        engine = R2TEngine([[0, 1]], [10.0], epsilon=1.0,
                            global_sensitivity=32.0)

        with pytest.raises(ValueError):
            engine.run_bounded(tau=-1.0)

        assert engine.lp_builder is None


# ---------------------------------------------------------------------------
# 3. 单实体闭式解
# ---------------------------------------------------------------------------
class TestSingleEntityClosedForm:
    """单一主实体时截断 LP 有闭式解 Q(I, τ) = min(Q(I), τ)。"""

    def test_single_primary_entity_closed_form(self):
        """一个主实体、3 条引用它的 join 行。

        Q(I) = 10 + 20 + 30 = 60；截断后每个主实体最多拿 τ，
        故 Q(I, τ) = min(60, τ)。
        """
        connections = [[0, 1], [0, 2], [0, 3]]
        values = [10.0, 20.0, 30.0]
        engine = R2TEngine(connections, values, epsilon=1.0,
                            global_sensitivity=128.0)

        for tau in (5.0, 25.0, 60.0, 100.0):
            result = engine.run_bounded(tau=tau, noise=0.0)
            # 有界目标 = 截断 LP 最优值
            assert result.bounded_result == pytest.approx(min(60.0, tau))
            # 原始真值与 τ 无关，恒为 60
            assert result.original_result == pytest.approx(60.0)
            assert result.dp_result == pytest.approx(min(60.0, tau))

    def test_single_entity_truncation_bias_is_reported(self):
        """truncation_bias = original − bounded，截断生效时为正。"""
        connections = [[0, 1], [0, 2]]
        values = [10.0, 20.0]
        engine = R2TEngine(connections, values, epsilon=1.0,
                            global_sensitivity=64.0)

        result = engine.run_bounded(tau=5.0, noise=0.0)

        # 真值 30，截断后 5 ⇒ 偏差 25
        assert result.original_result == pytest.approx(30.0)
        assert result.bounded_result == pytest.approx(5.0)
        assert result.truncation_bias == pytest.approx(25.0)

    def test_no_truncation_yields_zero_bias(self):
        """τ 足够大（≥ 真值）时不发生截断，偏差为 0。"""
        connections = [[0, 1], [0, 2]]
        values = [10.0, 20.0]
        engine = R2TEngine(connections, values, epsilon=1.0,
                            global_sensitivity=64.0)

        result = engine.run_bounded(tau=1000.0, noise=0.0)

        assert result.bounded_result == pytest.approx(30.0)
        assert result.original_result == pytest.approx(30.0)
        assert result.truncation_bias == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 4. 敏感度：删除主实体的影响 ≤ τ
# ---------------------------------------------------------------------------
class TestDeletionSensitivity:
    """删除任一主实体后，LP 最优值的变化量 ≤ τ。"""

    def test_two_entities_delete_neighbour_enumeration(self):
        """双实体实例：枚举删除每个主实体（含其邻居行）后的 LP 值。

        实例：主表列为第 0 列，实体 0 与实体 1；共 3 条 join 行。

            行0 = [0, 10]  权重 10   （引用主实体 0）
            行1 = [0, 11]  权重 20   （引用主实体 0）
            行2 = [1, 12]  权重 30   （引用主实体 1）

        删除主实体 0 ⇒ 行0、行1 消失；删除主实体 1 ⇒ 行2 消失。
        """
        connections = [[0, 10], [0, 11], [1, 12]]
        values = [10.0, 20.0, 30.0]
        neighbours = {0: (0, 1), 1: (2,)}

        for tau in (5.0, 12.0, 25.0):
            original = solve_lp(connections, values, tau)

            for entity, removed_rows in neighbours.items():
                remaining = [conn for i, conn in enumerate(connections)
                             if i not in removed_rows]
                remaining_values = [v for i, v in enumerate(values)
                                    if i not in removed_rows]
                after = solve_lp(remaining, remaining_values, tau) \
                    if remaining else 0.0

                # 删除主实体对 LP 最优值的影响 ≤ τ
                assert original - after <= tau + 1e-8
                # 且不会因为删除而使最优值变大（约束只会放松）
                assert original - after >= -1e-8

    def test_deletion_sensitivity_holds_for_larger_graph(self):
        """稍大一点的图：同样枚举删除每个主实体并检查 ≤ τ。"""
        connections = [[0, 5], [0, 6], [1, 5], [1, 7], [2, 6]]
        values = [3.0, 4.0, 5.0, 6.0, 7.0]
        primary_entities = sorted({conn[0] for conn in connections})

        for tau in (2.0, 6.0, 11.0):
            original = solve_lp(connections, values, tau)

            for entity in primary_entities:
                remaining = [conn for conn in connections if conn[0] != entity]
                remaining_values = [v for v, conn in zip(values, connections)
                                    if conn[0] != entity]
                after = solve_lp(remaining, remaining_values, tau) \
                    if remaining else 0.0

                assert original - after <= tau + 1e-8

    def test_noise_scale_covers_deletion_sensitivity(self):
        """噪声尺度 τ/ε 必须覆盖删除主实体的实际影响（否则 DP 不成立）。

        注意：这里比较的必须是**截断 LP 最优值**（`bounded_result`），
        而非未截断真值（`original_result`）。
        """
        connections = [[0, 5], [0, 6], [1, 5], [1, 7]]
        values = [3.0, 4.0, 5.0, 6.0]
        epsilon = 0.8
        tau = 5.0

        engine = R2TEngine(connections, values, epsilon=epsilon,
                            global_sensitivity=64.0)
        result = engine.run_bounded(tau=tau, noise=0.0)

        original = result.bounded_result
        for entity in (0, 1):
            remaining = [conn for conn in connections if conn[0] != entity]
            remaining_values = [v for v, conn in zip(values, connections)
                                if conn[0] != entity]
            after = solve_lp(remaining, remaining_values, tau) \
                if remaining else 0.0
            assert original - after <= result.noise_scale * epsilon + 1e-8


# ---------------------------------------------------------------------------
# 5. 噪声尺度
# ---------------------------------------------------------------------------
class TestNoiseScale:
    """噪声尺度必须是 τ/ε，与 R2T 竞速的 log2(GS)·τ/ε 不同。"""

    def test_noise_scale_is_tau_over_epsilon(self):
        engine = R2TEngine([[0, 1], [0, 2]], [10.0, 20.0], epsilon=0.8,
                            global_sensitivity=1024.0)

        result = engine.run_bounded(tau=25.0, noise=0.0)

        assert result.noise_scale == pytest.approx(25.0 / 0.8)
        assert result.epsilon == pytest.approx(0.8)

    def test_noise_scale_does_not_depend_on_global_sensitivity(self):
        """GS 不参与本机制的噪声尺度（GS 只用于公开域校验）。"""
        scales = []
        for gs in (64.0, 1024.0, 65536.0):
            engine = R2TEngine([[0, 1], [0, 2]], [10.0, 20.0], epsilon=0.8,
                                global_sensitivity=gs)
            scales.append(engine.run_bounded(tau=25.0, noise=0.0).noise_scale)

        assert scales[0] == pytest.approx(scales[1]) == pytest.approx(scales[2])

    def test_sampled_noise_has_laplace_scale(self):
        """采样噪声的期望绝对值应接近尺度 τ/ε。"""
        epsilon = 0.8
        tau = 20.0
        engine = R2TEngine([[0, 1], [0, 2]], [10.0, 20.0], epsilon=epsilon,
                            global_sensitivity=1024.0)

        samples = [engine.run_bounded(tau=tau).noise_added for _ in range(3000)]
        empirical = sum(abs(s) for s in samples) / len(samples)

        assert empirical == pytest.approx(tau / epsilon, rel=0.12)

    def test_sampled_noise_is_symmetric(self):
        """Laplace 噪声的符号应对称（不能总是同号）。"""
        engine = R2TEngine([[0, 1], [0, 2]], [10.0, 20.0], epsilon=1.0,
                            global_sensitivity=1024.0)

        samples = [engine.run_bounded(tau=10.0).noise_added for _ in range(400)]

        assert any(s > 0 for s in samples)
        assert any(s < 0 for s in samples)

    def test_explicit_noise_is_used_verbatim(self):
        """显式噪声只用于测试/复现，必须原样使用。"""
        engine = R2TEngine([[0, 1], [0, 2]], [10.0, 20.0], epsilon=1.0,
                            global_sensitivity=1024.0)

        result = engine.run_bounded(tau=4.0, noise=-7.5)

        assert result.noise_added == pytest.approx(-7.5)
        assert result.dp_result == pytest.approx(
            result.bounded_result - 7.5)


# ---------------------------------------------------------------------------
# 6. 无偏恢复 / 不减惩罚、不 clip
# ---------------------------------------------------------------------------
class TestNoBiasRecovery:
    """无噪声时 dp_result 精确恢复 Q(I, τ)；且不做 clip。"""

    def test_zero_noise_recovers_exact_target(self):
        connections = [[0, 1], [0, 2], [1, 2]]
        values = [100.0, 150.0, 200.0]
        engine = R2TEngine(connections, values, epsilon=0.8,
                            global_sensitivity=256.0)

        for tau in (10.0, 100.0, 1000.0):
            result = engine.run_bounded(tau=tau, noise=0.0)

            # dp_result 恢复的是**有界目标**（截断 LP 值）
            assert result.dp_result == pytest.approx(result.bounded_result)
            assert result.dp_result == pytest.approx(
                solve_lp(connections, values, tau))

    def test_no_r2t_penalty_is_subtracted(self):
        """本机制**不减** R2T 偏移惩罚项。

        竞速机制会减去 log(GS)·ln(log(GS)/β)·τ/ε（此处为正的量）。
        有界目标机制的输出必须等于 Q(I, τ) + noise，不含该惩罚。
        """
        connections = [[0, 1], [0, 2], [1, 2]]
        values = [100.0, 150.0, 200.0]
        epsilon, beta, gs, tau = 0.8, 0.1, 256.0, 20.0
        engine = R2TEngine(connections, values, epsilon=epsilon, beta=beta,
                            global_sensitivity=gs)

        result = engine.run_bounded(tau=tau, noise=0.0)

        log_gs = 8.0  # log2(256)
        penalty = log_gs * math.log(log_gs / beta) * tau / epsilon
        assert penalty > 0
        assert result.dp_result == pytest.approx(result.bounded_result)
        assert result.dp_result == pytest.approx(
            result.bounded_result + penalty, abs=penalty + 1e-9)

    def test_negative_result_is_not_clipped(self):
        """不做 clip / 后处理：结果为负时如实返回。"""
        engine = R2TEngine([[0, 1]], [10.0], epsilon=1.0,
                            global_sensitivity=32.0)

        result = engine.run_bounded(tau=4.0, noise=-100.0)

        assert result.dp_result < 0
        assert result.dp_result == pytest.approx(
            result.bounded_result - 100.0)

    def test_truncation_bias_definition(self):
        """truncation_bias = original_result − bounded_result。"""
        engine = R2TEngine([[0, 1], [0, 2]], [10.0, 20.0], epsilon=1.0,
                            global_sensitivity=64.0)

        result = engine.run_bounded(tau=5.0, noise=1.0)

        assert result.truncation_bias == pytest.approx(
            result.original_result - result.bounded_result)


# ---------------------------------------------------------------------------
# 7. 别名去重与多主实体（Q5）
# ---------------------------------------------------------------------------
class TestAliasAndMultiplePrimaryEntities:
    """自连接别名去重、Q5 多主实体保持。"""

    def test_self_join_alias_is_deduplicated(self):
        """同一物理元组经多个别名出现时只建一条约束行。

        行 [7, 7] 的两个别名指向同一物理元组 7 ⇒ 只有一条约束行，
        且该行的权重份额上界仍是 τ（不因别名重复而被放大）。
        """
        connections = [[7, 7]]
        values = [3.0]
        engine = R2TEngine(connections, values, epsilon=1.0,
                            global_sensitivity=32.0)

        result = engine.run_bounded(tau=2.0, noise=0.0)

        # 一个主实体 ⇒ 闭式解 min(Q(I), τ) = min(3, 2) = 2
        assert result.bounded_result == pytest.approx(2.0)
        # 真值 3 未被截断改变
        assert result.original_result == pytest.approx(3.0)
        assert result.truncation_bias == pytest.approx(1.0)

    def test_alias_dedup_keeps_tau_bound(self):
        """别名重复不得让单行拿到超过 τ 的份额。"""
        connections = [[7, 7], [8, 8]]
        values = [100.0, 100.0]
        engine = R2TEngine(connections, values, epsilon=1.0,
                            global_sensitivity=256.0,
                            primary_columns=[0, 1])

        result = engine.run_bounded(tau=10.0, noise=0.0)

        # 两个物理主实体，各 ≤ τ ⇒ Q(I, τ) ≤ 2τ
        assert result.bounded_result <= 20.0 + 1e-8
        # 真值恒为 200
        assert result.original_result == pytest.approx(200.0)

    def test_q5_multiple_primary_entities_are_preserved(self):
        """Q5 风格实例：两个主隐私表 + 公共表，约束分别落在两个主表上。

        列 0 = 主表 A，列 1 = 主表 B，列 2 = 公共表。
        同一物理元组经别名出现时共用同一个 id（行 [4, 5, 4]）。
        """
        connections = [
            [4, 5, 4],   # A.4 与 B.5 别名引用公共元组 4
            [4, 6, 7],   # A.4 与 B.6
            [8, 6, 9],   # A.8 与 B.6
        ]
        values = [10.0, 20.0, 30.0]
        engine = R2TEngine(connections, values, epsilon=1.0,
                            global_sensitivity=256.0,
                            primary_columns=[0, 1])

        result = engine.run_bounded(tau=15.0, noise=0.0)

        # A 的实体 {4, 8}，B 的实体 {5, 6} ⇒ 4 条约束行
        assert engine.lp_builder.num_primary_tuples == 4
        # 每个主实体的份额 ≤ τ ⇒ 总值 ≤ 4τ
        assert result.bounded_result <= 4 * 15.0 + 1e-8
        # 真值与 τ 无关
        assert result.original_result == pytest.approx(sum(values))

    def test_q5_matches_direct_lp_solve(self):
        """Q5 实例：run_bounded 的 Q(I, τ) 与独立 LP 求解一致。"""
        connections = [
            [4, 5, 4],
            [4, 6, 7],
            [8, 6, 9],
        ]
        values = [10.0, 20.0, 30.0]
        tau = 12.0
        engine = R2TEngine(connections, values, epsilon=1.0,
                            global_sensitivity=256.0,
                            primary_columns=[0, 1])

        result = engine.run_bounded(tau=tau, noise=0.0)

        assert result.bounded_result == pytest.approx(
            solve_lp(connections, values, tau, primary_columns=[0, 1]))
        assert result.original_result == pytest.approx(true_total(values))

    def test_multi_primary_entities_each_capped_at_tau(self):
        """多主实体时：所有主实体的份额之和不超过 |R_P| · τ。"""
        connections = [[0, 1], [0, 2], [1, 3], [2, 3]]
        values = [10.0, 20.0, 30.0, 40.0]
        tau = 6.0
        engine = R2TEngine(connections, values, epsilon=1.0,
                            global_sensitivity=256.0,
                            primary_columns=[0, 1])

        result = engine.run_bounded(tau=tau, noise=0.0)

        num_primary = engine.lp_builder.num_primary_tuples
        assert num_primary == 4
        assert result.bounded_result <= num_primary * tau + 1e-8


# ---------------------------------------------------------------------------
# 8. 截断偏差（非零实例）
# ---------------------------------------------------------------------------
class TestTruncationBias:
    """truncation_bias 必须真实反映截断造成的下偏，而不是恒为 0。"""

    def test_bias_is_non_zero_when_truncation_bites(self):
        """τ 明显小于真值时，偏差为正且等于 真值 − 有界目标。"""
        connections = [[0, 1], [0, 2], [0, 3]]
        values = [10.0, 20.0, 30.0]
        tau = 5.0
        engine = R2TEngine(connections, values, epsilon=1.0,
                            global_sensitivity=128.0)

        result = engine.run_bounded(tau=tau, noise=0.0)

        # 真值 60，截断到 τ=5 ⇒ 偏差 55
        assert result.original_result == pytest.approx(60.0)
        assert result.bounded_result == pytest.approx(5.0)
        assert result.truncation_bias == pytest.approx(55.0)
        assert result.truncation_bias > 0

    def test_bias_matches_manual_difference(self):
        """偏差必须严格等于 original − bounded。"""
        connections = [[0, 1], [0, 2], [1, 2], [2, 3]]
        values = [4.0, 8.0, 16.0, 32.0]
        engine = R2TEngine(connections, values, epsilon=0.8,
                            global_sensitivity=256.0)

        for tau in (3.0, 9.0, 25.0, 100.0):
            result = engine.run_bounded(tau=tau, noise=0.0)

            assert result.original_result == pytest.approx(true_total(values))
            assert result.bounded_result == pytest.approx(
                solve_lp(connections, values, tau))
            assert result.truncation_bias == pytest.approx(
                result.original_result - result.bounded_result)

    def test_bias_shrinks_as_tau_grows(self):
        """τ 增大 ⇒ 截断变弱 ⇒ 偏差单调不增。"""
        connections = [[0, 1], [0, 2], [0, 3]]
        values = [10.0, 20.0, 30.0]
        engine = R2TEngine(connections, values, epsilon=1.0,
                            global_sensitivity=128.0)

        biases = [engine.run_bounded(tau=tau, noise=0.0).truncation_bias
                  for tau in (1.0, 5.0, 15.0, 30.0, 60.0, 100.0)]

        assert all(b >= -1e-9 for b in biases)
        assert all(biases[i] >= biases[i + 1] - 1e-9
                   for i in range(len(biases) - 1))
        # τ 足够大时偏差归零
        assert biases[-1] == pytest.approx(0.0)

    def test_bias_is_independent_of_noise(self):
        """偏差只由截断决定，与噪声无关。"""
        connections = [[0, 1], [0, 2], [0, 3]]
        values = [10.0, 20.0, 30.0]
        engine = R2TEngine(connections, values, epsilon=1.0,
                            global_sensitivity=128.0)

        quiet = engine.run_bounded(tau=7.0, noise=0.0)
        loud = engine.run_bounded(tau=7.0, noise=99.0)

        assert quiet.truncation_bias == pytest.approx(loud.truncation_bias)
        assert quiet.bounded_result == pytest.approx(loud.bounded_result)
        assert loud.dp_result != pytest.approx(quiet.dp_result)

    def test_bias_is_reported_even_when_dp_result_is_negative(self):
        """DP 输出为负不影响偏差的报告。"""
        connections = [[0, 1], [0, 2], [0, 3]]
        values = [10.0, 20.0, 30.0]
        engine = R2TEngine(connections, values, epsilon=1.0,
                            global_sensitivity=128.0)

        result = engine.run_bounded(tau=5.0, noise=-500.0)

        assert result.dp_result < 0
        assert result.truncation_bias == pytest.approx(55.0)

    def test_original_result_is_always_the_untruncated_total(self):
        """original_result 恒等于 Σ ψ(q_k)，与 τ 完全无关。"""
        connections = [[0, 1], [0, 2], [1, 2], [2, 3]]
        values = [4.0, 8.0, 16.0, 32.0]
        engine = R2TEngine(connections, values, epsilon=0.8,
                            global_sensitivity=256.0)

        totals = {engine.run_bounded(tau=tau, noise=0.0).original_result
                  for tau in (1.0, 5.0, 30.0, 500.0)}

        assert totals == {true_total(values)}


# ---------------------------------------------------------------------------
# 9. 结果对象的字段契约
# ---------------------------------------------------------------------------
class TestResultContract:
    """BoundedTargetResult 的字段与诊断语义。"""

    def test_all_required_fields_present(self):
        engine = R2TEngine([[0, 1], [0, 2]], [10.0, 20.0], epsilon=0.8,
                            global_sensitivity=64.0)

        result = engine.run_bounded(tau=10.0)

        for name in ("tau", "original_result", "bounded_result", "dp_result",
                     "truncation_bias", "noise_added", "noise_scale",
                     "epsilon", "solve_time", "total_execution_time"):
            assert hasattr(result, name)

        assert result.tau == pytest.approx(10.0)
        assert result.solve_time >= 0
        assert result.total_execution_time >= 0
        assert result.num_lp_solved == 1

    def test_diagnostics_are_labelled_and_not_dp_output(self):
        """除 dp_result 外的字段是内部诊断信息（依赖数据，不具 DP 保证）。"""
        engine = R2TEngine([[0, 1], [0, 2]], [10.0, 20.0], epsilon=0.8,
                            global_sensitivity=64.0)

        result = engine.run_bounded(tau=10.0)

        assert result.true_result == pytest.approx(30.0)
        assert result.original_result == pytest.approx(30.0)
        assert result.downward_sensitivity == pytest.approx(30.0)
        assert result.global_sensitivity == pytest.approx(64.0)
        # dp_result 是唯一的 DP 输出：等于有界目标 + 噪声
        assert result.dp_result == pytest.approx(
            result.bounded_result + result.noise_added)

    def test_all_outputs_are_finite(self):
        """输出字段必须是有限数。"""
        engine = R2TEngine([[0, 1], [0, 2]], [10.0, 20.0], epsilon=0.8,
                            global_sensitivity=64.0)

        result = engine.run_bounded(tau=10.0)

        for name in ("original_result", "bounded_result", "dp_result",
                     "truncation_bias", "noise_added", "noise_scale",
                     "solve_time", "total_execution_time"):
            value = getattr(result, name)
            assert math.isfinite(value), f"{name} 不是有限数: {value!r}"

    def test_run_bounded_does_not_consume_race_budget(self):
        """run_bounded 不生成 τ 序列、不做竞速（与 run() 独立）。"""
        engine = R2TEngine([[0, 1], [0, 2], [1, 2]], [100.0, 150.0, 200.0],
                            epsilon=0.8, global_sensitivity=256.0)

        result = engine.run_bounded(tau=16.0, noise=0.0)

        assert result.num_lp_solved == 1
        assert engine.race_to_top is None

    def test_repeated_calls_are_independent(self):
        """多次调用不共享噪声状态（每次重新采样）。"""
        engine = R2TEngine([[0, 1], [0, 2]], [10.0, 20.0], epsilon=1.0,
                            global_sensitivity=64.0)

        noises = {engine.run_bounded(tau=5.0).noise_added for _ in range(20)}

        assert len(noises) > 1
