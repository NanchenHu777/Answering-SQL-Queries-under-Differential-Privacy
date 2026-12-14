"""固定同一组噪声，验证剪枝与完整 LP 竞速输出一致。"""
import math
import random

import pytest

from r2t.early_stop import (EarlyStopRacer, RelaxationUpperBound,
                            solve_dual_upper_bound)
from r2t.lp_builder import LPBuilder
from r2t.r2t_engine import R2TEngine
from r2t.race_to_top import RaceToTop
from r2t.cplex_solver import LPSolver


def make_engine():
    # 不同物理表 ID 不相交，同一供应商/客户可关联多个结果。
    engine = R2TEngine([[0, 10], [0, 11], [1, 10], [1, 12]],
                       [100., 40., 70., 30.], epsilon=0.8,
                       global_sensitivity=256, primary_columns=[0, 1])
    engine.lp_solver = LPSolver(backend="highs")
    return engine


def test_sparse_dual_and_relaxation_bound():
    engine = make_engine()
    engine.compute_sensitivity()
    racer = EarlyStopRacer(engine)
    for tau in engine.lp_builder.generate_tau_values():
        lp = engine.lp_builder.build_lp(tau)
        optimum = engine.lp_solver.solve_lp(lp).objective_value
        assert solve_dual_upper_bound(lp) == pytest.approx(optimum)
        assert racer._relaxation_upper_bound(lp) >= optimum - 1e-7


@pytest.mark.parametrize("workers", [1, 2, 4])
@pytest.mark.parametrize("seed", [0, 7, 42, 2026])
def test_same_noise_matches_full_race(workers, seed):
    engine = make_engine()
    full = engine.run()
    race = engine.race_to_top
    random.seed(seed)
    noises = {tau: race.compute_laplace_noise(tau) for tau in full.all_lp_results}
    expected = race.race_to_top(full.all_lp_results, noises=noises)
    actual, stats = EarlyStopRacer(engine).run(workers, noises=noises)
    assert actual.noisy_result == pytest.approx(expected.noisy_result, abs=1e-6)
    assert stats['num_solved'] + len(stats['skipped']) == stats['num_tau']
    for cert in stats['certificates'].values():
        assert cert['adjusted_upper_bound'] <= cert['incumbent']
    for tau, value in actual.lp_results_by_tau.items():
        assert value == pytest.approx(full.all_lp_results[tau])


def test_first_candidate_establishes_incumbent_before_parallel_batch():
    engine = make_engine()
    full = engine.run()
    noises = {tau: -1e9 for tau in full.all_lp_results}
    noises[256.] = engine.race_to_top.compute_penalty(256.) + 1e6
    result, stats = EarlyStopRacer(engine).run(num_workers=4, noises=noises)
    assert result.selected_tau == 256.
    assert stats['num_solved'] == 1


def test_large_positive_noise_can_make_large_tau_win():
    engine = make_engine()
    full = engine.run()
    race = engine.race_to_top
    noises = {tau: 0.0 for tau in full.all_lp_results}
    noises[256.] = race.compute_penalty(256.) + 1e6
    actual, stats = EarlyStopRacer(engine).run(noises=noises)
    expected = race.race_to_top(full.all_lp_results, noises=noises)
    assert actual.selected_tau == 256.
    assert actual.noisy_result == pytest.approx(expected.noisy_result)
    assert stats['num_solved'] < stats['num_tau']


def test_all_negative_candidates_return_baseline_without_solving():
    engine = make_engine()
    full = engine.run()
    noises = {tau: -1e9 for tau in full.all_lp_results}
    actual, stats = EarlyStopRacer(engine).run(noises=noises)
    assert actual.noisy_result == 0
    assert actual.lp_results_by_tau == {}
    assert stats['num_solved'] == 0


def test_all_pruned_reports_no_selected_tau_instead_of_fake_zero():
    """全部候选被基线 Q(I,0)=0 剪掉时，``selected_tau`` 必须是 None。

    ⚠️ 回归测试：`selected_tau = 0.0` 是**错的**——0.0 **不是** τ 网格上的
       值（τ 序列是 2^1..2^L）。把它当成「选中了 τ=0」会让下游按 τ 索引
       时凭空多出一个不存在的分支（例如噪声尺度 L·τ/ε 变成 0）。
       正确语义是「**没有分支胜出**，返回的是论文式 (8) 的基线项 0」。
    """
    engine = make_engine()
    full = engine.run()
    noises = {tau: -1e9 for tau in full.all_lp_results}
    actual, stats = EarlyStopRacer(engine).run(noises=noises)

    assert stats['num_solved'] == 0
    assert actual.noisy_result == 0
    assert actual.selected_tau is None, (
        '全部候选被剪掉时 selected_tau 必须是 None（没有分支胜出），'
        f'实际是 {actual.selected_tau!r}')
    # None 不得是 τ 网格上的任何一个值
    assert actual.selected_tau not in full.all_lp_results


def test_selected_tau_is_a_real_tau_when_some_branch_solves():
    """只要有分支被解出，``selected_tau`` 必须是 τ 网格上的真实值。"""
    engine = make_engine()
    full = engine.run()
    noises = {tau: -1e9 for tau in full.all_lp_results}
    noises[256.] = engine.race_to_top.compute_penalty(256.) + 1e6
    actual, stats = EarlyStopRacer(engine).run(noises=noises)
    assert stats['num_solved'] >= 1
    assert actual.selected_tau is not None
    assert actual.selected_tau in full.all_lp_results


def test_pruned_output_matches_full_even_when_all_branches_are_pruned():
    """全部被剪枝时，剪枝路径的 DP 输出必须与完整路径一致（基线 0）。"""
    engine = make_engine()
    full = engine.run()
    race = engine.race_to_top
    noises = {tau: -1e9 for tau in full.all_lp_results}
    expected = race.race_to_top(full.all_lp_results, noises=noises)
    actual, stats = EarlyStopRacer(engine).run(noises=noises)
    assert actual.noisy_result == pytest.approx(expected.noisy_result)
    assert stats['num_solved'] == 0


@pytest.mark.parametrize('bad_noise', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_noise_rejected_even_when_all_candidates_could_be_pruned(bad_noise):
    engine = make_engine()
    noises = {2.**j: -1e9 for j in range(1, 9)}
    noises[2.] = bad_noise
    with pytest.raises(ValueError, match='有限'):
        EarlyStopRacer(engine).run(noises=noises)


def test_fixed_noise_is_not_resampled(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError('传入噪声后不应再次采样')
    monkeypatch.setattr(RaceToTop, 'compute_laplace_noise', fail)
    engine = make_engine()
    actual, _ = EarlyStopRacer(engine).run(noises={2.**j: 0. for j in range(1, 9)})
    assert actual.noisy_result >= 0


# ---------------------------------------------------------------------------
# 共享 LP 结构复用
# ---------------------------------------------------------------------------
def test_all_taus_share_the_same_lp_structure():
    """不同 τ 的 LP 只有 rhs 不同：目标 / 变量界 / 稀疏约束必须共享同一份。"""
    engine = make_engine()
    engine.compute_sensitivity()
    builder = engine.lp_builder
    taus = builder.generate_tau_values()
    lps = builder.build_lp_batch(taus)

    first = lps[0]
    for lp in lps:
        assert lp.objective_coefficients == first.objective_coefficients
        assert lp.variable_bounds == first.variable_bounds
        assert lp.constraint_triplets is first.constraint_triplets
        assert lp.num_variables == first.num_variables
        assert lp.num_constraints == first.num_constraints
        assert lp.constraint_senses == first.constraint_senses
        # 只有 rhs 随 τ 变化
        assert lp.constraint_rhs == [lp.tau] * lp.num_constraints

    # 每个 τ 仍然是独立对象（缓存语义不变）
    assert len({id(lp) for lp in lps}) == len(taus)


def test_shared_structure_matches_rebuilt_lp():
    """共享结构必须与按 τ 重新推导的 LP 完全一致（防回归）。"""
    connections = [[0, 10], [0, 11], [1, 10], [1, 12]]
    values = [100., 40., 70., 30.]
    builder = LPBuilder(connections, values, 256.0, primary_columns=[0, 1])
    shared = builder.shared_structure

    # 参考实现：按原逻辑重新推导一遍
    primary_index, rows, cols, vals = {}, [], [], []
    for var_idx, conn in enumerate(connections):
        for entity in dict.fromkeys(conn[c] for c in (0, 1)):
            if entity not in primary_index:
                primary_index[entity] = len(primary_index)
            rows.append(primary_index[entity])
            cols.append(var_idx)
            vals.append(1.0)

    assert shared.constraint_triplets == (rows, cols, vals)
    assert shared.objective_coefficients == [1.0] * len(connections)
    assert shared.variable_bounds == [(0.0, v) for v in values]
    assert shared.num_constraints == len(primary_index)


def test_shared_structure_counts_alias_once():
    """同一物理元组经多别名出现时只建一行，但按列的贡献分别统计。"""
    builder = LPBuilder([[7, 7], [7, 8]], [2.0, 3.0], 256.0,
                        primary_columns=[0, 1])
    shared = builder.shared_structure

    # 实体 7 在两行中出现 → 只有一行约束（约束行 = 不同物理元组数）
    assert shared.num_constraints == 2
    assert shared.entity_to_row == {7: 0, 8: 1}
    # 按列的分组：列 0 的实体 7 出现在两行 → 贡献 2+3；列 1 只有实体 7、8
    assert shared.column_contributions[0] == {7: 5.0}
    assert shared.column_contributions[1] == {7: 2.0, 8: 3.0}
    # 物理实体的总贡献（跨列，实体只算一次）
    assert shared.entity_contributions == {7: 5.0, 8: 3.0}


# ---------------------------------------------------------------------------
# 上界预计算与更紧的合法上界
# ---------------------------------------------------------------------------
def _reference_bound(lp):
    """旧实现的上界（按物理实体行分组），用于比较紧度。"""
    import math
    total_weight = math.fsum(ub for _, ub in lp.variable_bounds)
    rows, cols, _ = lp.to_sparse_format()
    contributions, covered = {}, set()
    for row, col in zip(rows, cols):
        contributions[row] = contributions.get(row, 0.0) + lp.variable_bounds[col][1]
        covered.add(col)
    if len(covered) != lp.num_variables:
        return total_weight
    entity_bound = math.fsum(min(lp.constraint_rhs[j], weight)
                             for j, weight in contributions.items())
    return min(total_weight, entity_bound)


def test_upper_bound_never_below_lp_optimum():
    """上界必须是 LP 最优值的上界（剪枝安全性的根本要求）。"""
    engine = make_engine()
    engine.compute_sensitivity()
    racer = EarlyStopRacer(engine)
    builder = engine.lp_builder
    calc = racer._relaxation_bound_calculator()

    for tau in builder.generate_tau_values():
        lp = builder.build_lp(tau)
        optimum = engine.lp_solver.solve_lp(lp).objective_value
        assert calc.bound_for_tau(tau) >= optimum - 1e-7
        assert racer._relaxation_upper_bound(lp) >= optimum - 1e-7


def test_upper_bound_check_is_one_sided_not_equality():
    """上界**允许**严格大于 LP 最优值；判据必须是单边的。

    ⚠️ 回归测试：曾有人用 ``math.isclose(bound, optimum)`` 来判上界是否
       安全。那是**错的**：松弛上界本来就可能比最优值**更松**
       （例如多主隐私列下按列分组的界），用等值判据会把「上界偏松」
       误判成「上界不安全」，从而让整批实验被错误地判失败。
       正确判据是单边的：``bound >= optimum - tol``。
    """
    # 多主隐私列、别名共享同一物理实体 → 按列分组的界严格大于最优值。
    conns = [[1, 0], [2, 0], [2, 3], [0, 4], [3, 2]]
    agg = [97.0, 149.0, 3.0, 116.0, 12.0]
    builder = LPBuilder(conns, agg, 256.0, primary_columns=[0, 1])
    calc = RelaxationUpperBound(builder.shared_structure)
    solver = LPSolver(backend="highs")

    lp = builder.build_lp(4.0)
    optimum = solver.solve_lp(lp).objective_value
    bound = calc.bound_for_tau(4.0)

    # 上界确实比最优值**更松**（不是等值）
    assert bound > optimum
    # 但仍然**不低于**最优值（单边安全）
    assert bound >= optimum - 1e-7
    # 等值判据在这里会失败 —— 这正是要防的坑
    assert not math.isclose(bound, optimum, rel_tol=1e-9, abs_tol=1e-5)


@pytest.mark.parametrize("seed", [0, 1, 7, 42, 2026])
def test_upper_bound_sound_on_random_instances(seed):
    """随机实例上界不得低于真实 LP 最优值。"""
    rng = random.Random(seed)
    solver = LPSolver(backend="highs")
    for _ in range(12):
        ncols = rng.randint(1, 3)
        nrow = rng.randint(1, 5)
        high = rng.randint(1, 6)
        conns = [[rng.randint(0, high) for _ in range(ncols)]
                 for _ in range(nrow)]
        agg = [float(rng.randint(1, 40)) for _ in range(nrow)]
        cols = sorted(rng.sample(range(ncols), rng.randint(1, ncols)))
        builder = LPBuilder(conns, agg, 256.0, primary_columns=cols)
        calc = RelaxationUpperBound(builder.shared_structure)
        for tau in (0.5, 1.0, 4.0, 30.0, 500.0):
            lp = builder.build_lp(tau)
            optimum = solver.solve_lp(lp).objective_value
            assert calc.bound_for_tau(tau) >= optimum - 1e-7


def test_upper_bound_is_not_looser_than_previous_implementation():
    """新上界不得比旧实现更松（否则剪枝效率退步）。"""
    engine = make_engine()
    engine.compute_sensitivity()
    racer = EarlyStopRacer(engine)
    builder = engine.lp_builder
    calc = racer._relaxation_bound_calculator()

    for tau in builder.generate_tau_values():
        lp = builder.build_lp(tau)
        assert calc.bound_for_tau(tau) <= _reference_bound(lp) + 1e-9


def test_multi_primary_column_group_bound_is_tighter():
    """多主实体列时，按列分组给出更紧的合法上界。

    场景：列 1 的实体 0 覆盖了两个连接结果，因此该列整体只受一个 τ 约束；
    而按物理实体分组会把实体 0 与实体 1 的截断值相加（更松）。
    """
    # row0: col0=0, col1=0（别名，同一物理实体）
    # row1: col0=1, col1=0
    conns = [[0, 0], [1, 0]]
    agg = [100.0, 50.0]
    builder = LPBuilder(conns, agg, 256.0, primary_columns=[0, 1])
    calc = RelaxationUpperBound(builder.shared_structure)

    # 旧界：实体 0（150）+ 实体 1（50）各截断一次 → 2τ
    assert _reference_bound(builder.build_lp(10.0)) == pytest.approx(20.0)
    # 新界：列 1 只有一个实体 0 覆盖全部变量 → 1τ
    assert calc.bound_for_tau(10.0) == pytest.approx(10.0)
    # 且仍然是合法上界
    solver = LPSolver(backend="highs")
    optimum = solver.solve_lp(builder.build_lp(10.0)).objective_value
    assert calc.bound_for_tau(10.0) >= optimum - 1e-7


def test_column_group_bound_respects_alias_sharing():
    """别名共享同一 entity id 时，不得因跨列重复计入而低估上界。"""
    # 同一物理实体 7 出现在列 0 与列 1；实体 8 只在列 1。
    conns = [[7, 7], [7, 8]]
    agg = [100.0, 50.0]
    builder = LPBuilder(conns, agg, 256.0, primary_columns=[0, 1])
    calc = RelaxationUpperBound(builder.shared_structure)
    solver = LPSolver(backend="highs")

    for tau in (1.0, 5.0, 100.0, 1000.0):
        lp = builder.build_lp(tau)
        optimum = solver.solve_lp(lp).objective_value
        bound = calc.bound_for_tau(tau)
        assert bound >= optimum - 1e-7
        assert bound <= _reference_bound(lp) + 1e-9


def test_uncovered_variable_falls_back_to_total_weight():
    """未被任何主隐私约束覆盖的变量 → 退化为总权重上界。

    这是一般 LP（非全覆盖）情形：任何"按行分组求和"都不再是上界，
    因为未覆盖变量的权重不受 τ 限制。
    """
    # 只有第 0 列是主隐私列，第 1 列不是 → 每行的变量都被覆盖。
    # 构造覆盖不全的情形：变量数为 0。
    builder = LPBuilder([], [], 256.0, primary_columns=[0])
    calc = RelaxationUpperBound(builder.shared_structure)
    assert calc.all_covered is True
    assert calc.bound_for_tau(1.0) == 0.0

    # 真正未覆盖：构造一个没有约束行的 builder（空连接）
    empty = LPBuilder([], [], 256.0, primary_columns=[0])
    assert empty.build_lp(1.0).num_constraints == 0


def test_uncovered_general_lp_bound_is_total_weight():
    """一般 LP（部分变量未被主隐私约束覆盖）必须退回总权重上界。"""
    from r2t.early_stop import RelaxationUpperBound as _Calc

    class _FakeShared:
        """模拟一个变量未被任何约束行覆盖的共享结构。"""
        num_variables = 3
        num_constraints = 1
        total_weight = 30.0
        objective_coefficients = [1.0, 1.0, 1.0]
        variable_bounds = [(0.0, 10.0), (0.0, 10.0), (0.0, 10.0)]
        constraint_triplets = ([0], [0], [1.0])
        row_entities = [0]
        entity_to_row = {0: 0}
        column_entities = [(0,), (0,), (0,)]
        entity_contributions = {0: 10.0}
        column_contributions = {0: {0: 10.0}}
        column_row_of = {0: {0: 0}}
        column_variables = {0: {0}}  # 只覆盖 1/3 个变量 → 不可用

    calc = _Calc(_FakeShared())
    assert calc.all_covered is False
    # 未覆盖 → 只能用总权重上界
    assert calc.bound_for_tau(1.0) == pytest.approx(30.0)
    assert calc.bound_for_tau(1000.0) == pytest.approx(30.0)


def test_partial_coverage_column_group_is_excluded():
    """未覆盖全部变量的列分组不得参与上界（否则会低估 → 错误剪枝）。

    构造：列 0 只出现在第 0 行，列 1 出现在两行。
    列 0 的分组只覆盖 1/2 个变量，若用它求和会漏掉第 1 行的权重。
    """
    conns = [[0, 10], [5, 11]]
    agg = [100.0, 100.0]
    builder = LPBuilder(conns, agg, 256.0, primary_columns=[0, 1])
    shared = builder.shared_structure

    # 两列都覆盖全部变量（每行在两列上都有实体）
    assert shared.column_variables[0] == {0, 1}
    assert shared.column_variables[1] == {0, 1}

    # 人工构造"列 0 只覆盖部分变量"的共享结构
    class _Partial:
        pass

    partial = _Partial()
    for attr in dir(shared):
        if not attr.startswith('_'):
            setattr(partial, attr, getattr(shared, attr))
    partial.column_variables = {0: {0}, 1: {0, 1}}
    partial.column_contributions = {0: {0: 100.0}, 1: {10: 100.0, 11: 100.0}}

    calc = RelaxationUpperBound(partial)
    # 列 0 的分组因覆盖不全被剔除，只剩列 1
    assert len(calc.column_groups) == 1
    # 仍然不得低于真实 LP 最优值
    solver = LPSolver(backend="highs")
    for tau in (1.0, 10.0, 1000.0):
        optimum = solver.solve_lp(builder.build_lp(tau)).objective_value
        assert calc.bound_for_tau(tau) >= optimum - 1e-7


def test_bound_calculator_is_cached_and_reused():
    """上界预计算器应按 builder 缓存，不随 τ 重复解析稀疏矩阵。"""
    engine = make_engine()
    engine.compute_sensitivity()
    racer = EarlyStopRacer(engine)
    first = racer._relaxation_bound_calculator()
    second = racer._relaxation_bound_calculator()
    assert first is second

    # 换了 builder 之后必须重建（不能复用旧结构）
    other = R2TEngine([[0, 10]], [1.0], epsilon=0.8,
                      global_sensitivity=256, primary_columns=[0, 1])
    other.compute_sensitivity()
    racer.engine = other
    third = racer._relaxation_bound_calculator()
    assert third is not first
    assert third.shared is other.lp_builder.shared_structure


def test_bounds_for_taus_matches_per_tau_calls():
    """批量上界与逐个计算必须一致。"""
    engine = make_engine()
    engine.compute_sensitivity()
    racer = EarlyStopRacer(engine)
    calc = racer._relaxation_bound_calculator()
    taus = engine.lp_builder.generate_tau_values()
    batch = calc.bounds_for_taus(taus)
    assert set(batch) == set(taus)
    for tau in taus:
        assert batch[tau] == pytest.approx(calc.bound_for_tau(tau))


def test_early_stop_matches_full_lp_on_multi_entity_instances():
    """多主实体实例上，固定噪声的剪枝结果必须与完整 LP 完全一致。"""
    rng = random.Random(20261205)
    for _ in range(8):
        ncols = rng.randint(2, 3)
        nrow = rng.randint(2, 6)
        high = rng.randint(1, 6)
        conns = [[rng.randint(0, high) for _ in range(ncols)]
                 for _ in range(nrow)]
        agg = [float(rng.randint(1, 40)) for _ in range(nrow)]
        cols = list(range(ncols))
        engine = R2TEngine(conns, agg, epsilon=0.8, global_sensitivity=256,
                           primary_columns=cols)
        engine.lp_solver = LPSolver(backend="highs")
        full = engine.run()
        race = engine.race_to_top
        noises = {tau: race.compute_laplace_noise(tau)
                  for tau in full.all_lp_results}
        expected = race.race_to_top(full.all_lp_results, noises=noises)
        actual, stats = EarlyStopRacer(engine).run(noises=noises)

        assert actual.noisy_result == pytest.approx(expected.noisy_result,
                                                     abs=1e-6)
        assert stats['num_solved'] + len(stats['skipped']) == stats['num_tau']
        for tau, value in actual.lp_results_by_tau.items():
            assert value == pytest.approx(full.all_lp_results[tau])


def test_duplicate_alias_instance_matches_full_lp():
    """重复别名（同一物理实体多次出现）的实例也必须与完整 LP 一致。"""
    engine = R2TEngine([[7, 7], [7, 8], [7, 7]], [10.0, 20.0, 5.0],
                       epsilon=0.8, global_sensitivity=256,
                       primary_columns=[0, 1])
    engine.lp_solver = LPSolver(backend="highs")
    full = engine.run()
    race = engine.race_to_top
    noises = {tau: race.compute_laplace_noise(tau)
              for tau in full.all_lp_results}
    expected = race.race_to_top(full.all_lp_results, noises=noises)
    actual, stats = EarlyStopRacer(engine).run(noises=noises)

    assert actual.noisy_result == pytest.approx(expected.noisy_result,
                                                 abs=1e-6)
    for cert in stats['certificates'].values():
        assert cert['adjusted_upper_bound'] <= cert['incumbent'] + 1e-9
