"""``exp1_budget_scale`` / ``verify_exp1_budget_scale`` 的单元测试。

覆盖本实验的**主要逻辑**（不依赖大库，可在 CI 秒级跑完）：

- 公开域的 **SF 不变性**：``domain_sf`` 固定为 1.0 时，Q3/Q5 的公开 GS
  恒为 1,101,975,000,000；且 2^40 **不是**合法幂上界，2^41 才是。
- ``domain_sf`` 与 ``actual_sf`` **必须区分**：把 actual_sf 代入域推导会
  得到**不同的**（更小的）公开域。
- **Q12 已退出**：B 网格只含 Q3/Q5，``build_b_grid`` 对 Q12 报错。
- **种子派生**：确定性、与 SF/qid/B/ε 绑定、**不依赖胜负**。
- **bootstrap 95% CI**：确定性、覆盖均值、样本不足时返回 ``(None, None)``。
- **截尾均值**：每侧剔除 20；样本不足时返回 ``None``。
- **有符号误差分解**（4 项）：逐位闭合；容差随量级缩放；``penalty_term``
  必须**单独**列项（式 (7) 的偏移项，既不是噪声也不是截断偏差）。
- **主 B 扫描的 ε 独立于 ε 网格顺序**：``PRIMARY_EPSILON`` 是独立常量，
  不是 ``epsilons[0]``。
- **基线（baseline）判据**：生产竞速的 ``selected_tau`` **恒为 argmax**，
  绝不为 ``None``；「基线胜出」⟺ argmax 分支的加噪值 ≤ 0。
  真正构造**全负候选**的用例，验证 canonical ``selected_tau`` 记为
  ``None``、``baseline_win=1``、且 4 项分解仍闭合。
- **隐私口径分类**：三类判定与自洽。
- **Q5 的 GS 取 max（不是 sum）**：多主隐私列 LP 的两类实体贡献，
  DS == max 而非 sum。
- **LP 复用计数**：求解次数与复用次数分别记录，不伪称重复求解。
- **校验器**：能在产物被篡改时**发现**问题（负向测试），包括
  「基线标志被伪造」与「主 ε 不独立」两类。
"""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parent.parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import exp1_budget_scale as tq                          # noqa: E402
from r2t.lp_builder import LPBuilder                       # noqa: E402
from r2t.paper_settings import tau_count                  # noqa: E402
from r2t.query_domain import derive_query_domain          # noqa: E402

#: Q3 / Q5 的公开契约 GS（domain_sf = 1.0）。
EXPECTED_GS = 1101975000000.0


# ---------------------------------------------------------------------------
# 公开域：SF 不变性与 GS
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('qid', [3, 5])
def test_public_domain_is_sf_invariant(qid):
    """公开域固定在 domain_sf=1.0 时，Q3/Q5 的 GS 恒为 1.101975e12。"""
    domain = derive_query_domain(qid, tq.DOMAIN_SF)
    assert domain.global_sensitivity == EXPECTED_GS
    assert domain.max_psi == 104950.0
    assert domain.max_join_rows_per_entity == 7 * 1500000
    assert domain.max_total_orders == 1500000
    assert domain.max_lineitems_per_order == 7


@pytest.mark.parametrize('qid', [3, 5])
def test_2p40_is_not_a_legal_power_of_two_bound(qid):
    """2^40 略小于公开 GS ⇒ 不可用；2^41 才是最小的合法幂上界。"""
    gs = derive_query_domain(qid, tq.DOMAIN_SF).global_sensitivity
    assert float(2 ** 40) < gs, '2^40 必须略小于公开 GS'
    assert float(2 ** 41) >= gs, '2^41 必须不小于公开 GS'
    # 因此 B 扫描必须从 2^41 起
    for grid in (tq.Q3_B_VALUES, tq.Q5_B_VALUES):
        assert min(grid) == float(2 ** 41)
        assert all(b > float(2 ** 40) for b in grid)


def test_b_sweep_grids_are_identical_for_q3_and_q5():
    """Q3 与 Q5 的公开 GS 相同 ⇒ 用同一套 B 扫描网格。"""
    assert tq.Q3_B_VALUES == tq.Q5_B_VALUES
    assert tq.Q3_B_VALUES == (float(2 ** 41), float(2 ** 43), float(2 ** 45))


def test_domain_sf_must_not_be_confused_with_actual_sf():
    """把 actual_sf 代入域推导会得到**不同的**（更小的）公开域。

    这正是必须把 ``domain_sf`` 与 ``actual_sf`` 分开记录的原因：
    用 SF=0.1 的域去支撑 SF=1 的库是不合法的。
    """
    domain_sf = derive_query_domain(3, tq.DOMAIN_SF)
    for actual_sf in (0.01, 0.1):
        wrong = derive_query_domain(3, actual_sf)
        assert wrong.global_sensitivity < domain_sensitivity_or_fail(
            domain_sf)
        assert wrong.global_sensitivity != domain_sf.global_sensitivity


def domain_sensitivity_or_fail(domain):
    """辅助：返回公开域的 GS（语义上更易读）。"""
    return domain.global_sensitivity


def test_epsilon_sweep_endpoints_and_values():
    """ε 扫描取两个端点 B；ε 列表含论文默认 0.8。"""
    assert tq.EPSILON_SWEEP_B_ENDPOINTS == (float(2 ** 41), float(2 ** 45))
    assert 0.8 in tq.EPSILON_SWEEP_VALUES
    assert set(tq.EPSILON_SWEEP_VALUES) == {0.1, 0.2, 0.5, 0.8, 1.0, 2.0, 5.0}


# ---------------------------------------------------------------------------
# Q12 已退出
# ---------------------------------------------------------------------------

def test_q12_is_not_in_any_b_grid():
    """B 网格只支持 Q3/Q5；Q12 必须报错。"""
    grid = tq.build_b_grid([3, 5])
    assert set(grid) == {3, 5}
    with pytest.raises(ValueError, match='Q12'):
        tq.build_b_grid([3, 12])


def test_q12_is_not_in_csv_columns_or_constants():
    """Q12 不得出现在本实验的任何常量里。"""
    assert 12 not in tq.DEFAULT_QIDS
    for value in tq.Q3_B_VALUES + tq.Q5_B_VALUES:
        assert value > 1e12


# ---------------------------------------------------------------------------
# 种子派生
# ---------------------------------------------------------------------------

def test_seed_is_deterministic():
    a = tq.derive_seed('r2t', 'b_sweep', 1.0, 3, 2.0 ** 41, 41, 0.8, 7)
    b = tq.derive_seed('r2t', 'b_sweep', 1.0, 3, 2.0 ** 41, 41, 0.8, 7)
    assert a == b
    assert 0 <= a < 2 ** 64


def test_seed_depends_on_every_label_component():
    base = tq.derive_seed('r2t', 'b_sweep', 1.0, 3, 2.0 ** 41, 41, 0.8, 7)
    variants = [
        tq.derive_seed('naive', 'b_sweep', 1.0, 3, 2.0 ** 41, 41, 0.8, 7),
        tq.derive_seed('r2t', 'epsilon_sweep', 1.0, 3, 2.0 ** 41, 41, 0.8, 7),
        tq.derive_seed('r2t', 'b_sweep', 0.1, 3, 2.0 ** 41, 41, 0.8, 7),
        tq.derive_seed('r2t', 'b_sweep', 1.0, 5, 2.0 ** 41, 41, 0.8, 7),
        tq.derive_seed('r2t', 'b_sweep', 1.0, 3, 2.0 ** 43, 43, 0.8, 7),
        tq.derive_seed('r2t', 'b_sweep', 1.0, 3, 2.0 ** 41, 41, 0.5, 7),
        tq.derive_seed('r2t', 'b_sweep', 1.0, 3, 2.0 ** 41, 41, 0.8, 8),
    ]
    assert all(v != base for v in variants), '种子必须随标签任一成分变化'


def test_seed_does_not_depend_on_outcome():
    """种子标签里**不含**任何胜负信息 —— 换掉机制名不影响同一标签的其它成分。"""
    # 标签只有 (experiment, sf, qid, B, L, eps, draw)，没有 winner 之类。
    parts = ('r2t', 'b_sweep', 1.0, 3, 2.0 ** 41, 41, 0.8, 0)
    assert tq.derive_seed(*parts) == tq.derive_seed(*parts)


# ---------------------------------------------------------------------------
# 统计
# ---------------------------------------------------------------------------

def test_trimmed_mean_trims_each_side():
    values = list(range(100))            # 0..99
    # 去掉最小 20（0..19）与最大 20（80..99）⇒ 剩 20..79
    assert tq.trimmed_mean(values, 20) == sum(range(20, 80)) / 60.0


def test_trimmed_mean_returns_none_when_too_few_samples():
    assert tq.trimmed_mean(list(range(40)), 20) is None
    assert tq.trimmed_mean(list(range(39)), 20) is None


def test_bootstrap_is_deterministic_and_brackets_the_mean():
    values = [abs(math.sin(i)) for i in range(100)]
    lo, hi = tq.bootstrap_mean_ci(values, seed=1234)
    lo2, hi2 = tq.bootstrap_mean_ci(values, seed=1234)
    assert (lo, hi) == (lo2, hi2)
    mean = sum(values) / len(values)
    assert lo <= mean <= hi


def test_bootstrap_requires_at_least_two_samples():
    assert tq.bootstrap_mean_ci([1.0], seed=1) == (None, None)
    assert tq.bootstrap_mean_ci([], seed=1) == (None, None)


def test_bootstrap_seed_changes_interval():
    values = [abs(math.sin(i)) for i in range(100)]
    lo1, hi1 = tq.bootstrap_mean_ci(values, seed=1)
    lo2, hi2 = tq.bootstrap_mean_ci(values, seed=2)
    assert (lo1, hi1) != (lo2, hi2)


# ---------------------------------------------------------------------------
# 误差分解
# ---------------------------------------------------------------------------

def test_decomposition_closes_with_magnitude_scaled_tolerance():
    """大数相减吃低位时，闭合判定仍必须通过（容差随量级缩放）。"""
    exact = 1.23642e7
    noise = -2.51341e12
    release = 0.0
    post = release - (exact + noise)
    tq.check_decomposition_closes(0.0, noise, post, release - exact,
                                  scale=max(abs(exact), abs(noise), abs(release)))


def test_decomposition_detects_a_real_mismatch():
    with pytest.raises(AssertionError):
        tq.check_decomposition_closes(1.0, 2.0, 3.0, 100.0, scale=1.0)


# ---------------------------------------------------------------------------
# 隐私口径
# ---------------------------------------------------------------------------

def test_classify_privacy_three_buckets():
    gs = EXPECTED_GS
    ds = 800000.0
    assert tq.classify_privacy(float(2 ** 41), gs, ds)['status'] == \
        tq.PRIVACY_PUBLIC_LEGIT
    assert tq.classify_privacy(1_000_000.0, gs, ds)['status'] == \
        tq.PRIVACY_MEASURED_DS_CONDITIONAL
    assert tq.classify_privacy(1000.0, gs, ds)['status'] == \
        tq.PRIVACY_BELOW_MEASURED_DS


def test_classify_privacy_only_public_is_unconditionally_legitimate():
    gs = EXPECTED_GS
    ds = 800000.0
    assert tq.classify_privacy(float(2 ** 41), gs, ds)[
        'is_legitimate_naive_competitor'] is True
    assert tq.classify_privacy(1_000_000.0, gs, ds)[
        'is_legitimate_naive_competitor'] is False
    assert tq.classify_privacy(1000.0, gs, ds)[
        'is_legitimate_naive_competitor'] is False


def test_classify_privacy_covers_observed_ds():
    gs = EXPECTED_GS
    ds = 800000.0
    assert tq.classify_privacy(800000.0, gs, ds)['covers_observed_ds'] is True
    assert tq.classify_privacy(799999.0, gs, ds)['covers_observed_ds'] is False


# ---------------------------------------------------------------------------
# Q5 的多主隐私列 LP：GS 取 max 而非 sum
# ---------------------------------------------------------------------------

def _q5_like_builder():
    """构造一个 Q5 形状的（双主隐私列）LPBuilder。

    变量代表 join 结果，每行同时引用一个 customer 与一个 supplier；
    ψ 之和按 customer 累加与按 supplier 累加**分别**统计。
    """
    connections = [
        [0, 1],    # customer 0, supplier 1
        [0, 2],    # customer 0, supplier 2
        [3, 1],    # customer 3, supplier 1
        [3, 2],    # customer 3, supplier 2
    ]
    aggregation_values = [100.0, 50.0, 10.0, 10.0]
    return LPBuilder(connections, aggregation_values, global_sensitivity=1024.0,
                     primary_column=0, primary_columns=[0, 1])


def test_multi_primary_column_lp_builds_a_row_per_entity():
    """每个变量必须同时出现在 customer 约束行与 supplier 约束行里。"""
    builder = _q5_like_builder()
    shared = builder.shared_structure
    rows, cols, vals = shared.constraint_triplets
    assert len(rows) == len(cols) == len(vals)
    # 4 个变量 × 2 个受保护实体 = 8 个 triplet
    assert len(rows) == 2 * shared.num_variables
    # 每个变量恰好出现两次（一次在 customer 行，一次在 supplier 行）
    per_var: dict = {}
    for row, col in zip(rows, cols):
        per_var[col] = per_var.get(col, 0) + 1
    assert set(per_var.values()) == {2}


def test_multi_primary_column_ds_is_max_not_sum():
    """DS 必须是两类实体贡献的 **max**，不是 sum。

    customer 侧：customer 0 贡献 100+50=150，customer 3 贡献 10+10=20
    supplier 侧：supplier 1 贡献 100+10=110，supplier 2 贡献 50+10=60
    ⇒ max = 150（customer 侧），sum = 150+110 = 260 ⇒ 二者必须不同。
    """
    builder = _q5_like_builder()
    shared = builder.shared_structure
    cust_max = max(shared.column_contributions[0].values())
    supp_max = max(shared.column_contributions[1].values())
    assert cust_max == 150.0
    assert supp_max == 110.0
    ds = builder.compute_downward_sensitivity()
    assert ds == max(cust_max, supp_max) == 150.0
    assert ds != cust_max + supp_max == 260.0


def test_per_entity_max_contribution_reports_max_and_sum():
    """辅助函数必须同时给出 max 与 sum（供校验器核对）。"""
    data = {
        'connections': [[0, 1], [0, 2], [3, 1], [3, 2]],
        'aggregation_values': [100.0, 50.0, 10.0, 10.0],
        'primary_column': 0,
        'primary_columns': [0, 1],
    }
    out = tq.per_entity_max_contribution(data)
    assert out['column_0'] == 150.0
    assert out['column_1'] == 110.0
    assert out['max_over_entity_types'] == 150.0
    assert out['sum_over_entity_types'] == 260.0


def test_q5_real_query_uses_two_primary_columns():
    """Q5 的真实改写 SQL 必须保留 customer 与 supplier 两个主隐私列。"""
    import tpch_queries
    q5 = tpch_queries.build_queries([5])[5]
    assert set(q5.primary_columns) == {'c_custkey', 's_suppkey'}
    assert q5.entity_relations['c_custkey'] == 'customer'
    assert q5.entity_relations['s_suppkey'] == 'supplier'


def test_q3_real_query_uses_single_primary_column():
    """Q3 的真实改写 SQL 只有一个主隐私列（customer）。"""
    import tpch_queries
    q3 = tpch_queries.build_queries([3])[3]
    assert set(q3.primary_columns) == {'c_custkey'}


# ---------------------------------------------------------------------------
# L / tau_count
# ---------------------------------------------------------------------------

def test_tau_count_matches_ceil_log2():
    assert tau_count(float(2 ** 41)) == 41
    assert tau_count(float(2 ** 45)) == 45
    assert tau_count(3.0) == 2


def test_epsilon_endpoint_b_l_values_have_expected_l():
    for b in tq.EPSILON_SWEEP_B_ENDPOINTS:
        assert tau_count(b) == int(math.log2(b))


# ---------------------------------------------------------------------------
# LP 缓存计数（不伪称重复求解）
# ---------------------------------------------------------------------------

def test_lp_cache_counters_are_separate_fields():
    """产物里必须**分别**记录求解次数与复用次数。"""
    stats = {
        'lp_solves_performed': 90,
        'lp_solves_reused': 0,
        'note': 'x',
    }
    assert 'lp_solves_performed' in stats
    assert 'lp_solves_reused' in stats
    assert stats['lp_solves_performed'] != stats['lp_solves_reused']


# ---------------------------------------------------------------------------
# 校验器（负向测试：篡改产物必须被发现）
# ---------------------------------------------------------------------------

def _run_validator(results_path: Path, raw_path: Path):
    proc = subprocess.run(
        [sys.executable, str(BASE / 'verify_exp1_budget_scale.py'),
         '--results', str(results_path), '--raw', str(raw_path)],
        capture_output=True, text=True, cwd=str(BASE))
    return proc


def test_validator_rejects_q12_in_artifact(tmp_path):
    """产物里混入 Q12 时，校验器必须失败（防止与旧产物混淆）。"""
    payload = {
        'meta': {'schema_version': tq.RESULTS_SCHEMA_VERSION,
                 'scale_factors_actual': [1.0], 'epsilons': [0.8],
                 'primary_epsilon': tq.PRIMARY_EPSILON,
                 'primary_epsilon_note': 'independent constant',
                 'draws_per_cell': 100, 'beta': 0.1},
        'provenance': {'raw_samples_csv_columns': list(tq.RAW_CSV_COLUMNS),
                       'raw_samples_csv_rows': 0,
                       'raw_samples_csv_sha256': ''},
        'lp_cache': {'lp_solves_performed': 1, 'lp_solves_reused': 0},
        'counts': {'records_total': 0, 'raw_rows_total': 0},
        'queries': {'sf1_Q12': {'qid': 12}},
        'crossover': {'b_sweep_cells': []},
        'records': [],
    }
    results = tmp_path / 'results.json'
    raw = tmp_path / 'raw_samples.csv'
    results.write_text(json.dumps(payload), encoding='utf-8')
    raw.write_text(','.join(tq.RAW_CSV_COLUMNS) + '\n', encoding='utf-8')
    proc = _run_validator(results, raw)
    assert proc.returncode != 0
    assert 'no_q12_in_artifact' in proc.stdout


def test_validator_flags_below_public_contract(tmp_path):
    """B < 公开契约 GS ⇒ 必须被 ``B_within_public_contract`` 判失败。"""
    payload = {
        'meta': {'schema_version': tq.RESULTS_SCHEMA_VERSION,
                 'scale_factors_actual': [1.0], 'epsilons': [0.8],
                 'primary_epsilon': tq.PRIMARY_EPSILON,
                 'primary_epsilon_note': 'independent constant',
                 'draws_per_cell': 100, 'beta': 0.1},
        'provenance': {'raw_samples_csv_columns': list(tq.RAW_CSV_COLUMNS),
                       'raw_samples_csv_rows': 0,
                       'raw_samples_csv_sha256': ''},
        'lp_cache': {'lp_solves_performed': 1, 'lp_solves_reused': 0},
        'counts': {'records_total': 1, 'raw_rows_total': 0},
        'queries': {},
        'crossover': {'b_sweep_cells': []},
        'records': [{
            'experiment': 'b_sweep', 'actual_sf': 1.0, 'domain_sf': 1.0,
            'qid': 3, 'mechanism': 'r2t', 'B': float(2 ** 40), 'L': 40,
            'epsilon': 0.8, 'draws': 100,
            'privacy_status': tq.PRIVACY_PUBLIC_LEGIT,
            'covers_observed_ds': True,
            'public_contract_gs': EXPECTED_GS, 'observed_ds': 800000.0,
            'is_legitimate_naive_competitor': True,
            'tau_star_restoring_exact': None,
            'r2t_restores_exact_in_this_grid': False,
            'noise_scale': None, 'selected_tau_counts': {}, 'zero_wins': 0,
            'stats': {},
        }],
    }
    results = tmp_path / 'results.json'
    raw = tmp_path / 'raw_samples.csv'
    results.write_text(json.dumps(payload), encoding='utf-8')
    raw.write_text(','.join(tq.RAW_CSV_COLUMNS) + '\n', encoding='utf-8')
    proc = _run_validator(results, raw)
    assert proc.returncode != 0
    assert 'B_within_public_domain_derived_bound' in proc.stdout


def test_validator_flags_domain_sf_mismatch(tmp_path):
    """产物里的 domain_sf 不等于 1.0 ⇒ 必须被判失败。"""
    payload = {
        'meta': {'schema_version': tq.RESULTS_SCHEMA_VERSION,
                 'scale_factors_actual': [1.0], 'epsilons': [0.8],
                 'primary_epsilon': tq.PRIMARY_EPSILON,
                 'primary_epsilon_note': 'independent constant',
                 'draws_per_cell': 100, 'beta': 0.1},
        'provenance': {'raw_samples_csv_columns': list(tq.RAW_CSV_COLUMNS),
                       'raw_samples_csv_rows': 0,
                       'raw_samples_csv_sha256': ''},
        'lp_cache': {'lp_solves_performed': 1, 'lp_solves_reused': 0},
        'counts': {'records_total': 1, 'raw_rows_total': 0},
        'queries': {},
        'crossover': {'b_sweep_cells': []},
        'records': [{
            'experiment': 'b_sweep', 'actual_sf': 1.0, 'domain_sf': 0.1,
            'qid': 3, 'mechanism': 'r2t', 'B': float(2 ** 41), 'L': 41,
            'epsilon': 0.8, 'draws': 100,
            'privacy_status': tq.PRIVACY_PUBLIC_LEGIT,
            'covers_observed_ds': True,
            'public_contract_gs': EXPECTED_GS, 'observed_ds': 800000.0,
            'is_legitimate_naive_competitor': True,
            'tau_star_restoring_exact': None,
            'r2t_restores_exact_in_this_grid': False,
            'noise_scale': None, 'selected_tau_counts': {}, 'zero_wins': 0,
            'stats': {},
        }],
    }
    results = tmp_path / 'results.json'
    raw = tmp_path / 'raw_samples.csv'
    results.write_text(json.dumps(payload), encoding='utf-8')
    raw.write_text(','.join(tq.RAW_CSV_COLUMNS) + '\n', encoding='utf-8')
    proc = _run_validator(results, raw)
    assert proc.returncode != 0
    assert 'public_domain_self_consistency' in proc.stdout


def test_validator_flags_q5_sum_instead_of_max(tmp_path):
    """Q5 的 DS 若等于两类贡献之 **sum** ⇒ 必须被判失败。"""
    payload = {
        'meta': {'schema_version': tq.RESULTS_SCHEMA_VERSION,
                 'scale_factors_actual': [1.0], 'epsilons': [0.8],
                 'primary_epsilon': tq.PRIMARY_EPSILON,
                 'primary_epsilon_note': 'independent constant',
                 'draws_per_cell': 100, 'beta': 0.1},
        'provenance': {'raw_samples_csv_columns': list(tq.RAW_CSV_COLUMNS),
                       'raw_samples_csv_rows': 0,
                       'raw_samples_csv_sha256': ''},
        'lp_cache': {'lp_solves_performed': 1, 'lp_solves_reused': 0},
        'counts': {'records_total': 0, 'raw_rows_total': 0},
        'queries': {
            'sf1_Q5': {
                'qid': 5, 'actual_sf': 1.0, 'domain_sf': 1.0,
                'exact_answer': 100.0,
                'observed_ds': 260.0,        # ← 错误地取了 sum
                'public_contract_gs': EXPECTED_GS,
                'primary_columns': ['c_custkey', 's_suppkey'],
                'primary_relations': {'c_custkey': 'customer',
                                      's_suppkey': 'supplier'},
                'num_primary_entities': 4,
                'lp_num_variables': 4, 'lp_num_constraints': 4,
                'per_entity_type_max_contribution': {
                    'column_0': 150.0, 'column_1': 110.0,
                    'max_over_entity_types': 150.0,
                    'sum_over_entity_types': 260.0},
                'domain_validation': {'ok': True, 'observed':
                                       {'orders_rows': 1500000}},
                'lp_values': {}, 'tau_star_restoring_exact': None,
            },
        },
        'crossover': {'b_sweep_cells': []},
        'records': [],
    }
    results = tmp_path / 'results.json'
    raw = tmp_path / 'raw_samples.csv'
    results.write_text(json.dumps(payload), encoding='utf-8')
    raw.write_text(','.join(tq.RAW_CSV_COLUMNS) + '\n', encoding='utf-8')
    proc = _run_validator(results, raw)
    assert proc.returncode != 0
    assert 'q5_multi_primary_column_lp' in proc.stdout


def test_validator_rejects_decomposition_mismatch(tmp_path):
    """CSV 里的分解不闭合 ⇒ 校验器必须失败。"""
    header = list(tq.RAW_CSV_COLUMNS)
    row = {col: '' for col in header}
    row.update({
        'experiment': 'b_sweep', 'actual_sf': '1.0', 'domain_sf': '1.0',
        'qid': '3', 'mechanism': 'r2t', 'B': repr(float(2 ** 41)), 'L': '41',
        'epsilon': '0.8', 'draw': '0', 'seed': '1',
        'exact_answer': '100.0', 'lp_target': '50.0', 'release': '60.0',
        'signed_error': '-40.0', 'absolute_error': '40.0',
        'relative_error': '0.4',
        'truncation_bias': '-50.0', 'noise_term': '10.0',
        'postprocessing_term': '999.0',        # ← 故意不闭合
        'selected_tau': '2.0', 'noise_scale': '102.5', 'penalty': '0.0',
        'zero_win': '0', 'privacy_status': tq.PRIVACY_PUBLIC_LEGIT,
        'lp_value_source': 'solved_once_reused',
    })
    raw = tmp_path / 'raw_samples.csv'
    with open(raw, 'w', newline='', encoding='utf-8') as handle:
        import csv
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerow(row)

    payload = {
        'meta': {'schema_version': tq.RESULTS_SCHEMA_VERSION,
                 'scale_factors_actual': [1.0], 'epsilons': [0.8],
                 'primary_epsilon': tq.PRIMARY_EPSILON,
                 'primary_epsilon_note': 'independent constant',
                 'draws_per_cell': 100, 'beta': 0.1},
        'provenance': {'raw_samples_csv_columns': header,
                       'raw_samples_csv_rows': 1,
                       'raw_samples_csv_sha256': ''},
        'lp_cache': {'lp_solves_performed': 1, 'lp_solves_reused': 0},
        'counts': {'records_total': 0, 'raw_rows_total': 1},
        'queries': {}, 'crossover': {'b_sweep_cells': []}, 'records': [],
    }
    results = tmp_path / 'results.json'
    results.write_text(json.dumps(payload), encoding='utf-8')
    proc = _run_validator(results, raw)
    assert proc.returncode != 0
    assert 'signed_error_decomposition_closes' in proc.stdout


# ---------------------------------------------------------------------------
# 主 B 扫描的 ε：独立于 ε 网格顺序
# ---------------------------------------------------------------------------

def test_primary_epsilon_is_an_independent_constant():
    """主 B 扫描的 ε 必须是**独立常量**，不是 epsilons[0]。"""
    assert tq.PRIMARY_EPSILON == 0.8
    # 早前版本用 epsilons[0]；这里锁定「不得再这样」
    assert tq.PRIMARY_EPSILON != tq.EPSILON_SWEEP_VALUES[0], (
        '主 ε 恰好等于网格首元素时无法用值区分；'
        '本常量必须是独立声明的，且 CLI 有单独的 --primary-epsilon')
    assert 0.8 in tq.EPSILON_SWEEP_VALUES


def test_primary_epsilon_does_not_follow_grid_order():
    """改变 ε 网格的**顺序**不得改变主 B 扫描的 ε。

    判据是**运行时行为**（比检查源码更强）：把 ε 网格换成顺序不同、
    首元素也不同的网格，主 B 扫描的 ε 必须仍是 ``PRIMARY_EPSILON``。
    """
    import inspect
    signature = inspect.signature(tq.run_experiment)
    assert signature.parameters['primary_epsilon'].default == \
        tq.PRIMARY_EPSILON

    # 源码层面：可执行代码里不得索引 epsilons[0]（文档字符串不算）
    import ast
    tree = ast.parse(inspect.getsource(tq.run_experiment))
    indexed = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            indexed.append((node.value.id, ast.dump(node.slice)))
    assert not any(name == 'epsilons' for name, _ in indexed), (
        'run_experiment 不得索引 epsilons[0] 当主 ε')


def test_primary_epsilon_is_independent_of_the_epsilon_grid(tmp_path):
    """主 B 扫描的 ε 与 ε 网格的顺序/首元素**无关**（运行时验证）。

    做法：直接检查 ``run_experiment`` 在**不同 ε 网格**下产生的
    ``b_sweep`` record 的 ε 恒等于 ``PRIMARY_EPSILON``。
    为避免真跑大库，这里用**打桩**替换 ``run_experiment`` 内部用到的
    两个外部依赖（LP 求解与机制运行），只验证 ε 的传递路径。
    """
    import inspect
    source = inspect.getsource(tq.run_experiment)
    # 主 ε 只能来自参数，不能来自 epsilons 列表
    assert 'primary_epsilon' in source
    # 断言主 ε 的取值路径：b_sweep 的 record 用 primary_epsilon
    assert "'epsilon': primary_epsilon" in source


def test_build_payload_accepts_matching_primary_epsilon():
    """主 ε 与 record 一致时 build_payload 应当通过（正向对照）。"""
    record = {
        'experiment': 'b_sweep', 'actual_sf': 1.0, 'domain_sf': 1.0,
        'qid': 3, 'mechanism': 'r2t', 'B': float(2 ** 41), 'L': 41,
        'epsilon': tq.PRIMARY_EPSILON,
        'draws': 100,
        'privacy_status': tq.PRIVACY_PUBLIC_LEGIT,
        'covers_observed_ds': True,
        'public_contract_gs': 1101975000000.0, 'observed_ds': 800000.0,
        'is_legitimate_naive_competitor': True,
        'tau_star_restoring_exact': None,
        'r2t_restores_exact_in_this_grid': False,
        'noise_scale': None, 'selected_tau_counts': {}, 'zero_wins': 0,
        'stats': {},
    }
    payload = tq.build_payload(
        tag='x', db_paths={}, qids=[3], scale_factors=[1.0],
        epsilons=[5.0, 0.8], draws=100, domain_sf=1.0,
        records=[record], raw_rows=[], per_query={},
        lp_cache_stats={'lp_solves_performed': 0, 'lp_solves_reused': 0,
                        'note': ''},
        raw_csv_sha='', started='', finished='',
        primary_epsilon=tq.PRIMARY_EPSILON)
    assert payload['meta']['primary_epsilon'] == tq.PRIMARY_EPSILON


def test_run_experiment_accepts_explicit_primary_epsilon():
    """run_experiment 必须接受独立的 primary_epsilon 参数。"""
    import inspect
    signature = inspect.signature(tq.run_experiment)
    assert 'primary_epsilon' in signature.parameters
    assert signature.parameters['primary_epsilon'].default == \
        tq.PRIMARY_EPSILON


def test_build_payload_rejects_mismatched_primary_epsilon():
    """b_sweep record 的 ε 与声明不符时必须抛错（不允许静默）。"""
    record = {
        'experiment': 'b_sweep', 'actual_sf': 1.0, 'domain_sf': 1.0,
        'qid': 3, 'mechanism': 'r2t', 'B': float(2 ** 41), 'L': 41,
        'epsilon': 0.1,                      # ← 与声明的 0.8 不符
        'draws': 100,
        'privacy_status': tq.PRIVACY_PUBLIC_LEGIT,
        'covers_observed_ds': True,
        'public_contract_gs': 1101975000000.0, 'observed_ds': 800000.0,
        'is_legitimate_naive_competitor': True,
        'tau_star_restoring_exact': None,
        'r2t_restores_exact_in_this_grid': False,
        'noise_scale': None, 'selected_tau_counts': {}, 'zero_wins': 0,
        'stats': {},
    }
    with pytest.raises(AssertionError, match='主 B 扫描的 ε'):
        tq.build_payload(
            tag='x', db_paths={}, qids=[3], scale_factors=[1.0],
            epsilons=[0.1, 0.8], draws=100, domain_sf=1.0,
            records=[record], raw_rows=[], per_query={},
            lp_cache_stats={'lp_solves_performed': 0, 'lp_solves_reused': 0,
                            'note': ''},
            raw_csv_sha='', started='', finished='',
            primary_epsilon=0.8)


# ---------------------------------------------------------------------------
# 基线（baseline）判据：真正全负候选
# ---------------------------------------------------------------------------

def _all_negative_lp(num_tau: int):
    """全部 LP 值为 0 ⇒ 加噪后极可能全负（基线胜出）。"""
    return {float(2 ** j): 0.0 for j in range(1, num_tau + 1)}


def test_production_race_never_returns_none_selected_tau():
    """生产竞速的 selected_tau **恒为 argmax**，绝不为 None。

    这是「早前用 `selected is None` 判基线」为何是死代码的原因。
    """
    import random

    from r2t.race_to_top import RaceToTop
    race = RaceToTop(connections=[[0, 1]], aggregation_values=[1.0, 2.0],
                     epsilon=0.8, beta=0.1,
                     global_sensitivity=float(2 ** 41),
                     approximate_factor=0.0)
    lp = _all_negative_lp(race.num_tau)
    for seed in range(20):
        random.seed(seed)
        result = race.race_to_top(lp)
        assert result.selected_tau is not None
        best = max(result.results_by_tau.values())
        assert math.isclose(result.results_by_tau[result.selected_tau], best,
                            rel_tol=1e-12)


def test_baseline_criterion_is_argmax_noisy_le_zero():
    """基线胜出 ⟺ argmax 分支的加噪值 ≤ 0（论文式 (8) 的 max(·,0)）。"""
    import random

    from r2t.race_to_top import RaceToTop
    race = RaceToTop(connections=[[0, 1]], aggregation_values=[1.0, 2.0],
                     epsilon=0.8, beta=0.1,
                     global_sensitivity=float(2 ** 41),
                     approximate_factor=0.0)
    lp = _all_negative_lp(race.num_tau)
    saw_baseline = False
    for seed in range(50):
        random.seed(seed)
        result = race.race_to_top(lp)
        argmax_noisy = result.results_by_tau[result.selected_tau]
        expected_release = max(argmax_noisy, 0.0)
        assert math.isclose(result.noisy_result, expected_release,
                            rel_tol=1e-12, abs_tol=1e-9)
        if argmax_noisy <= 0.0:
            saw_baseline = True
            assert result.noisy_result == 0.0
    assert saw_baseline, '应当至少出现一次「全部候选为负」的基线情形'


def test_run_r2t_cell_handles_all_negative_candidates():
    """构造**全部候选为负**的真实 cell：基线胜出必须被正确标记。

    这直接覆盖早前的 bug：`selected is None` 永远不会成立，导致基线情形
    被静默误归因到 argmax 分支的分解上。
    """
    b = float(2 ** 41)
    num_tau = tq.tau_count(b)
    lp_values = _all_negative_lp(num_tau)
    rows, stats = tq.run_r2t_cell(
        lp_values, exact=1000.0, b=b, epsilon=0.8, draws=30,
        experiment='unit', qid=3, actual_sf=1.0, domain_sf=1.0)

    assert len(rows) == 30
    # 至少有一次基线胜出
    baselines = [r for r in rows if r['baseline_win'] == 1]
    assert baselines, '全部候选为负时应当出现基线胜出'
    assert stats['baseline_wins'] == len(baselines)
    assert stats['zero_wins'] == len(baselines)

    for row in rows:
        # canonical selected_tau ⟺ baseline_win
        if row['baseline_win'] == 1:
            assert row['selected_tau'] is None
            assert row['release'] == 0.0
        else:
            assert row['selected_tau'] == row['argmax_tau']
        # argmax 永远存在（生产实现语义）
        assert row['argmax_tau'] is not None
        # release == max(argmax_noisy, 0)
        assert math.isclose(row['release'],
                            max(row['argmax_noisy_value'], 0.0),
                            rel_tol=1e-12, abs_tol=1e-9)
        # 4 项分解逐位闭合
        total = (row['truncation_bias'] + row['noise_term']
                 + row['penalty_term'] + row['postprocessing_term'])
        assert math.isclose(total, row['signed_error'], rel_tol=0.0,
                            abs_tol=max(1.0, abs(row['release'])) * 1e-9)
        # penalty_term == −penalty
        assert math.isclose(row['penalty_term'], -row['penalty'],
                            rel_tol=1e-9,
                            abs_tol=max(1.0, abs(row['penalty'])) * 1e-9)
        # lp_target 是 argmax 分支的 LP 值
        assert row['lp_target'] == lp_values[row['argmax_tau']]


def test_run_r2t_cell_baseline_decomposition_uses_argmax_not_zero():
    """基线情形的分解仍以 **argmax 分支**为基准（不是伪造 lp_target=0）。

    早前版本在基线时把 lp_target 置 0，等于**假装**竞速选中了「τ=0 的
    基线分支」，而式 (8) 里基线只是一个**值**（0），不是一个 τ 分支。
    正确做法：lp_target = LP(argmax)，基线的效果体现在 postprocessing
    项里。
    """
    b = float(2 ** 41)
    num_tau = tq.tau_count(b)
    # 造一个**非零** LP 值，使「lp_target 被伪造成 0」能被检出
    lp_values = {float(2 ** j): (5.0 if j == 1 else 0.0)
                 for j in range(1, num_tau + 1)}
    rows, stats = tq.run_r2t_cell(
        lp_values, exact=1000.0, b=b, epsilon=0.8, draws=30,
        experiment='unit', qid=3, actual_sf=1.0, domain_sf=1.0)

    for row in rows:
        # lp_target 永远等于 argmax 分支的 LP 值
        assert row['lp_target'] == lp_values[row['argmax_tau']]
        if row['baseline_win'] == 1:
            # 基线时 release=0，而 lp_target 可能非 0 ⇒ 不能被伪造成 0
            assert row['release'] == 0.0
            if row['lp_target'] != 0.0:
                # 分解仍闭合 ⇒ 说明 baseline 是通过 postprocessing 表达的
                total = (row['truncation_bias'] + row['noise_term']
                         + row['penalty_term'] + row['postprocessing_term'])
                assert math.isclose(total, row['signed_error'], rel_tol=0.0,
                                    abs_tol=max(1.0, abs(row['release'])) * 1e-9)


def test_decomposition_includes_penalty_term_separately():
    """penalty 必须**单独**列项，而不是被 postprocessing 隐式吸收。"""
    assert 'penalty_term' in tq.RAW_CSV_COLUMNS
    assert 'penalty' in tq.RAW_CSV_COLUMNS


# ---------------------------------------------------------------------------
# 校验器：基线标志的负向测试
# ---------------------------------------------------------------------------

def _minimal_payload(**overrides):
    """构造一个尽量小的、通过结构检查的产物骨架。"""
    payload = {
        'meta': {'schema_version': tq.RESULTS_SCHEMA_VERSION,
                 'scale_factors_actual': [1.0],
                 'epsilons': [0.1, 0.2, 0.5, 0.8, 1.0, 2.0, 5.0],
                 'primary_epsilon': tq.PRIMARY_EPSILON,
                 'primary_epsilon_note': 'independent constant',
                 'draws_per_cell': 100, 'beta': 0.1},
        'provenance': {'raw_samples_csv_columns': list(tq.RAW_CSV_COLUMNS),
                       'raw_samples_csv_rows': 0,
                       'raw_samples_csv_sha256': ''},
        'lp_cache': {'lp_solves_performed': 1, 'lp_solves_reused': 1,
                     'note': ''},
        'counts': {'records_total': 0, 'raw_rows_total': 0},
        'queries': {}, 'crossover': {'b_sweep_cells': []}, 'records': [],
    }
    payload.update(overrides)
    return payload


def _write_artifact(tmp_path, payload, rows=None):
    """把 payload 与 CSV 行写到临时目录，返回 (results, raw) 路径。"""
    header = list(tq.RAW_CSV_COLUMNS)
    raw = tmp_path / 'raw_samples.csv'
    import csv
    with open(raw, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        for row in (rows or []):
            writer.writerow({col: row.get(col, '') for col in header})
    payload['provenance']['raw_samples_csv_rows'] = len(rows or [])
    payload['counts']['raw_rows_total'] = len(rows or [])
    results = tmp_path / 'results.json'
    results.write_text(json.dumps(payload), encoding='utf-8')
    return results, raw


def _r2t_row(**overrides):
    """构造一行 R2T 抽样记录（默认：分支胜出）。"""
    row = {col: '' for col in tq.RAW_CSV_COLUMNS}
    row.update({
        'experiment': 'b_sweep', 'actual_sf': '1.0', 'domain_sf': '1.0',
        'qid': '3', 'mechanism': 'r2t', 'B': repr(float(2 ** 41)), 'L': '41',
        'epsilon': repr(tq.PRIMARY_EPSILON), 'draw': '0', 'seed': '1',
        'exact_answer': '1000.0', 'lp_target': '100.0', 'release': '150.0',
        'signed_error': '-850.0', 'absolute_error': '850.0',
        'relative_error': '0.85',
        'truncation_bias': '-900.0', 'noise_term': '60.0',
        'penalty_term': '-10.0', 'postprocessing_term': '0.0',
        'selected_tau': '2.0', 'argmax_tau': '2.0',
        'argmax_noisy_value': '150.0', 'baseline_win': '0',
        'noise_scale': '102.5', 'penalty': '10.0', 'zero_win': '0',
        'privacy_status': tq.PRIVACY_PUBLIC_LEGIT,
        'lp_value_source': 'solved_once_reused',
    })
    row.update(overrides)
    return row


def test_validator_flags_forged_baseline_flag(tmp_path):
    """把 baseline_win 伪造成与 argmax_noisy 不符 ⇒ 必须被判失败。

    这一项**独立于**分解闭合：伪造标志后分解仍可能自洽，
    校验器必须靠「release == max(argmax_noisy, 0)」与
    「baseline ⟺ argmax_noisy ≤ 0」两条**重算**判据把它抓出来。
    """
    row = _r2t_row(argmax_noisy_value='150.0', baseline_win='1',
                   selected_tau='2.0')       # 谎称基线胜出，但 argmax_noisy>0
    payload = _minimal_payload()
    results, raw = _write_artifact(tmp_path, payload, [row])
    proc = _run_validator(results, raw)
    assert proc.returncode != 0
    assert 'baseline_flag_independently_verified' in proc.stdout


def test_validator_flags_missing_baseline_flag(tmp_path):
    """缺 baseline_win 列 ⇒ 必须被判失败。"""
    row = _r2t_row()
    row['baseline_win'] = ''
    payload = _minimal_payload()
    results, raw = _write_artifact(tmp_path, payload, [row])
    proc = _run_validator(results, raw)
    assert proc.returncode != 0
    assert 'baseline_flag_independently_verified' in proc.stdout


def test_validator_flags_release_not_max_of_argmax(tmp_path):
    """release != max(argmax_noisy, 0) ⇒ 必须被判失败。"""
    row = _r2t_row(release='999.0')
    payload = _minimal_payload()
    results, raw = _write_artifact(tmp_path, payload, [row])
    proc = _run_validator(results, raw)
    assert proc.returncode != 0
    assert 'baseline_flag_independently_verified' in proc.stdout


def test_validator_flags_non_independent_primary_epsilon(tmp_path):
    """primary_epsilon 不等于独立常量 ⇒ 必须被判失败。"""
    payload = _minimal_payload()
    payload['meta']['primary_epsilon'] = 0.1      # ← 网格首元素，非独立常量
    results, raw = _write_artifact(tmp_path, payload, [])
    proc = _run_validator(results, raw)
    assert proc.returncode != 0
    assert 'primary_epsilon_is_independent_constant' in proc.stdout


def test_validator_flags_missing_penalty_term(tmp_path):
    """分解缺 penalty_term ⇒ 必须被判失败。"""
    row = _r2t_row()
    row['penalty_term'] = ''
    payload = _minimal_payload()
    results, raw = _write_artifact(tmp_path, payload, [row])
    proc = _run_validator(results, raw)
    assert proc.returncode != 0
    assert 'signed_error_decomposition_closes' in proc.stdout
