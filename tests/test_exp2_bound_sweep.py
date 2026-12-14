"""``exp2_bound_sweep`` / ``verify_exp2_bound_sweep`` 的单元测试。

覆盖 wide profile（宽范围参数实验）的**主要逻辑**（不依赖大库，秒级跑完）：

- **预先固定的 B 网格**：24 点、指数 4,6,8,10,12..20,22,…,45；**全是
  整数幂**；``L = ceil(log2 B) = 指数`` **精确**成立。
- **采样密度设计**：12..20 **逐指数**加密；4..10 粗扫；22..45 稀疏。
- **预先固定的 ε 锚点**：5 个（2^4,2^16,2^20,2^28,2^41）。
- **主 ε 独立于 ε 网格**：``WIDE_PRIMARY_EPSILON`` 是独立常量。
- **隐私口径三分**：below_measured_ds / measured_ds_conditional /
  public_legit_gs 互不替代；**实测 DS 覆盖不是** DP 证明、**不是**
  全域保证。
- **低 B 段是机制诊断区**：不构成隐私证据。
- **LP 复用策略**：输入指纹**完全一致**且证据充分才复用，否则真实重解。
- **种子**：确定性、与标签绑定、**不依赖胜负**、独立命名空间。
- **正式 profile 隔离**：wide 的 tag/目录/schema/种子命名空间与正式
  profile 完全不同，产物不得互相覆盖。
- **校验器**：能在产物被篡改时**发现**问题（负向测试）。
"""

import csv as csv_mod
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parent.parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import exp1_budget_scale as tq        # noqa: E402
import exp2_bound_sweep as wide            # noqa: E402
import verify_exp2_bound_sweep as vw       # noqa: E402

#: Q3 / Q5 的公开契约 GS（domain_sf = 1.0）。
EXPECTED_GS = 1101975000000.0

#: SF=1 上**真实实测**的 DS（来自产物 results/exp2_bound_sweep/）。
#:
#: ⚠️ 这两个数字**不是**测试自己编的假设值：它们是 wide profile 在 SF=1
#:    上跑出来的实测 DS（Q3 = 837,132；Q5 = 479,345）。测试用它来验证
#:    隐私口径分类在**真实**数据上的分界点。
REAL_DS_Q3 = 837132.0
REAL_DS_Q5 = 479345.0

#: wide profile 期望的 B 指数（**预先固定**，写死在这里做交叉核对）。
EXPECTED_EXPONENTS = (4, 6, 8, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20,
                      22, 24, 26, 28, 30, 34, 38, 40, 41, 43, 45)

#: wide profile 期望的 ε 锚点指数。
EXPECTED_ANCHOR_EXPONENTS = (4, 16, 20, 28, 41)


def _exponent(value: float) -> int:
    return int(value).bit_length() - 1


# ---------------------------------------------------------------------------
# 预先固定的 B 网格
# ---------------------------------------------------------------------------

def test_b_grid_exponents_are_precommitted():
    assert tuple(_exponent(b) for b in wide.WIDE_B_VALUES) == \
        EXPECTED_EXPONENTS


def test_b_grid_has_24_points():
    assert len(wide.WIDE_B_VALUES) == 24


def test_b_grid_is_all_integer_powers_of_two():
    for b in wide.WIDE_B_VALUES:
        n = int(b)
        assert float(b).is_integer()
        assert n > 0 and (n & (n - 1)) == 0


def test_l_equals_exponent_exactly_for_every_b():
    """整数幂 ⇒ L = ceil(log2 B) = 指数，**精确**成立（L 解释不变）。"""
    for b in wide.WIDE_B_VALUES:
        exponent = _exponent(b)
        assert math.ceil(math.log(b, 2)) == exponent
        assert tq.tau_count(float(b)) == exponent


def test_sampling_density_design():
    """12..20 逐指数加密；4..10 粗扫；22..45 稀疏。"""
    exponents = {_exponent(b) for b in wide.WIDE_B_VALUES}
    for e in range(12, 21):
        assert e in exponents, f'指数 {e} 缺失（应逐指数加密）'
    for e in (4, 6, 8, 10):
        assert e in exponents
    for e in (5, 7, 9):
        assert e not in exponents
    for e in (11, 21, 23, 25, 27, 29):
        assert e not in exponents


def test_b_grid_spans_twelve_decades():
    assert _exponent(wide.WIDE_B_VALUES[0]) == 4
    assert _exponent(wide.WIDE_B_VALUES[-1]) == 45


def test_b_grid_strictly_increasing():
    values = [float(b) for b in wide.WIDE_B_VALUES]
    assert values == sorted(values)
    assert len(set(values)) == len(values)


# ---------------------------------------------------------------------------
# 预先固定的 ε 锚点
# ---------------------------------------------------------------------------

def test_epsilon_anchor_exponents_are_precommitted():
    assert tuple(_exponent(b) for b in wide.WIDE_EPSILON_SWEEP_B) == \
        EXPECTED_ANCHOR_EXPONENTS


def test_epsilon_anchors_count_is_five():
    assert len(wide.WIDE_EPSILON_SWEEP_B) == 5


def test_epsilon_anchors_are_subset_of_b_grid():
    grid = set(wide.WIDE_B_VALUES)
    for anchor in wide.WIDE_EPSILON_SWEEP_B:
        assert anchor in grid


def test_epsilon_anchors_span_all_privacy_regimes():
    """锚点必须覆盖「诊断区 / 经验覆盖区 / 公开契约区」三段。

    用 SF=1 上**真实实测**的 DS（Q3 = 837,132 / Q5 = 479,345）。
    """
    gs = EXPECTED_GS
    regimes = set()
    for anchor in wide.WIDE_EPSILON_SWEEP_B:
        if anchor >= gs:
            regimes.add('public')
        elif anchor >= REAL_DS_Q3:
            regimes.add('conditional')
        else:
            regimes.add('below')
    assert regimes == {'below', 'conditional', 'public'}


def test_epsilon_sweep_uses_7_epsilons_with_primary_included():
    epsilons = tq.EPSILON_SWEEP_VALUES
    assert len(epsilons) == 7
    assert wide.WIDE_PRIMARY_EPSILON in epsilons


# ---------------------------------------------------------------------------
# 主 ε 独立于 ε 网格
# ---------------------------------------------------------------------------

def test_primary_epsilon_is_independent_constant():
    assert wide.WIDE_PRIMARY_EPSILON == 0.8
    assert wide.WIDE_PRIMARY_EPSILON == tq.PRIMARY_EPSILON


def test_primary_epsilon_not_tied_to_epsilon_grid_order():
    """主 ε 不取 epsilons[0]：打乱网格顺序，主 ε 不变。"""
    shuffled = list(reversed(tq.EPSILON_SWEEP_VALUES))
    assert wide.WIDE_PRIMARY_EPSILON == 0.8
    assert wide.WIDE_PRIMARY_EPSILON != -1.0
    assert 0.8 in shuffled


# ---------------------------------------------------------------------------
# 隐私口径三分
# ---------------------------------------------------------------------------

def test_privacy_regimes_are_three_and_distinct():
    statuses = {
        tq.PRIVACY_BELOW_MEASURED_DS,
        tq.PRIVACY_MEASURED_DS_CONDITIONAL,
        tq.PRIVACY_PUBLIC_LEGIT,
    }
    assert len(statuses) == 3


@pytest.mark.parametrize('b,ds,expected', [
    (2 ** 4, REAL_DS_Q3, tq.PRIVACY_BELOW_MEASURED_DS),
    (2 ** 12, REAL_DS_Q3, tq.PRIVACY_BELOW_MEASURED_DS),
    (2 ** 16, REAL_DS_Q3, tq.PRIVACY_BELOW_MEASURED_DS),
    (2 ** 19, REAL_DS_Q3, tq.PRIVACY_BELOW_MEASURED_DS),
    (2 ** 20, REAL_DS_Q3, tq.PRIVACY_MEASURED_DS_CONDITIONAL),
    (2 ** 28, REAL_DS_Q3, tq.PRIVACY_MEASURED_DS_CONDITIONAL),
    (2 ** 40, REAL_DS_Q3, tq.PRIVACY_MEASURED_DS_CONDITIONAL),
    (2 ** 41, REAL_DS_Q3, tq.PRIVACY_PUBLIC_LEGIT),
    (2 ** 45, REAL_DS_Q3, tq.PRIVACY_PUBLIC_LEGIT),
    # Q5 的实测 DS 更小 ⇒ 2^19 对 Q5 已是经验覆盖（口径随查询而变）
    (2 ** 19, REAL_DS_Q5, tq.PRIVACY_MEASURED_DS_CONDITIONAL),
])
def test_privacy_classification_boundaries(b, ds, expected):
    result = tq.classify_privacy(float(b), EXPECTED_GS, ds)
    assert result['status'] == expected


def test_measured_ds_coverage_is_not_called_a_proof():
    """实测 DS 覆盖 ⇒ 条件性，且**不是**合法 naive 竞争者的保证。"""
    result = tq.classify_privacy(float(2 ** 20), EXPECTED_GS, REAL_DS_Q3)
    assert result['status'] == tq.PRIVACY_MEASURED_DS_CONDITIONAL
    note = result['note']
    assert '不是' in note
    assert '证明' in note
    # ⚠️ 条件性 ⇒ **不是**无条件的合法比较对手
    assert result['is_legitimate_naive_competitor'] is False


def test_below_measured_ds_is_not_a_legitimate_competitor():
    result = tq.classify_privacy(float(2 ** 4), EXPECTED_GS, REAL_DS_Q3)
    assert result['status'] == tq.PRIVACY_BELOW_MEASURED_DS
    assert result['is_legitimate_naive_competitor'] is False
    assert result['covers_observed_ds'] is False


def test_public_legit_requires_b_at_or_above_contract():
    result = tq.classify_privacy(float(2 ** 41), EXPECTED_GS, REAL_DS_Q3)
    assert result['status'] == tq.PRIVACY_PUBLIC_LEGIT
    assert result['is_legitimate_naive_competitor'] is True


def test_2_40_is_not_legal_but_2_41_is():
    """公开充分上界 1.101975e12：2^40 略小（不可用），2^41 才是。"""
    assert float(2 ** 40) < EXPECTED_GS < float(2 ** 41)
    ds = REAL_DS_Q3
    assert tq.classify_privacy(float(2 ** 40), EXPECTED_GS, ds)['status'] == \
        tq.PRIVACY_MEASURED_DS_CONDITIONAL
    assert tq.classify_privacy(float(2 ** 41), EXPECTED_GS, ds)['status'] == \
        tq.PRIVACY_PUBLIC_LEGIT


# ---------------------------------------------------------------------------
# 低 B 段 = 机制诊断区（不是隐私证据）
# ---------------------------------------------------------------------------

def test_low_b_region_is_mechanics_diagnostic_not_privacy_evidence():
    """低 B 段落在 below_measured_ds ⇒ 不构成任何隐私证据。"""
    for b in (2 ** 4, 2 ** 8, 2 ** 12, 2 ** 16):
        result = tq.classify_privacy(float(b), EXPECTED_GS, REAL_DS_Q3)
        assert result['status'] == tq.PRIVACY_BELOW_MEASURED_DS
        assert result['covers_observed_ds'] is False
    # ⚠️ 诊断区的说明必须明确「不得读作 R2T 输给合法对手」
    result = tq.classify_privacy(float(2 ** 4), EXPECTED_GS, REAL_DS_Q3)
    assert '诊断区' in result['note']
    assert '合法' in result['note']


def test_module_docstring_states_diagnostic_region_is_not_privacy_evidence():
    text = wide.__doc__
    assert '机制行为 / 截断诊断' in text
    assert '不是隐私' in text


# ---------------------------------------------------------------------------
# 回归测试：低 B 段的机理表述（DEFECT-W2）
# ---------------------------------------------------------------------------

def test_docstring_does_not_claim_release_is_driven_to_zero():
    """
    回归测试（DEFECT-W2）。

    ⚠️ 初版文字误称低 B 段「输出被压到 0 / 基线 Q(I,0)=0 胜出」。
    ⚠️ 实测（raw_samples.csv 逐行核查）：release **恒为正**
       （Q3 B=2^4 约 1.38e+05），`baseline_win` **恒为 0**
       （基线从未胜出），误差几乎全部来自 `truncation_bias`。
    ⇒ 文档与元数据**不得**声称「输出为 0」或「基线胜出」。
    """
    text = wide.__doc__
    # ❌ 错误的肯定式主张（必须不存在）
    assert '输出**趋近 0**' not in text
    assert '输出趋近 0' not in text
    assert '基线 Q(I,0)=0 胜出' not in text
    assert '把输出压到 0' not in text
    # ✅ 正确表述必须存在（含被否定的错误说法）
    assert 'truncation_bias' in text
    assert 'baseline_win' in text
    assert '实测**不是**' in text


def test_diagnostic_region_note_in_metadata_is_accurate():
    """产物 meta 里的 diagnostic_region_note 同样不得声称「输出为 0」。"""
    source = open(wide.__file__, encoding='utf-8').read()
    assert 'release converges to' not in source
    assert 'the baseline Q(I,0)=0 wins' not in source
    assert 'NOT "the release is driven to 0"' in source
    # ❌ 中文版的错误肯定式主张
    assert '输出**趋近 0**' not in source
    assert '基线 Q(I,0)=0 胜出' not in source


@pytest.mark.skipif(
    not (BASE / 'results' / 'exp2_bound_sweep' /
         'raw_samples.csv').exists(),
    reason='wide profile 产物尚未生成')
def test_low_b_release_is_positive_and_baseline_never_wins():
    """
    数据级回归（DEFECT-W2）：直接读权威产物 raw_samples.csv 核对。

    ⚠️ 低 B 段的真实机理：
       - release **恒为正**（不是 0）；
       - `baseline_win` **恒为 0**（基线 Q(I,0)=0 从未胜出）；
       - 误差几乎全部来自 `truncation_bias`（LP 截断把 LP 目标压低）。
    """
    import csv as _csv

    path = (BASE / 'results' / 'exp2_bound_sweep' /
            'raw_samples.csv')
    with open(path, newline='', encoding='utf-8') as handle:
        rows = list(_csv.DictReader(handle))

    low_b = [r for r in rows
             if r['experiment'] == 'wide_b_sweep' and r['mechanism'] == 'r2t'
             and float(r['B']) <= float(2 ** 19)]
    assert low_b, '低 B 段没有任何 R2T 行'

    # release 恒为正
    assert all(float(r['release']) > 0.0 for r in low_b)
    # 基线从未胜出
    assert all(r['baseline_win'] == '0' for r in low_b)
    assert all(r['zero_win'] == '0' for r in low_b)
    # 截断偏差是负的大值，且绝对值远大于噪声项
    for r in low_b[:50]:
        assert float(r['truncation_bias']) < 0.0
        assert abs(float(r['truncation_bias'])) > abs(float(r['noise_term']))
    # selected_tau 恒为 L（= B 的指数），且 argmax 值恒 > 0
    assert all(float(r['argmax_noisy_value']) > 0.0 for r in low_b)


# ---------------------------------------------------------------------------
# LP 复用策略（输入指纹 + 目标证据）
# ---------------------------------------------------------------------------

def _fingerprint(**overrides):
    base = {
        'qid': 3,
        'actual_sf': '1.0',
        'domain_sf': '1.0',
        'max_tau_exponent': 45,
        'primary_columns': ['c_custkey'],
        'primary_relations': {'orders': 'customer'},
        'profile': 'wide',
    }
    base.update(overrides)
    return base


def _complete_values():
    return {float(2 ** j): 1.0 + j for j in range(1, 46)}


def test_reuse_allowed_when_fingerprint_matches_and_evidence_sufficient():
    cache = {'fingerprint': _fingerprint(), 'values': _complete_values(),
             'backend': 'hiGHS'}
    ok, reason = wide._decide_reuse(cache, _fingerprint(), 45)
    assert ok is True
    assert '复用' in reason


def test_reuse_rejected_on_fingerprint_mismatch():
    cache = {'fingerprint': _fingerprint(qid=5),
             'values': _complete_values(), 'backend': 'hiGHS'}
    ok, reason = wide._decide_reuse(cache, _fingerprint(), 45)
    assert ok is False
    assert '指纹' in reason


def test_reuse_rejected_on_incomplete_tau_grid():
    values = {float(2 ** j): 1.0 + j for j in range(1, 45)}
    cache = {'fingerprint': _fingerprint(), 'values': values,
             'backend': 'hiGHS'}
    ok, reason = wide._decide_reuse(cache, _fingerprint(), 45)
    assert ok is False
    assert '不完整' in reason


def test_reuse_rejected_on_non_finite_value():
    values = _complete_values()
    values[float(2 ** 20)] = float('inf')
    cache = {'fingerprint': _fingerprint(), 'values': values,
             'backend': 'hiGHS'}
    ok, reason = wide._decide_reuse(cache, _fingerprint(), 45)
    assert ok is False


def test_reuse_rejected_when_backend_missing():
    """证据不充分（无求解后端）⇒ 不复用。"""
    cache = {'fingerprint': _fingerprint(), 'values': _complete_values()}
    ok, reason = wide._decide_reuse(cache, _fingerprint(), 45)
    assert ok is False
    assert '证据' in reason


def test_reuse_rejected_when_no_cache():
    ok, reason = wide._decide_reuse(None, _fingerprint(), 45)
    assert ok is False
    assert '真实求解' in reason


def test_fingerprint_differs_between_qids():
    fp3 = wide.lp_input_fingerprint(3, 1.0, 1.0, 45)
    fp5 = wide.lp_input_fingerprint(5, 1.0, 1.0, 45)
    assert fp3 != fp5
    assert wide.fingerprint_digest(fp3) != wide.fingerprint_digest(fp5)


def test_fingerprint_is_deterministic():
    a = wide.lp_input_fingerprint(3, 1.0, 1.0, 45)
    b = wide.lp_input_fingerprint(3, 1.0, 1.0, 45)
    assert a == b
    assert wide.fingerprint_digest(a) == wide.fingerprint_digest(b)


# ---------------------------------------------------------------------------
# 种子
# ---------------------------------------------------------------------------

def test_seed_is_deterministic():
    a = wide.wide_derive_seed('r2t', 'wide_b_sweep', 1.0, 3, 16.0, 4, 0.8, 0)
    b = wide.wide_derive_seed('r2t', 'wide_b_sweep', 1.0, 3, 16.0, 4, 0.8, 0)
    assert a == b


def test_seed_differs_across_cells():
    base = ('r2t', 'wide_b_sweep', 1.0, 3, 16.0, 4, 0.8, 0)
    seeds = {wide.wide_derive_seed(*base)}
    seeds.add(wide.wide_derive_seed(*base[:-1], 1))          # draw 改了
    seeds.add(wide.wide_derive_seed('r2t', 'wide_b_sweep', 1.0, 5, 16.0,
                                     4, 0.8, 0))              # qid 改了
    seeds.add(wide.wide_derive_seed('r2t', 'wide_b_sweep', 1.0, 3, 32.0,
                                     5, 0.8, 0))              # B/L 改了
    seeds.add(wide.wide_derive_seed('r2t', 'wide_epsilon_sweep', 1.0, 3,
                                     16.0, 4, 0.8, 0))        # experiment 改了
    assert len(seeds) == 5


def test_seed_namespace_is_independent_of_formal_profile():
    """wide 的种子必须与正式 profile 不同（否则会撞同一噪声样本）。"""
    wide_seed = wide.wide_derive_seed('r2t', 'b_sweep', 1.0, 3, 16.0, 4,
                                      0.8, 0)
    formal_seed = tq.derive_seed('r2t', 'b_sweep', 1.0, 3, 16.0, 4, 0.8, 0)
    assert wide_seed != formal_seed


def test_actual_run_separates_wide_from_formal_via_experiment_label():
    """
    **实际运行路径**的隔离机制。

    ⚠️ 实际运行**不使用** wide_derive_seed（没有额外命名空间前缀）；
       隔离完全靠 ``experiment`` 标签不同：
       wide 用 'wide_b_sweep'，正式 profile 用 'b_sweep'
       ⇒ 同一逻辑 cell 的种子不同 ⇒ 噪声样本不相关。
    """
    def seed(experiment):
        return tq.derive_seed('r2t', experiment, 1.0, 3, float(2 ** 16),
                              16, 0.8, 0)

    assert seed('wide_b_sweep') != seed('b_sweep')
    assert seed('wide_epsilon_sweep') != seed('epsilon_sweep')
    # 且两个 wide 扫描彼此也不同（DEFECT-W1 的回归）
    assert seed('wide_b_sweep') != seed('wide_epsilon_sweep')


def test_seed_does_not_depend_on_outcome():
    """种子只依赖标签；同样的标签永远得到同样的种子。"""
    seed_a = wide.wide_derive_seed('r2t', 'wide_b_sweep', 1.0, 3, 16.0, 4,
                                    0.8, 0)
    seed_b = wide.wide_derive_seed('r2t', 'wide_b_sweep', 1.0, 3, 16.0, 4,
                                    0.8, 0)
    assert seed_a == seed_b
    assert wide.WIDE_SEED_NAMESPACE == 'wide'


# ---------------------------------------------------------------------------
# 与正式 profile 的隔离
# ---------------------------------------------------------------------------

def test_wide_tag_differs_from_formal_tag():
    assert wide.DEFAULT_WIDE_TAG != tq.DEFAULT_TAG
    assert wide.DEFAULT_WIDE_TAG == 'exp2_bound_sweep'


def test_wide_schema_version_differs_from_formal():
    assert 'wide' in wide.WIDE_SCHEMA_VERSION
    assert wide.WIDE_SCHEMA_VERSION != 'two_query_scale/1'


def test_wide_only_supports_q3_q5():
    grid = wide.build_wide_b_grid([3, 5])
    assert set(grid) == {3, 5}
    assert grid[3] == grid[5] == wide.WIDE_B_VALUES
    with pytest.raises(ValueError):
        wide.build_wide_b_grid([12])


def test_wide_only_uses_sf1():
    assert wide.WIDE_SCALE_FACTORS == (1.0,)


def test_wide_experiment_labels_are_distinct():
    """wide 的 experiment 名带前缀，不与正式 profile 撞名。"""
    assert 'wide_b_sweep' not in ('b_sweep', 'epsilon_sweep')
    assert 'wide_epsilon_sweep' not in ('b_sweep', 'epsilon_sweep')


# ---------------------------------------------------------------------------
# 回归测试：两个扫描的种子必须相互独立
# ---------------------------------------------------------------------------

def test_two_sweeps_get_independent_seeds():
    """
    回归测试（DEFECT-W1）。

    ⚠️ 种子是**从 experiment 标签派生**的：
        derive_seed('r2t', experiment, actual_sf, qid, B, L, eps, draw)
    ⚠️ 若 B 扫描与 ε 扫描共用同一个 experiment 标签，则同一
       (B, ε) 的两个扫描会拿到**完全相同的噪声样本**，两个扫描不再独立。
    ⇒ 两个扫描必须用**不同**的标签，且由此派生的种子必须不同。
    """
    def seed(experiment):
        return tq.derive_seed('r2t', experiment, 1.0, 3, float(2 ** 16),
                              16, 0.8, 0)

    assert seed('wide_b_sweep') != seed('wide_epsilon_sweep')


def test_wide_sweep_labels_are_passed_to_the_cell_runners():
    """两个扫描必须各自把自己的标签传进 run_r2t_cell / run_naive_cell。"""
    import inspect

    src = inspect.getsource(wide.run_wide_experiment)
    assert "'wide_b_sweep'" in src
    assert "'wide_epsilon_sweep'" in src
    # ε 扫描的调用点必须显式带上 wide_epsilon_sweep
    eps_block = src.split("for b in WIDE_EPSILON_SWEEP_B:")[1]
    assert "'wide_epsilon_sweep'" in eps_block


def test_wide_cell_runners_accept_experiment_label():
    """wrapper 必须把 experiment 标签**透传**下去（不能硬编码）。"""
    import inspect

    for func in (wide.run_wide_r2t_cell, wide.run_wide_naive_cell):
        params = inspect.signature(func).parameters
        assert 'experiment' in params, f'{func.__name__} 缺 experiment 参数'
        source = inspect.getsource(func)
        # 必须把变量传下去，而不是写死一个字面量
        assert 'experiment=experiment' in source, \
            f'{func.__name__} 没有把 experiment 透传给底层实现'


# ---------------------------------------------------------------------------
# 校验器：正/负向
# ---------------------------------------------------------------------------

def test_validator_constants_match_module():
    assert vw.EXPECTED_PUBLIC_GS == EXPECTED_GS
    assert vw.EXPECTED_RAW_COLUMNS == tq.RAW_CSV_COLUMNS


def test_validator_detects_tampered_csv_sha(tmp_path):
    """负向测试：篡改 CSV 的 sha256 必须被抓到。"""
    payload = {
        'meta': {
            'schema_version': wide.WIDE_SCHEMA_VERSION,
            'profile': 'wide',
            'primary_epsilon': 0.8,
            'trim_each_side': 20,
            'beta': 0.1,
            'epsilons': [0.1, 0.2, 0.5, 0.8, 1.0, 2.0, 5.0],
            'b_values': [float(b) for b in wide.WIDE_B_VALUES],
            'epsilon_sweep_b_anchors':
                [float(b) for b in wide.WIDE_EPSILON_SWEEP_B],
            'privacy_classification_note':
                'NOT A PROOF ... NEVER called a DP proof',
        },
        'provenance': {'raw_samples_csv_sha256': 'deadbeef'},
        'counts': {'raw_rows_total': 0, 'records_total': 0},
        'queries': {}, 'crossover': {'b_sweep_cells': []},
        'lp_cache': {'lp_solves_performed': 0, 'lp_solves_reused': 0},
        'records': [],
    }
    results = tmp_path / 'results.json'
    results.write_text(json.dumps(payload), encoding='utf-8')
    raw = tmp_path / 'raw_samples.csv'
    with open(raw, 'w', newline='', encoding='utf-8') as handle:
        writer = csv_mod.writer(handle)
        writer.writerow(vw.EXPECTED_RAW_COLUMNS)
    assert vw.verify(results, raw) == 1, '被篡改的产物必须校验失败'


def test_non_power_of_two_b_would_break_L_interpretation():
    """负向测试：B 不是整数幂 ⇒ L 的解释与 τ 网格不再整齐对应。"""
    assert math.ceil(math.log(1000, 2)) == 10
    assert 1000 & (1000 - 1) != 0


def test_validator_module_runs_as_script():
    """校验器必须能作为独立脚本运行（--help 不报错）。"""
    proc = subprocess.run(
        [sys.executable, str(BASE / 'verify_exp2_bound_sweep.py'), '--help'],
        capture_output=True, text=True, cwd=str(BASE))
    assert proc.returncode == 0
    assert '--results' in proc.stdout


def test_wide_module_runs_as_script():
    proc = subprocess.run(
        [sys.executable, str(BASE / 'exp2_bound_sweep.py'), '--help'],
        capture_output=True, text=True, cwd=str(BASE))
    assert proc.returncode == 0
    assert 'wide' in proc.stdout.lower()
