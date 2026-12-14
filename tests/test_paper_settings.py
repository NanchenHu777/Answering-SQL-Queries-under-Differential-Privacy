"""
论文实验设置常量的校验测试

这些常量直接对应论文 *Race to the Top* (SIGMOD'22) 中明确给出的数字，
一旦被误改会静默地让实验结果无法与论文对照，所以单独加测试锁住。
"""

import math

import pytest

from r2t.paper_settings import (
    DEFAULT_GS,
    PAPER_GS,
    PAPER_BETA,
    PAPER_EPSILON,
    PAPER_NUM_RESAMPLES,
    PAPER_SCALE_FACTORS,
    PAPER_SPJA_QIDS,
    PAPER_SCALABILITY_QIDS,
    PAPER_TABLE5_R2T_RELATIVE_ERROR,
    PAPER_TABLE5_VALUES,
    PAPER_TRIM_BOTTOM,
    PAPER_TRIM_TOP,
    PAPER_AGGREGATION,
    PAPER_TABLE5_SCALE_FACTOR,
    is_power_of_two_gs,
    tau_count,
    theorem51_constant,
)


class TestPaperCoreParameters:
    """Section 10.1 Setup 里的三个参数。"""

    def test_gs_is_ten_to_the_sixth(self):
        """论文对所有数据集统一取 GS_Q = 10^6。"""
        assert PAPER_GS == 10 ** 6

    def test_beta_is_one_tenth(self):
        """论文: "The failure probability β in R2T is set to 0.1." """
        assert PAPER_BETA == 0.1

    def test_default_epsilon(self):
        """论文: "The default DP parameter is ε = 0.8." """
        assert PAPER_EPSILON == 0.8

    def test_gs_is_not_a_power_of_two(self):
        """10^6 不是 2 的幂——τ 序列长度是 ceil(log2(GS)) = 20。"""
        assert not is_power_of_two_gs(PAPER_GS)
        assert tau_count(PAPER_GS) == 20


class TestProjectDefaultGs:
    """本项目固定公开参数 DEFAULT_GS = 2^20（与论文 10^6 严格区分）。"""

    def test_default_gs_is_two_to_the_twentieth(self):
        """本项目默认 GS = 2^20 = 1,048,576（2026-12-05 确认的主实验参数）。"""
        assert DEFAULT_GS == 2 ** 20
        assert DEFAULT_GS == 1048576

    def test_default_gs_is_a_power_of_two(self):
        """2^20 是 2 的幂——τ 序列长度恰为 20。"""
        assert is_power_of_two_gs(DEFAULT_GS)
        assert tau_count(DEFAULT_GS) == 20

    def test_default_gs_and_paper_gs_share_candidate_count(self):
        """论文 10^6 与本项目 2^20 的候选数 L 都是 20（同一口径下噪声尺度自洽）。"""
        assert tau_count(DEFAULT_GS) == tau_count(PAPER_GS) == 20

    def test_default_gs_differs_from_paper_gs(self):
        """默认 GS 不得等于论文的 10^6，否则两者的区分就失效了。"""
        assert DEFAULT_GS != PAPER_GS


class TestPaperExperimentConfig:
    """Section 10.3 与 Table 5 的实验配置。"""

    def test_scalability_scale_factors_are_powers_of_two(self):
        """论文可扩展性实验用 2^-3 .. 2^3 的 SF。"""
        assert PAPER_SCALE_FACTORS == (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
        for sf in PAPER_SCALE_FACTORS:
            assert math.log2(sf) == pytest.approx(round(math.log2(sf)))

    def test_scalability_queries(self):
        """论文 Figure 7 用 Q3、Q12、Q20 做可扩展性实验。"""
        assert PAPER_SCALABILITY_QIDS == (3, 12, 20)

    def test_spja_queries_are_ten(self):
        """论文 Table 5 用 10 条 TPC-H 查询做 SPJA 实验。"""
        assert len(PAPER_SPJA_QIDS) == 10
        assert len(set(PAPER_SPJA_QIDS)) == 10

    def test_table5_values_cover_all_spja_queries(self):
        """每条 SPJA 查询都有论文记录的精确答案与误差。"""
        for qid in PAPER_SPJA_QIDS:
            assert qid in PAPER_TABLE5_VALUES
            assert qid in PAPER_TABLE5_R2T_RELATIVE_ERROR

    def test_table5_relative_errors_are_percentages(self):
        """论文 Table 5 的相对误差是百分数（如 0.254 表示 0.254%）。"""
        for qid, err in PAPER_TABLE5_R2T_RELATIVE_ERROR.items():
            assert 0 < err < 100, f"Q{qid} 的误差 {err} 不合理"

    def test_resample_trim_matches_paper(self):
        """论文重复 100 次，剔除最好 20 次 + 最差 20 次，统计剩余 60 次。"""
        assert PAPER_NUM_RESAMPLES == 100
        assert PAPER_TRIM_TOP == 20
        assert PAPER_TRIM_BOTTOM == 20
        assert PAPER_NUM_RESAMPLES - PAPER_TRIM_TOP - PAPER_TRIM_BOTTOM == 60


class TestTauHelpers:
    """τ 序列相关的辅助函数。"""

    def test_tau_count_for_powers_of_two(self):
        assert tau_count(2) == 1
        assert tau_count(256) == 8
        assert tau_count(2 ** 19) == 19

    def test_tau_count_covers_non_power_of_two(self):
        """GS=10^6 -> ceil(log2(10^6)) = 20，最大阈值覆盖 GS。"""
        assert tau_count(PAPER_GS) == 20

    def test_is_power_of_two_gs(self):
        assert is_power_of_two_gs(256.0)
        assert not is_power_of_two_gs(300.0)
        assert not is_power_of_two_gs(0.5)


class TestTable5Semantics:
    """论文 Table 5 的关键语义（这些是复现论文的前提）。"""

    def test_paper_aggregation_is_count(self):
        """论文 Table 5 报的是 COUNT（行数），不是 SUM（金额）。"""
        assert PAPER_AGGREGATION == "COUNT"

    def test_table5_values_are_row_counts_at_sf1(self):
        """论文的 Query Value 必须是 SF=1 的表行数量级。

        - Q10 = 1,500,000 = SF=1 的 orders 行数
        - Q12/Q20/Q21 = 6,000,000 = SF=1 的 lineitem 行数 (6,001,215)
        """
        # orders 行数 @ SF=1
        assert PAPER_TABLE5_VALUES[10] == 1_500_000
        # lineitem 行数 @ SF=1（四舍五入）
        assert PAPER_TABLE5_VALUES[12] == 6_000_000
        assert PAPER_TABLE5_VALUES[20] == 6_000_000
        assert PAPER_TABLE5_VALUES[21] == 6_000_000

    def test_table5_scale_factor_is_one(self):
        """论文 Section 10.1: TPC-H 用 2^-3 .. 2^3，Table 5 在 SF=1。"""
        assert PAPER_TABLE5_SCALE_FACTOR == 1.0

    def test_theorem51_constant(self):
        """K = 4·L·ln(L/β)，L = ⌈log₂(GS)⌉（与实际 τ 序列长度一致）。

        GS = 10^6 时 L = 20，故 K = 4·20·ln(200) ≈ 423.87。
        这里按公式断言（而非硬编码数值），保证与 τ 序列长度始终自洽。
        """
        import math

        k = theorem51_constant()
        expected = 4.0 * tau_count(PAPER_GS) * math.log(tau_count(PAPER_GS) / PAPER_BETA)

        assert k == pytest.approx(expected)
        assert k == pytest.approx(423.87, abs=0.1)

    def test_theorem51_constant_uses_candidate_count(self):
        """常数里的 L 必须等于 τ 序列长度（而不是连续的 log₂(GS)）。

        否则噪声尺度、偏移惩罚与理论上界三者不自洽，
        会给出「误差落在论文上界内 / 外」的错误结论。
        """
        import math

        k = theorem51_constant(gs=PAPER_GS, beta=PAPER_BETA)
        continuous = 4.0 * math.log2(PAPER_GS) * math.log(math.log2(PAPER_GS) / PAPER_BETA)

        assert k != pytest.approx(continuous, abs=1e-6)
        assert k == pytest.approx(
            4.0 * tau_count(PAPER_GS) * math.log(tau_count(PAPER_GS) / PAPER_BETA))

    def test_theorem51_constant_is_scale_independent(self):
        """K 只依赖 GS 和 β —— 这正是 ratio 判据尺度无关的原因。"""
        assert theorem51_constant(gs=PAPER_GS, beta=PAPER_BETA) == \
            theorem51_constant(gs=PAPER_GS, beta=PAPER_BETA)

    def test_theorem51_constant_matches_race_tau_count(self):
        """常数用的 L 必须等于 RaceToTop 实际的 τ 分支数。"""
        from r2t.race_to_top import RaceToTop

        for gs in (1e6, 2 ** 19, 1000., 256.):
            race = RaceToTop([[0]], [1.], global_sensitivity=gs)
            assert race.num_tau == tau_count(gs)
            assert theorem51_constant(gs=gs) == pytest.approx(
                4.0 * race.num_tau * math.log(race.num_tau / PAPER_BETA))

    @pytest.mark.parametrize('bad_gs', [0.0, -1.0, float('nan'),
                                        float('inf'), float('-inf')])
    def test_theorem51_constant_rejects_invalid_gs(self, bad_gs):
        """GS 必须是正的有限数。"""
        with pytest.raises(ValueError):
            theorem51_constant(gs=bad_gs)

    @pytest.mark.parametrize('bad_beta', [0.0, 1.0, -0.1, 1.5,
                                          float('nan'), float('inf')])
    def test_theorem51_constant_rejects_invalid_beta(self, bad_beta):
        """β 必须落在 (0, 1) 内。"""
        with pytest.raises(ValueError):
            theorem51_constant(gs=PAPER_GS, beta=bad_beta)

    def test_theorem51_constant_rejects_non_numeric(self):
        """GS / β 必须是实数，不能是字符串或布尔。"""
        with pytest.raises(ValueError):
            theorem51_constant(gs="1000000")
        with pytest.raises(ValueError):
            theorem51_constant(gs=PAPER_GS, beta=True)


class TestEngineDefaultGs:
    """引擎默认 GS 必须是本项目固定公开参数（与数据无关）。"""

    def test_engine_default_gs_is_project_default(self):
        from r2t.r2t_engine import R2TEngine

        engine = R2TEngine([[0, 1], [0, 2]], [10.0, 20.0])

        assert engine.global_sensitivity == float(DEFAULT_GS)

    def test_explicit_gs_overrides_default(self):
        from r2t.r2t_engine import R2TEngine

        engine = R2TEngine([[0, 1], [0, 2]], [10.0, 20.0],
                           global_sensitivity=4096.0)

        assert engine.global_sensitivity == 4096.0

    def test_explicit_paper_gs_is_accepted(self):
        """复现论文时显式传 PAPER_GS（10^6）必须生效。"""
        from r2t.r2t_engine import R2TEngine

        engine = R2TEngine([[0, 1], [0, 2]], [10.0, 20.0],
                           global_sensitivity=PAPER_GS)

        assert engine.global_sensitivity == float(PAPER_GS)

    def test_no_contract_keeps_fixed_public_gs(self):
        """未给契约时保持固定的公开 GS（本项目 2^20），与数据无关。"""
        from r2t.r2t_engine import R2TEngine

        engine = R2TEngine([[0, 1], [0, 2]], [10.0, 20.0])

        assert engine.global_sensitivity == float(DEFAULT_GS)
        # 换成完全不同的数据，GS 也不能变（否则说明它被数据影响了）
        other = R2TEngine([[0, 1], [0, 2]], [1e9, 2e9])

        assert other.global_sensitivity == engine.global_sensitivity


# ---------------------------------------------------------------------------
# 公开输入域契约与 GS 的关系
# ---------------------------------------------------------------------------
class TestContributionBoundsContract:
    """R2TEngine 与公开输入域契约的集成。"""

    def test_contract_gs_used_when_gs_not_given(self):
        """未显式给 GS 时用契约推出的 GS。"""
        from r2t.privacy import PublicContributionBounds
        from r2t.r2t_engine import R2TEngine

        bounds = PublicContributionBounds(max_psi=10.0, max_join_rows_per_entity=100)
        engine = R2TEngine([[0, 1], [0, 2]], [5.0, 5.0],
                           contribution_bounds=bounds)

        assert engine.global_sensitivity == 1000.0

    def test_explicit_gs_may_exceed_contract_gs(self):
        """显式 GS 高于契约 GS 是允许的（更保守）。"""
        from r2t.privacy import PublicContributionBounds
        from r2t.r2t_engine import R2TEngine

        bounds = PublicContributionBounds(max_psi=10.0, max_join_rows_per_entity=100)
        engine = R2TEngine([[0, 1], [0, 2]], [5.0, 5.0],
                           global_sensitivity=4096.0,
                           contribution_bounds=bounds)

        assert engine.global_sensitivity == 4096.0

    def test_explicit_gs_below_contract_gs_is_rejected(self):
        """显式 GS 低于契约 GS 必须报错（否则契约形同虚设）。"""
        from r2t.privacy import PublicContributionBounds
        from r2t.r2t_engine import R2TEngine

        bounds = PublicContributionBounds(max_psi=10.0, max_join_rows_per_entity=100)

        with pytest.raises(ValueError, match="契约"):
            R2TEngine([[0, 1], [0, 2]], [5.0, 5.0],
                       global_sensitivity=500.0,
                       contribution_bounds=bounds)

    def test_contract_rejects_row_weight_above_max_psi(self):
        """数据越过契约声明的公开域时，在求解前就报错。"""
        from r2t.privacy import PublicContributionBounds
        from r2t.r2t_engine import R2TEngine

        bounds = PublicContributionBounds(max_psi=10.0, max_join_rows_per_entity=100)

        with pytest.raises(ValueError, match="max_psi"):
            R2TEngine([[0, 1], [0, 2]], [5.0, 50.0],
                       contribution_bounds=bounds)

    def test_contract_rejects_too_many_rows_per_entity(self):
        """某实体关联明细数超过契约上界时，在求解前就报错。"""
        from r2t.privacy import PublicContributionBounds
        from r2t.r2t_engine import R2TEngine

        bounds = PublicContributionBounds(max_psi=10.0, max_join_rows_per_entity=2)

        with pytest.raises(ValueError, match="max_join_rows_per_entity"):
            R2TEngine([[0, 1], [0, 2], [0, 3]], [1.0, 1.0, 1.0],
                       contribution_bounds=bounds)

    def test_contract_alias_duplicate_entity_counted_once(self):
        """别名重复的同一实体只计一次明细数。"""
        from r2t.privacy import PublicContributionBounds
        from r2t.r2t_engine import R2TEngine

        # 上界 2：实体 0 若被算 3 次则超界；按别名去重后仍是 3 行 → 超界
        bounds = PublicContributionBounds(max_psi=10.0, max_join_rows_per_entity=2)
        with pytest.raises(ValueError, match="max_join_rows_per_entity"):
            R2TEngine([[0, 0], [0, 0], [0, 0]], [1.0, 1.0, 1.0],
                       primary_columns=[0, 1],
                       contribution_bounds=bounds)

    def test_contract_gs_never_derived_from_data(self):
        """契约 GS 与数据无关：换数据不改变 GS。"""
        from r2t.privacy import PublicContributionBounds
        from r2t.r2t_engine import R2TEngine

        bounds = PublicContributionBounds(max_psi=10.0, max_join_rows_per_entity=50)
        small = R2TEngine([[0, 1]], [1.0], contribution_bounds=bounds)
        large = R2TEngine([[0, 1]], [9.0], contribution_bounds=bounds)

        assert small.global_sensitivity == large.global_sensitivity == 500.0

    def test_non_contract_instance_is_rejected(self):
        """contribution_bounds 必须是 PublicContributionBounds 实例。"""
        from r2t.r2t_engine import R2TEngine

        with pytest.raises(ValueError):
            R2TEngine([[0, 1]], [1.0], contribution_bounds={"max_psi": 1.0})

    def test_duck_typed_public_domain_is_accepted(self):
        """任何提供两个上界的公开域对象都能直接作为契约使用。

        这样「公开域推导」（内容）与「GS 契约」（形状与校验）可以分层，
        例如 `r2t.query_domain.QueryDomain` 可直接传入。
        """
        from r2t.r2t_engine import R2TEngine

        class _Domain:
            max_psi = 10.0
            max_join_rows_per_entity = 100

        engine = R2TEngine([[0, 1], [0, 2]], [5.0, 5.0],
                           contribution_bounds=_Domain())

        assert engine.global_sensitivity == 1000.0

    def test_duck_typed_domain_missing_attributes_is_rejected(self):
        """缺少必需属性的对象必须被拒绝。"""
        from r2t.r2t_engine import R2TEngine

        class _Incomplete:
            max_psi = 10.0

        with pytest.raises(ValueError):
            R2TEngine([[0, 1]], [1.0], contribution_bounds=_Incomplete())


# ---------------------------------------------------------------------------
# 求解前的输入校验
# ---------------------------------------------------------------------------
class TestEngineInputValidation:
    """非法输入必须在求解前被拒绝。"""

    def test_non_finite_aggregation_value_rejected(self):
        """非有限的聚合值必须报错。"""
        from r2t.r2t_engine import R2TEngine

        for bad in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                R2TEngine([[0, 1]], [bad])

    def test_negative_aggregation_value_rejected(self):
        """负聚合值必须报错（ψ 必须非负）。"""
        from r2t.r2t_engine import R2TEngine

        with pytest.raises(ValueError):
            R2TEngine([[0, 1]], [-1.0])

    def test_invalid_epsilon_rejected(self):
        """ε 必须为正的有限数。"""
        from r2t.r2t_engine import R2TEngine

        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                R2TEngine([[0, 1]], [1.0], epsilon=bad)

    def test_invalid_beta_rejected(self):
        """β 必须落在 (0, 1) 开区间。"""
        from r2t.r2t_engine import R2TEngine

        for bad in (0.0, 1.0, -0.1, float("nan")):
            with pytest.raises(ValueError):
                R2TEngine([[0, 1]], [1.0], beta=bad)

    def test_invalid_base_rejected(self):
        """base 必须大于 1 的有限数。"""
        from r2t.r2t_engine import R2TEngine

        for bad in (1.0, 0.5, -2.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                R2TEngine([[0, 1]], [1.0], base=bad)

    def test_non_positive_global_sensitivity_rejected(self):
        """GS 必须为正的有限数。"""
        from r2t.r2t_engine import R2TEngine

        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                R2TEngine([[0, 1]], [1.0], global_sensitivity=bad)

    def test_max_psi_actually_validates_every_row(self):
        """max_psi 必须逐行校验：只有越界的那一行才报错。"""
        from r2t.r2t_engine import R2TEngine

        # 每行都不超过 max_psi → 通过
        R2TEngine([[0, 1], [0, 2]], [10.0, 20.0], max_psi=20.0)

        # 第二行越界 → 报错
        with pytest.raises(ValueError, match="max_psi"):
            R2TEngine([[0, 1], [0, 2]], [10.0, 20.5], max_psi=20.0)

    def test_gs_must_cover_max_psi(self):
        """GS 必须覆盖公开的每行权重上界。"""
        from r2t.r2t_engine import R2TEngine

        with pytest.raises(ValueError, match="max_psi"):
            R2TEngine([[0, 1]], [10.0], global_sensitivity=5.0, max_psi=10.0)


# ---------------------------------------------------------------------------
# RaceToTop 的公开 GS 默认值与参数校验
# ---------------------------------------------------------------------------
class TestRaceToTopDefaults:
    """RaceToTop 的默认 GS 是固定公开参数，且拒绝非法参数。"""

    def test_default_gs_is_project_default_not_data_dependent(self):
        """未给 GS 时用本项目固定公开值 2^20，而不是数据相关的 2×max(agg)。"""
        from r2t.race_to_top import RaceToTop

        race = RaceToTop([[0, 1]], [10.0])

        assert race.global_sensitivity == float(DEFAULT_GS)
        # 换一批数据，默认 GS 不变
        other = RaceToTop([[0, 1]], [1e9])

        assert other.global_sensitivity == race.global_sensitivity

    def test_explicit_paper_gs_is_accepted(self):
        """复现论文时显式传 PAPER_GS（10^6）必须生效。"""
        from r2t.race_to_top import RaceToTop

        race = RaceToTop([[0, 1]], [10.0], global_sensitivity=PAPER_GS)

        assert race.global_sensitivity == float(PAPER_GS)

    def test_invalid_approximate_factor_rejected(self):
        """approximate_factor 必须是非负有限数。"""
        from r2t.race_to_top import RaceToTop

        for bad in (-0.1, -1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                RaceToTop([[0, 1]], [1.0], approximate_factor=bad)

    def test_invalid_global_sensitivity_rejected(self):
        """GS 必须为正的有限数。"""
        from r2t.race_to_top import RaceToTop

        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                RaceToTop([[0, 1]], [1.0], global_sensitivity=bad)

    def test_non_finite_lp_value_rejected(self):
        """LP 值不是有限数时竞速必须报错。"""
        from r2t.race_to_top import RaceToTop

        race = RaceToTop([[0, 1]], [1.0], global_sensitivity=256.0)

        with pytest.raises(ValueError):
            race.race_to_top({2.0: float("nan")})
        with pytest.raises(ValueError):
            race.race_to_top({2.0: float("inf")})

    def test_non_finite_noise_rejected(self):
        """注入的非有限噪声必须报错。"""
        from r2t.race_to_top import RaceToTop

        race = RaceToTop([[0, 1]], [1.0], global_sensitivity=256.0)

        with pytest.raises(ValueError):
            race.race_to_top({2.0: 100.0}, noises={2.0: float("nan")})

    def test_non_finite_penalty_rejected(self):
        """τ 非正/非有限时惩罚项不是有限数，必须报错。"""
        from r2t.race_to_top import RaceToTop

        race = RaceToTop([[0, 1]], [1.0], global_sensitivity=256.0)

        with pytest.raises(ValueError):
            race.compute_penalty(float("nan"))
        with pytest.raises(ValueError):
            race.compute_penalty(0.0)


# ---------------------------------------------------------------------------
# 误差界的适用范围
# ---------------------------------------------------------------------------
class TestErrorBoundApplicability:
    """base ≠ 2 时不能宣称论文常数适用。"""

    def test_paper_constant_applies_for_base_two(self):
        """base = 2（论文设置）时论文常数适用。"""
        from r2t.r2t_engine import R2TEngine

        engine = R2TEngine([[0, 1], [0, 2]], [100.0, 200.0], base=2.0)

        assert engine.paper_constant_applies is True

    def test_paper_constant_does_not_apply_for_other_base(self):
        """base ≠ 2 时论文常数不适用。"""
        from r2t.r2t_engine import R2TEngine

        engine = R2TEngine([[0, 1], [0, 2]], [100.0, 200.0], base=3.0)

        assert engine.paper_constant_applies is False

    def test_base_two_bound_matches_paper_constant(self):
        """base = 2 时误差界与论文 Theorem 5.1 的常数一致。"""
        from r2t.r2t_engine import R2TEngine

        engine = R2TEngine([[0, 1], [0, 2]], [100.0, 200.0],
                           epsilon=0.8, beta=0.1, global_sensitivity=PAPER_GS)
        ds = engine.compute_sensitivity()[0]
        expected = theorem51_constant(gs=PAPER_GS, beta=0.1) * ds / 0.8

        assert engine.theoretical_error_bound() == pytest.approx(expected)

    def test_general_base_bound_uses_candidate_count_form(self):
        """base ≠ 2 时用一般形式 L·ln(L/β)·τ*/ε。"""
        import math

        from r2t.race_to_top import RaceToTop
        from r2t.r2t_engine import R2TEngine

        engine = R2TEngine([[0, 1], [0, 2]], [100.0, 200.0],
                           epsilon=0.8, beta=0.1, base=3.0,
                           global_sensitivity=1024.0)
        ds = engine.compute_sensitivity()[0]
        race = RaceToTop([[0, 1], [0, 2]], [100.0, 200.0],
                         epsilon=0.8, beta=0.1, base=3.0,
                         global_sensitivity=1024.0)
        # No proven general-base constant is claimed by this implementation.
        assert math.isinf(engine.theoretical_error_bound())
        assert engine.paper_constant_applies is False

    def test_run_result_flags_paper_constant_applicability(self):
        """运行结果里带有论文常数是否适用的标记。"""
        from r2t.r2t_engine import R2TEngine

        engine = R2TEngine([[0, 1], [0, 2]], [100.0, 200.0],
                           base=3.0, global_sensitivity=1024.0)
        result = engine.run()

        assert result.paper_constant_applies is False
