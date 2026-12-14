"""支撑模块测试：隐私配置 / 聚合函数 / 准确性评估。

这三个模块此前没有任何自动化测试，但都被 `r2t_engine` 与报告链路依赖：

- `r2t/privacy.py`    —— ε / β 参数校验与预设、误差界估计、隐私级别推荐
- `r2t/aggregation.py`—— COUNT / SUM 的聚合值计算
- `evaluation/accuracy.py` —— 相对误差、加速比、汇总报告

用例只校验可确定的数学关系（不做统计断言），因此结果稳定、可复现。
"""

import math

import pytest

from evaluation.accuracy import (
    AccuracyEvaluator,
    EfficiencyEvaluator,
    PerformanceReport,
    json_safe,
    utility_decomposition,
)
from r2t.aggregation import (
    AggregationHandler,
    AggregationType,
    create_aggregation_handler,
)
from r2t.privacy import (
    PRIVACY_PRESETS,
    PrivacyAnalyzer,
    PrivacyConfig,
    PrivacyLevel,
    PublicContributionBounds,
)


# ---------------------------------------------------------------------------
# 隐私配置
# ---------------------------------------------------------------------------
class TestPublicContributionDomain:
    def test_public_contract_sets_gs_and_checks_alias_deduplication(self):
        from r2t import PublicContributionBounds, R2TEngine
        bounds = PublicContributionBounds(max_psi=10., max_join_rows_per_entity=2)
        engine = R2TEngine([[7, 7], [7, 8]], [4., 9.],
                           primary_columns=[0, 1], contribution_bounds=bounds)
        assert engine.global_sensitivity == 20.
        assert engine.compute_sensitivity()[0] == 13.
        with pytest.raises(ValueError, match='超过'):
            R2TEngine([[7], [7], [7]], [1., 1., 1.], contribution_bounds=bounds)
        with pytest.raises(ValueError, match='低于'):
            R2TEngine([[7]], [1.], global_sensitivity=19., contribution_bounds=bounds)

    def test_zero_weight_domain_uses_public_positive_mechanism_bound(self):
        from r2t import PublicContributionBounds, R2TEngine
        engine = R2TEngine([[7]], [0.],
                           contribution_bounds=PublicContributionBounds(0., 1))
        assert engine.global_sensitivity == 1.

    @pytest.mark.parametrize('bad', [-1., float('nan'), float('inf')])
    def test_engine_rejects_invalid_weights_before_solving(self, bad):
        from r2t import R2TEngine
        with pytest.raises(ValueError):
            R2TEngine([[0]], [bad])

    def test_race_default_gs_is_data_independent(self):
        from r2t import RaceToTop
        from r2t.paper_settings import DEFAULT_GS
        assert RaceToTop([[0]], [1.]).global_sensitivity == DEFAULT_GS
        assert RaceToTop([[0]], [10000000.]).global_sensitivity == DEFAULT_GS


class TestPrivacyConfig:
    """PrivacyConfig 的参数校验与预设。"""

    def test_valid_config(self):
        """合法的 ε / β 可以正常构造并序列化。"""
        cfg = PrivacyConfig(epsilon=0.8, beta=0.1)

        assert cfg.to_dict() == {"epsilon": 0.8, "beta": 0.1}
        assert "0.8" in str(cfg)

    def test_epsilon_must_be_positive(self):
        """ε ≤ 0 必须报错（否则隐私保证无意义）。"""
        with pytest.raises(ValueError):
            PrivacyConfig(epsilon=0.0)
        with pytest.raises(ValueError):
            PrivacyConfig(epsilon=-1.0)

    def test_beta_must_be_in_open_unit_interval(self):
        """β 必须落在 (0, 1) 开区间。"""
        for bad in (0.0, 1.0, 1.5):
            with pytest.raises(ValueError):
                PrivacyConfig(epsilon=1.0, beta=bad)

    def test_from_level_presets(self):
        """三个隐私级别映射到固定的 ε，且强度递减。"""
        high = PrivacyConfig.from_level(PrivacyLevel.HIGH)
        medium = PrivacyConfig.from_level(PrivacyLevel.MEDIUM)
        low = PrivacyConfig.from_level(PrivacyLevel.LOW)

        assert high.epsilon < medium.epsilon < low.epsilon
        assert (high.epsilon, medium.epsilon, low.epsilon) == (0.1, 0.8, 2.0)

    def test_named_presets_are_valid(self):
        """模块级预设表里的每个配置都必须能通过校验。"""
        assert set(PRIVACY_PRESETS) == {"high_privacy", "balanced", "fast_query"}
        for cfg in PRIVACY_PRESETS.values():
            assert cfg.epsilon > 0 and 0 < cfg.beta < 1


class TestPrivacyAnalyzer:
    """误差界估计与隐私级别推荐。"""

    def test_error_bound_decreases_with_epsilon(self):
        """误差界与 ε 成反比：ε 越大误差界越小。"""
        analyzer = PrivacyAnalyzer()

        loose = analyzer.estimate_error_bound(ds=200, gs=400, epsilon=5.0, max_i=9)
        strict = analyzer.estimate_error_bound(ds=200, gs=400, epsilon=0.8, max_i=9)

        assert loose > 0
        assert strict > loose

    def test_error_bound_handles_small_gs(self):
        """GS ≤ 1 时不应出现 log(0) 或除零。"""
        bound = PrivacyAnalyzer.estimate_error_bound(ds=10, gs=1, epsilon=1.0, max_i=1)

        assert math.isfinite(bound)
        assert bound > 0

    def test_recommend_level_low(self):
        """敏感度大、容错小时推荐低隐私（更大 ε）。"""
        level = PrivacyAnalyzer.recommend_privacy_level(
            data_size=1000, sensitivity=100, max_error_tolerance=50)

        assert level is PrivacyLevel.LOW

    def test_recommend_level_medium(self):
        """所需 ε 落在 [0.8, 2.0) 时推荐中等隐私。"""
        level = PrivacyAnalyzer.recommend_privacy_level(
            data_size=2, sensitivity=1, max_error_tolerance=1)

        assert level is PrivacyLevel.MEDIUM

    def test_recommend_level_high(self):
        """所需 ε 很小时推荐强隐私。"""
        level = PrivacyAnalyzer.recommend_privacy_level(
            data_size=2, sensitivity=1, max_error_tolerance=100)

        assert level is PrivacyLevel.HIGH


# ---------------------------------------------------------------------------
# 公开输入域契约
# ---------------------------------------------------------------------------
class TestPublicContributionBounds:
    """PublicContributionBounds：公开 GS 的推导与输入域校验。"""

    def test_gs_is_product_of_the_two_bounds(self):
        """GS = max_psi × max_join_rows_per_entity（公开上界的乘积）。"""
        bounds = PublicContributionBounds(max_psi=25.0, max_join_rows_per_entity=8)

        assert bounds.global_sensitivity == 200.0

    def test_gs_is_independent_of_data(self):
        """契约推出的 GS 只取决于公开假设，与任何数据无关。"""
        bounds = PublicContributionBounds(max_psi=10.0, max_join_rows_per_entity=100)

        # 契约不接触数据，因此同一个契约对象永远给出同一个 GS
        assert bounds.global_sensitivity == 1000.0
        assert PublicContributionBounds(
            max_psi=10.0, max_join_rows_per_entity=100
        ).global_sensitivity == bounds.global_sensitivity

    def test_max_psi_must_be_non_negative_and_finite(self):
        """max_psi 必须是非负有限数。"""
        for bad in (-1.0, float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                PublicContributionBounds(max_psi=bad, max_join_rows_per_entity=4)

    def test_max_psi_zero_is_allowed(self):
        """max_psi = 0 合法（COUNT 之外的退化情形）。"""
        bounds = PublicContributionBounds(max_psi=0.0, max_join_rows_per_entity=3)

        assert bounds.max_psi == 0.0
        assert bounds.global_sensitivity == 0.0

    def test_max_psi_must_be_numeric(self):
        """max_psi 必须是实数，不能是字符串或布尔。"""
        with pytest.raises(ValueError):
            PublicContributionBounds(max_psi="10", max_join_rows_per_entity=4)
        with pytest.raises(ValueError):
            PublicContributionBounds(max_psi=True, max_join_rows_per_entity=4)

    def test_join_rows_must_be_positive_integer(self):
        """每实体关联行数上界必须是正整数。"""
        for bad in (0, -1, 2.5, "4", True, None):
            with pytest.raises(ValueError):
                PublicContributionBounds(max_psi=1.0, max_join_rows_per_entity=bad)

    def test_validate_accepts_data_inside_the_domain(self):
        """落在契约域内的数据通过校验。"""
        bounds = PublicContributionBounds(max_psi=100.0, max_join_rows_per_entity=3)
        connections = [[0, 1], [0, 2], [0, 3]]
        values = [10.0, 20.0, 30.0]

        bounds.validate_dataset(connections, values, [0])

    def test_validate_rejects_row_weight_above_max_psi(self):
        """任一行权重超过 max_psi 必须报错。"""
        bounds = PublicContributionBounds(max_psi=100.0, max_join_rows_per_entity=5)
        connections = [[0, 1], [0, 2]]
        values = [10.0, 150.0]

        with pytest.raises(ValueError, match="max_psi"):
            bounds.validate_dataset(connections, values, [0])

    def test_validate_rejects_too_many_rows_per_entity(self):
        """某实体关联的明细数超过上界必须报错。"""
        bounds = PublicContributionBounds(max_psi=10.0, max_join_rows_per_entity=2)
        connections = [[0, 1], [0, 2], [0, 3]]  # 实体 0 关联 3 行
        values = [1.0, 1.0, 1.0]

        with pytest.raises(ValueError, match="max_join_rows_per_entity"):
            bounds.validate_dataset(connections, values, [0])

    def test_alias_duplicate_entity_counted_once(self):
        """别名重复的同一实体只计一次明细数。"""
        bounds = PublicContributionBounds(max_psi=10.0, max_join_rows_per_entity=2)
        # 两列都指向实体 0（同一物理元组的两个别名）→ 去重后只算 1 个实体
        connections = [[0, 0], [0, 0], [0, 0]]
        values = [1.0, 1.0, 1.0]

        # 去重后实体 0 关联 3 行，仍超界 → 报错（证明没有按别名重复计数放过）
        with pytest.raises(ValueError, match="max_join_rows_per_entity"):
            bounds.validate_dataset(connections, values, [0, 1])

    def test_alias_duplicate_entity_within_bound_passes(self):
        """别名重复且去重后未超界时通过校验。"""
        bounds = PublicContributionBounds(max_psi=10.0, max_join_rows_per_entity=3)
        connections = [[0, 0], [0, 0], [0, 0]]
        values = [1.0, 1.0, 1.0]

        bounds.validate_dataset(connections, values, [0, 1])

    def test_validate_rejects_negative_or_non_finite_weights(self):
        """负权重与非有限权重都不是合法输入。"""
        bounds = PublicContributionBounds(max_psi=100.0, max_join_rows_per_entity=5)
        connections = [[0, 1]]

        with pytest.raises(ValueError):
            bounds.validate_dataset(connections, [-1.0], [0])
        with pytest.raises(ValueError):
            bounds.validate_dataset(connections, [float("nan")], [0])
        with pytest.raises(ValueError):
            bounds.validate_dataset(connections, [float("inf")], [0])

    def test_validate_rejects_length_mismatch(self):
        """connections 与聚合值长度不一致必须报错。"""
        bounds = PublicContributionBounds(max_psi=10.0, max_join_rows_per_entity=5)

        with pytest.raises(ValueError):
            bounds.validate_dataset([[0, 1]], [1.0, 2.0], [0])

    def test_to_dict_reports_bounds_and_gs(self):
        """序列化包含两个上界与推出的 GS。"""
        bounds = PublicContributionBounds(max_psi=10.0, max_join_rows_per_entity=100)

        assert bounds.to_dict() == {
            'max_psi': 10.0,
            'max_join_rows_per_entity': 100,
            'global_sensitivity': 1000.0,
        }

    def test_is_hashable_and_immutable(self):
        """契约是不可变对象，可安全作为字典键。"""
        bounds = PublicContributionBounds(max_psi=10.0, max_join_rows_per_entity=100)

        assert {bounds: "ok"}[bounds] == "ok"
        with pytest.raises(Exception):
            bounds.max_psi = 20.0

    def test_from_public_domain_builds_contract(self):
        """可从任意提供两个上界的公开域对象构造契约。"""
        class _Domain:
            max_psi = 25.0
            max_join_rows_per_entity = 4

        bounds = PublicContributionBounds.from_public_domain(_Domain())

        assert bounds.max_psi == 25.0
        assert bounds.max_join_rows_per_entity == 4
        assert bounds.global_sensitivity == 100.0

    def test_from_public_domain_requires_both_attributes(self):
        """缺少任一必需属性都必须报错。"""
        class _OnlyPsi:
            max_psi = 1.0

        class _OnlyRows:
            max_join_rows_per_entity = 2

        with pytest.raises(ValueError):
            PublicContributionBounds.from_public_domain(_OnlyPsi())
        with pytest.raises(ValueError):
            PublicContributionBounds.from_public_domain(_OnlyRows())

    def test_from_public_domain_validates_values(self):
        """公开域对象的取值同样要通过契约的校验。"""
        class _BadDomain:
            max_psi = -1.0
            max_join_rows_per_entity = 4

        with pytest.raises(ValueError):
            PublicContributionBounds.from_public_domain(_BadDomain())


# ---------------------------------------------------------------------------
# 聚合函数
# ---------------------------------------------------------------------------
class TestAggregationHandler:
    """COUNT / SUM 的聚合值计算。"""

    def test_count_returns_one_per_row(self):
        """COUNT(*) 的每条记录权重恒为 1.0。"""
        handler = AggregationHandler(AggregationType.COUNT)
        data = [{"id": 1}, {"id": 2}, {"id": 3}]

        assert handler.get_aggregation_values(data) == [1.0, 1.0, 1.0]

    def test_sum_reads_named_column(self):
        """SUM 按列名取浮点值。"""
        handler = AggregationHandler(AggregationType.SUM)
        data = [{"salary": 1000}, {"salary": 2000}, {"salary": 3000}]

        assert handler.get_aggregation_values(data, "salary") == [
            1000.0, 2000.0, 3000.0]

    def test_sum_requires_column(self):
        """SUM 不指定列必须报错。"""
        handler = AggregationHandler(AggregationType.SUM)

        with pytest.raises(ValueError):
            handler.get_aggregation_values([{"x": 1}])

    def test_sum_missing_column_raises(self):
        """列不存在时报错，避免静默算出错误结果。"""
        handler = AggregationHandler(AggregationType.SUM)

        with pytest.raises(ValueError):
            handler.get_aggregation_values([{"salary": 1}], "bonus")

    def test_invalid_aggregation_type_rejected(self):
        """非枚举值不允许构造。"""
        with pytest.raises(ValueError):
            AggregationHandler("COUNT")

    def test_true_result_count_and_sum(self):
        """真实结果：COUNT 取条数，SUM 取总和。"""
        assert AggregationHandler.compute_true_result(
            [1.0, 1.0, 1.0], AggregationType.COUNT) == 3.0
        assert AggregationHandler.compute_true_result(
            [100.0, 200.0], AggregationType.SUM) == 300.0

    def test_factory_accepts_lowercase(self):
        """工厂函数大小写不敏感。"""
        handler = create_aggregation_handler("count")

        assert handler.agg_type is AggregationType.COUNT
        assert handler.get_aggregation_values([{}, {}]) == [1.0, 1.0]


# ---------------------------------------------------------------------------
# 准确性与效率评估
# ---------------------------------------------------------------------------
class TestAccuracyEvaluator:
    """相对误差等指标计算。"""

    def test_evaluate_metrics(self):
        """绝对/相对/百分比误差三者保持一致。"""
        metrics = AccuracyEvaluator.evaluate(
            true_result=100.0, dp_result=90.0, epsilon=0.8, ds=10.0, gs=50.0)

        assert metrics.absolute_error == pytest.approx(10.0)
        assert metrics.relative_error == pytest.approx(0.1)
        assert metrics.percentage_error == pytest.approx(10.0)
        assert metrics.epsilon == 0.8

    def test_zero_true_result(self):
        """真实结果为 0 时：无偏差记 0，有偏差记无穷。"""
        assert AccuracyEvaluator.evaluate(0.0, 0.0, 1.0, 0.0, 1.0).relative_error == 0.0
        assert AccuracyEvaluator.evaluate(
            0.0, 5.0, 1.0, 0.0, 1.0).relative_error == float("inf")

    def test_error_bound_inverse_to_epsilon(self):
        """误差界与 ε 成反比。"""
        strict = AccuracyEvaluator.estimate_error_bound(ds=100, gs=1000, epsilon=0.5)
        loose = AccuracyEvaluator.estimate_error_bound(ds=100, gs=1000, epsilon=5.0)

        assert strict > loose > 0


class TestEfficiencyEvaluator:
    """执行时间、加速比与效率。"""

    def test_speedup_and_efficiency(self):
        """加速比 = 串行时间/并行时间，效率 = 加速比/worker 数。"""
        metrics = EfficiencyEvaluator.evaluate(
            total_time=0.5, lp_count=5, serial_time=1.0, num_workers=2)

        assert metrics.avg_lp_time == pytest.approx(0.1)
        assert metrics.speedup == pytest.approx(2.0)
        assert metrics.efficiency == pytest.approx(1.0)

    def test_no_serial_time_leaves_speedup_none(self):
        """未提供串行基线时不臆造加速比。"""
        metrics = EfficiencyEvaluator.evaluate(total_time=0.5, lp_count=0)

        assert metrics.avg_lp_time == 0.0
        assert metrics.speedup is None

    def test_measure_execution_time(self):
        """计时包装器返回耗时与被调函数结果。"""
        elapsed, value = EfficiencyEvaluator.measure_execution_time(
            lambda a, b: a + b, 1, 2)

        assert value == 3
        assert elapsed >= 0

    def test_report_summary_requires_both_sections(self):
        """只填准确性或只填效率时，汇总为空。"""
        report = PerformanceReport()
        assert report.generate_summary() == {}

        report.add_accuracy_result(
            AccuracyEvaluator.evaluate(100.0, 90.0, 0.8, 10.0, 50.0))
        assert report.generate_summary() == {}

    def test_report_summary_values(self):
        """两类指标齐全后输出平均值与计数。"""
        report = PerformanceReport()
        report.add_accuracy_result(
            AccuracyEvaluator.evaluate(100.0, 90.0, 0.8, 10.0, 50.0))
        report.add_accuracy_result(
            AccuracyEvaluator.evaluate(100.0, 80.0, 0.8, 10.0, 50.0))
        report.add_efficiency_result(
            EfficiencyEvaluator.evaluate(0.5, 5, serial_time=1.0, num_workers=2))

        summary = report.generate_summary()

        assert summary["accuracy"]["result_count"] == 2
        assert summary["accuracy"]["average_relative_error"] == pytest.approx(0.15)
        assert summary["accuracy"]["max_relative_error"] == pytest.approx(0.2)
        assert summary["efficiency"]["average_speedup"] == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# 效用分解：截断偏差 vs 噪声误差
# ---------------------------------------------------------------------------
class TestUtilityDecomposition:
    """`utility_decomposition` 把总误差拆成截断偏差与噪声误差。"""

    def test_components_are_computed_from_inputs(self):
        """各分量严格对应定义。"""
        result = utility_decomposition(original=100.0, bounded=90.0, dp=95.0)

        assert result["original_result"] == 100.0
        assert result["bounded_result"] == 90.0
        assert result["dp_result"] == 95.0
        # 截断偏差 = original - bounded = 10（截断把目标压低了）
        assert result["truncation_bias"] == pytest.approx(10.0)
        # 有符号噪声误差 = dp - bounded = 5
        assert result["signed_noise_error"] == pytest.approx(5.0)
        assert result["absolute_noise_error"] == pytest.approx(5.0)
        assert result["total_absolute_error"] == pytest.approx(5.0)

    def test_signed_total_is_noise_minus_bias(self):
        """恒等式：total_signed_error = signed_noise_error - truncation_bias。

        截断偏差与噪声误差**相互抵消**，总误差是差不是和。
        """
        result = utility_decomposition(original=100.0, bounded=90.0, dp=95.0)

        assert result["total_signed_error"] == pytest.approx(-5.0)
        assert result["total_signed_error"] == pytest.approx(
            result["signed_noise_error"] - result["truncation_bias"])

    def test_identity_holds_for_arbitrary_values(self):
        """任意输入下恒等式都成立。"""
        for original, bounded, dp in [
            (100.0, 90.0, 95.0),
            (50.0, 50.0, 20.0),
            (7.0, 3.0, 11.0),
            (1e6, 999_999.0, 1_000_002.0),
        ]:
            result = utility_decomposition(original, bounded, dp)
            assert result["total_signed_error"] == pytest.approx(
                result["signed_noise_error"] - result["truncation_bias"])
            assert result["total_signed_error"] == pytest.approx(dp - original)
            assert result["total_absolute_error"] == pytest.approx(abs(dp - original))
            assert result["absolute_noise_error"] == pytest.approx(abs(dp - bounded))

    def test_noise_can_cancel_truncation_bias(self):
        """噪声恰好抵消截断偏差时，总误差为 0（但噪声本身不为 0）。"""
        result = utility_decomposition(original=100.0, bounded=90.0, dp=100.0)

        assert result["truncation_bias"] == pytest.approx(10.0)
        assert result["signed_noise_error"] == pytest.approx(10.0)
        assert result["total_signed_error"] == pytest.approx(0.0)
        assert result["total_absolute_error"] == pytest.approx(0.0)

    def test_relative_error_when_truth_nonzero(self):
        """真值非 0 时相对误差 = 总绝对误差 / |真值|。"""
        result = utility_decomposition(original=100.0, bounded=90.0, dp=95.0)

        assert result["relative_error"] == pytest.approx(0.05)
        assert result["relative_error_defined"] is True

    def test_relative_error_is_none_when_truth_is_zero(self):
        """真值为 0 时相对误差**无定义**：必须是 None，绝不是 0。

        把「无穷大」记成 0 会得出「DP 结果完美」的错误结论。
        """
        result = utility_decomposition(original=0.0, bounded=0.0, dp=5.0)

        assert result["relative_error"] is None
        assert result["relative_error_defined"] is False

    def test_zero_truth_with_zero_error_still_undefined(self):
        """真值为 0 且偏差也为 0 时，相对误差仍然**未定义**。

        相对误差是「尺度无关」的度量；真值为 0 时没有可用的分母，
        不能因为「这次恰好对上了」就宣称相对误差为 0。
        """
        result = utility_decomposition(original=0.0, bounded=0.0, dp=0.0)

        assert result["relative_error"] is None
        assert result["relative_error_defined"] is False
        assert result["total_absolute_error"] == pytest.approx(0.0)

    def test_result_is_json_serializable_strictly(self):
        """结果可直接被严格 JSON 序列化（allow_nan=False）。"""
        import json

        payload = utility_decomposition(original=0.0, bounded=0.0, dp=3.5)

        text = json.dumps(payload, allow_nan=False)
        assert "NaN" not in text and "Infinity" not in text
        assert json.loads(text)["relative_error"] is None

    def test_all_values_are_finite_when_defined(self):
        """定义良好的情况下，所有数值都是有限数。"""
        result = utility_decomposition(original=10.0, bounded=8.0, dp=9.0)

        for key, value in result.items():
            if isinstance(value, float):
                assert math.isfinite(value), f"{key} 不是有限数: {value}"


# ---------------------------------------------------------------------------
# JSON 安全序列化
# ---------------------------------------------------------------------------
class TestJsonSafe:
    """`json_safe` 把非有限浮点数转成 None，使输出是严格合法的 JSON。"""

    def test_non_finite_floats_become_none(self):
        """NaN / ±Infinity → None。"""
        assert json_safe(float("nan")) is None
        assert json_safe(float("inf")) is None
        assert json_safe(float("-inf")) is None

    def test_finite_floats_unchanged(self):
        """有限浮点数原样保留。"""
        assert json_safe(1.5) == 1.5
        assert json_safe(-0.0) == -0.0
        assert json_safe(0.0) == 0.0

    def test_integers_and_bools_unchanged(self):
        """整数与布尔不被误转成浮点数。"""
        assert json_safe(3) == 3
        assert json_safe(True) is True
        assert json_safe(False) is False
        assert isinstance(json_safe(3), int)
        assert isinstance(json_safe(True), bool)

    def test_recurses_into_nested_structures(self):
        """嵌套的 dict / list 里的非有限值也要被替换。"""
        payload = {
            "a": float("nan"),
            "b": [1.0, float("inf"), {"c": float("-inf"), "d": 2.0}],
            "e": {"f": {"g": float("nan")}},
        }

        safe = json_safe(payload)

        assert safe["a"] is None
        assert safe["b"][0] == 1.0
        assert safe["b"][1] is None
        assert safe["b"][2]["c"] is None
        assert safe["b"][2]["d"] == 2.0
        assert safe["e"]["f"]["g"] is None

    def test_tuples_and_sets_become_lists(self):
        """tuple / set 转成 list（JSON 没有这两种类型）。"""
        assert json_safe((1.0, float("nan"))) == [1.0, None]
        assert json_safe({1.0}) == [1.0]

    def test_output_passes_strict_json_dump(self):
        """结果能被 json.dump(..., allow_nan=False) 接受。"""
        import json

        payload = {
            "rel": float("nan"),
            "nested": [float("inf"), {"x": float("-inf")}],
        }

        text = json.dumps(json_safe(payload), allow_nan=False)

        assert "NaN" not in text
        assert "Infinity" not in text
        assert json.loads(text)["nested"][0] is None

    def test_division_by_zero_result_is_null_not_zero(self):
        """除零产生的 inf 必须变成 null，而不是 0。

        这是旧脚本「把无穷大记成 0」的正确替代：
        null 表示「未定义」，0 表示「确实为零」，二者含义完全不同。
        """
        import json

        true_result = 0.0
        absolute_error = 5.0
        relative = absolute_error / abs(true_result) if true_result else float("inf")

        payload = {"relative_error": relative}
        text = json.dumps(json_safe(payload), allow_nan=False)

        assert json.loads(text)["relative_error"] is None

    def test_unknown_types_pass_through(self):
        """无法识别的叶子原样返回（不抛异常）。"""
        marker = object()

        assert json_safe(marker) is marker
        assert json_safe("text") == "text"
        assert json_safe(None) is None


# ---------------------------------------------------------------------------
# 统一的误差界常数
# ---------------------------------------------------------------------------
class TestUnifiedErrorBoundConstant:
    """PrivacyAnalyzer / AccuracyEvaluator 的误差界都走同一个常数。"""

    def test_privacy_analyzer_uses_theorem51_constant(self):
        """PrivacyAnalyzer 的界 = K·DS/ε，K 来自 theorem51_constant。"""
        from r2t.paper_settings import PAPER_BETA, PAPER_GS, theorem51_constant

        ds, gs, epsilon = 200.0, PAPER_GS, 0.8
        expected = theorem51_constant(gs=gs, beta=PAPER_BETA) * ds / epsilon

        bound = PrivacyAnalyzer.estimate_error_bound(
            ds=ds, gs=gs, epsilon=epsilon, max_i=20)

        assert bound == pytest.approx(expected)

    def test_accuracy_evaluator_uses_theorem51_constant(self):
        """AccuracyEvaluator 的界与 PrivacyAnalyzer 的界一致。"""
        from r2t.paper_settings import PAPER_GS

        ds, gs, epsilon = 200.0, PAPER_GS, 0.8

        privacy_bound = PrivacyAnalyzer.estimate_error_bound(
            ds=ds, gs=gs, epsilon=epsilon, max_i=20)
        accuracy_bound = AccuracyEvaluator.estimate_error_bound(
            ds=ds, gs=gs, epsilon=epsilon)

        assert accuracy_bound == pytest.approx(privacy_bound)

    def test_bounds_match_engine_theoretical_bound(self):
        """两个评估器的界与引擎自己的理论上界一致（base=2 时）。"""
        from r2t.paper_settings import PAPER_GS
        from r2t.r2t_engine import R2TEngine

        engine = R2TEngine([[0, 1], [0, 2]], [100.0, 200.0],
                           epsilon=0.8, beta=0.1, global_sensitivity=PAPER_GS)
        ds = engine.compute_sensitivity()[0]

        expected = engine.theoretical_error_bound()

        assert AccuracyEvaluator.estimate_error_bound(
            ds=ds, gs=PAPER_GS, epsilon=0.8) == pytest.approx(expected)
        assert PrivacyAnalyzer.estimate_error_bound(
            ds=ds, gs=PAPER_GS, epsilon=0.8, max_i=20) == pytest.approx(expected)

    def test_invalid_gs_is_rejected(self):
        """非法 GS 直接报错，而不是静默产生一个假界。"""
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                PrivacyAnalyzer.estimate_error_bound(
                    ds=10.0, gs=bad, epsilon=1.0, max_i=1)
            with pytest.raises(ValueError):
                AccuracyEvaluator.estimate_error_bound(
                    ds=10.0, gs=bad, epsilon=1.0)

    def test_invalid_epsilon_is_rejected(self):
        """非正 ε 必须报错。"""
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                PrivacyAnalyzer.estimate_error_bound(
                    ds=10.0, gs=1000.0, epsilon=bad, max_i=1)
            with pytest.raises(ValueError):
                AccuracyEvaluator.estimate_error_bound(
                    ds=10.0, gs=1000.0, epsilon=bad)
