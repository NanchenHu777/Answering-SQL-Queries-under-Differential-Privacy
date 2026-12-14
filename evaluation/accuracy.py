"""
准确性和效率评估模块

负责：
1. 衡量DP结果与真实结果的偏差 (Accuracy)
2. 测量算法执行时间 (Efficiency)
3. 生成性能报告
4. 提供效用分解（截断偏差 vs 噪声误差）与 JSON 安全序列化辅助
"""

import time
import math
from typing import Any, Dict, List, Tuple, Optional
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# JSON 安全序列化
# ---------------------------------------------------------------------------
def json_safe(value: Any) -> Any:
    """递归地把结构转换成可被 ``json.dump(..., allow_nan=False)`` 接受的形式。

    背景
    ----
    Python 的 JSON 序列化器默认允许 ``NaN`` / ``Infinity``（``allow_nan=True``），
    这会写出**非标准 JSON**（``NaN``、``Infinity``、``-Infinity`` 不是合法 JSON 字面量）。
    严格的下游解析器（如 Go 的 ``encoding/json``、Rust 的 ``serde_json``、多数 JS 解析器）
    读到这些值会直接报错。

    实验脚本里最容易出现的非有限值来自**除零**：

    - 真值（exact answer）为 0 时，相对误差 ``|DP − true| / |true|`` 是 ``inf``；
    - 上界为 0 时，实测/上界比值是 ``inf``。

    旧脚本为了绕过这一点，把这类比值**记成 0**——那会把「相对误差无穷大」
    伪装成「相对误差为零」，是**错误的结论**。正确的做法是显式记为 ``None``
    （表示「未定义」），并让 JSON 里出现 ``null`` 而不是 ``NaN``。

    规则
    ----
    - ``float`` 且非有限（``nan`` / ``inf`` / ``-inf``）→ ``None``
    - ``dict`` → 递归处理每个 value（key 保持不变）
    - ``list`` / ``tuple`` / ``set`` → 递归处理每个元素（tuple / set 转成 list）
    - 其他类型原样返回

    Args:
        value: 任意结构

    Returns:
        只含有限浮点数的等价结构；无法转换的叶子保持原样。
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, int):
        return value
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    return value


# ---------------------------------------------------------------------------
# 效用分解：截断偏差 vs 噪声误差
# ---------------------------------------------------------------------------

def utility_decomposition(original: float,
                          bounded: float,
                          dp: float) -> Dict[str, Any]:
    """把 DP 结果与真值的总误差拆成「截断偏差」与「噪声误差」两部分。

    语义
    ----
    设：

    - ``original``：未截断的精确目标值 ``Q(I)``（真值）；
    - ``bounded`` ：经过截断（有界化）后的目标值 ``Q(I, τ)``；
    - ``dp``      ：最终对外发布的 DP 输出。

    则

    .. code-block:: text

        truncation_bias      = original - bounded        # 截断带来的系统性下偏
        signed_noise_error  = dp - bounded              # 噪声带来的有符号偏移
        total_signed_error  = dp - original              # = 噪声误差 − 截断偏差
        total_absolute_error = |dp - original|
        absolute_noise_error = |dp - bounded|

    恒等式
    ------
    ``total_signed_error == signed_noise_error − truncation_bias``：
    截断偏差与噪声误差在**符号上相互抵消**，总误差是两者的差而不是和。
    这解释了为什么「DP 结果更接近真值」并不代表「噪声更小」。

    相对误差
    --------
    ``relative_error`` = ``total_absolute_error / |original|``。当真值为 0 时
    相对误差**无定义**，此时返回 ``None`` 并置 ``relative_error_defined = False``；
    **绝不**记成 0（把「无穷大」记成「零」会给出错误结论）。

    Args:
        original: 未截断的精确值（真值）
        bounded: 截断后的目标值
        dp: 对外发布的 DP 输出

    Returns:
        只含有限浮点数（相对误差未定义时为 ``None``）的字典，可直接
        ``json.dump(..., allow_nan=False)``。
    """
    original = float(original)
    bounded = float(bounded)
    dp = float(dp)

    truncation_bias = original - bounded
    signed_noise_error = dp - bounded
    total_signed_error = dp - original
    total_absolute_error = abs(total_signed_error)
    absolute_noise_error = abs(signed_noise_error)

    if original != 0.0:
        relative_error = total_absolute_error / abs(original)
        relative_error_defined = True
    else:
        # 真值为 0：相对误差无定义（真值不可能既为 0 又允许无界相对偏差）
        relative_error = None
        relative_error_defined = False

    return {
        'original_result': original,
        'bounded_result': bounded,
        'dp_result': dp,
        'truncation_bias': truncation_bias,
        'signed_noise_error': signed_noise_error,
        'absolute_noise_error': absolute_noise_error,
        'total_signed_error': total_signed_error,
        'total_absolute_error': total_absolute_error,
        'relative_error': relative_error,
        'relative_error_defined': relative_error_defined,
    }


@dataclass
class AccuracyMetrics:
    """准确性指标"""
    true_result: float
    dp_result: float
    absolute_error: float      # |DP - True|
    relative_error: float      # |DP - True| / |True|
    percentage_error: float    # 相对误差的百分比
    epsilon: float
    downward_sensitivity: float
    global_sensitivity: float


@dataclass
class EfficiencyMetrics:
    """效率指标"""
    total_time: float          # 总执行时间 (秒)
    lp_count: int              # LP求解的数量
    avg_lp_time: float         # 单个LP的平均时间
    speedup: Optional[float]   # 并行加速比（相对于串行）
    efficiency: Optional[float] # 效率 = speedup / num_workers


class AccuracyEvaluator:
    """准确性评估器"""

    @staticmethod
    def evaluate(true_result: float, dp_result: float,
                epsilon: float, ds: float, gs: float) -> AccuracyMetrics:
        """
        评估DP结果的准确性

        Args:
            true_result: 真实查询结果
            dp_result: 差分隐私答案
            epsilon: 隐私预算
            ds: 向下敏感性
            gs: 全局敏感性

        Returns:
            AccuracyMetrics对象
        """
        absolute_error = abs(dp_result - true_result)

        # 处理true_result为0的情况
        if true_result != 0:
            relative_error = absolute_error / abs(true_result)
        else:
            relative_error = float('inf') if absolute_error > 0 else 0.0

        percentage_error = relative_error * 100

        return AccuracyMetrics(
            true_result=true_result,
            dp_result=dp_result,
            absolute_error=absolute_error,
            relative_error=relative_error,
            percentage_error=percentage_error,
            epsilon=epsilon,
            downward_sensitivity=ds,
            global_sensitivity=gs,
        )

    @staticmethod
    def estimate_error_bound(ds: float, gs: float, epsilon: float) -> float:
        """
        估计误差界（论文 Theorem 5.1）

            |Q̃(I) − Q(I)| ≤ K · DS / ε,  K = 4·L·ln(L/β),  L = ceil(log2(GS))

        该常数由 `r2t.paper_settings.theorem51_constant` **统一提供**，
        与 `RaceToTop` 实际使用的候选数 L 完全一致（避免各处重复实现
        造成常数不一致，进而给出「误差落在上界内」的错误结论）。

        Args:
            ds: Downward Sensitivity
            gs: Global Sensitivity（公开参数）
            epsilon: 隐私预算

        Returns:
            误差上界估计值

        Raises:
            ValueError: gs / beta 非法，或 epsilon 非正。
        """
        from r2t.paper_settings import PAPER_BETA, theorem51_constant

        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError(f"epsilon 必须是正的有限数，得到 {epsilon!r}")

        constant = theorem51_constant(gs=gs, beta=PAPER_BETA)

        return constant * float(ds) / float(epsilon)


class EfficiencyEvaluator:
    """效率评估器"""

    @staticmethod
    def measure_execution_time(func, *args, **kwargs) -> Tuple[float, any]:
        """
        测量函数执行时间

        Args:
            func: 要执行的函数
            *args: 位置参数
            **kwargs: 关键字参数

        Returns:
            (执行时间, 函数返回值)
        """
        start_time = time.time()
        result = func(*args, **kwargs)
        elapsed_time = time.time() - start_time

        return elapsed_time, result

    @staticmethod
    def evaluate(total_time: float, lp_count: int,
                serial_time: Optional[float] = None,
                num_workers: Optional[int] = None) -> EfficiencyMetrics:
        """
        评估算法效率

        Args:
            total_time: 总执行时间
            lp_count: LP求解数量
            serial_time: 串行执行时间（用于计算加速比）
            num_workers: 工作进程数

        Returns:
            EfficiencyMetrics对象
        """
        avg_lp_time = total_time / lp_count if lp_count > 0 else 0

        # 计算加速比
        speedup = None
        efficiency = None
        if serial_time is not None and serial_time > 0:
            speedup = serial_time / total_time
            if num_workers and num_workers > 0:
                efficiency = speedup / num_workers

        return EfficiencyMetrics(
            total_time=total_time,
            lp_count=lp_count,
            avg_lp_time=avg_lp_time,
            speedup=speedup,
            efficiency=efficiency,
        )


class PerformanceReport:
    """性能报告生成器"""

    def __init__(self):
        """初始化报告"""
        self.accuracy_results: List[AccuracyMetrics] = []
        self.efficiency_results: List[EfficiencyMetrics] = []

    def add_accuracy_result(self, metrics: AccuracyMetrics) -> None:
        """添加准确性指标"""
        self.accuracy_results.append(metrics)

    def add_efficiency_result(self, metrics: EfficiencyMetrics) -> None:
        """添加效率指标"""
        self.efficiency_results.append(metrics)

    def generate_summary(self) -> Dict:
        """
        生成性能总结

        Returns:
            包含准确性和效率汇总的字典
        """
        if not self.accuracy_results or not self.efficiency_results:
            return {}

        # 准确性汇总
        errors = [m.relative_error for m in self.accuracy_results]
        avg_error = sum(errors) / len(errors) if errors else 0
        max_error = max(errors) if errors else 0

        # 效率汇总
        times = [m.total_time for m in self.efficiency_results]
        avg_time = sum(times) / len(times) if times else 0

        # 加速比汇总
        speedups = [m.speedup for m in self.efficiency_results if m.speedup is not None]
        avg_speedup = sum(speedups) / len(speedups) if speedups else None

        return {
            'accuracy': {
                'average_relative_error': avg_error,
                'max_relative_error': max_error,
                'result_count': len(self.accuracy_results),
            },
            'efficiency': {
                'average_execution_time': avg_time,
                'result_count': len(self.efficiency_results),
                'average_speedup': avg_speedup,
            }
        }

    def print_summary(self) -> None:
        """打印性能总结"""
        summary = self.generate_summary()

        if not summary:
            print("No results to report")
            return

        print("\n" + "="*60)
        print("性能评估报告")
        print("="*60)

        print("\n【准确性指标】")
        if 'accuracy' in summary:
            acc = summary['accuracy']
            print(f"  平均相对误差: {acc['average_relative_error']:.2%}")
            print(f"  最大相对误差: {acc['max_relative_error']:.2%}")
            print(f"  测试结果数: {acc['result_count']}")

        print("\n【效率指标】")
        if 'efficiency' in summary:
            eff = summary['efficiency']
            print(f"  平均执行时间: {eff['average_execution_time']:.3f}s")
            print(f"  测试结果数: {eff['result_count']}")
            if eff['average_speedup']:
                print(f"  平均加速比: {eff['average_speedup']:.2f}x")

        print("\n" + "="*60 + "\n")


if __name__ == "__main__":
    # 测试
    print("准确性和效率评估模块已加载")

    # 示例
    evaluator_acc = AccuracyEvaluator()
    metrics_acc = evaluator_acc.evaluate(
        true_result=409.6,
        dp_result=380.5,
        epsilon=0.8,
        ds=200.6,
        gs=401
    )
    print(f"\n准确性指标:")
    print(f"  相对误差: {metrics_acc.relative_error:.2%}")
    print(f"  绝对误差: {metrics_acc.absolute_error:.2f}")

    evaluator_eff = EfficiencyEvaluator()
    metrics_eff = evaluator_eff.evaluate(
        total_time=0.43,
        lp_count=9,
        serial_time=0.43,
        num_workers=1
    )
    print(f"\n效率指标:")
    print(f"  总时间: {metrics_eff.total_time:.3f}s")
    print(f"  平均LP时间: {metrics_eff.avg_lp_time:.3f}s")
