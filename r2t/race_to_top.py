"""
竞速机制 (Race-to-Top) 模块

对应论文 R2T (SIGMOD'22) Section 5。

论文公式
--------
式 (4)(5)：给定几何递增的 τ 序列 τ(j) = 2^j, j = 1..log2(GS)，
对每个 j 计算

    Q̃(I, τ(j)) = Q(I, τ(j))
                  + Lap( log(GS) · τ(j) / ε )
                  − log(GS) · ln( log(GS) / β ) · τ(j) / ε        …… 式 (7)

式 (8)：最终输出

    Q̃(I) = max( max_j Q̃(I, τ(j)), Q(I, 0) )                        …… 式 (8)

其中 Q(I, 0) = 0。

隐私性
------
每个 τ(j) 分支消耗 ε / log(GS) 的预算（由基本组合定理累加为 ε）；
Lap 噪声的尺度与该分支的敏感度上界 τ(j) 匹配，因此每个分支是 ε/log(GS)-DP。
对所有分支取最大值是后处理，不额外消耗预算。

注意
----
- 本实现非 2 的幂 GS 向上取整，使用 L=ceil(log2(GS)) 个候选；
  噪声尺度和偏移均使用公开候选数 L，确保组合预算不超过 ε。
- 偏移项（减去的常数）只依赖 GS、β、ε、τ，不依赖数据，因此不泄露信息。

GS 的默认值
-----------
未显式传入 `global_sensitivity` 时，本类使用**固定的公开参数**
`paper_settings.DEFAULT_GS`（本项目主实验固定 2^20）。

⚠️ 历史实现曾用 `2 × max(aggregation_values)` 作为默认值，那是**数据相关**的：
   τ 序列的长度与噪声尺度会随数据变化，等价于泄露数据，破坏 DP 保证。
   因此该数据相关的兜底已被移除；本类**不再**从数据推导 GS。

⚠️ `paper_settings.PAPER_GS`（论文的 10^6）是**论文事实**，不是本项目默认值；
   需要复现论文时显式传入 `global_sensitivity=PAPER_GS`。
"""

import math
import random
import logging
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

try:
    from .paper_settings import DEFAULT_GS
except ImportError:  # pragma: no cover - 直接以脚本方式加载时的兜底
    import importlib.util
    from pathlib import Path

    _spec = importlib.util.spec_from_file_location(
        'paper_settings', Path(__file__).parent / 'paper_settings.py')
    _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)
    DEFAULT_GS = _module.DEFAULT_GS

logger = logging.getLogger(__name__)


@dataclass
class RaceResult:
    """竞速结果"""
    selected_tau: Optional[float]     # 选中的τ值；None = 没有分支胜出（基线 Q(I,0)=0）
    noisy_result: float              # 加噪后的结果
    true_lp_result: float            # 原始LP求解值
    laplace_noise: float             # 添加的Laplace噪声
    penalty: float                   # 截断惩罚项（偏移）
    results_by_tau: Dict[float, float]  # 所有τ对应的noisy结果
    lp_results_by_tau: Dict[float, float] = None  # 所有τ对应的LP原值


class RaceToTop:
    """竞速机制实现"""

    def __init__(self,
                 connections: List[List[int]],
                 aggregation_values: List[float],
                 epsilon: float = 0.8,
                 beta: float = 0.1,
                 base: float = 2.0,
                 global_sensitivity: Optional[float] = None,
                 approximate_factor: float = 0.0):
        """
        初始化竞速机制

        Args:
            connections: JOIN关系
            aggregation_values: 聚合值
            epsilon: 差分隐私预算（总预算 ε）
            beta: 失败概率上界
            base: τ 序列的底数（论文取 2）
            global_sensitivity: 全局敏感度 GS 上界（**公开参数**）；
                不传时用**本项目固定公开值** `paper_settings.DEFAULT_GS`（2^20）。
                复现论文请显式传 `paper_settings.PAPER_GS`（10^6）。
            approximate_factor: LP 近似求解的相对误差因子（论文默认 0）；
                必须是非负有限数
        """
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon 必须为正的有限数")
        if not 0 < beta < 1:
            raise ValueError("beta 必须在 (0, 1) 内")
        if not math.isfinite(base) or base <= 1:
            raise ValueError("base 必须大于 1")
        if not math.isfinite(approximate_factor) or approximate_factor < 0:
            raise ValueError("approximate_factor 必须是非负有限数")
        self.connections = connections
        self.aggregation_values = aggregation_values
        self.epsilon = epsilon
        self.beta = beta
        self.base = base
        self.approximate_factor = float(approximate_factor)

        # 全局敏感度（决定τ的个数和范围）。
        # 未显式给出时用**固定的公开参数**（本项目默认 2^20）。
        # 绝不能用数据推导 GS —— τ 的取值与噪声尺度会泄露数据。
        if global_sensitivity is not None:
            if not math.isfinite(global_sensitivity) or global_sensitivity <= 0:
                raise ValueError("global_sensitivity 必须是正的有限数")
            self.global_sensitivity = float(global_sensitivity)
        else:
            self.global_sensitivity = float(DEFAULT_GS)

    @property
    def num_tau(self) -> int:
        """τ 的个数（= log2(GS)，向上取整到至少 1）"""
        if self.global_sensitivity <= 0:
            return 1
        return max(1, int(math.ceil(math.log(self.global_sensitivity, self.base))))

    @property
    def log_gs(self) -> float:
        """log2(GS)，用于式 (7) 中的噪声尺度与偏移项"""
        return float(self.num_tau)

    def compute_laplace_noise(self,
                              tau: float,
                              epsilon: Optional[float] = None,
                              max_i: Optional[int] = None) -> float:
        """
        为单个 LP 结果生成 Laplace 噪声（论文式 (7) 的第二项）

        noise ~ Laplace(0, scale), scale = τ / ε_branch。

        其中 ε_branch = ε / L，L = num_tau，故 scale = L · τ / ε；
        approximate_factor 非零时再乘以 (1 + approximate_factor)。

        Args:
            tau: 阈值参数
            epsilon: 总隐私预算
            max_i: 保留的兼容参数；**不使用**（论文用的是 log2(GS)）

        Returns:
            噪声值（有限数）

        Raises:
            ValueError: τ 非正/非有限，或采样出的噪声不是有限数
        """
        eps = self.epsilon if epsilon is None else epsilon
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("epsilon 必须为正的有限数")
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError("tau 必须为正的有限数")

        # 论文式 (7): 尺度 = log(GS) · τ / ε
        scale = self.log_gs * tau / eps * (self.approximate_factor + 1)
        if not math.isfinite(scale):
            raise ValueError("噪声尺度不是有限数（检查 GS、τ、ε 与近似因子）")

        # 标准 Laplace(0,1) 采样：±ln(1/(1-u))，再乘尺度
        u = random.uniform(0, 1)
        while u >= 1.0:
            u = random.uniform(0, 1)
        b = math.log(1.0 / (1.0 - u))
        noise = b * scale if random.random() > 0.5 else -b * scale
        if not math.isfinite(noise):
            raise ValueError("采样出的噪声不是有限数")
        return noise

    def compute_penalty(self,
                        tau: float,
                        max_i: Optional[int] = None,
                        epsilon: Optional[float] = None) -> float:
        """
        计算截断惩罚项（论文式 (7) 的第三项）

        penalty = log(GS) · ln( log(GS) / β ) · τ / ε

        这个偏移把截断估计往下压，压的量与噪声尺度同阶，
        保证取 max 时不会系统性高估（论文 Theorem 5.1 的上界）。

        Args:
            tau: 阈值参数
            max_i: 保留的兼容参数；**不使用**
            epsilon: 总隐私预算

        Returns:
            惩罚值

        Raises:
            ValueError: tau 非正/非有限，或 ε 非正/非有限
        """
        eps = self.epsilon if epsilon is None else epsilon
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("epsilon 必须为正的有限数")
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError("tau 必须为正的有限数")

        log_gs = self.log_gs
        penalty = (log_gs * math.log(log_gs / self.beta) * tau / eps
                   * (self.approximate_factor + 1))

        return penalty

    def race_to_top(self,
                    lp_results: Dict[float, float],
                    max_i: Optional[int] = None,
                    noises: Optional[Dict[float, float]] = None) -> RaceResult:
        """
        执行竞速机制（论文式 (7)(8)）

        对每个 τ：
            Q̃(I, τ) = Q(I, τ) + Lap(log(GS)·τ/ε) − log(GS)·ln(log(GS)/β)·τ/ε
        最终：
            Q̃(I) = max( max_τ Q̃(I, τ), Q(I, 0) )

        Args:
            lp_results: {tau: lp_value} - LP求解结果
            max_i: 保留的兼容参数；**不使用**
            noises: 预先采好的噪声 {tau: noise}（可选，用于复现性）

        Returns:
            RaceResult对象

        Raises:
            ValueError: lp_results 为空，或 LP 值 / 噪声值不是有限数
        """
        if not lp_results:
            raise ValueError("LP results cannot be empty")

        noisy_results: Dict[float, float] = {}
        noise_values: Dict[float, float] = {}
        penalty_values: Dict[float, float] = {}

        # 对每个τ计算noisy结果
        for tau, lp_value in lp_results.items():
            if not math.isfinite(lp_value):
                raise ValueError(
                    f"τ={tau} 的 LP 值不是有限数: {lp_value!r}")
            if not math.isfinite(tau) or tau <= 0:
                raise ValueError(f"τ 必须是正的有限数: {tau!r}")

            noise = (noises[tau] if noises is not None else
                     self.compute_laplace_noise(tau, self.epsilon, max_i))
            if not math.isfinite(noise):
                raise ValueError(f"τ={tau} 的噪声不是有限数: {noise!r}")
            noise_values[tau] = noise

            penalty = self.compute_penalty(tau, max_i, self.epsilon)
            if not math.isfinite(penalty):
                raise ValueError(f"τ={tau} 的惩罚项不是有限数: {penalty!r}")
            penalty_values[tau] = penalty

            noisy_result = lp_value + noise - penalty
            noisy_results[tau] = noisy_result

            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"τ={tau:.2f}: LP={lp_value:.2f}, "
                             f"noise={noise:.2f}, penalty={penalty:.2f}, "
                             f"noisy={noisy_result:.2f}")

        # 竞速：论文式 (8) —— 取所有分支的最大值，并包含 Q(I, 0) = 0
        selected_tau = max(noisy_results.keys(),
                           key=lambda t: noisy_results[t])
        best = noisy_results[selected_tau]

        # Q(I, 0) = 0（论文式 (8) 的下界项）
        if best < 0.0:
            best = 0.0

        return RaceResult(
            selected_tau=selected_tau,
            noisy_result=best,
            true_lp_result=lp_results[selected_tau],
            laplace_noise=noise_values[selected_tau],
            penalty=penalty_values[selected_tau],
            results_by_tau=noisy_results,
            lp_results_by_tau=dict(lp_results)
        )

    def race_to_top_batch(self,
                          all_lp_results: List[Tuple[float, float]],
                          num_runs: int = 1) -> List[RaceResult]:
        """
        执行多次竞速（用于蒙特卡洛实验）

        Args:
            all_lp_results: [(tau1, lp_val1), (tau2, lp_val2), ...]
            num_runs: 运行次数（多次运行得到不同的噪声采样）

        Returns:
            RaceResult列表
        """
        results = []
        max_i = len(all_lp_results)

        for _ in range(num_runs):
            lp_dict = {tau: lp_val for tau, lp_val in all_lp_results}
            results.append(self.race_to_top(lp_dict, max_i))

        return results


class RaceToTopAnalytics:
    """竞速分析工具"""

    @staticmethod
    def analyze_race_results(race_results: List[RaceResult]) -> Dict:
        """
        分析多次竞速的统计结果

        Args:
            race_results: 竞速结果列表

        Returns:
            包含统计信息的字典
        """
        if not race_results:
            return {}

        import statistics

        noisy_results = [r.noisy_result for r in race_results]
        selected_taus = [r.selected_tau for r in race_results]

        return {
            'mean_noisy_result': statistics.mean(noisy_results),
            'median_noisy_result': statistics.median(noisy_results),
            'stdev_noisy_result': statistics.stdev(noisy_results) if len(noisy_results) > 1 else 0,
            'min_noisy_result': min(noisy_results),
            'max_noisy_result': max(noisy_results),
            'most_selected_tau': max(set(selected_taus),
                                    key=selected_taus.count),
            'tau_frequency': dict([(tau, selected_taus.count(tau))
                                  for tau in set(selected_taus)])
        }


if __name__ == "__main__":
    # 测试
    connections = [[0, 1], [0, 2], [1, 2]]
    agg_values = [100.0, 150.0, 200.0]

    race = RaceToTop(connections, agg_values, epsilon=0.8, beta=0.1,
                     global_sensitivity=400.0)
    print("✓ RaceToTop initialized")
    print(f"  GS: {race.global_sensitivity}, log2(GS)={race.log_gs}, "
          f"τ 个数={race.num_tau}")

    lp_results = {
        2.0: 200.0,
        4.0: 350.0,
        8.0: 400.0,
        16.0: 450.0
    }

    race_result = race.race_to_top(lp_results)
    print("✓ Race completed")
    print(f"  Selected τ: {race_result.selected_tau}")
    print(f"  Noisy result: {race_result.noisy_result:.2f}")
    print(f"  LP result: {race_result.true_lp_result:.2f}")
    print(f"  Noise: {race_result.laplace_noise:.2f}")
    print(f"  Penalty: {race_result.penalty:.2f}")
