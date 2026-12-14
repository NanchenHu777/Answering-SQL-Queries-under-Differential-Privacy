"""
隐私预算管理模块

负责：
1. 设置ε (epsilon) 隐私预算
2. 设置δ (delta) 失败概率
3. 验证隐私参数合理性
4. 声明**公开输入域契约**（`PublicContributionBounds`）——
   用调用方的公开假设界定「每行权重上界」与「每个受保护实体关联行数上界」，
   由此得到公开的全局敏感度上界 GS。
"""

import math
from enum import Enum
from dataclasses import dataclass
from typing import List, Optional, Sequence

try:
    from .paper_settings import PAPER_BETA, theorem51_constant
except ImportError:  # pragma: no cover - 直接以脚本方式加载时的兜底
    import importlib.util
    from pathlib import Path

    _spec = importlib.util.spec_from_file_location(
        'paper_settings', Path(__file__).parent / 'paper_settings.py')
    _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)
    PAPER_BETA = _module.PAPER_BETA
    theorem51_constant = _module.theorem51_constant


class PrivacyLevel(Enum):
    """隐私级别"""
    HIGH = "high"      # 最强隐私
    MEDIUM = "medium"  # 平衡方案
    LOW = "low"        # 较弱隐私


@dataclass
class PrivacyConfig:
    """隐私配置"""
    epsilon: float          # 隐私预算 (越小隐私越强)
    beta: float = 0.1       # 失败概率参数

    def __post_init__(self):
        """验证参数"""
        if self.epsilon <= 0:
            raise ValueError(f"epsilon must be positive, got {self.epsilon}")
        if not (0 < self.beta < 1):
            raise ValueError(f"beta must be in (0, 1), got {self.beta}")

    @classmethod
    def from_level(cls, level: PrivacyLevel) -> 'PrivacyConfig':
        """
        从隐私级别创建配置

        Args:
            level: PrivacyLevel枚举值

        Returns:
            PrivacyConfig对象
        """
        presets = {
            PrivacyLevel.HIGH: PrivacyConfig(epsilon=0.1, beta=0.1),
            PrivacyLevel.MEDIUM: PrivacyConfig(epsilon=0.8, beta=0.1),
            PrivacyLevel.LOW: PrivacyConfig(epsilon=2.0, beta=0.1),
        }

        if level not in presets:
            raise ValueError(f"Unknown privacy level: {level}")

        return presets[level]

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            'epsilon': self.epsilon,
            'beta': self.beta,
        }

    def __str__(self) -> str:
        """字符串表示"""
        return f"PrivacyConfig(ε={self.epsilon}, β={self.beta})"


@dataclass(frozen=True)
class PublicContributionBounds:
    """公开输入域契约：用**调用方的公开假设**界定全局敏感度 GS。

    背景
    ----
    R2T 的全局敏感度 GS 必须是**事先给定的公开参数**：
    它决定 τ 序列的长度与噪声尺度，若由数据推出就会泄露数据、破坏 DP 保证。
    本契约给出一种**不依赖数据**的公开推导方式：

        GS = max_psi × max_join_rows_per_entity

    其中：

    - `max_psi`：**每一行** join 结果的权重上界（ψ(q_k) ≤ max_psi）。
      COUNT 语义下恒为 1；SUM 语义下是该列的最大可能取值。
    - `max_join_rows_per_entity`：**每个受保护实体**（主隐私元组）
      关联的 join 结果行数的上界。删除该实体最多影响这么多行，
      因此答案的变化量至多 `max_join_rows_per_entity × max_psi`。

    两个上界相乘即得 GS 的公开上界。

    ⚠️ 契约的合法性由**调用方**保证：它必须来自 schema / 业务约束等
       公开信息，而不能来自对当前数据的统计（例如「本次数据里 ψ 的最大值」）。
       本类只做形状与取值校验，不（也无法）验证调用方的假设是否成立。

    别名
    ----
    同一物理元组经多个别名出现时只计一次（见 `R2TEngine` 的校验逻辑），
    因此 `max_join_rows_per_entity` 约束的是**去重后的**关联行数。
    """

    max_psi: float
    max_join_rows_per_entity: int

    @classmethod
    def from_public_domain(cls, domain: object) -> 'PublicContributionBounds':
        """从任意**公开域**描述对象构造契约（鸭子类型）。

        接受任何同时提供 `max_psi` 与 `max_join_rows_per_entity` 属性的对象，
        例如 `r2t.query_domain.QueryDomain`（它把 TPC-H 的公开约束
        推导成这两个上界）。这样「公开域推导」与「R2T 的 GS 契约」
        分层：前者负责**内容**，本类负责**形状与校验**。

        Args:
            domain: 公开域描述对象

        Returns:
            `PublicContributionBounds`

        Raises:
            ValueError: 对象缺少必需属性，或属性取值非法。
        """
        for attr in ("max_psi", "max_join_rows_per_entity"):
            if not hasattr(domain, attr):
                raise ValueError(
                    f"公开域对象缺少必需属性 {attr}: {type(domain).__name__}")
        return cls(max_psi=getattr(domain, "max_psi"),
                   max_join_rows_per_entity=getattr(
                       domain, "max_join_rows_per_entity"))

    def __post_init__(self):
        """校验契约参数的取值范围。"""
        if isinstance(self.max_psi, bool) or not isinstance(self.max_psi, (int, float)):
            raise ValueError(
                f"max_psi 必须是实数，得到 {self.max_psi!r}")
        psi = float(self.max_psi)
        if not math.isfinite(psi):
            raise ValueError(f"max_psi 必须是有限数，得到 {self.max_psi!r}")
        if psi < 0:
            raise ValueError(f"max_psi 必须非负，得到 {self.max_psi!r}")

        rows = self.max_join_rows_per_entity
        if isinstance(rows, bool) or not isinstance(rows, int):
            raise ValueError(
                f"max_join_rows_per_entity 必须是整数，得到 {rows!r}")
        if rows <= 0:
            raise ValueError(
                f"max_join_rows_per_entity 必须是正整数，得到 {rows!r}")

        object.__setattr__(self, "max_psi", psi)

    @property
    def global_sensitivity(self) -> float:
        """由契约推出的公开 GS 上界 = max_psi × max_join_rows_per_entity。"""
        value = float(self.max_psi) * int(self.max_join_rows_per_entity)
        if not math.isfinite(value):
            raise ValueError("公开贡献界的乘积必须为有限数")
        return value

    def validate_dataset(self,
                         connections: Sequence[Sequence[int]],
                         aggregation_values: Sequence[float],
                         primary_columns: Sequence[int]) -> None:
        """校验实际数据是否落在契约声明的公开输入域内。

        检查两件事：

        1. **每行权重**：每个 ψ(q_k) ≤ max_psi；
        2. **每个受保护实体的关联明细数**：去重后不超过
           `max_join_rows_per_entity`（别名重复的同一实体只计一次）。

        Args:
            connections: JOIN 结果的 entity 连接关系
            aggregation_values: 每行的聚合值 ψ(q_k)
            primary_columns: 受保护实体所在的列下标

        Raises:
            ValueError: 任一检查失败时抛出，并说明违反的是哪一项。
        """
        if len(connections) != len(aggregation_values):
            raise ValueError("connections和aggregation_values长度不匹配")

        psi_bound = float(self.max_psi)
        for idx, value in enumerate(aggregation_values):
            try:
                weight = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"第 {idx} 行的聚合值不是数值: {value!r}")
            if not math.isfinite(weight):
                raise ValueError(f"第 {idx} 行的聚合值必须是有限数: {value!r}")
            if weight < 0:
                raise ValueError(f"第 {idx} 行的聚合值必须非负: {value!r}")
            if weight > psi_bound:
                raise ValueError(
                    f"第 {idx} 行的权重 {weight} 超过公开上界 max_psi={psi_bound}")

        # 每个受保护实体关联的明细数（别名重复实体去重后只计一次）
        counts: dict = {}
        for idx, connection in enumerate(connections):
            if any(col >= len(connection) for col in primary_columns):
                raise ValueError(
                    f"第 {idx} 行缺少指定的主隐私列 {list(primary_columns)}")
            for entity in dict.fromkeys(connection[col] for col in primary_columns):
                counts[entity] = counts.get(entity, 0) + 1

        row_bound = int(self.max_join_rows_per_entity)
        for entity, count in counts.items():
            if count > row_bound:
                raise ValueError(
                    f"受保护实体 {entity} 关联了 {count} 条明细，"
                    f"超过公开上界 max_join_rows_per_entity={row_bound}")

    def to_dict(self) -> dict:
        """转换为字典（便于写入实验元数据）。"""
        return {
            'max_psi': self.max_psi,
            'max_join_rows_per_entity': self.max_join_rows_per_entity,
            'global_sensitivity': self.global_sensitivity,
        }

    def __str__(self) -> str:
        return (f"PublicContributionBounds(max_psi={self.max_psi}, "
                f"max_join_rows_per_entity={self.max_join_rows_per_entity}, "
                f"GS={self.global_sensitivity})")


class PrivacyAnalyzer:
    """隐私分析工具"""

    @staticmethod
    def estimate_error_bound(ds: float, gs: float, epsilon: float,
                            max_i: int = None) -> float:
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
            max_i: 保留的兼容参数；**不使用**（候选数由 GS 决定）

        Returns:
            误差上界的估计值

        Raises:
            ValueError: gs / beta 非法，或 epsilon 非正。
        """
        import math

        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError(f"epsilon 必须是正的有限数，得到 {epsilon!r}")

        beta = PAPER_BETA
        constant = theorem51_constant(gs=gs, beta=beta)

        return constant * float(ds) / float(epsilon)

    @staticmethod
    def recommend_privacy_level(data_size: int,
                                sensitivity: float,
                                max_error_tolerance: float) -> PrivacyLevel:
        """
        根据数据特性推荐隐私级别

        Args:
            data_size: 数据规模
            sensitivity: 向下敏感性
            max_error_tolerance: 可接受的最大误差

        Returns:
            推荐的PrivacyLevel
        """
        import math

        # 估计所需的ε值
        log_gs = math.log2(max(data_size, 2))
        required_epsilon = log_gs * sensitivity / max_error_tolerance

        # 根据所需ε推荐隐私级别
        if required_epsilon >= 2.0:
            return PrivacyLevel.LOW
        elif required_epsilon >= 0.8:
            return PrivacyLevel.MEDIUM
        else:
            return PrivacyLevel.HIGH


# 预设配置
PRIVACY_PRESETS = {
    'high_privacy': PrivacyConfig(epsilon=0.1, beta=0.05),
    'balanced': PrivacyConfig(epsilon=0.8, beta=0.1),
    'fast_query': PrivacyConfig(epsilon=2.0, beta=0.1),
}


if __name__ == "__main__":
    # 测试
    print("=== 隐私配置测试 ===")

    # 从级别创建
    cfg_high = PrivacyConfig.from_level(PrivacyLevel.HIGH)
    print(f"High privacy: {cfg_high}")

    cfg_med = PrivacyConfig.from_level(PrivacyLevel.MEDIUM)
    print(f"Medium privacy: {cfg_med}")

    # 误差界估计
    analyzer = PrivacyAnalyzer()
    error = analyzer.estimate_error_bound(
        ds=200, gs=400, epsilon=0.8, max_i=9
    )
    print(f"\nEstimated error bound: {error:.1f}")

    # 推荐隐私级别
    level = analyzer.recommend_privacy_level(
        data_size=1000, sensitivity=100, max_error_tolerance=50
    )
    print(f"Recommended privacy level: {level}")
