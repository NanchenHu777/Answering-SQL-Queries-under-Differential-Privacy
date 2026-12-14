"""
R2T (Race-to-the-Top) 差分隐私库

核心组件：
- lp_builder: 截断 LP 构造（论文 Section 6）
- race_to_top: 竞速机制（论文 Section 5，式 (7)(8)）
- r2t_engine: 端到端编排
- early_stop: 求解前上界剪枝与分批并行（参考论文 Section 9）
- tpch_extractor: TPC-H 查询的 R2T 输入抽取
- aggregation / privacy: 聚合函数与隐私预算配置

使用 `R2TEngine` 作为完整算法入口。
"""

from .aggregation import AggregationType, AggregationHandler
from .paper_settings import DEFAULT_GS, PAPER_GS
from .privacy import PrivacyConfig, PublicContributionBounds
from .query_domain import (
    QueryDomain,
    QueryDomainViolation,
    derive_query_domain,
    validate_query_domain,
)
from .lp_builder import LPBuilder, LPProblem
from .cplex_solver import LPSolver, CPLEXSolver, LPSolutionResult
from .race_to_top import RaceToTop, RaceResult
from .r2t_engine import R2TEngine, R2TEngineResult, BoundedTargetResult
from .early_stop import EarlyStopRacer
from .tpch_extractor import TPCHJoinExtractor

__all__ = [
    'AggregationType',
    'AggregationHandler',
    'DEFAULT_GS',
    'PAPER_GS',
    'PrivacyConfig',
    'PublicContributionBounds',
    'QueryDomain',
    'QueryDomainViolation',
    'derive_query_domain',
    'validate_query_domain',
    'LPBuilder',
    'LPProblem',
    'LPSolver',
    'CPLEXSolver',
    'LPSolutionResult',
    'RaceToTop',
    'RaceResult',
    'R2TEngine',
    'R2TEngineResult',
    'BoundedTargetResult',
    'EarlyStopRacer',
    'TPCHJoinExtractor',
]

__version__ = '2.0.0'
