"""
聚合函数实现模块

支持：
- COUNT: 计数
- SUM: 求和
"""

from enum import Enum
from typing import List, Optional, Callable


class AggregationType(Enum):
    """支持的聚合函数类型"""
    COUNT = "COUNT"
    SUM = "SUM"
    # 第二篇论文扩展
    # MAX = "MAX"
    # MEAN = "MEAN"
    # MEDIAN = "MEDIAN"


class AggregationHandler:
    """
    聚合函数处理器

    负责：
    1. 验证聚合类型
    2. 计算聚合值
    3. 处理GROUP BY (如需要)
    """

    def __init__(self, agg_type: AggregationType):
        """
        Args:
            agg_type: 聚合函数类型
        """
        if not isinstance(agg_type, AggregationType):
            raise ValueError(f"Unknown aggregation type: {agg_type}")

        self.agg_type = agg_type
        self.handler = self._get_handler()

    def _get_handler(self) -> Callable:
        """获取对应聚合函数的处理函数"""
        handlers = {
            AggregationType.COUNT: self._handle_count,
            AggregationType.SUM: self._handle_sum,
        }
        return handlers[self.agg_type]

    def _handle_count(self, data: List[dict], column: Optional[str] = None) -> List[float]:
        """
        处理COUNT聚合

        Args:
            data: JOIN结果集 [{'col1': val1, ...}, ...]
            column: 不使用（COUNT(*)）

        Returns:
            聚合值列表，每条记录对应1.0
        """
        return [1.0] * len(data)

    def _handle_sum(self, data: List[dict], column: str) -> List[float]:
        """
        处理SUM聚合

        Args:
            data: JOIN结果集
            column: 被求和的列名

        Returns:
            聚合值列表 [data[0][column], data[1][column], ...]
        """
        if column is None:
            raise ValueError("SUM aggregation requires column name")

        aggregation_values = []
        for row in data:
            if column not in row:
                raise ValueError(f"Column '{column}' not found in data")
            aggregation_values.append(float(row[column]))

        return aggregation_values

    def get_aggregation_values(self, data: List[dict], column: Optional[str] = None) -> List[float]:
        """
        获取聚合值

        Args:
            data: JOIN结果集
            column: 聚合列（SUM需要）

        Returns:
            聚合值列表
        """
        return self.handler(data, column)

    @staticmethod
    def compute_true_result(aggregation_values: List[float], agg_type: AggregationType) -> float:
        """
        计算真实聚合结果

        Args:
            aggregation_values: 每条JOIN记录的聚合值
            agg_type: 聚合类型

        Returns:
            真实结果
        """
        if agg_type == AggregationType.COUNT:
            return float(len(aggregation_values))
        elif agg_type == AggregationType.SUM:
            return float(sum(aggregation_values))
        else:
            raise ValueError(f"Unknown aggregation type: {agg_type}")


def create_aggregation_handler(agg_type: str) -> AggregationHandler:
    """
    工厂函数：创建聚合处理器

    Args:
        agg_type: 聚合函数类型字符串 ('COUNT', 'SUM', ...)

    Returns:
        AggregationHandler对象
    """
    agg_enum = AggregationType[agg_type.upper()]
    return AggregationHandler(agg_enum)


if __name__ == "__main__":
    # 测试
    handler = AggregationHandler(AggregationType.COUNT)
    data = [{'id': 1}, {'id': 2}, {'id': 3}]
    agg_vals = handler.get_aggregation_values(data)
    print(f"COUNT result: {agg_vals}")

    handler = AggregationHandler(AggregationType.SUM)
    data = [{'salary': 1000}, {'salary': 2000}, {'salary': 3000}]
    agg_vals = handler.get_aggregation_values(data, 'salary')
    print(f"SUM result: {agg_vals}")
    print(f"True sum: {sum(agg_vals)}")
