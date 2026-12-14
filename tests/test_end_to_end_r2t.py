"""端到端集成测试：从 SQL 查询到差分隐私答案。

这一层只保留「跨模块」的验证，单元级用例见：

- `test_sql_parser.py`  —— SQL 解析 / JOIN 提取
- `test_r2t_core.py`    —— LP / 求解 / 竞速 / 引擎
- `test_support_modules.py` —— 隐私配置 / 聚合 / 评估

数据流：
    SQL → TPCHJoinExtractor（connections + 聚合值 + 主表列）
        → R2TEngine（GS → τ 网格 → LP → 竞速）→ DP 答案
"""

import random

import pytest

from r2t.r2t_engine import R2TEngine
from r2t.tpch_extractor import TPCHJoinExtractor
from r2t.sql_parser import ConnectionExtractor


class MockQueryConnector:
    """返回预置 tuple 行的连接器（与 DuckDB 的 execute_query 一致）。"""

    def __init__(self, rows, columns=None):
        self.rows = rows
        self.columns = columns

    def execute_query(self, sql: str, as_tuples: bool = True):
        if as_tuples:
            return self.rows
        return [dict(zip(self.columns, r)) for r in self.rows]


class TestPipeline:
    """SQL → R2T 的完整链路。"""

    def test_tpch_style_data_flow(self):
        """TPC-H 风格结果集（order_id, SUM(quantity)）能被 R2T 正确处理。"""
        tpch_results = [(1, 100.0), (2, 250.0), (3, 175.5), (5, 300.0)]

        connections = ConnectionExtractor.extract_connections_from_result(
            tpch_results, num_entities=1)
        agg_values = ConnectionExtractor.extract_aggregation_values(
            tpch_results, num_entities=1)

        assert sum(agg_values) == pytest.approx(825.5)

        result = R2TEngine(connections, agg_values, epsilon=1.0, beta=0.1,
                           global_sensitivity=2048.0).run(verbose=False)

        assert result.true_result == pytest.approx(825.5)
        assert result.num_lp_solved > 0
        assert result.dp_result >= 0

    def test_sql_query_to_dp_answer(self):
        """三表 JOIN + SUM 的真实 SQL 能走完整条流水线。"""
        sql = """
            SELECT c.c_custkey, o.o_orderkey, l.l_linenumber,
                   SUM(l.l_quantity) AS agg_value
            FROM customer c
            JOIN orders   o ON c.c_custkey  = o.o_custkey
            JOIN lineitem l ON l.l_orderkey = o.o_orderkey
            GROUP BY c.c_custkey, o.o_orderkey, l.l_linenumber
        """
        rows = [
            (1, 10, 1, 5.0),
            (1, 10, 2, 3.0),
            (2, 20, 1, 7.0),
            (2, 21, 1, 2.0),
        ]
        db = MockQueryConnector(rows, columns=["c_custkey", "o_orderkey",
                                               "l_linenumber", "agg_value"])

        data = TPCHJoinExtractor(db).extract(
            sql=sql,
            entity_columns=["c_custkey", "o_orderkey", "l_linenumber"],
            agg_column="agg_value",
            primary_columns=["c_custkey"],
            aggregation="SUM",
        )

        assert data['true_result'] == pytest.approx(17.0)
        assert len(data['connections']) == len(rows)
        assert data['primary_column'] == 0
        assert data['num_primary_entities'] == 2  # 两个 customer

        result = R2TEngine(data['connections'], data['aggregation_values'],
                           epsilon=0.8, beta=0.1, global_sensitivity=64.0,
                           primary_column=data['primary_column']).run(verbose=False)

        assert result.true_result == pytest.approx(17.0)
        # DS = 主表(customer)单个元组参与的所有记录权重之和的最大值
        #      customer 1 -> 5+3=8, customer 2 -> 7+2=9
        assert result.downward_sensitivity == pytest.approx(9.0)
        assert result.num_lp_solved > 0
        assert result.solver in ("cplex", "highs")

    def test_entity_ids_are_column_scoped(self):
        """不同表的主键数值相同也必须是不同 entity。

        customer.c_custkey=1 与 orders.o_orderkey=1 是两个不同的 entity，
        否则主表的敏感度会被高估。
        """
        rows = [(1, 1, 5.0), (1, 2, 3.0)]
        db = MockQueryConnector(rows, columns=["c_custkey", "o_orderkey", "v"])

        data = TPCHJoinExtractor(db).extract(
            sql="SELECT c_custkey, o_orderkey, v FROM t",
            entity_columns=["c_custkey", "o_orderkey"],
            agg_column="v",
            primary_columns=["c_custkey"],
        )

        # entity: (c_custkey=1), (o_orderkey=1), (o_orderkey=2) -> 3 个
        # 若按值去重（不区分列），c_custkey=1 与 o_orderkey=1 会被合并成 2 个
        assert len({e for conn in data['connections'] for e in conn}) == 3
        # 主表只有 1 个 customer
        assert data['num_primary_entities'] == 1

    def test_self_join_aliases_share_physical_identity(self):
        columns = ["src", "dst", "weight"]
        rows = [(0, 1, 1.0), (0, 2, 1.0), (0, 3, 1.0),
                (1, 2, 1.0), (1, 3, 1.0), (2, 3, 1.0)]
        data = TPCHJoinExtractor(MockQueryConnector(rows, columns)).extract(
            "SELECT src, dst, weight FROM edges", ["src", "dst"], "weight",
            primary_columns=["src", "dst"],
            entity_relations={"src": "node", "dst": "node"})
        assert data['num_primary_entities'] == 4
        assert data['connections'][0][1] == data['connections'][3][0]
        engine = R2TEngine(data['connections'], data['aggregation_values'],
                           global_sensitivity=256,
                           primary_columns=data['primary_columns'])
        result = engine.run()
        assert result.downward_sensitivity == 3
        assert result.all_lp_results[2] == pytest.approx(4)

    def test_multiple_primary_tables_keep_equal_keys_separate(self):
        data = TPCHJoinExtractor(MockQueryConnector(
            [(1, 1, 2.0)], ["customer", "supplier", "weight"])).extract(
                "SELECT customer, supplier, weight FROM t",
                ["customer", "supplier"], "weight",
                primary_columns=["customer", "supplier"],
                entity_relations={"customer": "customer", "supplier": "supplier"})
        assert data['num_primary_entities'] == 2
        assert data['connections'][0][0] != data['connections'][0][1]

    def test_multiple_primary_columns_require_relation_identity(self):
        with pytest.raises(ValueError, match="entity_relations"):
            TPCHJoinExtractor(MockQueryConnector([], [])).extract(
                "SELECT src, dst, weight FROM t", ["src", "dst"], "weight",
                primary_columns=["src", "dst"])

    def test_same_seed_gives_same_answer(self):
        """固定随机种子时 R2T 输出可复现（报告中数值可核对的前提）。"""
        connections = [[0, 1], [0, 2], [1, 2]]
        agg_values = [100.0, 150.0, 200.0]

        random.seed(42)
        first = R2TEngine(connections, agg_values, epsilon=0.8, beta=0.1,
                          global_sensitivity=256.0).run(verbose=False)

        random.seed(42)
        second = R2TEngine(connections, agg_values, epsilon=0.8, beta=0.1,
                           global_sensitivity=256.0).run(verbose=False)

        assert first.dp_result == pytest.approx(second.dp_result)
        assert first.selected_tau == second.selected_tau
