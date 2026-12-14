"""
SQL 解析与 JOIN 关系提取的单元测试。

覆盖：
1. `SQLParser`          —— SELECT / JOIN / WHERE / 别名的结构化解析
2. `JoinExtractor`      —— 从 SQL + 结果集提取 connections 与聚合值
3. `ConnectionExtractor`—— 旧接口：直接从结果集按列位置提取
4. 聚合值计算           —— COUNT / SUM 及异常降级
5. 单条 SQL 的端到端提取

跨模块的完整链路见 `test_end_to_end_r2t.py`。
"""

import pytest

from r2t.sql_parser import (
    JoinExtractor,
    ConnectionExtractor,
    SQLParser,
    JoinExtractionResult,
)


class MockDatabaseConnection:
    """模拟数据库连接用于测试"""

    def __init__(self):
        self.query_results = {}

    def cursor(self, *args, **kwargs):
        return MockCursor(self.query_results)

    def set_result(self, sql: str, result: list):
        """设置特定SQL的模拟结果"""
        self.query_results[sql.strip().upper()] = result


class MockCursor:
    """模拟数据库游标"""

    def __init__(self, results_map: dict):
        self.results_map = results_map
        self.current_result = None
        self.description = None

    def execute(self, sql: str):
        key = sql.strip().upper()
        if key in self.results_map:
            self.current_result = self.results_map[key]
            # 模拟description
            if self.current_result:
                cols = list(self.current_result[0].keys()) if isinstance(self.current_result[0], dict) else []
                self.description = [(col,) for col in cols]
        else:
            self.current_result = []
            self.description = []

    def fetchall(self):
        return self.current_result or []

    def fetchone(self):
        return self.current_result[0] if self.current_result else None

    def close(self):
        pass


class TestSQLParser:
    """SQL解析器测试"""

    @pytest.fixture
    def mock_conn(self):
        return MockDatabaseConnection()

    @pytest.fixture
    def parser(self, mock_conn):
        return SQLParser(mock_conn)

    def test_parse_select_clause_simple(self, parser):
        """测试简单SELECT语句解析"""
        sql = "SELECT COUNT(*) FROM orders"
        select, table, join, where = parser.parse_select_clause(sql)

        assert "COUNT" in select
        assert "orders" in table.lower()
        assert where is None

    def test_parse_select_clause_with_join(self, parser):
        """测试带JOIN的SELECT语句解析"""
        sql = "SELECT * FROM orders o JOIN lineitem l ON o.o_orderkey = l.l_orderkey"
        select, table, join, where = parser.parse_select_clause(sql)

        assert "orders" in table.lower()
        assert "join" in join.lower()
        assert "lineitem" in join.lower()

    def test_parse_select_clause_with_where(self, parser):
        """测试带WHERE条件的SELECT语句解析"""
        sql = "SELECT * FROM orders WHERE o_status = 'O'"
        select, table, join, where = parser.parse_select_clause(sql)

        assert where is not None
        assert "o_status" in where.lower()

    def test_extract_table_aliases(self, parser):
        """测试表别名提取"""
        sql = "SELECT * FROM orders o JOIN lineitem l ON o.o_orderkey = l.l_orderkey"
        aliases = parser.extract_table_aliases(sql)

        assert "o" in aliases
        assert "l" in aliases
        assert aliases["o"] == "orders"
        assert aliases["l"] == "lineitem"

    def test_extract_table_aliases_with_as(self, parser):
        """测试带AS的表别名提取"""
        sql = "SELECT * FROM orders AS o"
        aliases = parser.extract_table_aliases(sql)

        assert "o" in aliases
        assert aliases["o"] == "orders"

    def test_extract_join_condition(self, parser):
        """测试JOIN条件提取"""
        sql = "SELECT * FROM orders o JOIN lineitem l ON o.o_orderkey = l.l_orderkey"
        conditions = parser.extract_join_condition(sql)

        assert len(conditions) > 0
        left_col, right_col = conditions[0]
        assert "o_orderkey" in left_col.lower()
        assert "l_orderkey" in right_col.lower()

    def test_extract_join_condition_multiple(self, parser):
        """测试多个JOIN条件提取"""
        sql = """
            SELECT * FROM orders o
            JOIN lineitem l ON o.o_orderkey = l.l_orderkey
            JOIN part p ON l.l_partkey = p.p_partkey
        """
        conditions = parser.extract_join_condition(sql)

        assert len(conditions) >= 2


class TestJoinExtractor:
    """JOIN提取器测试"""

    @pytest.fixture
    def mock_conn(self):
        return MockDatabaseConnection()

    @pytest.fixture
    def extractor(self, mock_conn):
        return JoinExtractor(mock_conn)

    def test_extract_join_simple_count(self, extractor, mock_conn):
        """测试简单COUNT查询的JOIN提取"""
        sql = "SELECT COUNT(*) FROM orders o JOIN lineitem l ON o.o_orderkey = l.l_orderkey"

        # 设置模拟结果
        mock_results = [
            {'o_orderkey': 1, 'l_orderkey': 1},
            {'o_orderkey': 1, 'l_orderkey': 1},
            {'o_orderkey': 2, 'l_orderkey': 2},
        ]
        mock_conn.set_result(sql, mock_results)

        result = extractor.extract_join_from_sql(sql, agg_function='COUNT')

        assert isinstance(result, JoinExtractionResult)
        assert len(result.connections) == 3
        assert len(result.aggregation_values) == 3
        assert all(v == 1.0 for v in result.aggregation_values)
        assert result.true_result == 3.0

    def test_extract_join_with_sum(self, extractor, mock_conn):
        """测试SUM查询的JOIN提取"""
        sql = "SELECT SUM(l_quantity) FROM orders o JOIN lineitem l ON o.o_orderkey = l.l_orderkey"

        mock_results = [
            {'o_orderkey': 1, 'l_orderkey': 1, 'l_quantity': 10.0},
            {'o_orderkey': 1, 'l_orderkey': 1, 'l_quantity': 20.0},
            {'o_orderkey': 2, 'l_orderkey': 2, 'l_quantity': 15.0},
        ]
        mock_conn.set_result(sql, mock_results)

        result = extractor.extract_join_from_sql(sql, agg_function='SUM', agg_column='l_quantity')

        assert len(result.aggregation_values) == 3
        assert result.aggregation_values[0] == 10.0
        assert result.aggregation_values[1] == 20.0
        assert result.true_result == 45.0

    def test_extract_join_empty_result(self, extractor, mock_conn):
        """测试空查询结果"""
        sql = "SELECT * FROM orders WHERE FALSE"
        mock_conn.set_result(sql, [])

        result = extractor.extract_join_from_sql(sql)

        assert result.connections == []
        assert result.aggregation_values == []
        assert result.true_result == 0.0

    def test_extract_join_single_table(self, extractor, mock_conn):
        """测试单表查询"""
        sql = "SELECT * FROM orders"

        mock_results = [
            {'o_orderkey': 1, 'o_custkey': 100},
            {'o_orderkey': 2, 'o_custkey': 200},
        ]
        mock_conn.set_result(sql, mock_results)

        result = extractor.extract_join_from_sql(sql, agg_function='COUNT')

        # 单表查询也应该能处理
        assert result.true_result >= 0

    def test_extract_join_three_way(self, extractor, mock_conn):
        """三表 JOIN：每条结果连接 3 个 entity，SUM 正确累加。"""
        sql = """
            SELECT c.c_custkey, o.o_orderkey, l.l_linenumber,
                   SUM(l.l_quantity) AS l_quantity
            FROM customer c
            JOIN orders   o ON c.c_custkey  = o.o_custkey
            JOIN lineitem l ON l.l_orderkey = o.o_orderkey
            GROUP BY c.c_custkey, o.o_orderkey, l.l_linenumber
        """
        mock_results = [
            {'c_custkey': 1, 'o_orderkey': 10, 'l_linenumber': 1, 'l_quantity': 5.0},
            {'c_custkey': 1, 'o_orderkey': 10, 'l_linenumber': 2, 'l_quantity': 3.0},
            {'c_custkey': 2, 'o_orderkey': 20, 'l_linenumber': 1, 'l_quantity': 7.0},
        ]
        mock_conn.set_result(sql, mock_results)

        result = extractor.extract_join_from_sql(
            sql, agg_function='SUM', agg_column='l_quantity')

        assert len(result.connections) == 3
        # 每行连接 3 个 entity（customer / orders / lineitem 各一个）
        assert all(len(conn) == 3 for conn in result.connections)
        assert result.aggregation_values == [5.0, 3.0, 7.0]
        assert result.true_result == pytest.approx(15.0)


class TestConnectionExtractor:
    """ConnectionExtractor：按列位置从结果集提取的旧接口。"""

    def test_extract_connections_from_result(self):
        """前 num_entities 列是 entity，最后一列是聚合值。"""
        rows = [(1, 10, 5.0), (2, 20, 7.0)]

        connections = ConnectionExtractor.extract_connections_from_result(
            rows, num_entities=2)

        assert connections == [[1, 10], [2, 20]]

    def test_extract_aggregation_values(self):
        """取每行最后一列作为聚合值。"""
        rows = [(1, 10, 5.0), (2, 20, 7.0)]

        values = ConnectionExtractor.extract_aggregation_values(
            rows, num_entities=2)

        assert values == [5.0, 7.0]

    def test_extract_aggregation_default_to_one(self):
        """没有聚合值列时默认为 1.0，等价于 COUNT。"""
        rows = [(1, 10), (2, 20)]

        values = ConnectionExtractor.extract_aggregation_values(
            rows, num_entities=2)

        assert values == [1.0, 1.0]


class TestAggregationValues:
    """聚合值计算测试"""

    @pytest.fixture
    def extractor(self):
        return JoinExtractor(MockDatabaseConnection())

    def test_compute_aggregation_count(self, extractor):
        """测试COUNT聚合值计算"""
        row = {'o_orderkey': 1, 'l_orderkey': 1}
        value = extractor._compute_aggregation_value(row, 'COUNT', None, "")

        assert value == 1.0

    def test_compute_aggregation_sum(self, extractor):
        """测试SUM聚合值计算"""
        row = {'l_quantity': 15.5}
        value = extractor._compute_aggregation_value(row, 'SUM', 'l_quantity', "")

        assert value == 15.5

    def test_compute_aggregation_sum_invalid_column(self, extractor):
        """测试SUM时缺少列（优雅降级处理）"""
        row = {'l_quantity': 15.5}

        # 当列不存在时，返回0.0而不是异常
        value = extractor._compute_aggregation_value(row, 'SUM', 'invalid_col', "")
        assert value == 0.0

    def test_compute_true_result_count(self, extractor):
        """测试COUNT真实结果计算"""
        agg_values = [1.0, 1.0, 1.0, 1.0]
        result = extractor._compute_true_result(agg_values, 'COUNT')

        assert result == 4.0

    def test_compute_true_result_sum(self, extractor):
        """测试SUM真实结果计算"""
        agg_values = [10.0, 20.0, 30.0]
        result = extractor._compute_true_result(agg_values, 'SUM')

        assert result == 60.0


# 集成测试
class TestIntegration:
    """集成测试"""

    def test_end_to_end_count_query(self):
        """端到端COUNT查询测试"""
        mock_conn = MockDatabaseConnection()

        sql = "SELECT * FROM orders JOIN lineitem ON orders.id = lineitem.order_id"
        results = [
            {'id': 1, 'order_id': 1},
            {'id': 1, 'order_id': 1},
            {'id': 2, 'order_id': 2},
        ]
        mock_conn.set_result(sql, results)

        extractor = JoinExtractor(mock_conn)
        result = extractor.extract_join_from_sql(sql, agg_function='COUNT')

        assert result.true_result == 3.0
        assert len(result.connections) == 3
        assert result.entities_count > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
