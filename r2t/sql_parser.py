"""
SQL解析与JOIN提取模块

功能：
1. 解析SQL查询语句
2. 从JOIN结果中提取entity连接关系 (connections)
3. 提取聚合值 (aggregation_values)
4. 转换为R2T算法的标准输入格式
"""

import re
import sqlparse
from sqlparse import tokens as T
from sqlparse.sql import Token, IdentifierList, Identifier, Where, Parenthesis
from typing import List, Tuple, Dict, Optional, Any, Union
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class JoinExtractionResult:
    """
    JOIN提取结果

    connections / aggregation_values 是 R2T 的直接输入；
    true_result 是真实查询答案（Σ aggregation_values）；
    entities_count 是参与连接的 entity 数量。

    为了兼容旧的三元组返回值，本对象可以被解包为
    (connections, aggregation_values, metadata)。
    """
    connections: List[List[Any]]
    aggregation_values: List[float]
    true_result: float
    entities_count: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __iter__(self):
        """兼容旧接口：connections, aggregation_values, metadata = result"""
        yield self.connections
        yield self.aggregation_values
        yield self.metadata


class SQLParser:
    """
    轻量级 SQL 结构解析器

    把一条 SELECT 语句拆成 select / table / join / where 四部分，
    并能提取表别名和 JOIN 等值条件。
    """

    def __init__(self, db_connector=None):
        self.db_connector = db_connector

    def parse_select_clause(self, sql: str) -> Tuple[str, str, Optional[str], Optional[str]]:
        """
        拆分 SELECT 语句

        Returns:
            (select_part, table_part, join_part, where_part)
            join_part / where_part 不存在时为 None
        """
        upper = sql.upper()
        idx_from = upper.find('FROM')

        if idx_from == -1:
            select_part = sql[len('SELECT'):].strip() if upper.startswith('SELECT') else sql.strip()
            return select_part, '', None, None

        select_part = sql[len('SELECT'):idx_from].strip()
        rest = sql[idx_from + len('FROM'):]
        upper_rest = rest.upper()

        idx_join = upper_rest.find('JOIN')
        idx_where = upper_rest.find('WHERE')

        boundary = [i for i in (idx_join, idx_where) if i != -1]
        table_end = min(boundary) if boundary else len(rest)
        table_part = rest[:table_end].strip()

        join_part = None
        if idx_join != -1:
            join_end = idx_where if idx_where != -1 else len(rest)
            join_part = rest[idx_join:join_end].strip()
            if idx_where != -1:
                join_part = rest[idx_join:idx_where].strip()

        where_part = None
        if idx_where != -1:
            where_part = rest[idx_where + len('WHERE'):].strip()

        return select_part, table_part, join_part, where_part

    def extract_table_aliases(self, sql: str) -> Dict[str, str]:
        """
        提取表别名映射 {alias: table}

        支持 FROM orders o / FROM orders AS o / JOIN lineitem l
        """
        tokens = list(sqlparse.parse(sql)[0].flatten())
        aliases: Dict[str, str] = {}

        i = 0
        while i < len(tokens):
            token = tokens[i]
            if token.ttype is T.Keyword and token.value.upper() in ('FROM', 'JOIN'):
                j = i + 1
                names: List[str] = []
                while j < len(tokens):
                    nxt = tokens[j]
                    if nxt.ttype is T.Keyword and nxt.value.upper() != 'AS':
                        break
                    if nxt.ttype in T.Name:
                        names.append(nxt.value)
                    j += 1

                names = [n for n in names if n.upper() != 'AS']
                if len(names) >= 2:
                    aliases[names[1]] = names[0]
                elif names:
                    aliases[names[0]] = names[0]

                i = j
                continue
            i += 1

        return aliases

    def extract_join_condition(self, sql: str) -> List[Tuple[str, str]]:
        """
        提取 JOIN 等值条件，返回 [(left_col, right_col), ...]

        例如 o.o_orderkey = l.l_orderkey → ("o.o_orderkey", "l.l_orderkey")
        """
        pattern = r'([A-Za-z_][\w]*\.[A-Za-z_][\w]*)\s*=\s*([A-Za-z_][\w]*\.[A-Za-z_][\w]*)'
        return re.findall(pattern, sql)


class JoinExtractor:
    """从SQL提取JOIN关系并转换为R2T格式"""

    def __init__(self, db_connector=None):
        """
        初始化JOIN提取器

        Args:
            db_connector: 数据库连接对象（用于执行查询）
        """
        self.db_connector = db_connector

    def extract_join_from_sql(self,
                              sql_query: str,
                              agg_function: Optional[str] = None,
                              agg_column: Optional[str] = None) -> JoinExtractionResult:
        """
        从SQL提取JOIN关系

        Args:
            sql_query: SQL查询语句
            agg_function: 显式指定聚合函数（COUNT/SUM/...）；None 则从SQL推断
            agg_column: SUM 等聚合对应的列名（结果集中该列是聚合值，不属于entity）

        Returns:
            JoinExtractionResult:
                - connections: [[entity_ids], ...] 每个JOIN结果中的entity IDs
                - aggregation_values: [v1, v2, ...]
                - true_result: Σ aggregation_values
                - entities_count: entity 数量
                - metadata: 附加信息
        """
        if not self.db_connector:
            raise ValueError("必须提供db_connector来执行查询")

        # 1. 解析SQL语句
        parsed = sqlparse.parse(sql_query)[0]

        # 2. 识别聚合函数类型（显式指定优先）
        detected_agg = self._detect_aggregation_function(parsed)
        agg_function = (agg_function or detected_agg).upper()

        # 3. 提取表名和JOIN条件
        tables, join_conditions = self._extract_tables_and_joins(parsed)

        # 4. 执行查询获得结果集
        result_set = self._execute_sql(sql_query)

        # 5. 结果集可能是 dict 行（RealDictCursor）或 tuple 行
        if result_set and isinstance(result_set[0], dict):
            connections, agg_values = self._dict_result_to_r2t_format(
                result_set, agg_function, agg_column
            )
        else:
            connections, agg_values = self._result_to_r2t_format(
                result_set,
                max(len(tables), 1),
                agg_function
            )

        metadata = {
            'entities_count': len(tables),
            'join_results_count': len(connections),
            'agg_function': agg_function,
            'tables': tables,
            'join_type': self._detect_join_type(parsed)
        }

        entities_count = self._count_entities(connections)

        return JoinExtractionResult(
            connections=connections,
            aggregation_values=agg_values,
            true_result=sum(agg_values),
            entities_count=entities_count,
            metadata=metadata,
        )

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    def _execute_sql(self, sql: str) -> List:
        """执行 SQL，兼容 execute_query 接口和原生 cursor 接口"""
        if hasattr(self.db_connector, 'execute_query'):
            return self.db_connector.execute_query(sql)

        cursor = self.db_connector.cursor()
        try:
            cursor.execute(sql)
            return cursor.fetchall()
        finally:
            try:
                cursor.close()
            except Exception:
                pass

    def _count_entities(self, connections: List[List[Any]]) -> int:
        """统计不同 (列, 值) 组合构成的 entity 数量"""
        seen = set()
        for conn in connections:
            for col_idx, value in enumerate(conn):
                seen.add((col_idx, value))
        return len(seen)

    def _compute_aggregation_value(self, row: Dict, agg_function: str,
                                   agg_column: Optional[str],
                                   alias: str = "") -> float:
        """
        从一行结果中计算聚合值

        COUNT → 1.0；SUM/AVG 等 → 取 agg_column 列的值；缺列时返回 0.0
        """
        agg = (agg_function or 'COUNT').upper()

        if agg == 'COUNT':
            return 1.0

        column = agg_column or alias
        if column and column in row:
            try:
                return float(row[column])
            except (TypeError, ValueError):
                return 0.0

        return 0.0

    def _compute_true_result(self, agg_values: List[float],
                             agg_function: str) -> float:
        """真实结果 = Σ aggregation_values（COUNT/SUM 都是求和）"""
        return float(sum(agg_values))

    def _dict_result_to_r2t_format(self, result_set: List[Dict],
                                   agg_function: str,
                                   agg_column: Optional[str]):
        """dict 结果集 → (connections, aggregation_values)"""
        connections: List[List[Any]] = []
        aggregation_values: List[float] = []

        for row in result_set:
            entity_ids = [v for k, v in row.items() if k != agg_column]
            agg_value = self._compute_aggregation_value(
                row, agg_function, agg_column
            )
            connections.append(entity_ids)
            aggregation_values.append(agg_value)

        return connections, aggregation_values

    def _detect_aggregation_function(self, parsed) -> str:
        """识别SQL中的聚合函数"""
        sql_upper = str(parsed).upper()

        if 'SUM(' in sql_upper:
            return 'SUM'
        elif 'COUNT(' in sql_upper:
            return 'COUNT'
        elif 'MAX(' in sql_upper:
            return 'MAX'
        elif 'AVG(' in sql_upper or 'MEAN(' in sql_upper:
            return 'AVG'
        elif 'MIN(' in sql_upper:
            return 'MIN'
        else:
            # 默认为COUNT
            return 'COUNT'

    def _extract_tables_and_joins(self, parsed) -> Tuple[List[str], List[Dict]]:
        """从SQL中提取表名和JOIN条件"""
        tables = []
        join_conditions = []

        tokens = list(parsed.flatten())
        i = 0

        while i < len(tokens):
            token = tokens[i]

            # FROM / JOIN 关键字在 sqlparse 中的 ttype 是 Token.Keyword
            if token.ttype is T.Keyword and token.value.upper() in ('FROM', 'JOIN'):
                # 跳过空白，下一个 Name token 即表名（忽略别名）
                j = i + 1
                while j < len(tokens) and tokens[j].is_whitespace:
                    j += 1

                if j < len(tokens):
                    table_name = tokens[j].value.strip()
                    if table_name and table_name.upper() not in (
                        'ON', 'WHERE', 'GROUP', 'ORDER', 'LIMIT', 'JOIN', 'AS'
                    ):
                        tables.append(table_name)

            i += 1

        return tables, join_conditions

    def _detect_join_type(self, parsed) -> str:
        """识别JOIN类型"""
        sql_upper = str(parsed).upper()

        if 'FULL' in sql_upper and 'JOIN' in sql_upper:
            return 'FULL'
        elif 'LEFT' in sql_upper and 'JOIN' in sql_upper:
            return 'LEFT'
        elif 'RIGHT' in sql_upper and 'JOIN' in sql_upper:
            return 'RIGHT'
        elif 'INNER' in sql_upper and 'JOIN' in sql_upper:
            return 'INNER'
        else:
            return 'INNER'  # 默认INNER JOIN

    def _result_to_r2t_format(self, result_set, num_tables: int, agg_function: str) -> Tuple[List[List[int]], List[float]]:
        """
        将查询结果集（tuple 行）转换为R2T格式

        Args:
            result_set: 数据库查询结果 (list of tuples)
            num_tables: JOIN中的表数量
            agg_function: 聚合函数类型

        Returns:
            connections: 每个JOIN结果中的entity IDs
            aggregation_values: 对应的聚合值
        """
        connections = []
        aggregation_values = []

        if not result_set:
            return connections, aggregation_values

        # 根据结果的列数推断结构
        # 假设结构：[entity_id_1, entity_id_2, ..., entity_id_n, aggregation_value]

        for row in result_set:
            if len(row) == 0:
                continue

            # 提取entity IDs（前num_tables列）
            entity_ids = list(row[:num_tables])

            # 提取聚合值（最后一列）
            agg_value = float(row[-1]) if len(row) > num_tables else 1.0

            connections.append(entity_ids)
            aggregation_values.append(agg_value)

        return connections, aggregation_values

    def parse_simple_join(self, sql: str, result_set: List[Tuple]) -> Tuple[List[List[int]], List[float]]:
        """
        针对简单JOIN情况的快速解析

        预期SQL格式：
        SELECT * FROM table_a JOIN table_b ON table_a.id = table_b.id

        预期结果集格式：
        [(a_id_1, b_id_1, agg_1), (a_id_2, b_id_2, agg_2), ...]
        """
        parsed = sqlparse.parse(sql)[0]
        num_tables = self._count_join_tables(parsed)

        connections = []
        aggregation_values = []

        for row in result_set:
            # 前num_tables列是entity IDs
            entity_ids = list(row[:num_tables])
            # 如果有更多列，最后一列是聚合值；否则默认为1.0
            agg_value = float(row[-1]) if len(row) > num_tables else 1.0

            connections.append(entity_ids)
            aggregation_values.append(agg_value)

        return connections, aggregation_values

    def _count_join_tables(self, parsed) -> int:
        """统计JOIN表数量"""
        sql_upper = str(parsed).upper()

        # 计算FROM + JOIN出现次数
        from_count = sql_upper.count('FROM')
        join_count = sql_upper.count('JOIN')

        return from_count + join_count


class ConnectionExtractor:
    """旧接口兼容性 - 直接从结果集提取connections"""

    @staticmethod
    def extract_connections_from_result(result_set: List[Tuple], num_entities: int) -> List[List[int]]:
        """
        从数据库结果集提取connections

        Args:
            result_set: 查询结果 [(e1_id, e2_id, ..., agg_val), ...]
            num_entities: entity数量

        Returns:
            connections: [[e1_id, e2_id, ...], ...]
        """
        connections = []
        for row in result_set:
            entity_ids = list(row[:num_entities])
            connections.append(entity_ids)

        return connections

    @staticmethod
    def extract_aggregation_values(result_set: List[Tuple], num_entities: int) -> List[float]:
        """
        从数据库结果集提取聚合值

        Args:
            result_set: 查询结果
            num_entities: entity数量

        Returns:
            aggregation_values: [agg_1, agg_2, ...]
        """
        aggregation_values = []
        for row in result_set:
            # 最后一列是聚合值
            if len(row) > num_entities:
                agg_value = float(row[-1])
            else:
                agg_value = 1.0

            aggregation_values.append(agg_value)

        return aggregation_values
