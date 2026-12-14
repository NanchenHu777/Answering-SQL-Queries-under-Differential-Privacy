"""
TPC-H 查询的 R2T 输入抽取

职责
----
把一条 TPC-H 查询（去 GROUP BY / ORDER BY 的改写版）在数据库上执行，
得到「连接结果 + 聚合值」，并转换为 R2T 的标准输入：
- `connections`   每个 join 结果引用到的 entity id 列表
- `aggregation_values` 每个 join 结果的 ψ(q_k)

关于「哪个列是主隐私表」
----------------------
论文的截断约束只加在 **主隐私表 R_P** 的元组上（式 (11) 的 C_j(I)）。
本模块要求调用方显式给出主表在结果集中的列下标 `primary_column`，
不做隐式猜测——猜错会直接破坏 DP 保证。

entity id 的语义
----------------
不同表的主键数值可能重复。默认按列区分；通过 entity_relations 显式指定
物理表后，按 (物理表, 主键) 统一身份，让自连接别名共享同一元组 ID。
primary_columns 返回所有主隐私列下标；primary_column 保留首列供旧调用兼容。
"""

import logging
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


class TPCHJoinExtractor:
    """
    把 TPC-H 查询结果转成 R2T 输入。

    与旧的 `sql_parser.JoinExtractor` 的区别：
    - 显式区分「entity 列」与「聚合列」，不靠「最后一列是聚合值」猜；
    - 保留每列的原始值类型（复合主键可以多列合成一个 entity）；
    - 输出 `primary_column`，供 LPBuilder 建立截断约束。
    """

    def __init__(self, db_connector):
        """
        Args:
            db_connector: 需要提供 `execute_query(sql)` 的连接器
        """
        self.db_connector = db_connector

    def extract(self,
                sql: str,
                entity_columns: Sequence[str],
                agg_column: str,
                primary_columns: Optional[Sequence[str]] = None,
                aggregation: str = "SUM",
                entity_relations: Optional[Dict[str, str]] = None) -> Dict:
        """
        执行查询并抽取 R2T 输入。

        Args:
            sql: 查询 SQL（结果集列名需与 entity_columns / agg_column 对应）
            entity_columns: 结果集中构成 entity 的列，按顺序
            agg_column: 承载聚合值的列名
            primary_columns: 各主隐私元组的 ID 列（每列代表一个元组），
                默认为 entity_columns[0]。复合主键应先在 SQL 中组合为一个 ID。
            entity_relations: entity 列名到物理表名的映射。多主隐私列时必填；
                同表的不同别名填相同表名，不同表填不同表名。
            aggregation: 'SUM' 或 'COUNT'

        Returns:
            dict:
                connections          [[entity_id, ...], ...]
                aggregation_values   [psi(q_k), ...]
                true_result          SUM aggregation_values
                primary_column       主表在 connections 中的列下标
                num_primary_entities 主表中不同元组的数量
                num_rows             join 结果行数
        """
        if not self.db_connector:
            raise ValueError("必须提供db_connector来执行查询")

        primary_columns = list(
            [entity_columns[0]] if primary_columns is None else primary_columns)
        if not primary_columns or any(c not in entity_columns for c in primary_columns):
            raise ValueError("primary_columns 必须指定有效的 entity 列")
        primary_indices = [entity_columns.index(c) for c in primary_columns]
        # 多列可能代表别名，也可能代表不同主隐私表，必须显式声明物理关系。
        if len(primary_columns) > 1 and (
                entity_relations is None or
                any(c not in entity_relations for c in primary_columns)):
            raise ValueError("多个主隐私列必须通过 entity_relations 声明所属物理表")
        entity_relations = entity_relations or {}

        rows = self._execute(sql)
        if not rows:
            return {
                'connections': [],
                'aggregation_values': [],
                'true_result': 0.0,
                'primary_column': primary_indices[0],
                'primary_columns': primary_indices,
                'num_primary_entities': 0,
                'num_rows': 0,
                'columns': [],
            }

        columns = self._columns(sql, rows)
        index = {name: i for i, name in enumerate(columns)}

        missing = [c for c in list(entity_columns) + [agg_column] if c not in index]
        if missing:
            raise ValueError(
                f"查询结果缺少列 {missing}；实际列为 {columns}。"
                f"请检查查询的 SELECT 列表。"
            )

        # entity id 映射：(列下标, 原始值) -> 全局稠密 id
        mapping: Dict[Tuple[object, object], int] = {}
        connections: List[List[int]] = []
        agg_values: List[float] = []

        for row in rows:
            conn: List[int] = []
            for col in entity_columns:
                scope = ("relation", entity_relations[col]) if col in entity_relations \
                    else ("column", index[col])
                key = (scope, row[index[col]])
                if key not in mapping:
                    mapping[key] = len(mapping)
                conn.append(mapping[key])
            connections.append(conn)

            agg_values.append(
                self._agg_value(row, row[index[agg_column]], aggregation))

        # 主表列在 connections 中的位置
        primary_column = primary_indices[0]

        # 所有别名引用到的物理元组的并集。
        primary_entities = {conn[col] for conn in connections
                            for col in primary_indices}

        return {
            'connections': connections,
            'aggregation_values': agg_values,
            'true_result': float(sum(agg_values)),
            'primary_column': primary_column,
            'primary_columns': primary_indices,
            'num_primary_entities': len(primary_entities),
            'num_rows': len(rows),
            'columns': columns,
        }

    # ------------------------------------------------------------------
    def _execute(self, sql: str) -> List:
        """执行查询，返回 tuple 行"""
        if hasattr(self.db_connector, 'execute_query'):
            return self.db_connector.execute_query(sql, as_tuples=True) \
                if _accepts_as_tuples(self.db_connector) \
                else self.db_connector.execute_query(sql)

        cursor = self.db_connector.cursor()
        try:
            cursor.execute(sql)
            return cursor.fetchall()
        finally:
            try:
                cursor.close()
            except Exception:
                pass

    def _columns(self, sql: str, rows: List) -> List[str]:
        """取结果集的列名"""
        if hasattr(self.db_connector, 'execute_query'):
            try:
                out = self.db_connector.execute_query(sql, as_tuples=False)
                if out and isinstance(out[0], dict):
                    return list(out[0].keys())
            except TypeError:
                pass
            except Exception:
                pass

        # 退化路径：用 DuckDB 的 description
        conn = getattr(self.db_connector, 'conn', None)
        if conn is not None:
            cur = conn.cursor()
            try:
                cur.execute(sql)
                desc = cur.description
                return [d[0] for d in desc] if desc else []
            except Exception:
                pass
            finally:
                try:
                    cur.close()
                except Exception:
                    pass

        # 最后兜底：按位置命名
        return [f"c{i}" for i in range(len(rows[0]))]

    @staticmethod
    def _agg_value(row, value, aggregation: str) -> float:
        """取出聚合值"""
        agg = (aggregation or 'SUM').upper()

        if agg == 'COUNT':
            return 1.0

        if value is None:
            return 0.0
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0


def _accepts_as_tuples(connector) -> bool:
    """检查 execute_query 是否支持 as_tuples 参数"""
    import inspect
    try:
        sig = inspect.signature(connector.execute_query)
        return 'as_tuples' in sig.parameters
    except (TypeError, ValueError):
        return False
