"""当前支持的官方 TPC-H Q3/Q5/Q10/Q12 单汇总改写。

保留连接、筛选与所选聚合表达式，去掉分组排序，将 SUM 展开为逐行 ψ。
官方 SQL 来自 TPC-H V3.0.1（仓库内随附于 `vendor/tpch-dbgen/queries/`）；
固定参数在下方。

⚠️ 官方 SQL 主体直接内嵌在 `_OFFICIAL_BODIES` 中，因此**运行已生成的
数据库时无需读取外部 SQL 文件**；`vendor/tpch-dbgen/queries/` 仅用于
人工核对与来源校验（见 `tests/test_tpch_queries.py`）。
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

#: 邻接模型：删除实体级联（删除受保护实体时级联删除其 orders / lineitem）。
#: 域的语义是「关联行数 ≤ 公开上界」，不要求行数精确等于某个值。
DEFAULT_NEIGHBOR_MODEL = 'delete_entity_cascade'


@dataclass(frozen=True)
class TPCHQuery:
    qid: int
    name: str
    official_sql: str
    rewritten_sql: str
    primary_relation: str
    entity_columns: List[str]
    agg_column: str
    aggregation: str
    params: Dict[str, str] = field(default_factory=dict)
    notes: str = ''
    primary_columns: Tuple[str, ...] = ()
    entity_relations: Dict[str, str] = field(default_factory=dict)
    #: 邻接模型标识。默认「删除实体级联」；只是**声明**，
    #: 不影响现有 API 与现有查询的行为。
    neighbor_model: str = DEFAULT_NEIGHBOR_MODEL

    @property
    def primary_relations(self) -> Tuple[str, ...]:
        return tuple(dict.fromkeys(self.entity_relations[c] for c in self.primary_columns))

    @property
    def join_sql(self) -> str:
        return self.rewritten_sql


DEFAULT_QIDS = [3, 5, 10, 12]
RECOMMENDED_QIDS = list(DEFAULT_QIDS)
PARAMETERS = {
    3: {'1': 'BUILDING', '2': '1995-03-15'},
    5: {'1': 'ASIA', '2': '1994-01-01'},
    10: {'1': '1993-10-01'},
    12: {'1': 'MAIL', '2': 'SHIP', '3': '1994-01-01'},
}


def _strip_control_directives(sql: str) -> str:
    return '\n'.join(line for line in sql.splitlines()
                     if not line.strip().startswith(('--', ':'))).strip()


def _fill_params(sql: str, params: Dict[str, str]) -> str:
    for key in sorted(params, key=lambda k: -len(k)):
        sql = sql.replace(f':{key}', params[key])
    return sql


# 官方主体保留在代码中，运行已生成数据库时无需读取外部 SQL 文件。
_OFFICIAL_BODIES = {
    3: """
select
    l_orderkey,
    sum(l_extendedprice * (1 - l_discount)) as revenue,
    o_orderdate,
    o_shippriority
from
    customer,
    orders,
    lineitem
where
    c_mktsegment = ':1'
    and c_custkey = o_custkey
    and l_orderkey = o_orderkey
    and o_orderdate < date ':2'
    and l_shipdate > date ':2'
group by
    l_orderkey,
    o_orderdate,
    o_shippriority
order by
    revenue desc,
    o_orderdate
""",
    5: """
select
    n_name,
    sum(l_extendedprice * (1 - l_discount)) as revenue
from
    customer,
    orders,
    lineitem,
    supplier,
    nation,
    region
where
    c_custkey = o_custkey
    and l_orderkey = o_orderkey
    and l_suppkey = s_suppkey
    and c_nationkey = s_nationkey
    and s_nationkey = n_nationkey
    and n_regionkey = r_regionkey
    and r_name = ':1'
    and o_orderdate >= date ':2'
    and o_orderdate < date ':2' + interval '1' year
group by
    n_name
order by
    revenue desc
""",
    10: """
select
    c_custkey,
    c_name,
    sum(l_extendedprice * (1 - l_discount)) as revenue,
    c_acctbal,
    n_name,
    c_address,
    c_phone,
    c_comment
from
    customer,
    orders,
    lineitem,
    nation
where
    c_custkey = o_custkey
    and l_orderkey = o_orderkey
    and o_orderdate >= date ':1'
    and o_orderdate < date ':1' + interval '3' month
    and l_returnflag = 'R'
    and c_nationkey = n_nationkey
group by
    c_custkey,
    c_name,
    c_acctbal,
    c_phone,
    n_name,
    c_address,
    c_comment
order by
    revenue desc
""",
    12: """
select
    l_shipmode,
    sum(case
        when o_orderpriority = '1-URGENT'
            or o_orderpriority = '2-HIGH'
        then 1
        else 0
    end) as high_line_count,
    sum(case
        when o_orderpriority <> '1-URGENT'
            and o_orderpriority <> '2-HIGH'
        then 1
        else 0
    end) as low_line_count
from
    orders,
    lineitem
where
    o_orderkey = l_orderkey
    and l_shipmode in (':1', ':2')
    and l_commitdate < l_receiptdate
    and l_shipdate < l_commitdate
    and l_receiptdate >= date ':3'
    and l_receiptdate < date ':3' + interval '1' year
group by
    l_shipmode
order by
    l_shipmode
""",
}

_REWRITTEN_BODIES = {
    3: """
select
    c_custkey, o_orderkey, l_orderkey, l_linenumber,
    l_extendedprice * (1 - l_discount) as revenue
from
    customer, orders, lineitem
where
    c_mktsegment = ':1'
    and c_custkey = o_custkey
    and l_orderkey = o_orderkey
    and o_orderdate < date ':2'
    and l_shipdate > date ':2'
""",
    5: """
select
    c_custkey, o_orderkey, l_orderkey, l_linenumber,
    s_suppkey, n_nationkey, r_regionkey,
    l_extendedprice * (1 - l_discount) as revenue
from
    customer, orders, lineitem, supplier, nation, region
where
    c_custkey = o_custkey
    and l_orderkey = o_orderkey
    and l_suppkey = s_suppkey
    and c_nationkey = s_nationkey
    and s_nationkey = n_nationkey
    and n_regionkey = r_regionkey
    and r_name = ':1'
    and o_orderdate >= date ':2'
    and o_orderdate < date ':2' + interval '1' year
""",
    10: """
select
    c_custkey, o_orderkey, l_orderkey, l_linenumber, n_nationkey,
    l_extendedprice * (1 - l_discount) as revenue
from
    customer, orders, lineitem, nation
where
    c_custkey = o_custkey
    and l_orderkey = o_orderkey
    and o_orderdate >= date ':1'
    and o_orderdate < date ':1' + interval '3' month
    and l_returnflag = 'R'
    and c_nationkey = n_nationkey
""",
    12: """
select
    o_orderkey, l_orderkey, l_linenumber,
    case
        when o_orderpriority = '1-URGENT'
            or o_orderpriority = '2-HIGH'
        then 1
        else 0
    end as high_line_count
from
    orders, lineitem
where
    o_orderkey = l_orderkey
    and l_shipmode in (':1', ':2')
    and l_commitdate < l_receiptdate
    and l_shipdate < l_commitdate
    and l_receiptdate >= date ':3'
    and l_receiptdate < date ':3' + interval '1' year
""",
}

_QUERY_META = {
    3: ('Shipping Priority', ['c_custkey', 'o_orderkey', 'l_orderkey', 'l_linenumber'],
        'revenue', ('c_custkey',), '3 表连接；逐行折扣销售额'),
    5: ('Local Supplier Volume', ['c_custkey', 'o_orderkey', 'l_orderkey', 'l_linenumber',
                                's_suppkey', 'n_nationkey', 'r_regionkey'],
        'revenue', ('c_custkey', 's_suppkey'), '6 表连接；同时保护 Customer 和 Supplier'),
    10: ('Returned Item Reporting', ['c_custkey', 'o_orderkey', 'l_orderkey', 'l_linenumber',
                                    'n_nationkey'],
         'revenue', ('c_custkey',), '4 表连接；保留退货过滤'),
    12: ('Shipping Modes and Order Priority', ['o_orderkey', 'l_orderkey', 'l_linenumber'],
         'high_line_count', ('o_orderkey',), '2 表连接；只发布官方高优先级计数'),
}
_ENTITY_RELATIONS = {'c_custkey': 'customer', 's_suppkey': 'supplier', 'o_orderkey': 'orders'}


def build_queries(qids: Optional[List[int]] = None) -> Dict[int, TPCHQuery]:
    """构造已验证的查询集合；未知或已退出的编号显式报错。"""
    out = {}
    for qid in DEFAULT_QIDS if qids is None else qids:
        if qid not in DEFAULT_QIDS:
            raise KeyError(f'当前支持 Q{DEFAULT_QIDS}；Q{qid} 不在当前验证集合内')
        name, entities, agg, primary, notes = _QUERY_META[qid]
        relations = {column: _ENTITY_RELATIONS[column] for column in primary}
        params = PARAMETERS[qid]
        out[qid] = TPCHQuery(
            qid=qid, name=name,
            official_sql=_fill_params(_strip_control_directives(_OFFICIAL_BODIES[qid]), params),
            rewritten_sql=_fill_params(_strip_control_directives(_REWRITTEN_BODIES[qid]), params),
            primary_relation=relations[primary[0]], entity_columns=list(entities),
            agg_column=agg, aggregation='SUM', params=dict(params), notes=notes,
            primary_columns=primary, entity_relations=relations)
    return out
