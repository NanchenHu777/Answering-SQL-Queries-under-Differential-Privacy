"""
查询级公开输入域（query-level public input domain）与 GS 推导

目的
----
`r2t/privacy.py` 的 `PublicContributionBounds` 只提供**形状**：
`GS = max_psi × max_join_rows_per_entity`。本模块补上**内容**：
对当前支持的 TPC-H 查询（Q3/Q5/Q10/Q12），从**公开的** TPC-H 生成约束
与业务约束推导出这两个上界，并提供一个可执行的**完整库校验器**
`validate_query_domain(db, domain)`，确认某个 DuckDB 实例确实落在这个
公开域内。

公开约束的出处
--------------
全部来自官方 TPC-H V3.0.1 `dbgen` 源码与规范（**与数据无关**）：

- `vendor/tpch-dbgen/dss.h`（官方 dbgen 源码，本仓库已随附）：
    - `O_LCNT_MIN 1` / `O_LCNT_MAX 7`  → 每个 order 最多 7 条 lineitem
    - `L_QTY_MIN 1`  / `L_QTY_MAX 50`  → `l_quantity ∈ [1, 50]`
    - `L_DCNT_MIN 0` / `L_DCNT_MAX 10` → `l_discount ∈ [0.00, 0.10]`
    - `L_TAX_MIN 0`  / `L_TAX_MAX 8`   → `l_tax ∈ [0.00, 0.08]`
- `vendor/tpch-dbgen/build.c` 的 `rpb_routine`：
    `price = 90000 + (p/10) % 20001 + (p % 1000) * 100`（单位：分），
    上界 `90000 + 20000 + 99900 = 209900` 分；
    `eprice = rprice * quantity`，`quantity ≤ 50`
    → `l_extendedprice ≤ 209900 × 50 = 10495000` 分 = **104950.00 美元**。
- `vendor/tpch-dbgen/dss.h` 的 `ORDERS_PER_CUST 10` 是**平均**每个客户的
  下单数，**不是**每客户最大订单数约束。因此它**不得**用作
  `max_join_rows_per_entity`；本模块用下面的「order cap」代替。

⚠️ `ORDERS_PER_CUST` 的误用
---------------------------
若把 `ORDERS_PER_CUST = 10` 当成「每个客户最多 10 单」并据此算
`max_join_rows_per_entity`，会把 GS 压到不安全的值：真实库中一个客户
可以关联 30+ 个 order，删除该客户的级联闭包会改变更多行，
答案变化量会超过所声明的 GS。**本模块禁止这种做法。**

GS 的推导
---------
邻接关系是**删除实体级联**（`delete_entity_cascade`）：
删除一个受保护实体（customer / supplier）时，同时级联删除它在
`orders` / `lineitem` 中的所有行。删除闭包**不要求**行数精确等于
某个值，只要求**不超过**某个上界——因此域的语义是「≤」而非「精确行数」。

对 Q3/Q5/Q10（金额 SUM 语义）：

    GS = max_psi × max_join_rows_per_entity
       = 104950 × (7 × order_cap)

其中 `order_cap` 是「单个实体允许关联的 order 行数上界」，
见下文的 order cap 规则。

对当前改写 Q12（以 order 为保护实体，明细 CASE 权重为 0 或 1）：

    GS = 1 × 7 = 7

当前 Q12 发布高优先级明细的 CASE SUM `high_line_count`，
每行 ψ ≤ 1；删除一个 order 最多影响 7 条 lineitem，
故 GS = 7。

order cap 规则
--------------
「客户/供应商每实体关联订单数 ≤ order_cap」与「每 order ≤ 7 lineitem」这两条
合起来给出「每实体关联的 join 结果行数 ≤ 7 × order_cap」。

`order_cap` 取自**公开的**规模约束：

    order_cap = floor(Decimal(str(sf)) × 1500000)

即「公开的 orders 表行数上界」。本项目实际支持的 scale factor 为
0.01 / 0.1 / 1，对应 order_cap = 15000 / 150000 / 1500000。
`Decimal(str(sf))` 保证 `sf = 0.1` 不被二进制浮点误差放大。

「所有 FK join 都不增行」是本模块的**核心前提**：customer → orders →
lineitem 以及 supplier / nation / region 的连接全部走**外键→唯一主键**
的等值连接，因此每条明细至多匹配一行，筛选后的行数不会超过明细行数，
删除一个实体只影响它自己的那些行，不会因为 join 放大效应而波及
无关实体。

Q5 的 customer / supplier 分开说明
-----------------------------------
Q5 同时保护 customer 与 supplier，两者**各自**满足上面的上界，
一条 join 结果行可以同时属于一个 customer 和一个 supplier，
两者贡献可重叠；但删除 customer 与删除 supplier 是两种不同的单实体
邻接操作。因此：

- 删除一个 customer：影响它自己的 ≤ 7 × order_cap 行；
- 删除一个 supplier：影响它自己的 ≤ 7 × order_cap 行；
- 两者取**最大值**（不是相加），因为一次邻接操作只删除一个实体。

本模块在 `to_dict()` 的 `entity_order_caps` 字段中把两者**分开列出**
（`customer` / `supplier` 两个键），避免把两种实体的约束混为一谈。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_FLOOR
from typing import Any, Dict, List, Optional, Tuple

__all__ = [
    "MAX_LINEITEMS_PER_ORDER",
    "MAX_QUANTITY",
    "MIN_QUANTITY",
    "MAX_DISCOUNT",
    "MIN_DISCOUNT",
    "MAX_RETAIL_PRICE_CENTS",
    "MAX_EXTENDED_PRICE",
    "SUPPORTED_SCALE_FACTORS",
    "ORDERS_PER_SF",
    "NEIGHBOR_MODEL_DELETE_CASCADE",
    "QueryDomain",
    "QueryDomainViolation",
    "derive_query_domain",
    "validate_query_domain",
    "order_cap_for_scale_factor",
]


class QueryDomainViolation(ValueError):
    """数据库未落在公开输入域内时抛出。

    是 `ValueError` 的子类，因此 `except ValueError` 仍能捕获。

    属性
    ----
    diagnostics
        完整的诊断字典（`ok=False`，含逐项检查结果、观测值与违规列表）。
    """

    def __init__(self, diagnostics: Dict[str, Any]):
        self.diagnostics = diagnostics
        violations = diagnostics.get('violations', [])
        qid = diagnostics.get('qid')
        sf = diagnostics.get('scale_factor')
        super().__init__(
            f"数据库未落在 Q{qid} @ sf={sf} 的公开输入域内：" + '；'.join(violations))


# ---------------------------------------------------------------------------
# 公开常量（出处见模块 docstring）
# ---------------------------------------------------------------------------

#: `dbgen/dss.h`: O_LCNT_MAX。每个 order 的 lineitem 行数上界。
MAX_LINEITEMS_PER_ORDER: int = 7

#: `dbgen/dss.h`: L_QTY_MIN / L_QTY_MAX。
MIN_QUANTITY: float = 1.0
MAX_QUANTITY: float = 50.0

#: `dbgen/dss.h`: L_DCNT_MIN / L_DCNT_MAX（discount 以 0.01 为单位）。
MIN_DISCOUNT: float = 0.0
MAX_DISCOUNT: float = 0.10

#: `dbgen/dss.h`: L_TAX_MIN / L_TAX_MAX。
MIN_TAX: float = 0.0
MAX_TAX: float = 0.08

#: `dbgen/build.c` `rpb_routine`: 零售价上界（分）。
MAX_RETAIL_PRICE_CENTS: int = 209900

#: `l_extendedprice` 的公开上界（美元）。
#: = 209900 分 × 50 件 / 100 = 104950.00
MAX_EXTENDED_PRICE: float = 104950.0

#: 本项目实际支持的 scale factor。
SUPPORTED_SCALE_FACTORS: Tuple[float, ...] = (0.01, 0.1, 1.0)

#: 每 1 个 scale factor 对应的公开 orders 行数上界。
ORDERS_PER_SF: int = 1_500_000

#: 邻接模型的标识：删除实体级联。
NEIGHBOR_MODEL_DELETE_CASCADE: str = "delete_entity_cascade"


# ---------------------------------------------------------------------------
# 规模相关的公开上界
# ---------------------------------------------------------------------------

def order_cap_for_scale_factor(scale_factor: Any) -> int:
    """返回给定 scale factor 的**公开** orders 行数上界（order cap）。

        order_cap = floor(Decimal(str(sf)) × 1500000)

    用 `Decimal(str(sf))` 而不是二进制浮点，避免 `sf = 0.1` 被
    `0.1 * 1500000 = 150000.00000000003` 之类的表示误差影响 floor 结果。

    Args:
        scale_factor: TPC-H scale factor（支持 0.01 / 0.1 / 1）

    Returns:
        order cap（正整数）

    Raises:
        ValueError: sf 不是受支持的 scale factor，或结果非正。
    """
    if isinstance(scale_factor, bool):
        raise ValueError(f"scale_factor 必须是数值，得到 {scale_factor!r}")
    try:
        sf = Decimal(str(scale_factor))
    except Exception as exc:  # pragma: no cover - Decimal 的异常类型不固定
        raise ValueError(f"scale_factor 必须是数值，得到 {scale_factor!r}") from exc

    if sf <= 0:
        raise ValueError(f"scale_factor 必须为正，得到 {scale_factor!r}")

    cap = int((sf * Decimal(ORDERS_PER_SF)).to_integral_value(rounding=ROUND_FLOOR))
    if cap <= 0:
        raise ValueError(
            f"scale_factor={scale_factor!r} 推出的 order cap 非正: {cap}")
    return cap


# ---------------------------------------------------------------------------
# 查询级公开域
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class QueryDomain:
    """一条查询的**公开输入域**及其推出的 GS。

    字段
    ----
    qid
        TPC-H 查询编号（3 / 5 / 10 / 12）。
    scale_factor
        生成该库所用的 scale factor。
    neighbor_model
        邻接模型标识。当前只支持 `delete_entity_cascade`。
    max_psi
        **每一行** join 结果的权重上界 ψ(q_k)。
    max_join_rows_per_entity
        **每个受保护实体**关联的 join 结果行数上界。
    global_sensitivity
        GS = max_psi × max_join_rows_per_entity。
    order_cap
        公开的 orders 行数上界（`floor(sf × 1500000)`）。
    max_lineitems_per_order
        每个 order 的 lineitem 行数上界（公开常量 7）。
    max_entity_order_cap
        单个受保护实体允许关联的 order 行数上界。

        Q3/Q5/Q10：等于 `order_cap`（一个客户/供应商最多关联 order_cap 个
        order，因此其关联的 join 结果行数 ≤ 7 × order_cap）。

        Q12：受保护实体是 order 本身，语义不同 —— 此处等于 `order_cap`
        （order 实体的**总数**上界）；Q12 的「每个 order 关联的行数上界」
        是 `max_lineitems_per_order` = 7。
    entity_order_caps
        **按实体分别列出**的 order cap，键为实体类型
        （`customer` / `supplier` / `order`）。Q5 的 customer 与 supplier
        两个键都存在且各自独立。
    protected_entities
        本查询保护的实体类型列表。
    max_total_lineitems
        公开的 lineitem 总行数上界（= order_cap × 7）。
    max_total_orders
        公开的 orders 总行数上界（= order_cap）。
    """

    qid: int
    scale_factor: float
    neighbor_model: str
    max_psi: float
    max_join_rows_per_entity: int
    order_cap: int
    max_lineitems_per_order: int
    max_entity_order_cap: int
    entity_order_caps: Dict[str, int]
    protected_entities: Tuple[str, ...]
    max_total_lineitems: int
    max_total_orders: int
    notes: str = ""
    _global_sensitivity: Optional[float] = field(default=None, repr=False,
                                                  compare=False)

    def __post_init__(self) -> None:
        if self.qid not in (3, 5, 10, 12):
            raise ValueError(f"当前只支持 Q3/Q5/Q10/Q12，得到 Q{self.qid}")
        if self.neighbor_model != NEIGHBOR_MODEL_DELETE_CASCADE:
            raise ValueError(
                f"当前只支持邻接模型 {NEIGHBOR_MODEL_DELETE_CASCADE!r}，"
                f"得到 {self.neighbor_model!r}")
        if not math.isfinite(self.max_psi) or self.max_psi < 0:
            raise ValueError(f"max_psi 必须是非负有限数，得到 {self.max_psi!r}")
        if self.max_join_rows_per_entity <= 0:
            raise ValueError(
                f"max_join_rows_per_entity 必须是正整数，"
                f"得到 {self.max_join_rows_per_entity!r}")
        if self.order_cap <= 0:
            raise ValueError(f"order_cap 必须是正整数，得到 {self.order_cap!r}")
        if self.max_lineitems_per_order <= 0:
            raise ValueError(
                f"max_lineitems_per_order 必须是正整数，"
                f"得到 {self.max_lineitems_per_order!r}")
        if self.max_entity_order_cap <= 0:
            raise ValueError(
                f"max_entity_order_cap 必须是正整数，"
                f"得到 {self.max_entity_order_cap!r}")
        if not self.entity_order_caps:
            raise ValueError("entity_order_caps 不能为空")
        for name, cap in self.entity_order_caps.items():
            if cap <= 0:
                raise ValueError(
                    f"实体 {name!r} 的 order cap 必须是正整数，得到 {cap!r}")
        if not self.protected_entities:
            raise ValueError("protected_entities 不能为空")

    @property
    def global_sensitivity(self) -> float:
        """由公开域推出的 GS = max_psi × max_join_rows_per_entity。"""
        if self._global_sensitivity is not None:
            return self._global_sensitivity
        value = float(self.max_psi) * int(self.max_join_rows_per_entity)
        if not math.isfinite(value):
            raise ValueError("GS 必须是有限数")
        return value

    @property
    def is_count_semantics(self) -> bool:
        """是否 COUNT 语义（ψ ≡ 1）。"""
        return self.max_psi <= 1.0

    def to_dict(self) -> Dict[str, Any]:
        """转换为可 JSON 序列化的字典（便于写入实验元数据）。"""
        return {
            'qid': self.qid,
            'scale_factor': self.scale_factor,
            'neighbor_model': self.neighbor_model,
            'max_psi': self.max_psi,
            'max_join_rows_per_entity': self.max_join_rows_per_entity,
            'global_sensitivity': self.global_sensitivity,
            'order_cap': self.order_cap,
            'max_lineitems_per_order': self.max_lineitems_per_order,
            'max_entity_order_cap': self.max_entity_order_cap,
            'entity_order_caps': dict(self.entity_order_caps),
            'protected_entities': list(self.protected_entities),
            'max_total_lineitems': self.max_total_lineitems,
            'max_total_orders': self.max_total_orders,
            'is_count_semantics': self.is_count_semantics,
            'notes': self.notes,
        }

    def to_json(self, **kwargs: Any) -> str:
        """序列化为 JSON 字符串。"""
        return json.dumps(self.to_dict(), ensure_ascii=False,
                          sort_keys=True, **kwargs)

    def __str__(self) -> str:
        return (f"QueryDomain(Q{self.qid}, sf={self.scale_factor}, "
                f"max_psi={self.max_psi:g}, "
                f"max_join_rows_per_entity={self.max_join_rows_per_entity}, "
                f"GS={self.global_sensitivity:g}, "
                f"neighbor_model={self.neighbor_model})")


# ---------------------------------------------------------------------------
# 域推导
# ---------------------------------------------------------------------------

def derive_query_domain(qid: int, sf: Any) -> QueryDomain:
    """推导某条查询在给定 scale factor 下的**公开输入域**与 GS。

    这是本模块的主 API：返回的 `global_sensitivity` 是一个**与数据无关**
    的公开参数，可直接作为 R2T 的 GS 使用。

    Args:
        qid: TPC-H 查询编号（3 / 5 / 10 / 12）
        sf: scale factor（0.01 / 0.1 / 1）

    Returns:
        `QueryDomain`

    Raises:
        ValueError: qid 不受支持，或 sf 不受支持。

    说明
    ----
    - **Q12** 官方只发布 order 级计数（ψ ≡ 1），且每个 order 最多 7 条
      lineitem → `max_psi = 1`，`max_join_rows_per_entity = 7`，
      `GS = 7`。
    - **Q3 / Q5 / Q10** 金额 SUM 语义：每行
      ψ = `l_extendedprice × (1 − l_discount)`，
      公开上界 `104950 × 1 = 104950`（discount ≥ 0 时 `(1−discount) ≤ 1`）。
      每实体关联行数 ≤ `7 × order_cap`。
    """
    if qid not in (3, 5, 10, 12):
        raise ValueError(f"当前只支持 Q3/Q5/Q10/Q12，得到 {qid!r}")

    sf_value = float(sf)
    if not any(abs(sf_value - s) < 1e-12 for s in SUPPORTED_SCALE_FACTORS):
        raise ValueError(
            f"当前支持的 scale factor 为 "
            f"{', '.join(str(s) for s in SUPPORTED_SCALE_FACTORS)}，得到 {sf!r}")

    order_cap = order_cap_for_scale_factor(sf_value)
    max_lines = MAX_LINEITEMS_PER_ORDER

    if qid == 12:
        # Q12：公开域只发布 order 级计数。
        #   ψ ≡ 1；删除一个 order 最多影响其 ≤ 7 条 lineitem。
        # 注意：此处**不**用 order_cap 推导 max_join_rows_per_entity，
        # 因为 Q12 的受保护实体是 order 本身，它关联的行数上界由
        # 「每 order ≤ 7 lineitem」直接给出。
        # entity_order_caps['order'] 记录的是「order 实体的**总数**上界」，
        # 与 Q3/Q5 中「单个实体的 order 数上界」语义不同，故单列。
        return QueryDomain(
            qid=12,
            scale_factor=sf_value,
            neighbor_model=NEIGHBOR_MODEL_DELETE_CASCADE,
            max_psi=1.0,
            max_join_rows_per_entity=max_lines,
            order_cap=order_cap,
            max_lineitems_per_order=max_lines,
            max_entity_order_cap=order_cap,
            entity_order_caps={'order': order_cap},
            protected_entities=('order',),
            max_total_lineitems=order_cap * max_lines,
            max_total_orders=order_cap,
            notes=('Q12 官方只发布 order 级计数（ψ≡1）；'
                   '删除一个 order 的级联闭包 ≤ 7 条 lineitem，故 GS=7。'),
        )

    # Q3 / Q5 / Q10：金额 SUM 语义。
    max_psi = MAX_EXTENDED_PRICE
    max_rows = max_lines * order_cap

    if qid == 3:
        entities = ('customer',)
        caps = {'customer': order_cap}
        notes = ('Q3：每行 ψ = l_extendedprice×(1−l_discount) ≤ 104950；'
                 '客户每实体 ≤ 7×order_cap 行。')
    elif qid == 5:
        entities = ('customer', 'supplier')
        caps = {'customer': order_cap, 'supplier': order_cap}
        notes = ('Q5：customer 与 supplier **各自**满足 ≤ 7×order_cap；'
                 '一次邻接操作只删除一个实体，故取两者最大值而非相加。')
    else:  # qid == 10
        entities = ('customer',)
        caps = {'customer': order_cap}
        notes = ('Q10：每行 ψ = l_extendedprice×(1−l_discount) ≤ 104950；'
                 '客户每实体 ≤ 7×order_cap 行。')

    return QueryDomain(
        qid=qid,
        scale_factor=sf_value,
        neighbor_model=NEIGHBOR_MODEL_DELETE_CASCADE,
        max_psi=max_psi,
        max_join_rows_per_entity=max_rows,
        order_cap=order_cap,
        max_lineitems_per_order=max_lines,
        max_entity_order_cap=order_cap,
        entity_order_caps=caps,
        protected_entities=entities,
        max_total_lineitems=order_cap * max_lines,
        max_total_orders=order_cap,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# 完整库校验
# ---------------------------------------------------------------------------

#: 校验所需的最少表集合（8 张标准 TPC-H 表）。
_REQUIRED_TABLES: Tuple[str, ...] = (
    'region', 'nation', 'customer', 'supplier', 'part', 'orders', 'lineitem',
)

#: 主键定义（与 `tpch_data.PRIMARY_KEYS` 一致，用于唯一性检查）。
_PRIMARY_KEYS: Dict[str, Tuple[str, ...]] = {
    'region': ('r_regionkey',),
    'nation': ('n_nationkey',),
    'customer': ('c_custkey',),
    'supplier': ('s_suppkey',),
    'orders': ('o_orderkey',),
    'lineitem': ('l_orderkey', 'l_linenumber'),
}

#: 外键定义：(子表, 子列, 父表, 父列)。
_FOREIGN_KEYS: Tuple[Tuple[str, str, str, str], ...] = (
    ('nation', 'n_regionkey', 'region', 'r_regionkey'),
    ('customer', 'c_nationkey', 'nation', 'n_nationkey'),
    ('supplier', 's_nationkey', 'nation', 'n_nationkey'),
    ('orders', 'o_custkey', 'customer', 'c_custkey'),
    ('lineitem', 'l_orderkey', 'orders', 'o_orderkey'),
    ('lineitem', 'l_suppkey', 'supplier', 's_suppkey'),
    ('lineitem', 'l_partkey', 'part', 'p_partkey'),
)

#: 「public nation/region 关联」：Q5/Q10 靠 nation/region 的名字与主键
#: 关联。要保证 join **不增行**，这些列必须唯一。
_PUBLIC_JOIN_UNIQUE: Tuple[Tuple[str, str], ...] = (
    ('nation', 'n_nationkey'),
    ('nation', 'n_name'),
    ('region', 'r_regionkey'),
    ('region', 'r_name'),
)


def _fetch(db: Any, sql: str) -> List[Tuple]:
    """在连接器上执行查询并返回 tuple 行。

    依次尝试：

    1. `DuckDBConnector.execute_query(sql, as_tuples=True)`；
    2. 带 `.conn` 属性的包装对象（取其 `.conn` 游标）；
    3. 裸 DuckDB 连接本身（`duckdb.DuckDBPyConnection`）。
    """
    if hasattr(db, 'execute_query'):
        try:
            return list(db.execute_query(sql, as_tuples=True))
        except TypeError:
            return list(db.execute_query(sql))

    conn = getattr(db, 'conn', None)
    if conn is not None and hasattr(conn, 'cursor'):
        cur = conn.cursor()
        try:
            cur.execute(sql)
            return cur.fetchall()
        finally:
            cur.close()

    # 裸 DuckDB 连接：本身就支持 execute / fetchall。
    if hasattr(db, 'execute') and hasattr(db, 'fetchall'):
        db.execute(sql)
        return db.fetchall()

    raise ValueError(
        "db 必须是提供 execute_query(sql) 的连接器、带 .conn 的包装对象，"
        "或裸 DuckDB 连接")


def _scalar(db: Any, sql: str) -> Any:
    """执行聚合查询并返回单值。"""
    rows = _fetch(db, sql)
    if not rows:
        return None
    return rows[0][0]


def _table_exists(db: Any, table: str) -> bool:
    """表是否存在。"""
    rows = _fetch(
        db,
        "SELECT count(*) FROM information_schema.tables "
        f"WHERE table_name = '{table}'")
    return bool(rows and rows[0][0])


def validate_query_domain(db: Any, domain: QueryDomain) -> Dict[str, Any]:
    """对一个**完整数据库**校验它是否落在 `domain` 声明的公开输入域内。

    校验项
    ------
    1. **表齐全**：region / nation / customer / supplier / orders / lineitem。
    2. **主键唯一**：6 张表的必需主键不得重复。
    3. **外键完备**：所有 FK 的子行必须能在父表找到（无孤儿行）。
    4. **join 不增行**：nation / region 的主键与名字必须唯一，
       保证 Q5/Q10 的 public nation/region 关联是「一对一」的，
       不会因重名而放大行数。
    5. **规模**：`orders` 总行数 ≤ 公开 order cap。
    6. **每 order 的 lineitem 数** ≤ 7。
    7. **明细总量**：lineitem 总行数 ≤ 7 × order cap。
    8. **金额**：非负、有限、≤ 104950（`l_extendedprice`），
       `o_totalprice` 同样非负有限。
    9. **quantity / discount 范围**：
       `l_quantity ∈ [1, 50]`，`l_discount ∈ [0.00, 0.10]`。
    10. **每实体的 order 数**：每个 customer / supplier 关联的 order 行数
        ≤ 公开的 entity order cap。

    所有统计都用 **DuckDB 聚合**完成（单次扫描、GROUP BY 计数），
    不把整表拉到 Python 侧。

    Args:
        db: `DuckDBConnector` 或裸 DuckDB 连接
        domain: `derive_query_domain` 的输出

    Returns:
        JSON 可序列化的诊断字典（`dict`）。包含 `ok`、各项检查结果、
        观测到的统计量与公开上界。**不包含**任何 DP 输出。

        ⚠️ 任一检查失败时**不会**返回，而是抛 `ValueError`；异常消息里
           列出全部违规项，诊断字典可通过 `err.diagnostics` 取得。

    Raises:
        ValueError: 任一检查失败时抛出，消息说明违反了哪一项。
            （`domain` 自身不合法时同样抛 `ValueError`。）
    """
    if not isinstance(domain, QueryDomain):
        raise ValueError("domain 必须是 QueryDomain 实例")

    diagnostics: Dict[str, Any] = {
        'qid': domain.qid,
        'scale_factor': domain.scale_factor,
        'neighbor_model': domain.neighbor_model,
        'ok': True,
        'violations': [],
        'checks': {},
        'observed': {},
        'bounds': {
            'max_psi': domain.max_psi,
            'max_join_rows_per_entity': domain.max_join_rows_per_entity,
            'global_sensitivity': domain.global_sensitivity,
            'order_cap': domain.order_cap,
            'max_lineitems_per_order': domain.max_lineitems_per_order,
            'max_entity_order_cap': domain.max_entity_order_cap,
            'entity_order_caps': dict(domain.entity_order_caps),
            'max_total_lineitems': domain.max_total_lineitems,
            'max_total_orders': domain.max_total_orders,
        },
    }
    violations: List[str] = diagnostics['violations']
    checks: Dict[str, Any] = diagnostics['checks']
    observed: Dict[str, Any] = diagnostics['observed']

    def fail(check: str, message: str) -> None:
        checks[check] = False
        violations.append(message)
        diagnostics['ok'] = False

    def passed(check: str) -> None:
        checks[check] = True

    # ---- 1. 表齐全 ----------------------------------------------------
    # `part` 只在 lineitem→part 的外键检查里需要，但它同样属于 TPC-H
    # schema 的一部分，因此一并要求存在。
    missing = [t for t in _REQUIRED_TABLES if not _table_exists(db, t)]
    if missing:
        fail('tables_present',
             f"数据库缺少必需的表: {sorted(set(missing))}")
        # 表不齐时后续统计无法进行，直接报错（诊断已记录在上方）。
        raise QueryDomainViolation(diagnostics)
    passed('tables_present')

    # ---- 2. 主键唯一 --------------------------------------------------
    pk_problems: List[str] = []
    for table, columns in _PRIMARY_KEYS.items():
        col_list = ', '.join(columns)
        dup = _scalar(
            db,
            f"SELECT count(*) FROM (SELECT {col_list} FROM {table} "
            f"GROUP BY {col_list} HAVING count(*) > 1)")
        if dup:
            pk_problems.append(f"{table}({col_list}) 有 {dup} 组重复主键")
    if pk_problems:
        fail('primary_keys_unique', '；'.join(pk_problems))
    else:
        passed('primary_keys_unique')

    # ---- 3. 外键完备 --------------------------------------------------
    fk_problems: List[str] = []
    for child, child_col, parent, parent_col in _FOREIGN_KEYS:
        if not _table_exists(db, parent):
            continue
        orphan = _scalar(
            db,
            f"SELECT count(*) FROM {child} c "
            f"LEFT JOIN {parent} p ON c.{child_col} = p.{parent_col} "
            f"WHERE p.{parent_col} IS NULL")
        if orphan:
            fk_problems.append(
                f"{child}.{child_col} -> {parent}.{parent_col} 有 {orphan} 行孤儿")
    if fk_problems:
        fail('foreign_keys_complete', '；'.join(fk_problems))
    else:
        passed('foreign_keys_complete')

    # ---- 4. public nation/region 关联不增行 ----------------------------
    join_problems: List[str] = []
    for table, column in _PUBLIC_JOIN_UNIQUE:
        dup = _scalar(
            db,
            f"SELECT count(*) FROM (SELECT {column} FROM {table} "
            f"GROUP BY {column} HAVING count(*) > 1)")
        if dup:
            join_problems.append(
                f"{table}.{column} 不唯一（{dup} 组重复），"
                f"public nation/region 关联可能放大行数")
    if join_problems:
        fail('public_join_no_expansion', '；'.join(join_problems))
    else:
        passed('public_join_no_expansion')

    # ---- 5. orders 总行数 ≤ 公开 cap -----------------------------------
    n_orders = _scalar(db, "SELECT count(*) FROM orders")
    observed['orders_rows'] = int(n_orders)
    if n_orders is None or n_orders > domain.max_total_orders:
        fail('orders_row_count',
             f"orders 行数 {n_orders} 超过公开上界 {domain.max_total_orders}")
    else:
        passed('orders_row_count')

    # ---- 6. 每 order 的 lineitem 数 ≤ 7 --------------------------------
    max_lines = _scalar(
        db,
        "SELECT coalesce(max(c), 0) FROM "
        "(SELECT count(*) AS c FROM lineitem GROUP BY l_orderkey)")
    observed['max_lineitems_per_order'] = int(max_lines)
    if max_lines > domain.max_lineitems_per_order:
        fail('lineitems_per_order',
             f"单个 order 最多关联 {max_lines} 条 lineitem，"
             f"超过公开上界 {domain.max_lineitems_per_order}")
    else:
        passed('lineitems_per_order')

    # ---- 7. lineitem 总行数 ≤ 7 × order cap ----------------------------
    n_lines = _scalar(db, "SELECT count(*) FROM lineitem")
    observed['lineitem_rows'] = int(n_lines)
    if n_lines is None or n_lines > domain.max_total_lineitems:
        fail('lineitem_row_count',
             f"lineitem 行数 {n_lines} 超过公开上界 {domain.max_total_lineitems}")
    else:
        passed('lineitem_row_count')

    # ---- 8. 金额：非负、有限、≤ 104950 ---------------------------------
    amount_problems: List[str] = []
    bad = _scalar(
        db,
        "SELECT count(*) FROM lineitem WHERE "
        "l_extendedprice IS NULL OR NOT isfinite(l_extendedprice) "
        "OR l_extendedprice < 0")
    if bad:
        amount_problems.append(f"lineitem 有 {bad} 行 l_extendedprice 非有限或为负")
    over = _scalar(
        db,
        f"SELECT count(*) FROM lineitem WHERE l_extendedprice > {MAX_EXTENDED_PRICE!r}")
    if over:
        amount_problems.append(
            f"lineitem 有 {over} 行 l_extendedprice 超过公开上界 {MAX_EXTENDED_PRICE!r}")
    bad_order = _scalar(
        db,
        "SELECT count(*) FROM orders WHERE "
        "o_totalprice IS NULL OR NOT isfinite(o_totalprice) OR o_totalprice < 0")
    if bad_order:
        amount_problems.append(f"orders 有 {bad_order} 行 o_totalprice 非有限或为负")
    if amount_problems:
        fail('amount_bounds', '；'.join(amount_problems))
    else:
        passed('amount_bounds')

    # ---- 9. quantity / discount 范围 -----------------------------------
    range_problems: List[str] = []
    bad_qty = _scalar(
        db,
        f"SELECT count(*) FROM lineitem WHERE l_quantity IS NULL "
        f"OR NOT isfinite(l_quantity) "
        f"OR l_quantity < {MIN_QUANTITY!r} OR l_quantity > {MAX_QUANTITY!r}")
    if bad_qty:
        range_problems.append(
            f"lineitem 有 {bad_qty} 行 l_quantity 超出 "
            f"[{MIN_QUANTITY:g}, {MAX_QUANTITY:g}]")
    bad_disc = _scalar(
        db,
        f"SELECT count(*) FROM lineitem WHERE l_discount IS NULL "
        f"OR NOT isfinite(l_discount) "
        f"OR l_discount < {MIN_DISCOUNT!r} OR l_discount > {MAX_DISCOUNT!r}")
    if bad_disc:
        range_problems.append(
            f"lineitem 有 {bad_disc} 行 l_discount 超出 "
            f"[{MIN_DISCOUNT:g}, {MAX_DISCOUNT:g}]")
    if range_problems:
        fail('quantity_discount_ranges', '；'.join(range_problems))
    else:
        passed('quantity_discount_ranges')

    # ---- 10. 每实体的 order 数 ≤ 公开 entity order cap ----------------
    entity_problems: List[str] = []
    entity_observed: Dict[str, Any] = {}
    for entity, cap in domain.entity_order_caps.items():
        if entity == 'order':
            # Q12：受保护实体是 order 本身，行数上界 = order cap。
            entity_observed['order'] = int(n_orders or 0)
            if (n_orders or 0) > cap:
                entity_problems.append(
                    f"order 实体行数 {n_orders} 超过公开上界 {cap}")
            continue
        if entity == 'customer':
            sql = ("SELECT coalesce(max(c), 0) FROM "
                   "(SELECT count(*) AS c FROM orders GROUP BY o_custkey)")
        elif entity == 'supplier':
            sql = ("SELECT coalesce(max(c), 0) FROM "
                   "(SELECT count(DISTINCT l_orderkey) AS c FROM lineitem GROUP BY l_suppkey)")
        else:
            continue
        max_entity_orders = _scalar(db, sql)
        entity_observed[entity] = int(max_entity_orders)
        if max_entity_orders > cap:
            entity_problems.append(
                f"{entity} 每实体最多关联 {max_entity_orders} 个 order，"
                f"超过公开上界 {cap}")
    observed['max_orders_per_entity'] = entity_observed
    if entity_problems:
        fail('orders_per_entity', '；'.join(entity_problems))
    else:
        passed('orders_per_entity')

    # ---- 汇总 ---------------------------------------------------------
    if diagnostics['ok']:
        return diagnostics

    raise QueryDomainViolation(diagnostics)


def _json_default(obj: Any) -> Any:
    """JSON 兜底序列化。"""
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, set):
        return sorted(obj)
    raise TypeError(f"无法序列化 {type(obj).__name__}")


if __name__ == "__main__":  # pragma: no cover - 手工检查入口
    for _sf in SUPPORTED_SCALE_FACTORS:
        for _qid in (3, 5, 10, 12):
            _d = derive_query_domain(_qid, _sf)
            print(_d)
            print("  ", _d.to_json())
