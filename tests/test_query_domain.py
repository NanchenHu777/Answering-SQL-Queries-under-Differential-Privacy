"""查询级公开输入域与 GS 推导的测试。

覆盖三层：

1. **公开常量与推导**（不依赖数据库）：
   Q12 的 GS=7；金额查询的单行上界 104950；order cap 的 Decimal 口径；
   `ORDERS_PER_CUST` 绝不能被当作硬度数。
2. **完整库校验**（依赖官方 dbgen 生成的 DuckDB 库）：
   合法库通过；注入违规后抛 `ValueError`。
3. **回归**：给 `TPCHQuery` 加 `neighbor_model` 不破坏现有 API。
"""

from decimal import Decimal
from pathlib import Path

import pytest

import tpch_queries
from r2t.query_domain import (
    MAX_EXTENDED_PRICE,
    MAX_LINEITEMS_PER_ORDER,
    MAX_QUANTITY,
    MAX_RETAIL_PRICE_CENTS,
    MAX_DISCOUNT,
    NEIGHBOR_MODEL_DELETE_CASCADE,
    SUPPORTED_SCALE_FACTORS,
    QueryDomain,
    derive_query_domain,
    order_cap_for_scale_factor,
    validate_query_domain,
)

BASE = Path(__file__).resolve().parent.parent

#: 官方 dbgen 生成的库（按 SF 存放）。没有库时相关用例跳过。
#:
#: 规范落点是 README 第 2 步的 ``data/tpch/sf_<SF>.duckdb``（也是
#: ``tpch_data.py`` 与三个实验脚本的默认查找路径）；后两个候选只是**本机
#: 历史归档**的兜底（这些库不随包分发），因此按 README 从零跑时命中的
#: 一定是第一个候选。
_DB_BY_SF = {
    0.01: BASE / "data" / "tpch" / "sf_0.01.duckdb",
    0.1: BASE / "data" / "tpch" / "sf_0.1.duckdb",
    1.0: BASE / "data" / "tpch" / "sf_1.duckdb",
}

#: 历史归档位置（仅当规范落点缺失、且本机存在旧归档时使用）。
_DB_FALLBACKS = {
    0.01: [BASE / "data" / "formal_gs20_20261205" / "sf_0.01.duckdb",
           BASE.parent / "r2t_realization" / "data" / "formal_gs20_20261205"
           / "sf_0.01.duckdb"],
    0.1: [BASE / "data" / "formal_gs20_20261205" / "sf_0.1.duckdb",
          BASE.parent / "r2t_realization" / "data" / "formal_gs20_20261205"
          / "sf_0.1.duckdb"],
    1.0: [BASE / "data" / "formal_gs20_20261205" / "sf_1.duckdb",
          BASE.parent / "r2t_realization" / "data" / "formal_gs20_20261205"
          / "sf_1.duckdb"],
}


def _duckdb():
    """返回 duckdb 模块；未安装时让用例跳过。"""
    return pytest.importorskip("duckdb")


def _db_path(sf: float):
    """返回某个 SF 实际可用的库路径（规范落点优先，其次历史归档兜底）。

    规范落点（``data/tpch/sf_<SF>.duckdb``，README 第 2 步产出）不存在时，
    依次尝试历史归档位置；都没有则返回规范落点，让调用方用自己的 skip
    判据处理。
    """
    canonical = _DB_BY_SF[sf]
    if canonical.exists():
        return canonical
    for fallback in _DB_FALLBACKS.get(sf, ()):
        if fallback.exists():
            return fallback
    return canonical


def _available_sf():
    """返回本地确实存在数据库文件的 SF 列表。"""
    return [sf for sf in _DB_BY_SF if _db_path(sf).exists()]


def _connect(sf: float):
    """打开某个 SF 的 DuckDB 库（只读）。"""
    duckdb = _duckdb()
    return duckdb.connect(str(_db_path(sf)), read_only=True)


class TestPublicConstants:
    """公开常量必须与官方 dbgen 源码一致。"""

    def test_lineitems_per_order_is_seven(self):
        """`dbgen/dss.h`: O_LCNT_MAX = 7。"""
        assert MAX_LINEITEMS_PER_ORDER == 7

    def test_quantity_range(self):
        """`dbgen/dss.h`: L_QTY_MIN=1, L_QTY_MAX=50。"""
        assert MAX_QUANTITY == 50

    def test_discount_range(self):
        """`dbgen/dss.h`: L_DCNT_MIN=0, L_DCNT_MAX=10 → 0.00..0.10。"""
        assert MAX_DISCOUNT == pytest.approx(0.10)

    def test_retail_price_cap_matches_rpb_routine(self):
        """`build.c` `rpb_routine`: 90000 + 20000 + 99900 = 209900 分。"""
        assert MAX_RETAIL_PRICE_CENTS == 209900

    def test_extended_price_cap_derivation(self):
        """104950 = 209900 分 × 50 件 / 100。"""
        assert MAX_EXTENDED_PRICE == pytest.approx(104950.0)
        assert (MAX_RETAIL_PRICE_CENTS * 50) / 100 == pytest.approx(104950.0)


class TestOrderCap:
    """order cap = floor(Decimal(str(sf)) × 1500000)。"""

    @pytest.mark.parametrize("sf,expected", [
        (0.01, 15000),
        (0.1, 150000),
        (1, 1500000),
    ])
    def test_supported_scale_factors(self, sf, expected):
        assert order_cap_for_scale_factor(sf) == expected

    def test_decimal_str_avoids_binary_float_error(self):
        """`Decimal(str(0.1))` 必须精确等于 0.1，而不是二进制近似。"""
        assert Decimal(str(0.1)) == Decimal("0.1")
        assert order_cap_for_scale_factor(0.1) == 150000

    def test_rejects_non_positive_scale_factor(self):
        with pytest.raises(ValueError):
            order_cap_for_scale_factor(0)
        with pytest.raises(ValueError):
            order_cap_for_scale_factor(-1)


class TestDeriveQueryDomain:
    """`derive_query_domain` 的公开 GS 推导。"""

    def test_q12_gs_is_seven(self):
        """Q12 只发布 order 级计数（ψ≡1），每 order ≤ 7 lineitem → GS=7。"""
        for sf in SUPPORTED_SCALE_FACTORS:
            d = derive_query_domain(12, sf)
            assert d.max_psi == 1.0
            assert d.max_join_rows_per_entity == 7
            assert d.global_sensitivity == 7

    def test_q12_is_count_semantics(self):
        d = derive_query_domain(12, 1.0)
        assert d.is_count_semantics

    @pytest.mark.parametrize("qid", [3, 5, 10])
    def test_amount_queries_psi_is_104950(self, qid):
        """金额 SUM 语义：单行 ψ 上界 104950。"""
        d = derive_query_domain(qid, 1.0)
        assert d.max_psi == pytest.approx(104950.0)
        assert not d.is_count_semantics

    @pytest.mark.parametrize("qid", [3, 5, 10])
    def test_amount_queries_gs_is_psi_times_7_times_order_cap(self, qid):
        """GS = max_psi × 7 × order_cap。"""
        d = derive_query_domain(qid, 0.1)
        assert d.max_join_rows_per_entity == 7 * d.order_cap
        assert d.global_sensitivity == pytest.approx(
            104950.0 * 7 * d.order_cap)

    def test_gs_uses_order_cap_not_orders_per_cust(self):
        """绝不能用 ORDERS_PER_CUST=10 当硬度数。

        公开的 order cap 随 SF 变化（15000 / 150000 / 1500000），
        而 `ORDERS_PER_CUST` 是一个与 SF 无关的常数 10。
        """
        caps = {derive_query_domain(3, sf).max_join_rows_per_entity
                for sf in SUPPORTED_SCALE_FACTORS}
        # 若错误地使用常数 10，三种 SF 会得到同一个值。
        assert len(caps) == len(SUPPORTED_SCALE_FACTORS)
        assert caps != {7 * 10}

        # 显式检查：每实体行数上界里含公开的 order cap。
        d = derive_query_domain(3, 1.0)
        assert d.order_cap == 1_500_000
        assert d.max_join_rows_per_entity == 7 * 1_500_000

    def test_q5_customer_and_supplier_are_separate(self):
        """Q5 的 customer / supplier 分开说明，取最大值而非相加。"""
        d = derive_query_domain(5, 0.1)
        assert d.protected_entities == ('customer', 'supplier')
        assert d.entity_order_caps == {'customer': 150000, 'supplier': 150000}
        # 分开列出，但 GS 用两者的最大值（不是相加）。
        assert d.max_join_rows_per_entity == 7 * 150000

    def test_q3_and_q10_protect_customer_only(self):
        for qid in (3, 10):
            d = derive_query_domain(qid, 0.1)
            assert d.protected_entities == ('customer',)
            assert set(d.entity_order_caps) == {'customer'}

    def test_neighbor_model_is_delete_entity_cascade(self):
        for qid in (3, 5, 10, 12):
            d = derive_query_domain(qid, 1.0)
            assert d.neighbor_model == NEIGHBOR_MODEL_DELETE_CASCADE

    def test_to_dict_is_json_serializable(self):
        import json
        d = derive_query_domain(5, 0.1)
        payload = d.to_dict()
        assert json.loads(json.dumps(payload)) == payload
        assert payload['global_sensitivity'] == pytest.approx(
            104950.0 * 7 * 150000)
        assert payload['entity_order_caps'] == {'customer': 150000,
                                                'supplier': 150000}

    def test_unknown_qid_raises(self):
        with pytest.raises(ValueError):
            derive_query_domain(99, 1.0)

    def test_unsupported_scale_factor_raises(self):
        with pytest.raises(ValueError):
            derive_query_domain(3, 10.0)

    def test_query_domain_rejects_bad_neighbor_model(self):
        with pytest.raises(ValueError):
            QueryDomain(qid=3, scale_factor=1.0, neighbor_model='nope',
                        max_psi=1.0, max_join_rows_per_entity=1, order_cap=1,
                        max_lineitems_per_order=7, max_entity_order_cap=1,
                        entity_order_caps={'customer': 1},
                        protected_entities=('customer',),
                        max_total_lineitems=7, max_total_orders=1)


class TestValidateOnRealDatabase:
    """对官方 dbgen 生成的完整库做校验。"""

    @pytest.mark.parametrize("qid", [3, 5, 10, 12])
    def test_valid_database_passes(self, qid):
        """合法库应通过校验并返回 ok=True 的诊断。"""
        sfs = _available_sf()
        if not sfs:
            pytest.skip("本地没有官方 dbgen 生成的 DuckDB 库")
        sf = sfs[0]
        con = _connect(sf)
        try:
            d = derive_query_domain(qid, sf)
            diagnostics = validate_query_domain(con, d)
            assert diagnostics['ok'] is True
            assert diagnostics['violations'] == []
            assert all(diagnostics['checks'].values())
            assert diagnostics['observed']['orders_rows'] > 0
        finally:
            con.close()

    @pytest.mark.parametrize("sf", [0.01, 0.1, 1.0])
    def test_all_available_databases_pass(self, sf):
        if sf not in _available_sf():
            pytest.skip(f"本地没有 SF={sf} 的库")
        con = _connect(sf)
        try:
            for qid in (3, 5, 10, 12):
                d = derive_query_domain(qid, sf)
                assert validate_query_domain(con, d)['ok']
        finally:
            con.close()

    def test_orders_row_count_observed_matches_public_cap(self):
        """观测到的 orders 行数不得超过公开 cap。"""
        sfs = _available_sf()
        if not sfs:
            pytest.skip("本地没有官方 dbgen 生成的 DuckDB 库")
        sf = sfs[0]
        con = _connect(sf)
        try:
            d = derive_query_domain(3, sf)
            diagnostics = validate_query_domain(con, d)
            assert diagnostics['observed']['orders_rows'] <= d.order_cap
            assert diagnostics['observed']['max_lineitems_per_order'] <= 7
            assert diagnostics['observed']['lineitem_rows'] <= d.max_total_lineitems
        finally:
            con.close()

    def test_q5_entity_order_cap_is_respected(self):
        """Q5：每 customer / supplier 关联的 order 行数不超过公开 cap。"""
        sfs = _available_sf()
        if not sfs:
            pytest.skip("本地没有官方 dbgen 生成的 DuckDB 库")
        sf = sfs[0]
        con = _connect(sf)
        try:
            d = derive_query_domain(5, sf)
            diagnostics = validate_query_domain(con, d)
            per_entity = diagnostics['observed']['max_orders_per_entity']
            assert per_entity['customer'] <= d.entity_order_caps['customer']
            assert per_entity['supplier'] <= d.entity_order_caps['supplier']
        finally:
            con.close()


class TestDomainBoundsRealJoinResults:
    """公开域的上界必须**真的**覆盖真实 join 结果。

    这是 GS 有效性的核心检验：若某条查询的实测 ψ 或每实体关联行数
    超过公开上界，则推出的 GS 偏小，DP 保证不成立。
    """

    @staticmethod
    def _extract(sf: float, qid: int):
        """在真实库上执行查询并抽取 R2T 输入。"""
        from db.connector import DuckDBConnector
        from r2t.tpch_extractor import TPCHJoinExtractor

        db = DuckDBConnector(str(_db_path(sf)))
        db.connect()
        try:
            q = tpch_queries.build_queries([qid])[qid]
            extractor = TPCHJoinExtractor(db)
            return extractor.extract(
                sql=q.rewritten_sql,
                entity_columns=q.entity_columns,
                agg_column=q.agg_column,
                primary_columns=q.primary_columns,
                entity_relations=q.entity_relations,
                aggregation=q.aggregation,
            )
        finally:
            db.close()

    @staticmethod
    def _max_rows_per_entity(connections, primary_columns):
        """每个受保护实体关联的行数上界（别名重复的实体去重后只计一次）。"""
        counts: dict = {}
        for conn in connections:
            for entity in dict.fromkeys(conn[i] for i in primary_columns):
                counts[entity] = counts.get(entity, 0) + 1
        return max(counts.values()) if counts else 0

    @pytest.mark.parametrize("qid", [3, 5, 10, 12])
    def test_real_psi_respects_public_bound(self, qid):
        """实测每行 ψ 不得超过公开的 max_psi。"""
        sfs = _available_sf()
        if not sfs:
            pytest.skip("本地没有官方 dbgen 生成的 DuckDB 库")
        for sf in sfs:
            data = self._extract(sf, qid)
            if not data['num_rows']:
                continue
            d = derive_query_domain(qid, sf)
            max_psi = max(abs(v) for v in data['aggregation_values'])
            assert max_psi <= d.max_psi, (
                f"Q{qid} @ sf={sf}: 实测 max_psi={max_psi} 超过公开上界 {d.max_psi}")

    @pytest.mark.parametrize("qid", [3, 5, 10, 12])
    def test_real_rows_per_entity_respect_public_bound(self, qid):
        """实测每实体关联行数不得超过公开的 max_join_rows_per_entity。"""
        sfs = _available_sf()
        if not sfs:
            pytest.skip("本地没有官方 dbgen 生成的 DuckDB 库")
        for sf in sfs:
            data = self._extract(sf, qid)
            if not data['num_rows']:
                continue
            d = derive_query_domain(qid, sf)
            max_rows = self._max_rows_per_entity(
                data['connections'], data['primary_columns'])
            assert max_rows <= d.max_join_rows_per_entity, (
                f"Q{qid} @ sf={sf}: 实测每实体 {max_rows} 行超过公开上界 "
                f"{d.max_join_rows_per_entity}")

    @pytest.mark.parametrize("qid", [3, 5, 10, 12])
    def test_public_contribution_bounds_contract_accepts_real_data(self, qid):
        """`PublicContributionBounds` 契约能接受真实抽取的数据。

        这保证 `r2t/privacy.py` 的契约与本模块推出的 GS **口径一致**。
        """
        from r2t.privacy import PublicContributionBounds

        sfs = _available_sf()
        if not sfs:
            pytest.skip("本地没有官方 dbgen 生成的 DuckDB 库")
        sf = sfs[0]
        data = self._extract(sf, qid)
        if not data['num_rows']:
            pytest.skip("该查询在本地库上无命中行")
        d = derive_query_domain(qid, sf)
        bounds = PublicContributionBounds(
            max_psi=d.max_psi,
            max_join_rows_per_entity=d.max_join_rows_per_entity)
        assert bounds.global_sensitivity == pytest.approx(d.global_sensitivity)
        # 不抛异常即为通过。
        bounds.validate_dataset(data['connections'],
                                data['aggregation_values'],
                                data['primary_columns'])

    @pytest.mark.parametrize("qid", [3, 5, 10, 12])
    def test_engine_accepts_derived_gs(self, qid):
        """`R2TEngine` 接受本模块推出的 GS，且实测 DS 被它覆盖。"""
        from r2t.privacy import PublicContributionBounds
        from r2t.r2t_engine import R2TEngine

        sfs = _available_sf()
        if not sfs:
            pytest.skip("本地没有官方 dbgen 生成的 DuckDB 库")
        sf = sfs[0]
        data = self._extract(sf, qid)
        if not data['num_rows']:
            pytest.skip("该查询在本地库上无命中行")
        d = derive_query_domain(qid, sf)
        bounds = PublicContributionBounds(
            max_psi=d.max_psi,
            max_join_rows_per_entity=d.max_join_rows_per_entity)
        engine = R2TEngine(
            connections=data['connections'],
            aggregation_values=data['aggregation_values'],
            epsilon=0.8, beta=0.1,
            global_sensitivity=d.global_sensitivity,
            primary_column=data['primary_column'],
            primary_columns=data['primary_columns'],
            contribution_bounds=bounds)
        assert engine.global_sensitivity == pytest.approx(d.global_sensitivity)
        ds, gs = engine.compute_sensitivity()
        assert ds <= gs


class TestValidateRejectsViolations:
    """注入违规后必须抛 ValueError。"""

    def _tiny_db(self, con):
        """在库里造一份最小可用数据。"""
        con.execute("DELETE FROM lineitem")
        con.execute("DELETE FROM orders")
        con.execute("DELETE FROM supplier")
        con.execute("DELETE FROM customer")
        con.execute("DELETE FROM nation")
        con.execute("DELETE FROM region")
        con.execute(
            "INSERT INTO region VALUES (0, 'EUROPE', 'r')")
        con.execute(
            "INSERT INTO nation VALUES (0, 'GERMANY', 0, 'n')")
        con.execute(
            "INSERT INTO customer VALUES (1, 'C', 'addr', 0, 'ph', 0.0, "
            "'BUILDING', 'c')")
        con.execute(
            "INSERT INTO supplier VALUES (1, 'S', 'addr', 0, 'ph', 0.0, 's')")
        con.execute(
            "INSERT INTO orders VALUES (1, 1, 'O', 100.0, DATE '1995-01-01', "
            "'1-URGENT', 'Clerk#1', 0, 'o')")
        con.execute(
            "INSERT INTO lineitem VALUES (1, 1, 1, 1, 5.0, 1000.0, 0.0, 0.0, "
            "'N', 'O', DATE '1995-01-02', DATE '1995-01-03', "
            "DATE '1995-01-04', 'NONE', 'MAIL', 'l')")

    def _fresh(self):
        """复制一份可写的最小库（内存）。"""
        duckdb = _duckdb()
        con = duckdb.connect(":memory:")
        con.execute("""
            CREATE TABLE region(r_regionkey BIGINT, r_name VARCHAR,
                                r_comment VARCHAR);
            CREATE TABLE nation(n_nationkey BIGINT, n_name VARCHAR,
                                n_regionkey BIGINT, n_comment VARCHAR);
            CREATE TABLE customer(c_custkey BIGINT, c_name VARCHAR,
                                  c_address VARCHAR, c_nationkey BIGINT,
                                  c_phone VARCHAR, c_acctbal DOUBLE,
                                  c_mktsegment VARCHAR, c_comment VARCHAR);
            CREATE TABLE supplier(s_suppkey BIGINT, s_name VARCHAR,
                                  s_address VARCHAR, s_nationkey BIGINT,
                                  s_phone VARCHAR, s_acctbal DOUBLE,
                                  s_comment VARCHAR);
            CREATE TABLE part(p_partkey BIGINT, p_name VARCHAR,
                              p_mfgr VARCHAR, p_brand VARCHAR, p_type VARCHAR,
                              p_size INTEGER, p_container VARCHAR,
                              p_retailprice DOUBLE, p_comment VARCHAR);
            CREATE TABLE orders(o_orderkey BIGINT, o_custkey BIGINT,
                                o_orderstatus VARCHAR, o_totalprice DOUBLE,
                                o_orderdate DATE, o_orderpriority VARCHAR,
                                o_clerk VARCHAR, o_shippriority INTEGER,
                                o_comment VARCHAR);
            CREATE TABLE lineitem(l_orderkey BIGINT, l_partkey BIGINT,
                                  l_suppkey BIGINT, l_linenumber INTEGER,
                                  l_quantity DOUBLE, l_extendedprice DOUBLE,
                                  l_discount DOUBLE, l_tax DOUBLE,
                                  l_returnflag VARCHAR, l_linestatus VARCHAR,
                                  l_shipdate DATE, l_commitdate DATE,
                                  l_receiptdate DATE, l_shipinstruct VARCHAR,
                                  l_shipmode VARCHAR, l_comment VARCHAR);
        """)
        con.execute("INSERT INTO part VALUES (1, 'P', 'M', 'B', 'T', 1, 'C', "
                     "100.0, 'p')")
        return con

    def test_minimal_valid_db_passes(self):
        con = self._fresh()
        try:
            self._tiny_db(con)
            d = derive_query_domain(3, 0.01)
            diagnostics = validate_query_domain(con, d)
            assert diagnostics['ok'] is True
        finally:
            con.close()

    def test_rejects_duplicate_primary_key(self):
        con = self._fresh()
        try:
            self._tiny_db(con)
            con.execute(
                "INSERT INTO orders VALUES (1, 1, 'O', 100.0, DATE '1995-01-01', "
                "'1-URGENT', 'Clerk#1', 0, 'o')")
            with pytest.raises(ValueError, match='重复主键'):
                validate_query_domain(con, derive_query_domain(3, 0.01))
        finally:
            con.close()

    def test_rejects_orphan_foreign_key(self):
        con = self._fresh()
        try:
            self._tiny_db(con)
            con.execute(
                "INSERT INTO orders VALUES (2, 999, 'O', 100.0, "
                "DATE '1995-01-01', '1-URGENT', 'Clerk#1', 0, 'o')")
            with pytest.raises(ValueError, match='孤儿'):
                validate_query_domain(con, derive_query_domain(3, 0.01))
        finally:
            con.close()

    def test_rejects_too_many_lineitems_per_order(self):
        """每 order 的 lineitem 数超过 7 → 违反。"""
        con = self._fresh()
        try:
            self._tiny_db(con)
            for i in range(2, 10):
                con.execute(
                    "INSERT INTO lineitem VALUES (1, 1, 1, ?, 5.0, 1000.0, 0.0, "
                    "0.0, 'N', 'O', DATE '1995-01-02', DATE '1995-01-03', "
                    "DATE '1995-01-04', 'NONE', 'MAIL', 'l')", [i])
            with pytest.raises(ValueError, match='lineitem'):
                validate_query_domain(con, derive_query_domain(3, 0.01))
        finally:
            con.close()

    def test_rejects_amount_above_public_cap(self):
        """l_extendedprice 超过 104950 → 违反。"""
        con = self._fresh()
        try:
            self._tiny_db(con)
            con.execute(
                "UPDATE lineitem SET l_extendedprice = 104950.01")
            with pytest.raises(ValueError, match='extendedprice'):
                validate_query_domain(con, derive_query_domain(3, 0.01))
        finally:
            con.close()

    def test_rejects_negative_amount(self):
        con = self._fresh()
        try:
            self._tiny_db(con)
            con.execute("UPDATE lineitem SET l_extendedprice = -1.0")
            with pytest.raises(ValueError, match='extendedprice'):
                validate_query_domain(con, derive_query_domain(3, 0.01))
        finally:
            con.close()

    def test_rejects_quantity_out_of_range(self):
        con = self._fresh()
        try:
            self._tiny_db(con)
            con.execute("UPDATE lineitem SET l_quantity = 51")
            with pytest.raises(ValueError, match='l_quantity'):
                validate_query_domain(con, derive_query_domain(3, 0.01))
        finally:
            con.close()

    def test_rejects_discount_out_of_range(self):
        con = self._fresh()
        try:
            self._tiny_db(con)
            con.execute("UPDATE lineitem SET l_discount = 0.11")
            with pytest.raises(ValueError, match='l_discount'):
                validate_query_domain(con, derive_query_domain(3, 0.01))
        finally:
            con.close()

    def test_rejects_duplicate_nation_name(self):
        """public nation 关联必须唯一，否则 join 会增行。"""
        con = self._fresh()
        try:
            self._tiny_db(con)
            con.execute("INSERT INTO nation VALUES (1, 'GERMANY', 0, 'n')")
            with pytest.raises(ValueError, match='不唯一'):
                validate_query_domain(con, derive_query_domain(5, 0.01))
        finally:
            con.close()

    def test_rejects_orders_above_public_cap(self):
        """orders 行数超过公开 cap → 违反。"""
        con = self._fresh()
        try:
            self._tiny_db(con)
            d = derive_query_domain(3, 0.01)
            # 造一个比公开 cap 小的域（order_cap=1），再放 2 个 order。
            small = QueryDomain(
                qid=3, scale_factor=0.01,
                neighbor_model=NEIGHBOR_MODEL_DELETE_CASCADE,
                max_psi=1.0, max_join_rows_per_entity=7,
                order_cap=1, max_lineitems_per_order=7,
                max_entity_order_cap=1,
                entity_order_caps={'customer': 1},
                protected_entities=('customer',),
                max_total_lineitems=7, max_total_orders=1)
            con.execute(
                "INSERT INTO orders VALUES (2, 1, 'O', 100.0, DATE '1995-01-01', "
                "'1-URGENT', 'Clerk#1', 0, 'o')")
            with pytest.raises(ValueError, match='orders 行数'):
                validate_query_domain(con, small)
            assert d.order_cap == 15000
        finally:
            con.close()

    def test_rejects_customer_with_too_many_orders(self):
        """单客户关联的 order 数超过公开 entity order cap → 违反。"""
        con = self._fresh()
        try:
            self._tiny_db(con)
            con.execute(
                "INSERT INTO orders VALUES (2, 1, 'O', 100.0, DATE '1995-01-01', "
                "'1-URGENT', 'Clerk#1', 0, 'o')")
            small = QueryDomain(
                qid=3, scale_factor=0.01,
                neighbor_model=NEIGHBOR_MODEL_DELETE_CASCADE,
                max_psi=1.0, max_join_rows_per_entity=7,
                order_cap=15000, max_lineitems_per_order=7,
                max_entity_order_cap=1,
                entity_order_caps={'customer': 1},
                protected_entities=('customer',),
                max_total_lineitems=15000 * 7, max_total_orders=15000)
            with pytest.raises(ValueError, match='order'):
                validate_query_domain(con, small)
        finally:
            con.close()

    def test_validate_rejects_non_domain_object(self):
        con = self._fresh()
        try:
            with pytest.raises(ValueError, match='QueryDomain'):
                validate_query_domain(con, {'qid': 3})
        finally:
            con.close()

    def test_rejects_missing_table(self):
        """缺表时报告缺哪些表。"""
        con = self._fresh()
        try:
            con.execute("DROP TABLE lineitem")
            with pytest.raises(ValueError, match='缺少必需的表'):
                validate_query_domain(con, derive_query_domain(3, 0.01))
        finally:
            con.close()

    def test_violation_carries_diagnostics(self):
        """违规异常携带完整诊断字典。"""
        from r2t.query_domain import QueryDomainViolation
        con = self._fresh()
        try:
            self._tiny_db(con)
            con.execute("UPDATE lineitem SET l_extendedprice = 999999.0")
            with pytest.raises(QueryDomainViolation) as excinfo:
                validate_query_domain(con, derive_query_domain(3, 0.01))
            diag = excinfo.value.diagnostics
            assert diag['ok'] is False
            assert diag['violations']
            assert diag['checks']['amount_bounds'] is False
            # 仍然是 ValueError 的子类。
            assert isinstance(excinfo.value, ValueError)
        finally:
            con.close()


class TestTPCHQueryNeighborModel:
    """给 `TPCHQuery` 增加 `neighbor_model` 不得破坏现有 API。"""

    def test_default_neighbor_model(self):
        for qid in tpch_queries.DEFAULT_QIDS:
            q = tpch_queries.build_queries([qid])[qid]
            assert q.neighbor_model == NEIGHBOR_MODEL_DELETE_CASCADE

    def test_existing_fields_unchanged(self):
        """既有字段与既有行为不受影响。"""
        q = tpch_queries.build_queries([5])[5]
        assert q.primary_columns == ('c_custkey', 's_suppkey')
        assert q.primary_relations == ('customer', 'supplier')
        assert q.aggregation == 'SUM'
        assert 'group by' not in q.rewritten_sql.lower()

    def test_neighbor_model_matches_query_domain(self):
        """查询声明的邻接模型必须与公开域模块一致。"""
        from r2t.query_domain import derive_query_domain
        for qid in tpch_queries.DEFAULT_QIDS:
            q = tpch_queries.build_queries([qid])[qid]
            d = derive_query_domain(qid, 1.0)
            assert q.neighbor_model == d.neighbor_model
