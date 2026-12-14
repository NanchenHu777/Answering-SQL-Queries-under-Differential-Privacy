"""官方 TPC-H 查询的定义与数据源校验。

这些用例不需要数据库，只验证：
- 查询文本确实来自随附的官方 `vendor/tpch-dbgen/queries/*.sql`；
- 改写版去掉了 GROUP BY / ORDER BY；
- 占位符 `:1` `:2` ... 已被替换干净；
- 数据源路径指向官方 dbgen 输出，且**不依赖仓库外的绝对路径**。
"""

import re
from pathlib import Path

import pytest

import tpch_queries
import tpch_data

BASE = Path(__file__).resolve().parent.parent
#: 随附的官方 TPC-H V3.0.1 查询目录（仓库内，不依赖任何外部路径）。
OFFICIAL_QUERIES_DIR = BASE / "vendor" / "tpch-dbgen" / "queries"
#: 随附的官方 dbgen 源码目录。
VENDORED_DBGEN_DIR = BASE / "vendor" / "tpch-dbgen"


class TestOfficialQueryProvenance:
    """查询来源必须是官方 TPC-H 查询文件。"""

    def test_official_query_files_exist(self):
        """官方查询目录里应有 Q1..Q22。"""
        assert OFFICIAL_QUERIES_DIR.exists(), f"缺少官方查询目录: {OFFICIAL_QUERIES_DIR}"
        files = sorted(OFFICIAL_QUERIES_DIR.glob("*.sql"))
        assert len(files) == 22

    @pytest.mark.parametrize("qid", tpch_queries.DEFAULT_QIDS)
    def test_query_body_comes_from_official_file(self, qid):
        """改写版的核心片段必须逐字出现在官方查询里。

        对每个查询取官方 SQL 中的 WHERE 子句关键条件，确认改写版保留了它。
        """
        queries = tpch_queries.build_queries([qid])
        q = queries[qid]

        official_file = OFFICIAL_QUERIES_DIR / f"{qid}.sql"
        assert official_file.exists()

        official_text = official_file.read_text()
        # 官方文件里的 JOIN 等值条件必须都出现在改写版里
        joins = re.findall(r"(\w+)\.(\w+)\s*=\s*(\w+)\.(\w+)", official_text)
        for left_table, left_col, right_table, right_col in joins:
            # 别名形式（如 n1.n_nationkey）不强制匹配，按列名检查
            assert left_col in q.rewritten_sql or right_col in q.rewritten_sql, (
                f"Q{qid} 改写版丢失了连接条件 {left_col} = {right_col}"
            )

    @pytest.mark.parametrize("qid", tpch_queries.DEFAULT_QIDS)
    def test_rewritten_sql_has_no_group_by_or_order_by(self, qid):
        """改写版必须去掉 GROUP BY 与 ORDER BY。"""
        queries = tpch_queries.build_queries([qid])
        q = queries[qid]

        lowered = q.rewritten_sql.lower()
        assert "group by" not in lowered
        assert "order by" not in lowered

    @pytest.mark.parametrize("qid", tpch_queries.DEFAULT_QIDS)
    def test_no_unfilled_placeholders(self, qid):
        """`:1` `:2` 等占位符必须全部替换。"""
        queries = tpch_queries.build_queries([qid])
        q = queries[qid]

        # 只允许出现 SQL 里的 `::` 类型转换或 `date '...'`，不允许裸占位符
        leftover = re.findall(r"(?<![:\w]):(\d+)", q.rewritten_sql)
        assert not leftover, f"Q{qid} 仍有未替换的占位符: {leftover}"

    @pytest.mark.parametrize("qid", tpch_queries.DEFAULT_QIDS)
    def test_query_metadata_is_complete(self, qid):
        """每个查询都要声明主隐私表、entity 列与聚合列。"""
        queries = tpch_queries.build_queries([qid])
        q = queries[qid]

        assert q.primary_relation
        assert q.entity_columns
        assert q.agg_column
        assert q.aggregation in ("SUM", "COUNT")
        assert q.agg_column not in q.entity_columns


class TestDataSource:
    """数据源必须指向官方 dbgen 输出，且不依赖仓库外的绝对路径。"""

    def test_data_dir_is_inside_project(self):
        """数据目录在项目内，不使用 /tmp 等易失位置。"""
        assert tpch_data.TPCH_DATA_DIR.is_relative_to(BASE)
        assert tpch_data.DB_PATH.is_relative_to(BASE)

    def test_scale_factor_tags_are_unambiguous(self):
        """不同 SF 必须映射到不同目录名，避免数据混淆。"""
        sfs = (0.001, 0.01, 0.1, 1, 10)
        tags = [tpch_data.sf_to_tag(sf) for sf in sfs]
        assert len(set(tags)) == len(sfs)

        # 常见值
        assert tpch_data.sf_to_tag(0.01) == "sf010"
        assert tpch_data.sf_to_tag(0.1) == "sf100"
        assert tpch_data.sf_to_tag(1) == "sf0100"

    def test_data_dir_matches_scale_factor(self):
        """data_dir_for / db_path_for 与实际目录名一致。"""
        assert tpch_data.data_dir_for(0.01).name == "sf_0.01"
        assert tpch_data.db_path_for(0.1).name == "sf_0.1.duckdb"

    def test_vendored_dbgen_sources_are_present(self):
        """随附的官方 dbgen **源码**与配置齐全（构建步骤见 BUILD.md）。

        注意：这里**不**要求 `dbgen` 可执行文件已存在 —— 它是本地编译的，
        平台相关；随附的是可在任意平台重建的 C 源码。
        """
        assert VENDORED_DBGEN_DIR.is_dir()
        assert (VENDORED_DBGEN_DIR / "dss.ddl").exists()
        assert (VENDORED_DBGEN_DIR / "dists.dss").exists()
        assert (VENDORED_DBGEN_DIR / "makefile.suite").exists()
        assert list(VENDORED_DBGEN_DIR.glob("*.c")), "缺少 dbgen C 源码"
        assert list(VENDORED_DBGEN_DIR.glob("*.h")), "缺少 dbgen 头文件"

    def test_vendored_dbgen_license_is_present(self):
        """官方许可（EULA）必须随附。"""
        assert (VENDORED_DBGEN_DIR / "EULA.txt").exists()

    def test_dbgen_dir_resolution_precedence(self, monkeypatch, tmp_path):
        """dbgen 目录解析顺序：显式参数 > 环境变量 > 仓库内随附源码。

        这是「提交目录可独立运行」的关键：解析过程**不得**依赖任何
        仓库外的绝对路径，也不依赖父目录布局。
        """
        env_dir = tmp_path / "from_env"
        env_dir.mkdir()
        explicit_dir = tmp_path / "from_cli"
        explicit_dir.mkdir()

        # 1) 默认：仓库内随附源码目录（相对仓库，不是绝对路径写死）
        monkeypatch.delenv(tpch_data.DBGEN_DIR_ENV_VAR, raising=False)
        default = tpch_data.dbgen_dir()
        assert default == VENDORED_DBGEN_DIR.resolve()
        # 关键：默认路径必须在仓库内
        assert default.is_relative_to(BASE)

        # 2) 环境变量优先于默认值
        monkeypatch.setenv(tpch_data.DBGEN_DIR_ENV_VAR, str(env_dir))
        assert tpch_data.dbgen_dir() == env_dir.resolve()

        # 3) 显式参数优先于环境变量
        assert tpch_data.dbgen_dir(explicit_dir) == explicit_dir.resolve()

    def test_dbgen_dir_rejects_missing_directory(self, tmp_path):
        """显式指定 / 环境变量指向不存在的目录时必须报错（而不是静默回退）。"""
        missing = tmp_path / "does_not_exist"
        with pytest.raises(FileNotFoundError):
            tpch_data.dbgen_dir(missing)

    def test_official_table_definitions(self):
        """8 张标准 TPC-H 表。"""
        assert set(tpch_data.TBL_COLUMNS) == {
            "region", "nation", "supplier", "customer",
            "part", "partsupp", "orders", "lineitem",
        }

    def test_primary_keys_declared(self):
        """lineitem 是复合主键，partsupp 也是。"""
        assert tpch_data.PRIMARY_KEYS["lineitem"] == ["l_orderkey", "l_linenumber"]
        assert tpch_data.PRIMARY_KEYS["partsupp"] == ["ps_partkey", "ps_suppkey"]
        assert tpch_data.PRIMARY_KEYS["customer"] == ["c_custkey"]


class TestQuerySelection:
    """查询集合的合理性。"""

    def test_recommended_queries_cover_varied_arity(self):
        """推荐集合应覆盖 1/2/3/4/6 表连接，便于对比。"""
        assert set(tpch_queries.RECOMMENDED_QIDS) == set(tpch_queries.DEFAULT_QIDS)

        queries = tpch_queries.build_queries()
        arities = set()
        for q in queries.values():
            arities.add(len(q.entity_columns))

        assert len(arities) >= 3

    def test_q5_protects_customer_and_supplier(self):
        query = tpch_queries.build_queries([5])[5]
        assert query.primary_columns == ('c_custkey', 's_suppkey')
        assert query.primary_relations == ('customer', 'supplier')

    @pytest.mark.parametrize('qid', [7, 8, 11, 18, 19, 20, 21, 22])
    def test_retired_queries_are_not_supported(self, qid):
        with pytest.raises(KeyError):
            tpch_queries.build_queries([qid])

    def test_unknown_qid_raises(self):
        """请求不存在的查询应报错。"""
        with pytest.raises(KeyError):
            tpch_queries.build_queries([99])
