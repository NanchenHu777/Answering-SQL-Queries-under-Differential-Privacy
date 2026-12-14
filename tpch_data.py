"""
TPC-H 数据装载模块

数据来源
--------
**唯一数据源**：TPC-H V3.0.1 官方 `dbgen` 生成的 `.tbl` 文件，
默认位于 `data/tpch/sf_<SF>/`（DuckDB 库落在 `data/tpch/sf_<SF>.duckdb`，
与三个实验脚本的默认查找路径一致）。

官方 dbgen 的定位（独立可运行的解析顺序）
------------------------------------------
本仓库**不依赖**任何仓库外的绝对路径。`dbgen` 可执行文件按下列顺序查找：

1. **命令行 `--dbgen-dir`**（显式指定，最高优先级）；
2. **环境变量 `TPCH_DBGEN_DIR`**（推荐用于 CI / 批量运行）；
3. **仓库内随附的源码** `vendor/tpch-dbgen/`（含 C 源码、`dss.ddl`、
   `dists.dss`、官方 `queries/` 与 `EULA.txt`）——
   需要先在本机编译出 `dbgen` 可执行文件，见 `vendor/tpch-dbgen/BUILD.md`。

生成方式（可复现）：

    cd data/tpch/sf_0.01
    DSS_PATH=$PWD DSS_CONFIG=$PWD /path/to/dbgen -vf -s 0.01

说明：`dbgen` 的 `DSS_CONFIG` 环境变量是**目录**（不是文件），
`DSS_PATH` 是 `.tbl` 输出目录，两者都必须指向本目录。
通常不必手工调用：`python tpch_data.py --sf <SF>` 会自动完成这一步。

表结构：8 张标准 TPC-H 表，`.tbl` 以 `|` 分隔、末尾多一个 `|`。
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# 项目根目录（submission_code/）
BASE_DIR = Path(__file__).resolve().parent

# 默认的 scale factor
DEFAULT_SCALE_FACTOR = 0.01

# 官方 dbgen 生成的数据目录（默认 SF=0.01 -> data/tpch/sf_0.01/）
TPCH_DATA_DIR = BASE_DIR / "data" / "tpch" / "sf_0.01"

#: DuckDB 库的规范位置：``data/tpch/``。README 第 1 步与三个实验脚本
#: 的默认查找路径都指向这里，因此按 README 从零跑不需要任何额外参数。
DB_DIR = BASE_DIR / "data" / "tpch"

# DuckDB 数据库文件（由 .tbl 装载而成）
DB_PATH = DB_DIR / "sf_0.01.duckdb"

#: 环境变量名：指向**已构建好**的官方 dbgen 目录（含 `dbgen` 可执行文件、
#: `dss.ddl` 与 `dists.dss`）。例如：
#:     export TPCH_DBGEN_DIR=/opt/tp-h/TPC-H\ V3.0.1/dbgen
DBGEN_DIR_ENV_VAR = "TPCH_DBGEN_DIR"

#: 仓库内随附的官方 dbgen **源码**目录（不含二进制，需自行编译）。
VENDORED_DBGEN_DIR = BASE_DIR / "vendor" / "tpch-dbgen"


def _resolve_dbgen_dir(explicit: Optional[Path] = None) -> Path:
    """解析官方 dbgen 目录。

    优先级（自高而低）：

    1. `explicit`（命令行 ``--dbgen-dir``）；
    2. 环境变量 ``TPCH_DBGEN_DIR``；
    3. 仓库内随附源码目录 ``vendor/tpch-dbgen``。

    任何一级都不会写入仓库外的绝对路径默认值——第 3 级是**相对仓库**的
    路径，因此本模块可以在任意机器、任意目录独立运行。

    Args:
        explicit: 显式指定的 dbgen 目录（命令行参数）

    Returns:
        dbgen 目录路径（不保证已构建，只是解析结果）

    Raises:
        FileNotFoundError: 显式指定或环境变量指定的目录不存在。
    """
    if explicit is not None:
        candidate = Path(explicit).expanduser().resolve()
        if not candidate.is_dir():
            raise FileNotFoundError(f"指定的 dbgen 目录不存在: {candidate}")
        return candidate

    env_value = os.environ.get(DBGEN_DIR_ENV_VAR)
    if env_value:
        candidate = Path(env_value).expanduser().resolve()
        if not candidate.is_dir():
            raise FileNotFoundError(
                f"环境变量 {DBGEN_DIR_ENV_VAR} 指向的目录不存在: {candidate}")
        return candidate

    return VENDORED_DBGEN_DIR.resolve()


def dbgen_dir(explicit: Optional[Path] = None) -> Path:
    """返回当前生效的官方 dbgen 目录。

    这是一个**函数**而不是模块常量：`TPCH_DBGEN_DIR` 可能在导入之后
    才被设置（测试、CI），常量会在导入时冻结旧值。

    Args:
        explicit: 显式指定的 dbgen 目录（命令行参数）

    Returns:
        dbgen 目录路径
    """
    return _resolve_dbgen_dir(explicit)


#: 兼容常量：**默认**（无环境变量、无显式参数）时生效的 dbgen 目录。
#: 指向仓库内随附源码目录，因此不含任何仓库外的绝对路径。
DBGEN_DIR = VENDORED_DBGEN_DIR.resolve()

# .tbl 列定义（与 TPC-H V3.0.1 dbgen 的 dists.dss / 表结构一致）
TBL_COLUMNS: Dict[str, Dict[str, str]] = {
    "region": {
        "r_regionkey": "BIGINT", "r_name": "VARCHAR", "r_comment": "VARCHAR",
    },
    "nation": {
        "n_nationkey": "BIGINT", "n_name": "VARCHAR", "n_regionkey": "BIGINT",
        "n_comment": "VARCHAR",
    },
    "supplier": {
        "s_suppkey": "BIGINT", "s_name": "VARCHAR", "s_address": "VARCHAR",
        "s_nationkey": "BIGINT", "s_phone": "VARCHAR", "s_acctbal": "DOUBLE",
        "s_comment": "VARCHAR",
    },
    "customer": {
        "c_custkey": "BIGINT", "c_name": "VARCHAR", "c_address": "VARCHAR",
        "c_nationkey": "BIGINT", "c_phone": "VARCHAR", "c_acctbal": "DOUBLE",
        "c_mktsegment": "VARCHAR", "c_comment": "VARCHAR",
    },
    "part": {
        "p_partkey": "BIGINT", "p_name": "VARCHAR", "p_mfgr": "VARCHAR",
        "p_brand": "VARCHAR", "p_type": "VARCHAR", "p_size": "INTEGER",
        "p_container": "VARCHAR", "p_retailprice": "DOUBLE", "p_comment": "VARCHAR",
    },
    "partsupp": {
        "ps_partkey": "BIGINT", "ps_suppkey": "BIGINT", "ps_availqty": "INTEGER",
        "ps_supplycost": "DOUBLE", "ps_comment": "VARCHAR",
    },
    "orders": {
        "o_orderkey": "BIGINT", "o_custkey": "BIGINT", "o_orderstatus": "VARCHAR",
        "o_totalprice": "DOUBLE", "o_orderdate": "DATE", "o_orderpriority": "VARCHAR",
        "o_clerk": "VARCHAR", "o_shippriority": "INTEGER", "o_comment": "VARCHAR",
    },
    "lineitem": {
        "l_orderkey": "BIGINT", "l_partkey": "BIGINT", "l_suppkey": "BIGINT",
        "l_linenumber": "INTEGER", "l_quantity": "DOUBLE",
        "l_extendedprice": "DOUBLE", "l_discount": "DOUBLE", "l_tax": "DOUBLE",
        "l_returnflag": "VARCHAR", "l_linestatus": "VARCHAR",
        "l_shipdate": "DATE", "l_commitdate": "DATE",
        "l_receiptdate": "DATE", "l_shipinstruct": "VARCHAR",
        "l_shipmode": "VARCHAR", "l_comment": "VARCHAR",
    },
}

# 常用表的主键列（R2T 的 entity 抽取用）
PRIMARY_KEYS: Dict[str, List[str]] = {
    "region": ["r_regionkey"],
    "nation": ["n_nationkey"],
    "supplier": ["s_suppkey"],
    "customer": ["c_custkey"],
    "part": ["p_partkey"],
    "partsupp": ["ps_partkey", "ps_suppkey"],
    "orders": ["o_orderkey"],
    "lineitem": ["l_orderkey", "l_linenumber"],
}


def sf_to_tag(scale_factor: float) -> str:
    """
    把 scale factor 转成目录/文件名用的短标签（固定 3 位小数）。

    0.01  -> "sf001"    0.1   -> "sf010"
    0.001 -> "sf0001"   1     -> "sf100"
    10    -> "sf1000"

    规则：SF 写成 "0." + 3 位小数 + 额外位；≥1 时小数部分补 0。
    这样 0.1 -> "010"、1 -> "100"，不会撞名。
    """
    sf = float(scale_factor)
    if sf >= 1:
        # 1 -> "100", 10 -> "1000"
        return f"sf{int(round(sf * 100)):04d}"

    # 小于 1：取 3 位小数，去掉小数点
    frac = f"{sf:.3f}".split(".")[1]      # 0.01 -> "010", 0.1 -> "100"
    return f"sf{frac}"


def sf_label(scale_factor: float) -> str:
    """规范的 SF 文件名标签，与实验脚本的 ``sf_<x>.duckdb`` 完全一致。

    0.01 -> "0.01", 0.1 -> "0.1", 1 -> "1"
    """
    sf = float(scale_factor)
    if sf == int(sf):
        return str(int(sf))
    return f"{sf:g}"


def data_dir_for(scale_factor: float) -> Path:
    """某个 scale factor 对应的 `.tbl` 目录（``data/tpch/sf_<x>/``）"""
    return DB_DIR / f"sf_{sf_label(scale_factor)}"


def db_path_for(scale_factor: float) -> Path:
    """某个 scale factor 对应的 DuckDB 文件（``data/tpch/sf_<x>.duckdb``）"""
    return DB_DIR / f"sf_{sf_label(scale_factor)}.duckdb"


def generate_data(scale_factor: float = 0.01,
                  output_dir: Optional[Path] = None,
                  dbgen_root: Optional[Path] = None) -> Path:
    """
    用官方 dbgen 生成 TPC-H 数据。

    Args:
        scale_factor: TPC-H scale factor（0.01 / 0.1 / 1 ...）
        output_dir: 输出目录；默认 `data/tpch/sf_<SF>`（按 SF 命名）
        dbgen_root: 官方 dbgen 目录；默认按
            `--dbgen-dir` > `TPCH_DBGEN_DIR` > `vendor/tpch-dbgen` 的顺序解析

    Returns:
        输出目录路径

    Raises:
        FileNotFoundError: dbgen 可执行文件或 `dss.ddl` / `dists.dss` 不存在。
    """
    import shutil
    import subprocess

    root = dbgen_dir(dbgen_root)

    out_dir = Path(output_dir) if output_dir else data_dir_for(scale_factor)
    out_dir.mkdir(parents=True, exist_ok=True)

    dbgen = root / "dbgen"
    if not dbgen.exists():
        raise FileNotFoundError(
            f"未找到官方 dbgen 可执行文件: {dbgen}\n"
            f"请先构建它（见 vendor/tpch-dbgen/BUILD.md），"
            f"或用 --dbgen-dir / 环境变量 {DBGEN_DIR_ENV_VAR} 指向已构建的官方 dbgen 目录。")

    # dbgen 需要在含 dss.ddl / dists.dss 的目录里运行
    for cfg in ("dss.ddl", "dists.dss"):
        src = root / cfg
        if not src.exists():
            raise FileNotFoundError(f"官方 dbgen 目录缺少配置文件: {src}")
        dst = out_dir / cfg
        if not dst.exists():
            shutil.copy2(src, dst)

    env = dict(os.environ)
    env["DSS_PATH"] = str(out_dir.resolve())
    env["DSS_CONFIG"] = str(out_dir.resolve())

    cmd = [str(dbgen), "-vf", "-s", str(scale_factor)]
    logger.info("运行 dbgen: %s (cwd=%s)", " ".join(cmd), out_dir)
    subprocess.run(cmd, cwd=str(out_dir), env=env, check=True)

    return out_dir


def data_available(scale_factor: Optional[float] = None) -> bool:
    """检查官方 `.tbl` 数据是否齐全

    Args:
        scale_factor: 不传则检查默认的 SF=0.01
    """
    data_dir = data_dir_for(scale_factor) if scale_factor is not None else TPCH_DATA_DIR
    if not data_dir.exists():
        return False
    return all((data_dir / f"{t}.tbl").exists() for t in TBL_COLUMNS)


def load_tpch_to_database(force_reload: bool = False,
                          data_dir: Optional[Path] = None,
                          db_path: Optional[Path] = None,
                          scale_factor: Optional[float] = None) -> str:
    """
    用 DuckDB 装载官方 `.tbl` 数据。

    Args:
        force_reload: 是否强制重新装载
        data_dir: `.tbl` 所在目录；默认按 scale_factor 推导
        db_path: DuckDB 文件路径；默认按 scale_factor 推导
        scale_factor: TPC-H scale factor

    Returns:
        DuckDB 文件路径
    """
    from db.connector import DuckDBConnector

    src_dir = Path(data_dir) if data_dir else (
        data_dir_for(scale_factor) if scale_factor is not None else TPCH_DATA_DIR)
    out_db = Path(db_path) if db_path else (
        db_path_for(scale_factor) if scale_factor is not None else DB_PATH)

    missing = [t for t in TBL_COLUMNS if not (src_dir / f"{t}.tbl").exists()]
    if missing:
        raise FileNotFoundError(
            f"缺少官方 TPC-H 数据文件: {missing}（应在 {src_dir}）。"
            f"请先运行 `python tpch_data.py --sf <scale factor>` 生成。")

    db = DuckDBConnector(str(out_db))

    if out_db.exists() and not force_reload:
        db.connect()
        try:
            n = db.execute_query("SELECT COUNT(*) FROM lineitem")[0][0]
            if n and n > 0:
                logger.info("复用已有数据库 %s (lineitem=%d 行)", out_db, n)
                db.close()
                return str(out_db)
        except Exception:
            pass
        db.close()

    out_db.unlink(missing_ok=True)
    out_db.parent.mkdir(parents=True, exist_ok=True)
    db.connect()

    logger.info("装载官方 TPC-H 数据: %s -> %s", src_dir, out_db)
    for table, columns in TBL_COLUMNS.items():
        tbl_file = src_dir / f"{table}.tbl"
        db.execute_query(
            f"CREATE OR REPLACE TABLE {table} AS "
            f"SELECT * FROM read_csv('{tbl_file}', delim='|', header=false, "
            f"columns={columns})"
        )
        count = db.execute_query(f"SELECT COUNT(*) FROM {table}")[0][0]
        logger.info("  %-9s %7d 行", table, count)

    db.close()
    return str(out_db)


def table_row_counts(db_path: Optional[Path] = None) -> Dict[str, int]:
    """返回各表的行数，用于确认数据规模"""
    from db.connector import DuckDBConnector

    path = str(Path(db_path) if db_path else DB_PATH)
    db = DuckDBConnector(path)
    db.connect()
    try:
        return {t: db.execute_query(f"SELECT COUNT(*) FROM {t}")[0][0]
                for t in TBL_COLUMNS}
    finally:
        db.close()


def _dbgen_dir_help() -> str:
    """`--dbgen-dir` 的帮助文本（含解析顺序说明）。"""
    return (
        "官方 dbgen 目录（含 dbgen 可执行文件、dss.ddl、dists.dss）。"
        "不指定时依次尝试：环境变量 TPCH_DBGEN_DIR、"
        "仓库内 vendor/tpch-dbgen（需先自行编译）。"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="用官方 dbgen 生成 TPC-H 数据并装载到 DuckDB")
    parser.add_argument("--sf", type=float, default=0.01,
                        help="TPC-H scale factor（0.01 / 0.1 / 1 ...）")
    parser.add_argument("--db-path", type=Path, default=None,
                        help="输出 DuckDB 文件；省略时使用 data/ 下的默认名称")
    parser.add_argument("--reload", action="store_true",
                        help="强制重新装载（默认复用已有数据库）")
    parser.add_argument("--dbgen-dir", type=Path, default=None,
                        help=_dbgen_dir_help())
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    print(f"=== TPC-H SF={args.sf} (.tbl 目录 {data_dir_for(args.sf)}) ===")

    if not data_available(args.sf):
        print(f"官方数据不存在，开始用 dbgen 生成 SF={args.sf} ...")
        generate_data(args.sf, dbgen_root=args.dbgen_dir)

    path = load_tpch_to_database(force_reload=args.reload,
                                 scale_factor=args.sf, db_path=args.db_path)
    print(f"\n✓ 数据库: {path}")
    print(f"  默认位置即实验脚本的查找路径（{db_path_for(args.sf)}），可直接跑第 2 步。")
    for table, n in table_row_counts(Path(path)).items():
        print(f"  {table:<10} {n:>8} 行")
