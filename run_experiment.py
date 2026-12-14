#!/usr/bin/env python3
"""
规范实验脚本：SF × 查询 × ε 矩阵

按论文的实验规范跑一遍，把结果**结构化记录**下来（JSON + Markdown 报告）。

实验规范（对齐论文 Section 10.1）
---------------------------------
- GS = 2^20（本项目固定公开参数，默认值；与数据无关）
  ⚠️ 论文取 GS = 10^6（`PAPER_GS`），复现论文时用 `--gs 1000000` 显式指定。
- β = 0.1
- ε 取一组值，做隐私 ↔ 精度的权衡曲线
- 每条查询重复跑 N 次（默认 100），**剔除最好 / 最差各 20 次**，
  统计剩余 60 次的平均误差（论文做法）
- 同时记录：DS、DS/精确值（信噪比）、论文 Theorem 5.1 误差上界、
  选中 τ、LP 数、耗时

输出
----
- `results/experiments/<tag>_results.json`   原始数据
- `results/experiments/<tag>_report.md`      Markdown 报告

用法
----
    python run_experiment.py --sf 0.05
    python run_experiment.py --sf 0.05 --qids 3 10 12
    python run_experiment.py --sf 0.05 --epsilons 0.8 5 20 100
    python run_experiment.py --sf 0.05 --runs 20 --no-resample
    python run_experiment.py --sf 0.05 --gs 1000000   # 复现论文 GS
"""

import argparse
import json
import logging
import platform
import random
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

import tpch_queries
import tpch_data
from db.connector import DuckDBConnector
from evaluation.accuracy import json_safe
from r2t.tpch_extractor import TPCHJoinExtractor
from r2t.r2t_engine import R2TEngine
from r2t.paper_settings import (
    DEFAULT_GS,
    PAPER_GS,
    PAPER_BETA,
    PAPER_NUM_RESAMPLES,
    PAPER_TRIM_TOP,
    PAPER_TRIM_BOTTOM,
    tau_count,
    theorem51_constant,
)

logger = logging.getLogger("r2t.experiment")

RESULTS_DIR = BASE / "results" / "experiments"

# 隐私实体配置统一由 tpch_queries.TPCHQuery 提供。


# ---------------------------------------------------------------------------
# 数据准备
# ---------------------------------------------------------------------------

def prepare_database(sf: float, force_reload: bool = False,
                     dbgen_dir: Optional[Path] = None) -> str:
    """确保 SF 对应的数据存在并已装进 DuckDB，返回数据库路径"""
    if not tpch_data.data_available(sf):
        print(f"[data] 生成官方 TPC-H 数据 (SF={sf}) ...")
        tpch_data.generate_data(sf, dbgen_root=dbgen_dir)

    db_path = tpch_data.load_tpch_to_database(force_reload=force_reload,
                                             scale_factor=sf)
    return db_path


# ---------------------------------------------------------------------------
# 单条查询的抽取（只做一次，供所有 ε / 所有重复复用）
# ---------------------------------------------------------------------------

def extract_query_data(db, qid: int, aggregation: Optional[str] = None) -> Optional[Dict]:
    """执行官方查询改写版，抽出 connections / ψ / 主表列

    Args:
        aggregation: 'SUM'（用查询自身的聚合表达式）或 'COUNT'（ψ≡1，只数行数）。
            论文 Table 5 报的是【行数】而非金额，所以要复现论文需用 'COUNT'。
    """
    q = tpch_queries.build_queries([qid])[qid]

    extractor = TPCHJoinExtractor(db)
    data = extractor.extract(
        sql=q.rewritten_sql,
        entity_columns=q.entity_columns,
        agg_column=q.agg_column,
        primary_columns=q.primary_columns,
        entity_relations=q.entity_relations,
        aggregation=aggregation or q.aggregation,
    )
    return data


def compute_ds(data: Dict) -> float:
    """DS = D_S_Q(I)：主隐私表中单个元组的最大贡献（数据相关，仅用于分析）"""
    primary_cols = data.get('primary_columns', [data['primary_column']])
    totals: Dict[int, float] = {}
    for idx, conn in enumerate(data['connections']):
        for pk in {conn[col] for col in primary_cols}:
            totals[pk] = totals.get(pk, 0.0) + data['aggregation_values'][idx]
    return max(totals.values()) if totals else 0.0


# ---------------------------------------------------------------------------
# 核心：对一条查询 × 一个 ε 跑 N 次，统计误差分布
# ---------------------------------------------------------------------------

def run_single(db, qid: int, epsilon: float, gs: float, beta: float,
               workers: int, runs: int, resample: bool,
               trim_top: int, trim_bottom: int,
               aggregation: Optional[str] = None) -> Optional[Dict]:
    """
    对一条查询、一个 ε，重复跑 R2T 并统计误差分布。

    重复的意义：Laplace 噪声是随机的，单次结果有偶然性。
    论文的做法是跑 100 次，剔除最好 / 最差各 20 次，统计剩余 60 次的平均误差。

    Returns:
        统计结果 dict，或 None（查询返回 0 行）
    """
    data = extract_query_data(db, qid, aggregation)

    if data['num_rows'] == 0:
        return None

    true_result = data['true_result']
    ds = compute_ds(data)

    engine = R2TEngine(
        connections=data['connections'],
        aggregation_values=data['aggregation_values'],
        epsilon=epsilon,
        beta=beta,
        global_sensitivity=gs,
        primary_column=data['primary_column'],
        primary_columns=data.get('primary_columns'),
    )

    # 求解一次 LP，重复跑只重采样噪声（论文的效率做法）
    t0 = time.time()
    result = engine.run(num_workers=workers, verbose=False)
    solve_time = time.time() - t0

    lp_results = result.all_lp_results

    # ---- 噪声重采样 ----
    if resample and runs > 1:
        random.seed(2026)
        samples = []
        for _ in range(runs):
            race = engine.race_to_top
            samples.append(race.race_to_top(lp_results).noisy_result)

        errors = [abs(s - true_result) for s in samples]

        # 真值为 0 时相对误差**无定义**（不是 0）。
        # 旧代码在这里写 `else 0.0`，把「无穷大」伪装成「零」——
        # 那会给出「DP 结果完美」的**错误结论**。
        # 这里显式记为 None，并用 `relative_error_defined` 标记。
        relative_error_defined = bool(true_result)
        rel_errors = [(e / abs(true_result)) if relative_error_defined else None
                      for e in errors]

        # 论文做法：剔除最好 / 最差各 N 次，统计剩余部分
        # （排序按绝对误差，与相对误差的单调性一致；真值为 0 时也成立）
        trim = min(trim_top, trim_bottom, max(0, (len(samples) - 1) // 2))
        if trim > 0:
            ordered = sorted(range(len(samples)), key=lambda i: errors[i])
            kept_idx = ordered[trim:len(ordered) - trim]
            kept_rel = [rel_errors[i] for i in kept_idx]
        else:
            kept_idx = list(range(len(samples)))
            kept_rel = rel_errors

        # 真值为 0 时相对误差统计无定义 → 记为 None（由 json_safe 写成 null）
        if relative_error_defined:
            mean_rel = statistics.fmean(kept_rel)
            median_rel = statistics.median(kept_rel)
            std_rel = statistics.stdev(kept_rel) if len(kept_rel) > 1 else 0.0
            min_rel = min(rel_errors)
            max_rel = max(rel_errors)
        else:
            mean_rel = None
            median_rel = None
            std_rel = None
            min_rel = None
            max_rel = None
    else:
        # 只跑一次（不重采样）
        errors = [result.error]
        rel_errors = [result.relative_error]
        kept_idx = [0]
        kept_rel = rel_errors
        mean_rel = result.relative_error
        median_rel = result.relative_error
        std_rel = 0.0
        min_rel = result.relative_error
        max_rel = result.relative_error
        relative_error_defined = bool(true_result)

    ds_ratio = ds / abs(true_result) if true_result else None

    # 论文 Theorem 5.1 的相对误差上界（尺度无关的正确性判据）
    #
    # 常数来源唯一：`r2t.paper_settings.theorem51_constant`，
    # 其中的 log2(GS) 用的是**候选数** L = ceil(log2(GS))，
    # 与 `RaceToTop.num_tau` / `tau_count` / `LPBuilder.generate_tau_values` 完全一致。
    # 之前这里自己写了一遍 `4·log2(gs)·ln(log2(gs)/β)`，
    # 在 GS 不是 2 的幂时（论文的 10^6 → L=20，而 log2(10^6)≈19.93）
    # 会与实际噪声尺度/偏移惩罚不自洽。
    constant = theorem51_constant(gs=gs, beta=beta)
    rel_error_bound = (constant * ds_ratio / epsilon
                       if ds_ratio is not None else None)

    # 理论适用性：论文的误差界要求 τ*(I) 落在 τ 序列的最大阈值之内。
    # 最大阈值 = 2^L（base=2），L = ceil(log2(GS))。
    # 若 DS > 最大阈值，则「DS ≤ GS」并不足以让 τ=GS 这一支真正覆盖真值，
    # 此时理论上界不适用 —— 标记为 False（**不报错**，实验照常记录）。
    #
    # ⚠️ 反过来也成立：DS ≤ GS 只说明「这次数据的 DS 落在公开参数内」，
    #    **不等于**已经证明输入落在公开输入域内（公开域契约才做那件事）。
    #    因此这里只标记「理论界是否适用」，不声称「公开域已被证明」。
    max_tau = float(2 ** tau_count(gs))
    theoretical_applicability = bool(ds <= max_tau)

    return {
        'qid': qid,
        'aggregation': (aggregation or 'SUM').upper(),
        'epsilon': epsilon,
        'num_rows': data['num_rows'],
        'num_primary_entities': data['num_primary_entities'],
        'primary_columns': list(tpch_queries.build_queries([qid])[qid].primary_columns),
        'primary_relations': list(tpch_queries.build_queries([qid])[qid].primary_relations),
        'true_result': true_result,
        'max_psi': max(data['aggregation_values']) if data['aggregation_values'] else 0.0,
        'ds': ds,
        'ds_over_true': ds_ratio,
        'ds_over_true_defined': ds_ratio is not None,
        'gs': gs,
        'beta': beta,
        # 单次运行的细节
        'single_dp_result': result.dp_result,
        'single_relative_error': result.relative_error,
        'selected_tau': result.selected_tau,
        'num_lp': result.num_lp_solved,
        'noise_added': result.noise_added,
        'penalty_subtracted': result.penalty_subtracted,
        'error_bound': result.error_bound,
        'lp_solve_time': solve_time,
        'solver': result.solver,
        'all_lp_results': lp_results,
        'resample_seed': 2026 if resample and runs > 1 else None,
        'resample_bound_exceedances': sum(e > result.error_bound for e in errors),
        # 多次采样的统计（论文口径）
        'runs': runs if resample else 1,
        'trimmed': len(kept_idx),
        'mean_relative_error': mean_rel,
        'median_relative_error': median_rel,
        'std_relative_error': std_rel,
        'min_relative_error': min_rel,
        'max_relative_error': max_rel,
        'relative_error_defined': relative_error_defined,
        # 论文 Theorem 5.1 的相对误差上界 + 实测/上界比值（尺度无关的正确性判据）
        'rel_error_bound': rel_error_bound,
        'rel_error_bound_defined': rel_error_bound is not None,
        'error_over_bound': (mean_rel / rel_error_bound
                             if rel_error_bound else None),
        # 误差是否落在论文上界内
        'within_error_bound': (result.error <= result.error_bound
                                if result.error_bound else None),
        # 论文理论上界是否适用于本次配置。
        # DS 超过 τ 序列的最大阈值（2^ceil(log2 GS)）时为 False：
        # 此时「DS ≤ GS」并不能保证最大阈值那一支真的覆盖真值，
        # 论文的误差界不可引用。**这不等于**公开输入域已被证明。
        'theoretical_applicability': theoretical_applicability,
        'max_tau': max_tau,
        'theorem51_constant': constant,
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def run_experiment(sf: float, qids: List[int], epsilons: List[float],
                   gs: float, beta: float, workers: int, runs: int,
                   resample: bool, force_reload: bool,
                   trim_top: int, trim_bottom: int,
                   aggregation: Optional[str] = None,
                   dbgen_dir: Optional[Path] = None) -> Dict:
    print("=" * 78)
    print(f"R2T 规范实验  SF={sf}")
    print("=" * 78)

    db_path = prepare_database(sf, force_reload=force_reload,
                               dbgen_dir=dbgen_dir)
    print(f"[data] 数据库: {db_path}")
    counts = tpch_data.table_row_counts(Path(db_path))
    for t, n in counts.items():
        print(f"        {t:<10} {n:>8} 行")

    print(f"\n[config] GS={gs:,.0f}  β={beta}  ε={epsilons}")
    print(f"[config] 查询={qids}  workers={workers}  runs={runs}  "
          f"resample={resample}")
    print(f"[config] 聚合语义={aggregation or 'SUM(查询自带)'}")

    db = DuckDBConnector(db_path)
    db.connect()

    records: List[Dict] = []
    try:
        for qid in qids:
            q = tpch_queries.build_queries([qid])[qid]
            print("\n" + "-" * 78)
            print(f"Q{qid}: {q.name}  "
                  f"(主隐私表 {', '.join(q.primary_relations)}, {q.aggregation})")
            print("-" * 78)

            for eps in epsilons:
                rec = run_single(db, qid, eps, gs, beta, workers, runs,
                                 resample, trim_top, trim_bottom, aggregation)
                if rec is None:
                    print(f"  ε={eps:<8g} 查询返回 0 行，跳过")
                    continue
                records.append(rec)

                # 相对误差在真值为 0 时无定义 → 显示为 n/a（不假装成 0%）
                def _pct(value):
                    return "     n/a" if value is None else f"{value*100:>6.3f}%"

                def _ratio(value):
                    return "   n/a" if value is None else f"{value:.3f}"

                ds_ratio_text = ("     n/a" if rec['ds_over_true'] is None
                                 else f"{rec['ds_over_true']*100:>6.3f}%")
                print(f"  ε={eps:<8g} 行数={rec['num_rows']:>7,}  "
                      f"精确={rec['true_result']:>16,.2f}  "
                      f"DS={rec['ds']:>12,.0f}  "
                      f"DS/精确={ds_ratio_text}")
                print(f"           平均相对误差={_pct(rec['mean_relative_error'])}  "
                      f"中位数={_pct(rec['median_relative_error'])}  "
                      f"标准差={_pct(rec['std_relative_error'])}  "
                      f"选中τ={rec['selected_tau']:,.0f}")
                print(f"           相对误差上界={_pct(rec['rel_error_bound'])}  "
                      f"实测/上界={_ratio(rec['error_over_bound'])}  "
                      f"LP数={rec['num_lp']}  "
                      f"LP耗时={rec['lp_solve_time']:.2f}s")
                if not rec['theoretical_applicability']:
                    print(f"           ⚠ 论文理论上界不适用："
                          f"DS={rec['ds']:,.0f} > 最大阈值={rec['max_tau']:,.0f}"
                          f"（仅作记录，不作结论）")
    finally:
        db.close()

    return {
        'meta': {
            'timestamp': datetime.now().isoformat(timespec='seconds'),
            'scale_factor': sf,
            'qids': qids,
            'epsilons': epsilons,
            'gs': gs,
            'beta': beta,
            'workers': workers,
            'runs': runs,
            'resample': resample,
            'aggregation': (aggregation or 'SUM').upper(),
            'trim_top': trim_top,
            'trim_bottom': trim_bottom,
            'database': str(db_path),
            'row_counts': counts,
            'python': platform.python_version(),
            'platform': platform.platform(),
            'solver': ', '.join(sorted({r['solver'] for r in records})),
            'implementation': 'multi-primary constraints fix (2026-11-30)',
            'timing_scope': 'one engine.run per configuration; excludes SQL extraction; 100 noise resamples are not 100 timing repetitions',
        },
        'records': records,
    }


# ---------------------------------------------------------------------------
# 报告生成
# ---------------------------------------------------------------------------

def write_report(data: Dict, out_path: Path):
    """生成 Markdown 报告"""
    meta = data['meta']
    records = data['records']

    lines: List[str] = []
    lines.append(f"# R2T 实验报告 — SF={meta['scale_factor']}")
    lines.append("")
    lines.append(f"- **运行时间**：{meta['timestamp']}")
    lines.append(f"- **Scale Factor**：{meta['scale_factor']}")
    lines.append(f"- **GS**：{meta['gs']:,.0f}（公开参数；论文取 10^6，"
                 f"本项目固定 2^20）")
    lines.append(f"- **β**：{meta['beta']}")
    lines.append(f"- **ε**：{meta['epsilons']}")
    lines.append(f"- **查询**：Q{meta['qids']}")
    lines.append(f"- **重复次数**：{meta['runs']}"
                 f"（剔除最好/最差各 {meta['trim_top']} 次）")
    lines.append(f"- **求解器**：{meta['solver']}")
    lines.append(f"- **环境**：Python {meta['python']}")
    lines.append("")

    # 数据规模
    lines.append("## 数据规模")
    lines.append("")
    lines.append("| 表 | 行数 |")
    lines.append("| --- | ---: |")
    for t, n in meta['row_counts'].items():
        lines.append(f"| {t} | {n:,} |")
    lines.append("")

    # 查询概览
    lines.append("## 查询概览与信噪比")
    lines.append("")
    lines.append("DS/精确值 是**信噪比**：单个用户贡献占答案的比例，"
                 "它越低，同样的 ε 精度越高。")
    lines.append("")
    lines.append("| Q | 命中行数 | 主表实体数 | 精确答案 | DS | DS/精确值 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    seen = set()
    for r in records:
        if r['qid'] in seen:
            continue
        seen.add(r['qid'])
        ds_ratio_cell = ("n/a" if r['ds_over_true'] is None
                         else f"{r['ds_over_true']*100:.3f}%")
        lines.append(
            f"| Q{r['qid']} | {r['num_rows']:,} | "
            f"{r['num_primary_entities']:,} | "
            f"{r['true_result']:,.2f} | {r['ds']:,.0f} | "
            f"{ds_ratio_cell} |")
    lines.append("")

    # 精度主表
    lines.append("## 精度结果")
    lines.append("")
    lines.append("平均/中位数/标准差来自截尾样本；最小/最大来自全部噪声样本。"
                 "误差上界为绝对误差单位，'在界内'仅检查独立的单次运行，"
                 "不代表全部重采样均在界内，也不能证明隐私正确性。"
                 "真值为 0 时相对误差无定义，记为 n/a。")
    lines.append("")
    lines.append("| Q | ε | 平均相对误差 | 中位数 | 标准差 | 最小 | 最大 | "
                 "误差上界 | 在界内 | 理论上界适用 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |")
    for r in records:
        def _cell(value):
            return "n/a" if value is None else f"{value*100:.3f}%"

        lines.append(
            f"| Q{r['qid']} | {r['epsilon']:g} | "
            f"{_cell(r['mean_relative_error'])} | "
            f"{_cell(r['median_relative_error'])} | "
            f"{_cell(r['std_relative_error'])} | "
            f"{_cell(r['min_relative_error'])} | "
            f"{_cell(r['max_relative_error'])} | "
            f"{r['error_bound']:,.0f} | "
            f"{'✓' if r['within_error_bound'] else '✗'} | "
            f"{'是' if r.get('theoretical_applicability', True) else '否'} |")
    lines.append("")

    # 效率
    lines.append("## 效率")
    lines.append("")
    lines.append("| Q | ε | LP 数 | 选中 τ | LP 求解耗时(s) | 噪声 | 惩罚 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in records:
        lines.append(
            f"| Q{r['qid']} | {r['epsilon']:g} | {r['num_lp']} | "
            f"{r['selected_tau']:,.0f} | {r['lp_solve_time']:.2f} | "
            f"{r['noise_added']:,.2f} | {r['penalty_subtracted']:,.2f} |")
    lines.append("")

    # 结论
    lines.append("## 观察")
    lines.append("")
    for qid in meta['qids']:
        rows = [r for r in records if r['qid'] == qid]
        if not rows:
            continue
        scored = [r for r in rows if r['mean_relative_error'] is not None]
        if not scored:
            lines.append(f"- **Q{qid}**：精确答案为 0，相对误差无定义，"
                         f"故不给出误差比较。")
            continue
        best = min(scored, key=lambda r: r['mean_relative_error'])
        worst = max(scored, key=lambda r: r['mean_relative_error'])
        ratio = rows[-1]['ds_over_true']
        ratio_text = "n/a" if ratio is None else f"{ratio*100:.3f}%"
        lines.append(
            f"- **Q{qid}**：DS/精确值 = {ratio_text}；"
            f"ε={best['epsilon']:g} 时误差最小（{best['mean_relative_error']*100:.2f}%），"
            f"ε={worst['epsilon']:g} 时误差最大（{worst['mean_relative_error']*100:.2f}%）")
    lines.append("")

    all_in_bound = all(r['within_error_bound'] for r in records
                       if r['within_error_bound'] is not None)
    lines.append(f"- 所有单次运行误差均落在论文 Theorem 5.1 上界内："
                 f"**{'是' if all_in_bound else '否'}**")

    # 理论适用性说明：必须显式声明「DS ≤ GS ≠ 公开输入域已被证明」
    not_applicable = [r for r in records
                      if not r.get('theoretical_applicability', True)]
    lines.append("")
    if not_applicable:
        lines.append(f"- ⚠ 有 {len(not_applicable)} 条配置的 DS 超过 τ 序列最大阈值，"
                     f"论文理论上界**不适用**（仅作记录，不得据此下结论）。")
    lines.append("- 「理论上界适用」只表示 τ 序列的最大阈值覆盖了本次的 DS；"
                 "**不表示**输入已落在公开输入域内——后者需要由公开输入域契约"
                 "（`PublicContributionBounds`）来保证。")
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="R2T 规范实验：SF × 查询 × ε 矩阵，结果记录到 JSON + Markdown")
    parser.add_argument("--sf", type=float, required=True,
                        help="TPC-H scale factor")
    parser.add_argument("--qids", type=int, nargs="+", default=None,
                        help="查询编号；默认跑全部可用查询")
    parser.add_argument("--epsilons", type=float, nargs="+",
                        default=[0.8, 5.0, 20.0, 100.0],
                        help="ε 列表")
    parser.add_argument("--gs", type=float, default=DEFAULT_GS,
                        help=f"公开参数 GS（默认 {DEFAULT_GS:g}，本项目固定公开值 2^20）；"
                             f"论文取值为 {PAPER_GS:g}，复现论文时显式指定")
    parser.add_argument("--beta", type=float, default=PAPER_BETA,
                        help=f"失败概率 β（默认 {PAPER_BETA}，论文值）")
    parser.add_argument("--workers", type=int, default=8,
                        help="并行求解 LP 的线程数")
    parser.add_argument("--runs", type=int, default=PAPER_NUM_RESAMPLES,
                        help=f"每组重复次数（默认 {PAPER_NUM_RESAMPLES}，论文值）")
    parser.add_argument("--no-resample", action="store_true",
                        help="不重采样噪声，只跑一次")
    parser.add_argument("--trim-top", type=int, default=PAPER_TRIM_TOP,
                        help=f"剔除最好的次数（默认 {PAPER_TRIM_TOP}）")
    parser.add_argument("--trim-bottom", type=int, default=PAPER_TRIM_BOTTOM,
                        help=f"剔除最差的次数（默认 {PAPER_TRIM_BOTTOM}）")
    parser.add_argument("--force-reload", action="store_true",
                        help="强制重新装载 .tbl")
    parser.add_argument("--aggregation", type=str, default=None,
                        choices=["SUM", "COUNT"],
                        help="聚合语义：SUM=用查询自带的金额聚合（默认）；"
                             "COUNT=ψ≡1 只数行数（论文 Table 5 用的就是这个）")
    parser.add_argument("--tag", type=str, default=None,
                        help="结果文件名标签；默认按 SF 生成")
    parser.add_argument("--dbgen-dir", type=Path, default=None,
                        help=tpch_data._dbgen_dir_help())
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    qids = args.qids if args.qids else tpch_queries.RECOMMENDED_QIDS

    data = run_experiment(
        sf=args.sf,
        qids=qids,
        epsilons=args.epsilons,
        gs=args.gs,
        beta=args.beta,
        workers=args.workers,
        runs=args.runs,
        resample=not args.no_resample,
        force_reload=args.force_reload,
        trim_top=args.trim_top,
        trim_bottom=args.trim_bottom,
        aggregation=args.aggregation,
        dbgen_dir=args.dbgen_dir,
    )

    # ---- 保存 ----
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"sf{args.sf:g}".replace(".", "")
    json_path = RESULTS_DIR / f"{tag}_results.json"
    md_path = RESULTS_DIR / f"{tag}_report.md"

    # `json_safe` 把所有非有限浮点数（NaN / ±Infinity）转成 None，
    # 再配合 `allow_nan=False` —— 写出的必须是**严格合法**的 JSON。
    # 注意：不能像旧代码那样把除零结果记成 0，
    # 那会把「误差无穷大」伪装成「误差为零」。
    json_path.write_text(
        json.dumps(json_safe(data), indent=2, ensure_ascii=False,
                   allow_nan=False),
        encoding="utf-8")
    write_report(data, md_path)

    print("\n" + "=" * 78)
    print("结果已保存：")
    print(f"  JSON: {json_path}")
    print(f"  报告: {md_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
