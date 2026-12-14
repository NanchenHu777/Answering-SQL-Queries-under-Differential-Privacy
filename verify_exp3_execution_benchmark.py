"""独立校验 `exp3_execution_benchmark` 产物的 schema 与数值自洽性。

这个脚本**不**重跑实验，也**不**产生任何新的计时数字；
它只**读**已经写好的 ``results.json`` / ``raw_trials.csv`` /
``memory.csv``，检查它们是否满足实验自己声明的每一条性质。

用途
----
给报告提供一份**独立的**「这份 artifact 说的是真的」证据：
报告可以引用本脚本的输出，而不必相信实验脚本自己。

★ 关键设计：**独立重算**（independent recomputation）
--------------------------------------------------
本脚本**不**从 ``results.json`` 里抄任何汇总数字，而是
**只从 ``raw_trials.csv`` 的逐行明细**重新计算：

- 每个 (sf, qid) 的每个 variant 的 ``mechanism_seconds`` 的
  **中位数**；
- **主加速比**（同 worker 数：结构复用 vs 安全剪枝）的
  **逐 repeat 比值的中位数** 与 **中位数时间之比**；
- DP 输出一致性（每个 repeat 内五个 variant 的 ``dp_result`` 相等）；
- 剪枝计数自洽（``num_lp_solved + num_pruned == num_tau``）。

然后把这些**重算值**与 ``results.json`` 里**声明**的值逐个比对。
⇒ 如果实验脚本的汇总写错了（或者手改了 JSON），本脚本会抓到。

检查项
------
1. ``results.json`` 的 ``schema`` == ``two_query_benchmark/1``；
2. ``raw_trials.csv`` 每一行的 ``schema`` == ``two_query_benchmark_trials/1``；
3. ``memory.csv`` 每一行的 ``schema`` == ``two_query_benchmark_memory/1``；
4. CSV 行数 == Σ_(sf, qid) (repeats × 5 个 variant)；
5. CSV 里出现的 qid 集合 == JSON 里声明的 qid 集合（**没有混入别的查询**），
   且 qid ⊆ {3, 5, 10, 12}；
6. CSV 与 JSON 的每个 (sf, qid, repeat, variant) 的
   ``mechanism_seconds`` / ``num_lp_solved`` / ``num_pruned`` /
   ``dp_result`` **逐位一致**；
7. **独立重算**：从 CSV 重算的每个 (sf, qid, variant) 的
   ``mechanism_seconds`` 中位数 == JSON 汇总里的中位数；
8. **独立重算**：从 CSV 重算的**主加速比**（同 worker 数）==
   JSON 汇总里声明的主加速比；
9. 每个 repeat 内，五个 variant 的 ``dp_result`` 在容差内相等；
10. 每个 repeat 内，剪枝 variant 的
    ``num_lp_solved + num_pruned == num_tau``；
11. 每个 repeat 内，剪枝 variant 解出的 LP 数 **≤** 同 worker 数的
    不剪枝 variant 的 LP 数（剪枝**不能**解更多的 LP）；
12. 每个 repeat 内，``winner_kind`` 在五个 variant 间一致；
13. 每个 repeat 内，``winner_kind == 'baseline'`` 的行其
    ``dp_result`` 必须 **== 0.0**；
14. 每个 repeat 内，``bound_sound`` 全为 1（逐 τ 的上界对 full LP 目标
    的有效性已被实验脚本核对过；本脚本核对的是这个**标记**的一致性）；
15. 内存 CSV：每一行的 ``unavailable`` 为 0 时，
    ``peak_rss_bytes_child`` 必须存在且为正；``unavailable`` 为 1 时
    必须给出 reason；**parent 峰值不得被当成 total**（检查
    ``peak_rss_bytes_total`` ≥ ``peak_rss_bytes_parent``）；
16. 汇总里声明的所有 ``checks.*`` 均为真。

用法
----
    python verify_exp3_execution_benchmark.py \
        --results results/exp3_execution_benchmark/results.json \
        --trials  results/exp3_execution_benchmark/raw_trials.csv \
        --memory  results/exp3_execution_benchmark/memory.csv
"""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

RESULTS_SCHEMA = 'two_query_benchmark/1'
CSV_SCHEMA = 'two_query_benchmark_trials/1'
MEMORY_CSV_SCHEMA = 'two_query_benchmark_memory/1'

REL_TOL = 1e-9
ABS_TOL = 1e-5

VARIANT_FULL_REBUILD = 'full_rebuild_serial'
VARIANT_REUSE_SERIAL = 'reuse_serial'
VARIANT_REUSE_PAR4 = 'reuse_par4'
VARIANT_PRUNE_SERIAL = 'prune_serial'
VARIANT_PRUNE_PAR4 = 'prune_par4'
VARIANTS: Tuple[str, ...] = (
    VARIANT_FULL_REBUILD,
    VARIANT_REUSE_SERIAL,
    VARIANT_REUSE_PAR4,
    VARIANT_PRUNE_SERIAL,
    VARIANT_PRUNE_PAR4,
)
PRUNED_VARIANTS = (VARIANT_PRUNE_SERIAL, VARIANT_PRUNE_PAR4)
ALLOWED_QIDS = (3, 5, 10, 12)

WINNER_KIND_BRANCH = 'branch'
WINNER_KIND_BASELINE = 'baseline'


def _f(value: str) -> Optional[float]:
    """把 CSV 里的字符串读成 float；空串 → None。"""
    if value is None or value == '':
        return None
    return float(value)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--trials', type=Path, required=True)
    parser.add_argument('--memory', type=Path, default=None,
                        help='memory.csv（可选，但强烈建议提供）')
    args = parser.parse_args()

    failures: List[str] = []
    passed: List[str] = []

    def check(condition: bool, message: str) -> None:
        if condition:
            passed.append(message)
        else:
            failures.append(message)

    payload = json.loads(args.results.read_text(encoding='utf-8'))
    with args.trials.open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))

    # 1) results schema
    check(payload.get('schema') == RESULTS_SCHEMA,
          f"results.json schema == {RESULTS_SCHEMA} "
          f"(实际 {payload.get('schema')!r})")

    # 2) csv schema
    bad_schema = [r for r in rows if r['schema'] != CSV_SCHEMA]
    check(not bad_schema,
          f"raw_trials.csv 全部 {len(rows)} 行的 schema == {CSV_SCHEMA}")

    records = payload['records']

    # 3) 行数
    expected_rows = sum(len(r['trials']) * len(VARIANTS) for r in records)
    check(len(rows) == expected_rows,
          f"raw_trials.csv 行数 == {expected_rows}（实际 {len(rows)}）")

    # 5) qid 集合：CSV 与 JSON 一致，且 ⊆ 受支持的集合
    json_qids = {int(r['qid']) for r in records}
    csv_qids = {int(r['qid']) for r in rows}
    check(csv_qids == json_qids,
          f"CSV 的 qid 集合 == JSON 的 qid 集合 "
          f"（CSV={sorted(csv_qids)}, JSON={sorted(json_qids)}）")
    unexpected = csv_qids - set(ALLOWED_QIDS)
    check(not unexpected,
          f"CSV 的 qid ⊆ {ALLOWED_QIDS}（意外出现 {sorted(unexpected)}）")

    # 索引 CSV 行：(sf, qid, repeat, variant) → row
    csv_index: Dict[Tuple[str, int, int, str], Dict] = {}
    for row in rows:
        key = (row['sf'], int(row['qid']), int(row['repeat']), row['variant'])
        csv_index[key] = row

    # ---- 6) CSV 与 JSON 逐位一致 + 9)~14) 每个 repeat 内的一致性校验 ----
    for record in records:
        qid = int(record['qid'])
        sf = record['sf']
        sf_key = f'{sf:g}'
        for trial in record['trials']:
            repeat = int(trial['repeat'])
            per_variant = trial['variants']

            # 6) CSV ↔ JSON
            for variant in VARIANTS:
                row = csv_index.get((sf_key, qid, repeat, variant))
                if row is None:
                    failures.append(
                        f'CSV 缺少 (sf={sf_key}, Q{qid}, repeat {repeat}, '
                        f'{variant})')
                    continue
                j = per_variant[variant]
                for csv_field, json_value, label in (
                        ('mechanism_seconds', j['mechanism_seconds'], 'time'),
                        ('num_lp_solved', j['num_lp_solved'], 'count'),
                        ('num_pruned', j['num_pruned'], 'count'),
                        ('dp_result', j['dp_result'], 'value')):
                    csv_value = (float(row[csv_field])
                                 if label != 'count'
                                 else int(row[csv_field]))
                    if isinstance(json_value, float):
                        if not math.isclose(csv_value, json_value,
                                            rel_tol=1e-12, abs_tol=1e-12):
                            failures.append(
                                f'{csv_field} 不一致: sf={sf_key} Q{qid} '
                                f'r{repeat} {variant} '
                                f'(CSV={csv_value!r}, JSON={json_value!r})')
                    elif csv_value != json_value:
                        failures.append(
                            f'{csv_field} 不一致: sf={sf_key} Q{qid} '
                            f'r{repeat} {variant} '
                            f'(CSV={csv_value!r}, JSON={json_value!r})')

            # 9) 五个 variant 的 dp_result 相等
            dp_values = {v: per_variant[v]['dp_result'] for v in VARIANTS}
            reference = dp_values[VARIANT_FULL_REBUILD]
            for variant, value in dp_values.items():
                if not math.isclose(value, reference, rel_tol=REL_TOL,
                                    abs_tol=ABS_TOL):
                    failures.append(
                        f'DP 输出不一致: sf={sf_key} Q{qid} r{repeat} '
                        f'{variant}={value!r} vs '
                        f'{VARIANT_FULL_REBUILD}={reference!r}')

            # 10) 剪枝计数自洽
            for variant in PRUNED_VARIANTS:
                j = per_variant[variant]
                if j['num_lp_solved'] + j['num_pruned'] != j['num_tau']:
                    failures.append(
                        f'剪枝计数不自洽: sf={sf_key} Q{qid} r{repeat} '
                        f'{variant}: {j["num_lp_solved"]}+{j["num_pruned"]}'
                        f' != {j["num_tau"]}')

            # 11) 剪枝不能解更多的 LP（同 worker 数比较）
            for pruned_variant, full_variant in (
                    (VARIANT_PRUNE_SERIAL, VARIANT_REUSE_SERIAL),
                    (VARIANT_PRUNE_PAR4, VARIANT_REUSE_PAR4)):
                if per_variant[pruned_variant]['num_lp_solved'] > \
                        per_variant[full_variant]['num_lp_solved']:
                    failures.append(
                        f'剪枝解了更多的 LP: sf={sf_key} Q{qid} r{repeat} '
                        f'{pruned_variant}='
                        f'{per_variant[pruned_variant]["num_lp_solved"]} > '
                        f'{full_variant}='
                        f'{per_variant[full_variant]["num_lp_solved"]}')

            # 12) winner_kind 一致
            kinds = {per_variant[v].get('winner_kind')
                     for v in VARIANTS}
            if len(kinds) != 1:
                failures.append(
                    f'winner_kind 在五个 variant 间不一致: sf={sf_key} '
                    f'Q{qid} r{repeat}: {sorted(map(str, kinds))}')

            # 13) baseline 胜出时 dp_result 必须是 0.0
            for variant in VARIANTS:
                j = per_variant[variant]
                if j.get('winner_kind') == WINNER_KIND_BASELINE:
                    if j['dp_result'] != 0.0:
                        failures.append(
                            f'基线胜出时 dp_result 必须为 0.0: sf={sf_key} '
                            f'Q{qid} r{repeat} {variant}='
                            f'{j["dp_result"]!r}')
                elif j.get('winner_kind') not in (WINNER_KIND_BRANCH,
                                                 WINNER_KIND_BASELINE):
                    failures.append(
                        f'winner_kind 取值非法: sf={sf_key} Q{qid} r{repeat} '
                        f'{variant}={j.get("winner_kind")!r}')

            # 14) bound_sound 标记
            for variant in PRUNED_VARIANTS:
                row = csv_index.get((sf_key, qid, repeat, variant))
                if row is None:
                    continue
                if row.get('bound_sound') != '1':
                    failures.append(
                        f'bound_sound != 1: sf={sf_key} Q{qid} r{repeat} '
                        f'{variant}')

    # ---- 7) 独立重算：mechanism_seconds 中位数 ----
    # 只用 CSV 的明细重算，不看 JSON 的汇总。
    csv_times: Dict[Tuple[str, int, str], List[float]] = defaultdict(list)
    csv_ratios: Dict[Tuple[str, int, str], List[float]] = defaultdict(list)
    # 主加速比：同 worker 数（结构复用 vs 安全剪枝）
    csv_reuse_ser: Dict[Tuple[str, int], List[float]] = defaultdict(list)
    csv_reuse_par4: Dict[Tuple[str, int], List[float]] = defaultdict(list)
    csv_prune_ser: Dict[Tuple[str, int], List[float]] = defaultdict(list)
    csv_prune_par4: Dict[Tuple[str, int], List[float]] = defaultdict(list)

    for row in rows:
        sf_key = row['sf']
        qid = int(row['qid'])
        variant = row['variant']
        seconds = _f(row['mechanism_seconds'])
        if seconds is None:
            continue
        csv_times[(sf_key, qid, variant)].append(seconds)
        key = (sf_key, qid)
        if variant == VARIANT_REUSE_SERIAL:
            csv_reuse_ser[key].append(seconds)
        elif variant == VARIANT_REUSE_PAR4:
            csv_reuse_par4[key].append(seconds)
        elif variant == VARIANT_PRUNE_SERIAL:
            csv_prune_ser[key].append(seconds)
        elif variant == VARIANT_PRUNE_PAR4:
            csv_prune_par4[key].append(seconds)

    # 逐 repeat 的比值（按 repeat 对齐）
    per_repeat_times: Dict[Tuple[str, int, int, str], float] = {}
    for row in rows:
        seconds = _f(row['mechanism_seconds'])
        if seconds is None:
            continue
        per_repeat_times[(row['sf'], int(row['qid']), int(row['repeat']),
                          row['variant'])] = seconds

    for record in records:
        sf_key = f'{record["sf"]:g}'
        qid = int(record['qid'])
        summary = record['summary']

        # 7) 中位数
        for variant in VARIANTS:
            values = csv_times.get((sf_key, qid, variant), [])
            if not values:
                failures.append(
                    f'CSV 中没有 (sf={sf_key}, Q{qid}, {variant}) 的计时行')
                continue
            recomputed = statistics.median(values)
            declared = summary['per_variant'][variant][
                'mechanism_seconds']['median']
            if declared is None or not math.isclose(
                    recomputed, declared, rel_tol=1e-9, abs_tol=1e-9):
                failures.append(
                    f'中位数不匹配: sf={sf_key} Q{qid} {variant} '
                    f'(CSV 重算={recomputed!r}, JSON 声明={declared!r})')

        # 8) 主加速比（独立重算）
        for label, reuse_map, prune_map in (
                ('serial', csv_reuse_ser, csv_prune_ser),
                ('parallel4', csv_reuse_par4, csv_prune_par4)):
            reuse_values = reuse_map.get((sf_key, qid), [])
            prune_values = prune_map.get((sf_key, qid), [])
            if not reuse_values or not prune_values:
                continue
            # (a) 逐 repeat 比值的中位数
            ratios: List[float] = []
            repeats = sorted({int(r['repeat']) for r in rows
                              if r['sf'] == sf_key and int(r['qid']) == qid})
            for repeat in repeats:
                base = per_repeat_times.get(
                    (sf_key, qid, repeat,
                     VARIANT_REUSE_SERIAL if label == 'serial'
                     else VARIANT_REUSE_PAR4))
                pruned = per_repeat_times.get(
                    (sf_key, qid, repeat,
                     VARIANT_PRUNE_SERIAL if label == 'serial'
                     else VARIANT_PRUNE_PAR4))
                if base and pruned:
                    ratios.append(base / pruned)
            recomputed_ratio_median = (statistics.median(ratios)
                                        if ratios else None)
            # (b) 中位数时间之比
            recomputed_median_ratio = (
                statistics.median(reuse_values) / statistics.median(prune_values)
                if statistics.median(prune_values) else None)

            declared_block = summary.get('primary_speedup_same_worker', {})
            declared = declared_block.get(label, {})
            for field, recomputed in (
                    ('per_repeat_ratio', recomputed_ratio_median),
                    ('median_speedup_of_median_times', recomputed_median_ratio)):
                if recomputed is None:
                    continue
                declared_value = declared.get(field)
                if isinstance(declared_value, dict):
                    declared_value = declared_value.get('median')
                if declared_value is None or not math.isclose(
                        recomputed, declared_value, rel_tol=1e-9, abs_tol=1e-9):
                    failures.append(
                        f'主加速比不匹配 ({label}.{field}): sf={sf_key} Q{qid} '
                        f'(CSV 重算={recomputed!r}, JSON 声明='
                        f'{declared_value!r})')

    # ---- 15) 内存 CSV ----
    if args.memory is not None and args.memory.exists():
        with args.memory.open(newline='', encoding='utf-8') as handle:
            memory_rows = list(csv.DictReader(handle))
        bad_mem_schema = [r for r in memory_rows
                          if r['schema'] != MEMORY_CSV_SCHEMA]
        check(not bad_mem_schema,
              f"memory.csv 全部 {len(memory_rows)} 行的 schema == "
              f"{MEMORY_CSV_SCHEMA}")
        for row in memory_rows:
            unavailable = row.get('unavailable') == '1'
            child = _f(row.get('peak_rss_bytes_child', ''))
            parent = _f(row.get('peak_rss_bytes_parent', ''))
            total = _f(row.get('peak_rss_bytes_total', ''))
            label = (f'sf={row["sf"]} Q{row["qid"]} {row["variant"]}')
            if unavailable:
                if not row.get('unavailable_reason'):
                    failures.append(
                        f'内存不可用但没有给出 reason: {label}')
            else:
                if child is None or child <= 0:
                    failures.append(
                        f'内存可用但 peak_rss_bytes_child 缺失或非正: {label}')
                if parent is None or parent <= 0:
                    failures.append(
                        f'内存可用但 peak_rss_bytes_parent 缺失或非正: {label}')
                # parent 峰值不得小于 total（total = parent + children）
                if parent is not None and total is not None:
                    if total < parent:
                        failures.append(
                            f'peak_rss_bytes_total < peak_rss_bytes_parent '
                            f'（parent 被当成了 total？）: {label} '
                            f'(parent={parent}, total={total})')
    else:
        passed.append('跳过 memory.csv 校验（未提供或文件不存在）')

    # ---- 16) JSON 里声明的 checks 均为真 ----
    for record in records:
        sf_key = f'{record["sf"]:g}'
        qid = int(record['qid'])
        checks = record['summary'].get('checks', {})
        for name, value in checks.items():
            if isinstance(value, bool) and not value:
                failures.append(
                    f'summary.checks.{name} 为假: sf={sf_key} Q{qid}')
            if name == 'winner_kind_counts':
                continue

    # ---- 报告 ----
    print('=' * 72)
    print('exp3_execution_benchmark 产物独立校验')
    print('=' * 72)
    print(f'results: {args.results}')
    print(f'trials : {args.trials}')
    if args.memory is not None:
        print(f'memory : {args.memory}')
    print()
    print(f'通过 {len(passed)} 项：')
    for message in passed:
        print(f'  [OK] {message}')
    if failures:
        print()
        print(f'失败 {len(failures)} 项：')
        for message in failures:
            print(f'  [FAIL] {message}')
        print()
        print(f'✗ 校验未通过（{len(failures)} 项失败）')
        raise SystemExit(1)
    print()
    print('✓ 全部校验通过')


if __name__ == '__main__':
    main()
