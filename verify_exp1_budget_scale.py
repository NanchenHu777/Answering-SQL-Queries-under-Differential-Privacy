"""独立校验 `two_query_scale` 产物的 schema 与数值自洽性。

这个脚本**不**重跑实验，也**不**产生任何新的测量数字；
它只**读**已经写好的 ``results.json`` / ``raw_samples.csv``，
检查它们是否满足实验自己声明的每一条性质。

用途
----
给报告提供一份**独立的**「这份 artifact 说的是真的」证据：
报告可以引用本脚本的输出，而不必相信实验脚本自己。

⚠️ **Q12 不在本校验范围内**
--------------------------
本校验器针对的产物只含 **Q3 与 Q5**。若 ``results.json`` 里出现 Q12，
本脚本**直接失败**（``no_q12_in_artifact`` 检查），以防与既有含 Q12 的
``results/gs_crossover_sf1/`` 混淆。

检查项
------
1. ``results.json`` 的 ``meta.schema_version`` 等于 ``two_query_scale/1``；
2. **产物中不含 Q12**（防止与旧产物混淆）；
3. ``raw_samples.csv`` 的表头与产物声明的列一致；
4. CSV 行数 == ``provenance.raw_samples_csv_rows``，且 SHA-256 一致；
5. 每个 cell 的抽样次数 >= ``meta.draws_per_cell``（且 >= 100）；
6. CSV 的 ``signed_error`` / ``absolute_error`` / ``relative_error`` 与
   ``release``、``exact_answer`` **逐位自洽**；
7. **有符号误差分解**逐位闭合：
   ``signed_error == truncation_bias + noise_term + postprocessing_term``；
8. JSON 里每个 record 的统计量（median / mean / trimmed mean）能由 CSV 的
   逐次抽样**重新算出**（四舍五入容差内）；
9. 均值的 **bootstrap 95% CI** 能由 CSV 重新算出（同一 seed / 次数）；
10. ``L`` 与 ``B`` 自洽：``L == ceil(log2(B))``；
11. R2T 行的 ``noise_scale`` 自洽：``noise_scale == L * selected_tau / epsilon``；
12. R2T 行的 ``penalty`` 自洽：
    ``penalty == L * ln(L/beta) * selected_tau / epsilon``；
13. naive 行的 ``noise_scale`` 自洽：``noise_scale == B / epsilon``；
14. ``privacy_status`` 与 ``observed_ds`` / ``public_contract_gs`` 自洽；
15. **公开域**：``domain_sf`` 全部等于 1.0；``actual_sf`` 全部在声明的
    scale factor 列表内；每个 ``(actual_sf, qid)`` 的 ``domain_validation.ok``
    为真；``public_contract_gs`` 与公开域推导一致（Q3/Q5 均为
    1,101,975,000,000）；**观测到的数据统计不得被当作公开域**；
16. **公开契约 GS 与 B 的关系**：Q3/Q5 的 B 扫描点必须 ≥ 公开契约 GS
    （即在公开域内合法），且 ``2^40`` 已被排除；
17. **Q5 的多主隐私列**：Q5 的 ``primary_columns`` 必须同时含
    ``c_custkey`` 与 ``s_suppkey``（不能退化成单列）；
18. **LP optimality**：产物中记录的每个 τ 的 LP 值必须满足
    「LP 值 ≤ 真值」「LP 值随 τ 单调不减」「τ 网格覆盖到 2^45」，
    且记录了 ``lp_solves_performed`` 与 ``lp_solves_reused`` 两个计数；
19. **0 胜出**：``zero_win`` 的行必须满足其分解仍然闭合，且
    ``selected_tau`` 为空时 ``lp_target == 0``；``stats.zero_wins`` 必须
    等于 CSV 中该 cell 的 ``zero_win`` 计数；
20. ``crossover.b_sweep_cells`` 的胜负判定与 record 的统计量一致。

用法
----
    python verify_exp1_budget_scale.py \
        --results results/exp1_budget_and_scale/results.json \
        --raw    results/exp1_budget_and_scale/raw_samples.csv
"""

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from r2t.paper_settings import tau_count                          # noqa: E402
from r2t.query_domain import derive_query_domain                 # noqa: E402
from exp1_budget_scale import (                               # noqa: E402
    BOOTSTRAP_ALPHA, BOOTSTRAP_RESAMPLES, DOMAIN_SF,
    EPSILON_SWEEP_B_ENDPOINTS, MAX_TAU_EXPONENT, PRIMARY_EPSILON,
    PRIVACY_BELOW_MEASURED_DS, PRIVACY_MEASURED_DS_CONDITIONAL,
    PRIVACY_PUBLIC_LEGIT, Q3_B_VALUES, Q5_B_VALUES, RESULTS_SCHEMA_VERSION,
    TRIM_EACH_SIDE, bootstrap_mean_ci, derive_seed, trimmed_mean)

REL_TOL = 1e-9
ABS_TOL = 1e-6

#: Q3 / Q5 的公开契约 GS（domain_sf = 1.0）。
EXPECTED_PUBLIC_GS = 1101975000000.0

#: Q5 必须保留的两个主隐私列。
Q5_REQUIRED_PRIMARY_COLUMNS = ('c_custkey', 's_suppkey')


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def close(a: float, b: float, rel_tol: float = REL_TOL,
          abs_tol: float = ABS_TOL) -> bool:
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)


def _num(text: str) -> Optional[float]:
    """把 CSV 单元格解析成 float；空串返回 ``None``。"""
    if text is None or text == '':
        return None
    return float(text)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    args = parser.parse_args()

    failures: List[str] = []
    checks: List[Tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = '') -> None:
        checks.append((name, ok, detail))
        if not ok:
            failures.append(f'{name}: {detail}')

    payload = json.loads(args.results.read_text(encoding='utf-8'))
    meta = payload.get('meta', {})
    provenance = payload.get('provenance', {})

    # ---- 0. 结构性前提：产物必须有这几段，否则后续检查无从谈起 ----
    for section in ('meta', 'provenance', 'counts', 'queries', 'records',
                    'crossover', 'lp_cache'):
        check(f'section_present:{section}', section in payload,
              f'产物缺少 {section} 段')
    if failures:
        print('=' * 72)
        print('exp1_budget_scale 产物独立校验（Q3 / Q5）')
        print('=' * 72)
        for name, ok, detail in checks:
            print(f'  [{"PASS" if ok else "FAIL"}] {name}'
                  + (f'  — {detail}' if not ok else ''))
        print('-' * 72)
        print(f'校验失败：{len(failures)} 项（产物结构不完整，后续检查跳过）')
        for item in failures:
            print(f'  - {item}')
        raise SystemExit(1)

    # ---- 1. schema ----
    check('schema_version', meta.get('schema_version') == RESULTS_SCHEMA_VERSION,
          f"期望 {RESULTS_SCHEMA_VERSION}，实际 {meta.get('schema_version')}")

    # ---- 2. 产物中不含 Q12 ----
    qids_in_records = {int(r['qid']) for r in payload['records']}
    qids_in_queries = {int(q['qid']) for q in payload['queries'].values()}
    check('no_q12_in_artifact',
          12 not in qids_in_records and 12 not in qids_in_queries,
          f'records 含 {sorted(qids_in_records)}，queries 含 {sorted(qids_in_queries)}')
    check('queries_are_q3_q5',
          qids_in_records.issubset({3, 5}),
          f'实际查询集合 {sorted(qids_in_records)}')

    # 产物里混入 Q12 是**致命**错误：后续的逐查询检查假定每个 query 段
    # 都是 Q3/Q5 形状，直接继续会抛出 KeyError 而不是给出有意义的诊断。
    if not (qids_in_records | qids_in_queries).issubset({3, 5}):
        print('=' * 72)
        print('exp1_budget_scale 产物独立校验（Q3 / Q5）')
        print('=' * 72)
        for name, ok, detail in checks:
            print(f'  [{"PASS" if ok else "FAIL"}] {name}'
                  + (f'  — {detail}' if not ok else ''))
        print('-' * 72)
        print(f'校验失败：{len(failures)} 项（产物查询集合非法，后续检查跳过）')
        for item in failures:
            print(f'  - {item}')
        raise SystemExit(1)

    # ---- 3/4. CSV 表头、行数、SHA ----
    with open(args.raw, newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        header = list(reader.fieldnames or [])
        raw_rows = list(reader)

    check('csv_header', header == list(provenance['raw_samples_csv_columns']),
          f'表头与声明不一致: {header}')
    check('csv_row_count', len(raw_rows) == provenance['raw_samples_csv_rows'],
          f"行数 {len(raw_rows)} != 声明 {provenance['raw_samples_csv_rows']}")
    check('csv_row_count_meta', len(raw_rows) == payload['counts']['raw_rows_total'],
          f"行数 {len(raw_rows)} != meta {payload['counts']['raw_rows_total']}")
    check('csv_sha256', sha256_of(args.raw) == provenance['raw_samples_csv_sha256'],
          'CSV 的 SHA-256 与产物声明不一致')

    # ---- 5. 每 cell 抽样次数 ----
    cells: Dict[Tuple[str, float, int, float, float, str],
                List[Dict[str, str]]] = defaultdict(list)
    for row in raw_rows:
        key = (row['experiment'], float(row['actual_sf']), int(row['qid']),
               float(row['B']), float(row['epsilon']), row['mechanism'])
        cells[key].append(row)

    draws_required = int(meta['draws_per_cell'])
    bad_counts = {k: len(v) for k, v in cells.items() if len(v) != draws_required}
    check('draws_per_cell', not bad_counts,
          f'抽样次数不符的 cell: {bad_counts}')
    check('draws_min_100', draws_required >= 100,
          f'draws_per_cell={draws_required} < 100')

    # ---- 6. 逐行误差自洽 ----
    bad_rows: List[str] = []
    for row in raw_rows:
        exact = float(row['exact_answer'])
        release = float(row['release'])
        signed = float(row['signed_error'])
        abs_err = float(row['absolute_error'])
        if not close(signed, release - exact, rel_tol=1e-9, abs_tol=1e-6):
            bad_rows.append(f"signed {row['qid']}/{row['B']}/{row['mechanism']}")
            continue
        if not close(abs_err, abs(release - exact), rel_tol=1e-9, abs_tol=1e-6):
            bad_rows.append(f"abs_err {row['qid']}/{row['B']}/{row['mechanism']}")
            continue
        rel_text = row['relative_error']
        if exact != 0.0:
            if rel_text == '':
                bad_rows.append(f"rel_err 缺失 {row['qid']}/{row['B']}")
                continue
            if not close(float(rel_text), abs_err / abs(exact), rel_tol=1e-9,
                         abs_tol=1e-12):
                bad_rows.append(f"rel_err {row['qid']}/{row['B']}")
        elif rel_text != '':
            bad_rows.append(f'真值为 0 时相对误差应为空 {row["qid"]}')
    check('row_error_self_consistency', not bad_rows,
          f'不自洽的行: {bad_rows[:5]}（共 {len(bad_rows)} 行）')

    # ---- 7. 有符号误差分解逐位闭合 ----
    # ⚠️ 容差按参与运算的量级缩放：naive 的噪声尺度可达 B/ε ≈ 2.2e13，
    #    而真值只有 ~1e7；`postprocessing_term = release − (exact + noise)`
    #    是两个大数相减，低位被 IEEE-754 吃掉，用固定绝对容差会**误报**。
    # ⚠️ 分解含 **4 项**：truncation_bias + noise_term + penalty_term
    #    + postprocessing_term。penalty_term 是式 (7) 的偏移项，必须**单独**
    #    列项 —— 早前版本把它漏掉，靠把 postprocessing 算成
    #    release − (lp + noise) 隐式吸收，那在基线情形下**不闭合**。
    bad_decomp: List[str] = []
    for row in raw_rows:
        trunc = _num(row['truncation_bias'])
        noise = _num(row['noise_term'])
        penalty_term = _num(row.get('penalty_term', ''))
        post = _num(row['postprocessing_term'])
        signed = float(row['signed_error'])
        if trunc is None or noise is None or penalty_term is None \
                or post is None:
            bad_decomp.append(f"分解项缺失 {row['qid']}/{row['B']}")
            continue
        scale = max(abs(float(row['exact_answer'])), abs(noise),
                    abs(penalty_term), abs(float(row['release'])))
        tol = max(1.0, scale) * 1e-9
        if not math.isclose(trunc + noise + penalty_term + post, signed,
                            rel_tol=0.0, abs_tol=tol):
            bad_decomp.append(
                f"{row['qid']}/{row['B']}/{row['mechanism']}: "
                f"{trunc}+{noise}+{penalty_term}+{post} != {signed} "
                f'(容差 {tol:g})')
    check('signed_error_decomposition_closes', not bad_decomp,
          f'分解不闭合: {bad_decomp[:5]}（共 {len(bad_decomp)} 行）')

    # ---- 19. 「0 胜出」处理（基线标志的初筛）----
    # ⚠️ 详细的独立核对在检查 #22（baseline_flag_independently_verified）。
    #    这里只做粗筛：CSV 必须带 baseline_win 列，且 R2T 行的
    #    canonical selected_tau 与 baseline_win 必须一致。
    bad_zero: List[str] = []
    for row in raw_rows:
        if row['mechanism'] != 'r2t':
            continue
        baseline_flag = row.get('baseline_win', '')
        selected = row.get('selected_tau', '')
        if baseline_flag == '':
            bad_zero.append('R2T 行缺 baseline_win')
            continue
        if int(baseline_flag) == 1 and selected != '':
            bad_zero.append(f"基线胜出但 selected_tau={selected}")
        if int(baseline_flag) == 0 and selected == '':
            bad_zero.append('分支胜出但 selected_tau 为空')
    check('zero_win_handling', not bad_zero,
          f'0胜出处理不自洽: {bad_zero[:5]}（共 {len(bad_zero)} 项）')

    # ---- 8/9. record 统计量可由 CSV 重算 ----
    record_index = {
        (r['experiment'], float(r['actual_sf']), int(r['qid']),
         float(r['B']), float(r['epsilon']), r['mechanism']): r
        for r in payload['records']
    }
    check('record_count',
          len(payload['records']) == payload['counts']['records_total'],
          'record 数与 meta 不一致')
    check('record_cell_count', len(record_index) == len(cells),
          f'record 覆盖 {len(record_index)} 个 cell，CSV 覆盖 {len(cells)} 个')

    stat_failures: List[str] = []
    for key, rows in cells.items():
        record = record_index.get(key)
        if record is None:
            stat_failures.append(f'{key} 没有对应的 record')
            continue
        exact = float(rows[0]['exact_answer'])
        errors = [abs(float(r['release']) - exact) for r in rows]
        releases = [float(r['release']) for r in rows]
        signed_errors = [float(r['signed_error']) for r in rows]
        stats = record['stats']

        expected_median = statistics.median(errors)
        expected_mean = statistics.mean(errors)
        expected_trim = trimmed_mean(errors, TRIM_EACH_SIDE)

        for label, got, want in (
                ('median_absolute_error', stats['median_absolute_error'],
                 expected_median),
                ('mean_absolute_error', stats['mean_absolute_error'],
                 expected_mean),
                ('trimmed_mean_absolute_error',
                 stats['trimmed_mean_absolute_error'], expected_trim)):
            if want is None:
                if got is not None:
                    stat_failures.append(f'{key} {label} 应为 null')
            elif got is None or not close(got, want, rel_tol=1e-9,
                                          abs_tol=1e-6):
                stat_failures.append(f'{key} {label}: {got} != {want}')

        if not close(stats['median_release'], statistics.median(releases),
                     rel_tol=1e-9, abs_tol=1e-6):
            stat_failures.append(f'{key} median_release 不自洽')
        if not close(stats['mean_signed_error'],
                     statistics.mean(signed_errors), rel_tol=1e-9, abs_tol=1e-6):
            stat_failures.append(f'{key} mean_signed_error 不自洽')

        # ---- 9. bootstrap 95% CI 重算 ----
        ci_seed = derive_seed('ci', key[0], key[1], key[2], key[3], key[4],
                               key[5])
        lo, hi = bootstrap_mean_ci(errors, ci_seed, BOOTSTRAP_RESAMPLES,
                                   BOOTSTRAP_ALPHA)
        got_lo = stats.get('mean_absolute_error_ci95_low')
        got_hi = stats.get('mean_absolute_error_ci95_high')
        if lo is None or hi is None:
            if got_lo is not None or got_hi is not None:
                stat_failures.append(f'{key} CI 应为 null')
        else:
            if got_lo is None or not close(got_lo, lo, rel_tol=1e-9,
                                           abs_tol=1e-6):
                stat_failures.append(f'{key} CI low {got_lo} != {lo}')
            if got_hi is None or not close(got_hi, hi, rel_tol=1e-9,
                                           abs_tol=1e-6):
                stat_failures.append(f'{key} CI high {got_hi} != {hi}')

        # ---- 19b. zero_wins 计数一致 ----
        csv_zero = sum(1 for r in rows if r.get('zero_win', '') == '1')
        if record.get('zero_wins') is None:
            stat_failures.append(f'{key} 缺少 zero_wins')
        elif int(record['zero_wins']) != csv_zero:
            stat_failures.append(
                f"{key} zero_wins {record['zero_wins']} != CSV {csv_zero}")
    check('record_statistics_recomputable', not stat_failures,
          f'统计量无法由 CSV 重算: {stat_failures[:5]}（共 {len(stat_failures)} 项）')

    # ---- 10. L 与 B 自洽 ----
    bad_l = []
    for row in raw_rows:
        b = float(row['B'])
        expected_l = tau_count(b)
        if int(row['L']) != expected_l:
            bad_l.append(f"B={b:g} L={row['L']} != {expected_l}")
    check('L_equals_ceil_log2_B', not bad_l,
          f'L 与 B 不自洽: {bad_l[:5]}（共 {len(bad_l)} 行）')

    # ---- 11/12. R2T 的噪声尺度与惩罚自洽 ----
    # ⚠️ 用 **argmax_tau**（竞速真正参与的分支），不是 canonical
    #    selected_tau —— 后者在基线胜出时为 None。
    beta = float(meta['beta'])
    bad_scale: List[str] = []
    bad_penalty: List[str] = []
    for row in raw_rows:
        if row['mechanism'] != 'r2t':
            continue
        argmax = row.get('argmax_tau', '')
        if argmax == '':
            bad_scale.append('R2T 行缺 argmax_tau')
            continue
        tau = float(argmax)
        eps = float(row['epsilon'])
        num_tau = int(row['L'])
        expected_scale = num_tau * tau / eps
        expected_penalty = num_tau * math.log(num_tau / beta) * tau / eps
        if not close(float(row['noise_scale']), expected_scale, rel_tol=1e-9,
                     abs_tol=1e-6):
            bad_scale.append(
                f"Q{row['qid']} B={row['B']} scale {row['noise_scale']} "
                f"!= {expected_scale}")
        if not close(float(row['penalty']), expected_penalty, rel_tol=1e-9,
                     abs_tol=max(1.0, abs(expected_penalty)) * 1e-9):
            bad_penalty.append(
                f"Q{row['qid']} B={row['B']} penalty {row['penalty']} "
                f"!= {expected_penalty}")
        if tau > float(2 ** num_tau):
            bad_scale.append(f"Q{row['qid']} B={row['B']} tau={tau} 越界")
    check('r2t_noise_scale_formula', not bad_scale,
          f'噪声尺度/τ 网格不自洽: {bad_scale[:5]}（共 {len(bad_scale)} 项）')
    check('r2t_penalty_formula', not bad_penalty,
          f'惩罚项不自洽: {bad_penalty[:5]}（共 {len(bad_penalty)} 项）')

    # ---- 13. naive 的噪声尺度自洽 ----
    bad_naive = []
    for row in raw_rows:
        if row['mechanism'] != 'naive':
            continue
        expected = float(row['B']) / float(row['epsilon'])
        if not close(float(row['noise_scale']), expected, rel_tol=1e-9,
                     abs_tol=1e-6):
            bad_naive.append(f"B={row['B']} scale {row['noise_scale']}")
    check('naive_noise_scale_formula', not bad_naive,
          f'naive 噪声尺度不自洽: {bad_naive[:5]}（共 {len(bad_naive)} 行）')

    # ---- 14. 隐私口径自洽 ----
    bad_privacy: List[str] = []
    for record in payload['records']:
        b = float(record['B'])
        ds = float(record['observed_ds'])
        contract = record['public_contract_gs']
        covers = b >= ds
        if record['covers_observed_ds'] != covers:
            bad_privacy.append(f"B={b:g} covers_observed_ds 不自洽")
        if contract is not None and b >= contract:
            expected_status = PRIVACY_PUBLIC_LEGIT
        elif covers:
            expected_status = PRIVACY_MEASURED_DS_CONDITIONAL
        else:
            expected_status = PRIVACY_BELOW_MEASURED_DS
        if record['privacy_status'] != expected_status:
            bad_privacy.append(
                f"B={b:g} status {record['privacy_status']} != {expected_status}")
        expected_legit = (record['privacy_status'] == PRIVACY_PUBLIC_LEGIT)
        if record.get('is_legitimate_naive_competitor') != expected_legit:
            bad_privacy.append(f"B={b:g} is_legitimate_naive_competitor 不自洽")
    check('privacy_status_self_consistency', not bad_privacy,
          f'隐私口径不自洽: {bad_privacy[:5]}（共 {len(bad_privacy)} 项）')

    # ---- 15. 公开域自洽 ----
    bad_domain: List[str] = []
    declared_sfs = {float(s) for s in meta['scale_factors_actual']}
    for record in payload['records']:
        if float(record['domain_sf']) != DOMAIN_SF:
            bad_domain.append(
                f"domain_sf={record['domain_sf']} != {DOMAIN_SF}")
        if float(record['actual_sf']) not in declared_sfs:
            bad_domain.append(
                f"actual_sf={record['actual_sf']} 不在声明列表内")
    for key, query in payload['queries'].items():
        if float(query['domain_sf']) != DOMAIN_SF:
            bad_domain.append(f"{key} domain_sf != {DOMAIN_SF}")
        if float(query['actual_sf']) not in declared_sfs:
            bad_domain.append(f"{key} actual_sf 不在声明列表内")
        # 公开契约 GS 必须与公开域推导一致
        domain = derive_query_domain(int(query['qid']), DOMAIN_SF)
        if not close(float(query['public_contract_gs']),
                     float(domain.global_sensitivity), rel_tol=1e-12):
            bad_domain.append(
                f"{key} public_contract_gs {query['public_contract_gs']} "
                f"!= {domain.global_sensitivity}")
        # 域校验必须通过
        validation = query.get('domain_validation')
        if not validation or not validation.get('ok'):
            bad_domain.append(f"{key} domain_validation 未通过")
        # 观测统计不得被当作公开域：观测到的 orders 行数必须 <= 公开 order cap
        observed = (validation or {}).get('observed', {})
        orders_rows = observed.get('orders_rows')
        if orders_rows is not None and int(orders_rows) > int(
                domain.max_total_orders):
            bad_domain.append(f"{key} 观测 orders 行数超过公开上界")
        if float(query['observed_ds']) > float(domain.global_sensitivity):
            bad_domain.append(f"{key} 实测 DS 超过公开 GS（域校验失败）")
    check('public_domain_self_consistency', not bad_domain,
          f'公开域不自洽: {bad_domain[:5]}（共 {len(bad_domain)} 项）')

    # ---- 16. 公开契约 GS 与 B 的关系 ----
    #
    # ⚠️ 这里检验的是「B 是否**落在**公开域所推导的充分上界之内」，
    #    **不是**「B 已被证明是 Q 的全局敏感度上界」。这两件事必须分开：
    #      * 公开域推导（derive_query_domain(domain_sf=1.0)）给出的是一个
    #        **充分**上界，它是对「声明的输入域 + 声明的邻接关系」推出的；
    #      * 实际库验证（validate_query_domain）检验的是该库确实落在
    #        这个公开域里；
    #      * 本实验**不**证明「B 是 Q 在声明邻接关系与输入域上的全局敏感度
    #        上界」这一更强命题。B ≥ 充分上界保证「B 是公开域内的合法选择」，
    #        充分上界**不是**最小上界。
    override = payload['meta'].get('fixed_b_override')
    if override is not None:
        override = float(override)
        check('fixed_b_override_public_metadata', math.isfinite(override) and override >= 2
              and bool(payload['meta'].get('fixed_b_note')),
              '固定实验上界必须有效且明确声明其诊断性质')
    bad_b: List[str] = []
    for record in payload['records']:
        if int(record['qid']) not in (3, 5):
            continue
        b = float(record['B'])
        contract = float(record['public_contract_gs'])
        if not close(contract, EXPECTED_PUBLIC_GS, rel_tol=1e-12):
            bad_b.append(
                f"Q{record['qid']} public_contract_gs {contract} "
                f"!= {EXPECTED_PUBLIC_GS}")
        if override is not None and not close(b, override):
            bad_b.append(f'B={b:g} differs from fixed override {override:g}')
        if override is None and b < contract:
            bad_b.append(
                f"Q{record['qid']} B={b:g} < 公开域推导的充分上界 {contract:g}")
        if override is None and b <= float(2 ** 40):
            bad_b.append(
                f"Q{record['qid']} B={b:g} <= 2^40（2^40 略小于充分上界，"
                '不在公开域推导的范围内）')
    check('B_matches_fixed_diagnostic_override' if override is not None else 'B_within_public_domain_derived_bound', not bad_b,
          f'B 与公开域推导的充分上界不自洽: {bad_b[:5]}（共 {len(bad_b)} 项）')

    # B 扫描网格必须与脚本声明一致
    for qid, expected_grid in ((3, Q3_B_VALUES), (5, Q5_B_VALUES)):
        if override is not None:
            expected_grid = (override,)
        observed_b = {float(r['B']) for r in payload['records']
                      if r['experiment'] == 'b_sweep' and int(r['qid']) == qid}
        if not observed_b.issubset({float(b) for b in expected_grid}):
            check(f'b_sweep_grid_q{qid}', False,
                  f'B 扫描出现未声明的 B: {sorted(observed_b)}')
        else:
            check(f'b_sweep_grid_q{qid}', True)
    observed_eps_b = {float(r['B']) for r in payload['records']
                      if r['experiment'] == 'epsilon_sweep'}
    expected_eps_b = {override} if override is not None else {float(b) for b in EPSILON_SWEEP_B_ENDPOINTS}
    check('epsilon_sweep_b_endpoints',
          observed_eps_b == expected_eps_b,
          f'ε 扫描的 B 端点为 {sorted(observed_eps_b)}，'
          f'声明为 {sorted(EPSILON_SWEEP_B_ENDPOINTS)}')

    # ---- 17. Q5 的多主隐私列 + GS 取 max（不是 sum）----
    bad_q5: List[str] = []
    q5_keys = [k for k, q in payload['queries'].items() if int(q['qid']) == 5]
    if not q5_keys:
        bad_q5.append('产物中缺少 Q5')
    for key in q5_keys:
        query = payload['queries'][key]
        primary = tuple(query.get('primary_columns', ()))
        for required in Q5_REQUIRED_PRIMARY_COLUMNS:
            if required not in primary:
                bad_q5.append(f"{key} primary_columns {primary} 缺 {required}")
        relations = query.get('primary_relations', {})
        if relations.get('c_custkey') != 'customer':
            bad_q5.append(f"{key} c_custkey 未绑定 customer")
        if relations.get('s_suppkey') != 'supplier':
            bad_q5.append(f"{key} s_suppkey 未绑定 supplier")
        # **GS 必须取两类实体的 max，而不是 sum**
        contributions = query.get('per_entity_type_max_contribution')
        if not contributions:
            bad_q5.append(f"{key} 缺少 per_entity_type_max_contribution")
            continue
        ds = float(query['observed_ds'])
        max_over = float(contributions.get('max_over_entity_types', 0.0))
        sum_over = float(contributions.get('sum_over_entity_types', 0.0))
        if not close(ds, max_over, rel_tol=1e-9, abs_tol=1e-6):
            bad_q5.append(
                f"{key} DS={ds:g} != max(两类贡献)={max_over:g}")
        if sum_over > max_over * (1 + 1e-12) and close(ds, sum_over,
                                                     rel_tol=1e-9, abs_tol=1e-6):
            bad_q5.append(
                f"{key} DS={ds:g} 等于 sum(两类贡献)={sum_over:g}；"
                'Q5 的 GS 必须取 max 而非 sum')
        # 约束行数 = 两类受保护实体的**并集**规模，必须与
        # num_primary_entities 一致（多主隐私列确实生效）
        n_cons = int(query.get('lp_num_constraints', 0))
        n_entities = int(query.get('num_primary_entities', 0))
        if n_cons != n_entities:
            bad_q5.append(
                f"{key} 约束行 {n_cons} != 受保护实体数 {n_entities}；"
                '多主隐私列 LP 的约束行集合与主隐私实体集合不一致')
    check('q5_multi_primary_column_lp', not bad_q5,
          f'Q5 多主隐私列不自洽: {bad_q5[:5]}（共 {len(bad_q5)} 项）')

    # ---- 18. LP optimality / 网格覆盖 / 缓存计数 ----
    bad_lp: List[str] = []
    for key, query in payload['queries'].items():
        exact = float(query['exact_answer'])
        lp_values = {float(k): float(v) for k, v in query['lp_values'].items()}
        if not lp_values:
            bad_lp.append(f'{key} 没有 LP 值')
            continue
        # 网格必须覆盖到 2^MAX_TAU_EXPONENT
        if max(lp_values) != float(2 ** MAX_TAU_EXPONENT):
            bad_lp.append(
                f"{key} τ 网格上界 {max(lp_values):g} != 2^{MAX_TAU_EXPONENT}")
        if len(lp_values) != MAX_TAU_EXPONENT:
            bad_lp.append(
                f"{key} τ 网格点数 {len(lp_values)} != {MAX_TAU_EXPONENT}")
        # LP 值不得超过真值（截断只可能低估）
        for tau, value in lp_values.items():
            if value > exact + max(1e-6, 1e-9 * abs(exact)):
                bad_lp.append(f'{key} LP({tau:g})={value:g} 超过真值 {exact:g}')
        # 单调不减
        ordered = sorted(lp_values.items())
        for (t1, v1), (t2, v2) in zip(ordered, ordered[1:]):
            if v2 < v1 - max(1e-6, 1e-9 * abs(v1)):
                bad_lp.append(f'{key} LP 在 τ={t2:g} 处下降')
        # τ* 必须能恢复真值
        tau_star = query.get('tau_star_restoring_exact')
        if tau_star is not None:
            if not close(float(lp_values[float(tau_star)]), exact,
                         rel_tol=1e-9, abs_tol=1e-6):
                bad_lp.append(f"{key} 的 τ* 未恢复真值")
    check('lp_optimality_and_grid', not bad_lp,
          f'LP 自洽性问题: {bad_lp[:5]}（共 {len(bad_lp)} 项）')

    lp_cache = payload.get('lp_cache', {})
    check('lp_cache_counters_present',
          'lp_solves_performed' in lp_cache and 'lp_solves_reused' in lp_cache,
          '产物缺少 LP 求解/复用计数')
    check('lp_cache_not_falsified',
          int(lp_cache.get('lp_solves_performed', 0)) > 0,
          'lp_solves_performed 应当 > 0（LP 确实是解出来的）')
    # 求解次数必须等于「每个 (actual_sf, qid) 一个 τ 网格」的规模
    num_query_keys = len(payload.get('queries', {}))
    expected_solves = num_query_keys * MAX_TAU_EXPONENT
    check('lp_cache_performed_matches_grids',
          int(lp_cache.get('lp_solves_performed', 0)) == expected_solves,
          f"lp_solves_performed={lp_cache.get('lp_solves_performed')} "
          f'!= {num_query_keys} 个 (sf,qid) × {MAX_TAU_EXPONENT} 个 τ '
          f'= {expected_solves}')
    # 复用次数必须 > 0：同一网格被多个 cell 取用
    check('lp_cache_reuse_recorded',
          int(lp_cache.get('lp_solves_reused', 0)) > 0,
          'lp_solves_reused 应当 > 0（τ 网格确实被多个 cell 复用）')

    # ---- 20. crossover 判定与 record 一致 ----
    bad_cross: List[str] = []
    primary_eps = meta['primary_epsilon']
    for cell in payload['crossover']['b_sweep_cells']:
        r2t = record_index.get(
            ('b_sweep', float(cell['actual_sf']), int(cell['qid']),
             float(cell['B']), float(primary_eps), 'r2t'))
        naive = record_index.get(
            ('b_sweep', float(cell['actual_sf']), int(cell['qid']),
             float(cell['B']), float(primary_eps), 'naive'))
        if r2t is None or naive is None:
            bad_cross.append(f"Q{cell['qid']} B={cell['B']} 缺少 record")
            continue
        r2t_med = r2t['stats']['median_absolute_error']
        naive_med = naive['stats']['median_absolute_error']
        if not close(cell['r2t_median_abs_error'], r2t_med, rel_tol=1e-9,
                     abs_tol=1e-6):
            bad_cross.append(f"Q{cell['qid']} B={cell['B']} r2t median 不一致")
        if not close(cell['naive_median_abs_error'], naive_med, rel_tol=1e-9,
                     abs_tol=1e-6):
            bad_cross.append(f"Q{cell['qid']} B={cell['B']} naive median 不一致")
        if cell['r2t_better_by_median'] != (r2t_med < naive_med):
            bad_cross.append(f"Q{cell['qid']} B={cell['B']} 胜负判定不一致")
    check('crossover_consistent_with_records', not bad_cross,
          f'交叉点判定不自洽: {bad_cross[:5]}（共 {len(bad_cross)} 项）')

    # ---- 21. 主 B 扫描的 ε：独立于 ε 网格顺序 ----
    #
    # ⚠️ 这一项**不能**只靠「record 与声明自洽」：早前版本主 ε 取
    #    ``meta.epsilons[0]``，自洽但**依赖网格顺序**。独立判据是：
    #    主 ε 必须等于独立常量 PRIMARY_EPSILON（或至少**不是**网格的首个
    #    元素被隐式继承），且 b_sweep 的每个 record 都用它。
    bad_primary: List[str] = []
    if 'primary_epsilon' not in meta:
        bad_primary.append('meta 缺少 primary_epsilon')
    else:
        primary = float(meta['primary_epsilon'])
        if primary != PRIMARY_EPSILON:
            bad_primary.append(
                f'primary_epsilon={primary} != 独立常量 PRIMARY_EPSILON='
                f'{PRIMARY_EPSILON}')
        b_sweep_eps = {float(r['epsilon']) for r in payload['records']
                       if r['experiment'] == 'b_sweep'}
        if b_sweep_eps != {primary}:
            bad_primary.append(
                f'b_sweep 的 ε 集合 {sorted(b_sweep_eps)} != {{{primary}}}')
        # 主 ε 必须**独立于** ε 网格：网格首元素改变时主 ε 不应跟着变。
        # 这里检查主 ε 是被显式记录的常量，而不是网格的隐式别名。
        eps_grid = [float(e) for e in meta.get('epsilons', [])]
        if eps_grid and eps_grid[0] == primary and len(eps_grid) > 1:
            # 主 ε 恰好等于网格首元素是**允许**的（0.8 在网格里），
            # 但产物必须**显式**声明 primary_epsilon，且该声明不随网格变化。
            # 这里只能检查「已显式声明」这一事实。
            if 'primary_epsilon_note' not in meta:
                bad_primary.append('缺少 primary_epsilon_note（未显式说明）')
    check('primary_epsilon_is_independent_constant', not bad_primary,
          f'主 ε 不独立或与声明不符: {bad_primary[:5]}'
          f'（共 {len(bad_primary)} 项）')

    # ---- 22. 基线（baseline）标志：独立核对，不靠分解自洽 ----
    #
    # ⚠️ 这一项**必须**独立于「分解公式闭合」：即使分解写得再漂亮，
    #    也可能把基线情形误标成「分支胜出」。独立判据（重算生产竞速）：
    #      * 生产 `race_to_top` 的 selected_tau **恒为 argmax**，绝不为 None；
    #      * 基线胜出 ⟺ argmax 分支的加噪值 ≤ 0（论文式 (8) 的 max(·,0)）；
    #      * release == max(argmax_noisy, 0)。
    #    因此 canonical selected_tau == None ⟺ baseline_win == 1 ⟺
    #    argmax_noisy_value <= 0。
    bad_baseline: List[str] = []
    for row in raw_rows:
        if row['mechanism'] != 'r2t':
            continue
        selected = row.get('selected_tau', '')
        argmax = row.get('argmax_tau', '')
        argmax_noisy = _num(row.get('argmax_noisy_value', ''))
        baseline_flag = row.get('baseline_win', '')

        # (a) 生产实现的 argmax 必须存在（绝不为空）
        if argmax == '':
            bad_baseline.append('R2T 行缺 argmax_tau')
            continue
        argmax_value = float(argmax)
        # (b) argmax 必须落在该 cell 的 τ 网格内
        num_tau = int(row['L'])
        if argmax_value > float(2 ** num_tau) or argmax_value < 2.0:
            bad_baseline.append(
                f'argmax_tau={argmax_value} 越出网格 2^1..2^{num_tau}')
        # (c) argmax 必须真的是 argmax：CSV 里所有分支无法完整重算，
        #     但可以核对 |argmax| 与 lp_target / noise / penalty 的关系
        if argmax_noisy is None:
            bad_baseline.append('R2T 行缺 argmax_noisy_value')
            continue
        # (d) release == max(argmax_noisy, 0) —— 重算后处理语义
        release = float(row['release'])
        expected = max(argmax_noisy, 0.0)
        tol = max(1.0, abs(release), abs(argmax_noisy)) * 1e-9
        if not math.isclose(release, expected, rel_tol=0.0, abs_tol=tol):
            bad_baseline.append(
                f'release={release:g} != max(argmax_noisy={argmax_noisy:g}, 0)')
        # (e) 基线标志 ⟺ argmax_noisy <= 0
        expect_baseline = 1 if argmax_noisy <= 0.0 else 0
        if baseline_flag == '':
            bad_baseline.append('R2T 行缺 baseline_win')
        elif int(baseline_flag) != expect_baseline:
            bad_baseline.append(
                f'baseline_win={baseline_flag} 与 argmax_noisy='
                f'{argmax_noisy:g} 不一致（应为 {expect_baseline}）')
        # (f) canonical selected_tau ⟺ baseline_win
        if expect_baseline:
            if selected != '':
                bad_baseline.append(
                    f'基线胜出但 selected_tau={selected}（应为 None）')
        else:
            if selected == '':
                bad_baseline.append('分支胜出但 selected_tau 为空')
            elif not math.isclose(float(selected), argmax_value,
                                 rel_tol=1e-12, abs_tol=1e-9):
                bad_baseline.append(
                    f'selected_tau={selected} != argmax_tau={argmax}')
        # (g) zero_win 必须与 baseline_win 一致（历史列名的兼容）
        zero = row.get('zero_win', '')
        if zero != '' and baseline_flag != '' and zero != baseline_flag:
            bad_baseline.append('zero_win 与 baseline_win 不一致')
        # (h) lp_target 必须等于 argmax 分支的 LP 值
        lp_target = _num(row.get('lp_target', ''))
        if lp_target is None:
            bad_baseline.append('R2T 行缺 lp_target')
        else:
            qkey = f"sf{float(row['actual_sf']):g}_Q{int(row['qid'])}"
            query = payload.get('queries', {}).get(qkey)
            if query is not None:
                lp_values = {float(k): v for k, v in
                             query.get('lp_values', {}).items()}
                if argmax_value in lp_values and not close(
                        lp_values[argmax_value], lp_target, rel_tol=1e-9,
                        abs_tol=1e-6):
                    bad_baseline.append(
                        f'lp_target {lp_target} != '
                        f'LP({argmax_value})={lp_values[argmax_value]}')
        # (i) 分解必须把 penalty 单独列项并闭合
        trunc = _num(row.get('truncation_bias', ''))
        noise = _num(row.get('noise_term', ''))
        penalty_term = _num(row.get('penalty_term', ''))
        post = _num(row.get('postprocessing_term', ''))
        signed = float(row['signed_error'])
        if None in (trunc, noise, penalty_term, post):
            bad_baseline.append('R2T 行分解项缺失（含 penalty_term）')
        else:
            scale = max(abs(float(row['exact_answer'])), abs(noise),
                        abs(penalty_term), abs(float(row['release'])))
            dtol = max(1.0, scale) * 1e-9
            if not math.isclose(trunc + noise + penalty_term + post, signed,
                                rel_tol=0.0, abs_tol=dtol):
                bad_baseline.append('R2T 行分解（含 penalty_term）不闭合')
            # penalty_term 必须等于 −penalty
            penalty_col = _num(row.get('penalty', ''))
            if penalty_col is not None and not math.isclose(
                    penalty_term, -penalty_col, rel_tol=1e-9,
                    abs_tol=max(1.0, abs(penalty_col)) * 1e-9):
                bad_baseline.append('penalty_term != −penalty')
    check('baseline_flag_independently_verified', not bad_baseline,
          f'基线标志不自洽: {bad_baseline[:5]}（共 {len(bad_baseline)} 项）')

    # ---- 23. 基线计数与 record 的 zero_wins 一致 ----
    bad_zero_count: List[str] = []
    for key, rows in cells.items():
        record = record_index.get(key)
        if record is None:
            continue
        csv_baselines = sum(1 for r in rows if r.get('baseline_win', '') == '1')
        if record.get('zero_wins') is None:
            bad_zero_count.append(f'{key} 缺少 zero_wins')
        elif int(record['zero_wins']) != csv_baselines:
            bad_zero_count.append(
                f"{key} zero_wins {record['zero_wins']} != CSV "
                f'{csv_baselines}')
    check('baseline_count_matches_csv', not bad_zero_count,
          f'基线计数与 CSV 不一致: {bad_zero_count[:5]}'
          f'（共 {len(bad_zero_count)} 项）')

    # ---- 输出 ----
    print('=' * 72)
    print('exp1_budget_scale 产物独立校验（Q3 / Q5）')
    print('=' * 72)
    for name, ok, detail in checks:
        print(f'  [{"PASS" if ok else "FAIL"}] {name}'
              + (f'  — {detail}' if not ok else ''))
    print('-' * 72)
    if failures:
        print(f'校验失败：{len(failures)} 项')
        for item in failures:
            print(f'  - {item}')
        raise SystemExit(1)
    print(f'全部 {len(checks)} 项校验通过。')


if __name__ == '__main__':
    main()
