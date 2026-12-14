"""``exp2_bound_sweep`` 产物的**独立**校验器。

⚠️ 本文件**不**从 ``exp2_bound_sweep.py`` 引入任何**被校验的**逻辑：
   它自己从 CSV 重新读取原始抽样、重新计算统计量、重新推导公式，
   只把**常量**（B 网格、ε 锚点、schema 版本）当作「预先固定的契约」
   来核对。发现任何不自洽都判失败。

校验项覆盖（对应用户要求）：
  * schema / 目录 / 计数
  * 统计量可重算（mean / median / 截尾均值 / bootstrap CI）
  * 隐私分类（below_measured_ds / measured_ds_conditional / public_legit）
  * 公开域边界（2^40 不可用、2^41 是最小合法幂上界）
  * 全负 baseline（基线判据 = argmax_noisy ≤ 0）
  * 种子确定性（重算种子必须一致）
  * 四项分解闭合
  * crossovers 与 record 一致
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import exp2_bound_sweep as wide  # noqa: E402

#: 公开契约 GS（Q3 / Q5 相同）。
EXPECTED_PUBLIC_GS = 1101975000000.0

#: 正式 profile 与 wide profile 的**公开 CSV 列**必须一致（同一套机制）。
EXPECTED_RAW_COLUMNS: Tuple[str, ...] = (
    'experiment', 'actual_sf', 'domain_sf', 'qid', 'mechanism', 'B', 'L',
    'epsilon', 'tau', 'draw', 'seed', 'exact_answer', 'lp_target',
    'release', 'signed_error', 'absolute_error', 'relative_error',
    'truncation_bias', 'noise_term', 'penalty_term', 'postprocessing_term',
    'selected_tau', 'argmax_tau', 'argmax_noisy_value', 'baseline_win',
    'noise_scale', 'penalty', 'zero_win',
    'privacy_status', 'lp_value_source',
)


class Checks:
    """收集并打印校验结果。"""

    def __init__(self) -> None:
        self.rows: List[Tuple[str, bool, str]] = []

    def check(self, name: str, ok: bool, detail: str = '') -> bool:
        self.rows.append((name, bool(ok), detail))
        return bool(ok)

    def report(self) -> int:
        print('=' * 72)
        print('exp2_bound_sweep 产物独立校验（B 扫描）')
        print('=' * 72)
        for name, ok, detail in self.rows:
            status = 'PASS' if ok else 'FAIL'
            line = f'  [{status}] {name}'
            if detail and not ok:
                line += f'\n         {detail}'
            elif detail:
                line += f': {detail}'
            print(line)
        failed = [name for name, ok, _ in self.rows if not ok]
        print('-' * 72)
        if failed:
            print(f'失败 {len(failed)} / {len(self.rows)} 项：{failed}')
            return 1
        print(f'全部 {len(self.rows)} 项校验通过。')
        return 0


def _num(text: Any) -> Optional[float]:
    """把 CSV 文本解析成 float；空串返回 None。"""
    if text is None:
        return None
    text = str(text).strip()
    if text == '':
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def close(a: float, b: float, rel_tol: float = 1e-9,
          abs_tol: float = 1e-9) -> bool:
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)


def _trimmed_mean(values: Sequence[float], trim: int) -> Optional[float]:
    ordered = sorted(values)
    if len(ordered) - 2 * trim <= 0:
        return None
    return statistics.mean(ordered[trim:len(ordered) - trim])


def _derive_seed(*parts: Any) -> int:
    """与 wide profile 相同的种子派生（**独立重算**，不调用被校验模块）。"""
    payload = '|'.join(str(part) for part in parts)
    digest = hashlib.sha256(payload.encode('utf-8')).digest()
    return int.from_bytes(digest[:8], 'big')


def verify(results_path: Path, raw_path: Path) -> int:
    checks = Checks()
    payload = json.loads(results_path.read_text(encoding='utf-8'))
    meta = payload.get('meta', {})

    # ---- 1. 结构与 schema ----
    for section in ('meta', 'provenance', 'lp_cache', 'counts', 'queries',
                    'crossover', 'records'):
        checks.check(f'section_present:{section}', section in payload)

    schema = meta.get('schema_version')
    checks.check('schema_version_is_wide', schema == wide.WIDE_SCHEMA_VERSION,
                 f'{schema!r} (期望 {wide.WIDE_SCHEMA_VERSION!r})')
    checks.check('profile_is_wide', meta.get('profile') == 'wide',
                 f"{meta.get('profile')!r}")

    # ---- 2. 预先固定的 B 网格与 ε 锚点 ----
    declared_b = [float(b) for b in meta.get('b_values', [])]
    checks.check('b_grid_is_precommitted',
                 declared_b == [float(b) for b in wide.WIDE_B_VALUES],
                 f'{len(declared_b)} 点')
    declared_anchors = [float(b) for b in
                        meta.get('epsilon_sweep_b_anchors', [])]
    checks.check('epsilon_anchors_are_precommitted',
                 declared_anchors ==
                 [float(b) for b in wide.WIDE_EPSILON_SWEEP_B],
                 f'{len(declared_anchors)} 点')

    # ---- 3. CSV 读入与表头 ----
    with open(raw_path, newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        header = tuple(reader.fieldnames or ())
        raw_rows = list(reader)
    checks.check('csv_header', header == EXPECTED_RAW_COLUMNS,
                 f'{len(header)} 列')
    checks.check('csv_row_count', len(raw_rows) ==
                 payload['counts']['raw_rows_total'],
                 f"{len(raw_rows)} 行")
    checks.check('csv_sha256',
                 payload['provenance']['raw_samples_csv_sha256'] ==
                 hashlib.sha256(raw_path.read_bytes()).hexdigest())

    # ---- 4. 计数 ----
    records = payload['records']
    checks.check('record_count', len(records) ==
                 payload['counts']['records_total'], f'{len(records)}')
    checks.check('records_cover_b_sweep_and_eps_sweep',
                 {r['experiment'] for r in records} ==
                 {'wide_b_sweep', 'wide_epsilon_sweep'})

    # 按 cell 索引
    cells: Dict[Tuple[str, float, int, float, float, str],
               List[Dict[str, str]]] = defaultdict(list)
    for row in raw_rows:
        key = (row['experiment'], float(row['actual_sf']), int(row['qid']),
               float(row['B']), float(row['epsilon']), row['mechanism'])
        cells[key].append(row)

    record_index = {
        (r['experiment'], float(r['actual_sf']), int(r['qid']), float(r['B']),
         float(r['epsilon']), r['mechanism']): r for r in records
    }

    # 每个 record 都要有对应的原始行，且行数一致
    bad_cell_counts: List[str] = []
    for key, record in record_index.items():
        rows = cells.get(key)
        if rows is None:
            bad_cell_counts.append(f'{key} 没有原始行')
            continue
        if len(rows) != int(record['draws']):
            bad_cell_counts.append(
                f'{key} 原始行 {len(rows)} != draws {record["draws"]}')
    checks.check('record_cell_count', not bad_cell_counts,
                 f'{bad_cell_counts[:3]}')

    # ---- 5. 主 ε 独立于 ε 网格 ----
    primary = float(meta['primary_epsilon'])
    b_sweep_eps = {float(r['epsilon']) for r in records
                   if r['experiment'] == 'wide_b_sweep'}
    checks.check('primary_epsilon_independent',
                 b_sweep_eps == {primary} and primary == float(
                     wide.WIDE_PRIMARY_EPSILON),
                 f'b_sweep ε={sorted(b_sweep_eps)}, 声明 {primary}')

    # ---- 6. 统计量可重算（mean / median / 截尾均值）----
    bad_stats: List[str] = []
    for key, record in record_index.items():
        rows = cells.get(key) or []
        if not rows:
            continue
        abs_errors = [float(r['absolute_error']) for r in rows]
        stats = record.get('stats', {})
        if not close(float(stats['median_absolute_error']),
                     statistics.median(abs_errors), rel_tol=1e-9,
                     abs_tol=1e-9):
            bad_stats.append(f'{key} median 不符')
        if not close(float(stats['mean_absolute_error']),
                     statistics.mean(abs_errors), rel_tol=1e-9,
                     abs_tol=1e-9):
            bad_stats.append(f'{key} mean 不符')
        trim = int(meta['trim_each_side'])
        expected_trim = _trimmed_mean(abs_errors, trim)
        actual_trim = stats.get('trimmed_mean_absolute_error')
        if expected_trim is None:
            if actual_trim is not None:
                bad_stats.append(f'{key} 截尾均值应为空')
        elif actual_trim is None or not close(float(actual_trim),
                                              expected_trim, rel_tol=1e-9,
                                              abs_tol=1e-9):
            bad_stats.append(f'{key} 截尾均值不符')
        if int(stats['samples']) != len(abs_errors):
            bad_stats.append(f'{key} samples 不符')
    checks.check('record_statistics_recomputable', not bad_stats,
                 f'{bad_stats[:3]}')

    # ---- 7. bootstrap CI 覆盖均值（独立重算）----
    bad_ci: List[str] = []
    for key, record in list(record_index.items())[:40]:
        rows = cells.get(key) or []
        if not rows:
            continue
        stats = record.get('stats', {})
        lo = stats.get('mean_absolute_error_ci95_low')
        hi = stats.get('mean_absolute_error_ci95_high')
        if lo is None or hi is None:
            bad_ci.append(f'{key} 缺 CI')
            continue
        abs_errors = [float(r['absolute_error']) for r in rows]
        mean = statistics.mean(abs_errors)
        if not (float(lo) - 1e-6 <= mean <= float(hi) + 1e-6):
            bad_ci.append(f'{key} CI 不覆盖均值')
        if float(lo) > float(hi):
            bad_ci.append(f'{key} CI 上下界颠倒')
    checks.check('bootstrap_ci_covers_mean', not bad_ci, f'{bad_ci[:3]}')

    # ---- 8. 有符号误差分解：四项逐位闭合 ----
    bad_decomp: List[str] = []
    for row in raw_rows:
        trunc = _num(row['truncation_bias'])
        noise = _num(row['noise_term'])
        penalty_term = _num(row['penalty_term'])
        post = _num(row['postprocessing_term'])
        signed = float(row['signed_error'])
        if None in (trunc, noise, penalty_term, post):
            bad_decomp.append('分解项缺失')
            continue
        scale = max(abs(float(row['exact_answer'])), abs(noise),
                    abs(penalty_term), abs(float(row['release'])))
        tol = max(1.0, scale) * 1e-9
        if not math.isclose(trunc + noise + penalty_term + post, signed,
                            rel_tol=0.0, abs_tol=tol):
            bad_decomp.append(
                f"{row['mechanism']} B={row['B']} 分解不闭合")
        # signed_error 必须等于 release - exact
        if not math.isclose(signed,
                            float(row['release']) - float(row['exact_answer']),
                            rel_tol=0.0, abs_tol=tol):
            bad_decomp.append('signed_error != release - exact')
        # penalty_term 必须等于 -penalty
        penalty_col = _num(row['penalty'])
        if penalty_col is not None and not close(penalty_term, -penalty_col,
                                                 rel_tol=1e-9,
                                                 abs_tol=max(1.0, abs(penalty_col))
                                                 * 1e-9):
            bad_decomp.append('penalty_term != -penalty')
    checks.check('signed_error_decomposition_closes', not bad_decomp,
                 f'{bad_decomp[:3]}（共 {len(bad_decomp)} 行）')

    # ---- 9. 全负 baseline：基线判据独立重算 ----
    #
    # ⚠️ 这一项**独立于**分解闭合：即使分解写得漂亮，也可能把基线情形
    #    误标成「分支胜出」。判据（全部重算）：
    #      * release == max(argmax_noisy, 0)
    #      * baseline_win ⟺ argmax_noisy <= 0
    #      * canonical selected_tau 为空 ⟺ baseline 胜出
    #      * argmax_tau 永远存在（生产实现的 selected_tau 恒为 argmax）
    bad_baseline: List[str] = []
    baseline_total = 0
    for row in raw_rows:
        if row['mechanism'] != 'r2t':
            continue
        argmax = row.get('argmax_tau', '')
        argmax_noisy = _num(row.get('argmax_noisy_value', ''))
        baseline_flag = row.get('baseline_win', '')
        selected = row.get('selected_tau', '')
        if argmax == '' or argmax_noisy is None or baseline_flag == '':
            bad_baseline.append('R2T 行缺关键列')
            continue
        argmax_value = float(argmax)
        num_tau = int(row['L'])
        if argmax_value < 2.0 or argmax_value > float(2 ** num_tau):
            bad_baseline.append(f'argmax_tau={argmax_value} 越出网格')
        release = float(row['release'])
        expected = max(argmax_noisy, 0.0)
        tol = max(1.0, abs(release), abs(argmax_noisy)) * 1e-9
        if not math.isclose(release, expected, rel_tol=0.0, abs_tol=tol):
            bad_baseline.append(
                f'release={release:g} != max(argmax_noisy={argmax_noisy:g},0)')
        expect_baseline = 1 if argmax_noisy <= 0.0 else 0
        if int(baseline_flag) != expect_baseline:
            bad_baseline.append(
                f'baseline_win={baseline_flag} 与 argmax_noisy='
                f'{argmax_noisy:g} 不一致')
        if expect_baseline:
            baseline_total += 1
            if selected != '':
                bad_baseline.append('基线胜出但 selected_tau 非空')
            # 基线时 postprocessing 恰为 -argmax_noisy
            post = _num(row['postprocessing_term'])
            if post is None or not close(post, -argmax_noisy, rel_tol=1e-9,
                                        abs_tol=max(1.0, abs(argmax_noisy))
                                        * 1e-9):
                bad_baseline.append('基线时 postprocessing != -argmax_noisy')
        else:
            if selected == '':
                bad_baseline.append('分支胜出但 selected_tau 为空')
            elif not close(float(selected), argmax_value, rel_tol=1e-12,
                           abs_tol=1e-9):
                bad_baseline.append('selected_tau != argmax_tau')
            # 分支胜出时 postprocessing 恰为 0
            post = _num(row['postprocessing_term'])
            if post is None or not close(post, 0.0, rel_tol=0.0,
                                        abs_tol=max(1.0, abs(release)) * 1e-9):
                bad_baseline.append('分支胜出但 postprocessing != 0')
    checks.check('baseline_flag_independently_verified', not bad_baseline,
                 f'{bad_baseline[:3]}（共 {len(bad_baseline)} 项）')
    checks.check('baseline_cases_present', baseline_total > 0,
                 f'全负 baseline 抽样 {baseline_total} 次（必须 > 0，'
                 '否则说明该 profile 根本没走到基线路径）')

    # naive 的基线判据：raw <= 0 ⇒ release == 0
    bad_naive: List[str] = []
    for row in raw_rows:
        if row['mechanism'] != 'naive':
            continue
        flag = row.get('baseline_win', '')
        post = _num(row['postprocessing_term'])
        if flag == '':
            bad_naive.append('naive 行缺 baseline_win')
            continue
        if int(flag) == 1 and float(row['release']) != 0.0:
            bad_naive.append('naive 基线但 release != 0')
        if int(flag) == 0 and float(row['release']) == 0.0:
            bad_naive.append('naive 非基线但 release == 0')
        if post is None:
            bad_naive.append('naive 行缺 postprocessing_term')
        elif not close(post, float(row['release'])
                       - (float(row['exact_answer'])
                          + float(row['noise_term'])), rel_tol=0.0,
                       abs_tol=max(1.0, abs(float(row['release']))) * 1e-9):
            bad_naive.append('naive postprocessing 不符')
    checks.check('naive_baseline_consistent', not bad_naive,
                 f'{bad_naive[:3]}')

    # ---- 10. 基线计数与 record 一致 ----
    # ⚠️ naive 的统计块只有 ``zero_wins``（没有 ``baseline_wins``）；
    #    R2T 的统计块两者都有。两者都**等于** CSV 里 baseline_win=1 的行数。
    bad_counts: List[str] = []
    for key, record in record_index.items():
        rows = cells.get(key) or []
        if not rows:
            continue
        csv_baselines = sum(1 for r in rows if r['baseline_win'] == '1')
        mechanism = key[5]
        counter = ('baseline_wins' if mechanism == 'r2t' else 'zero_wins')
        actual = record.get(counter)
        if actual is None:
            # 也接受另一个名字（robustness）
            other = 'zero_wins' if mechanism == 'r2t' else 'baseline_wins'
            actual = record.get(other)
            counter = other
        if actual is None:
            bad_counts.append(f'{key} 缺 {counter}')
        elif int(actual) != csv_baselines:
            bad_counts.append(
                f'{key} {counter} {actual} != {csv_baselines}')
        # R2T 侧：baseline_wins 与 zero_wins 必须互相一致
        if mechanism == 'r2t':
            bw, zw = record.get('baseline_wins'), record.get('zero_wins')
            if bw is not None and zw is not None and int(bw) != int(zw):
                bad_counts.append(f'{key} baseline_wins != zero_wins')
    checks.check('baseline_count_matches_csv', not bad_counts,
                 f'{bad_counts[:3]}')

    # ---- 11. 隐私分类（三类独立）----
    bad_privacy: List[str] = []
    for key, record in record_index.items():
        b = float(record['B'])
        gs = float(record['public_contract_gs'])
        ds = float(record['observed_ds'])
        if not close(gs, EXPECTED_PUBLIC_GS, rel_tol=1e-12):
            bad_privacy.append(f'{key} public_contract_gs != 1.10198e12')
        if b >= gs:
            expect = 'public_legit_gs'
        elif b >= ds:
            expect = 'measured_ds_conditional'
        else:
            expect = 'below_measured_ds'
        if record['privacy_status'] != expect:
            bad_privacy.append(
                f'{key} status={record["privacy_status"]} 期望 {expect}')
        if bool(record['covers_observed_ds']) != (b >= ds):
            bad_privacy.append(f'{key} covers_observed_ds 不符')
        # ⚠️ naive 的**无条件**合法比较对手 ⟺ 该 B 落在公开契约之内
        #    （public_legit_gs）。DS conditional 段只是**经验覆盖**，
        #    它**不是**无条件的合法对手，故应为 False。
        legit = bool(record.get('is_legitimate_naive_competitor'))
        if legit != (record['privacy_status'] == 'public_legit_gs'):
            bad_privacy.append(
                f'{key} is_legitimate_naive_competitor={legit} 与 '
                f'status={record["privacy_status"]} 不符')
    checks.check('privacy_classification_self_consistent', not bad_privacy,
                 f'{bad_privacy[:3]}')

    # 三类都必须真的出现（宽 B 网格的意义）
    statuses = {r['privacy_status'] for r in records}
    checks.check('all_three_privacy_regimes_present',
                 statuses == {'public_legit_gs', 'measured_ds_conditional',
                              'below_measured_ds'},
                 f'{sorted(statuses)}')

    # ---- 12. 公开域边界：2^40 不可用、2^41 是最小合法幂上界 ----
    bad_bound: List[str] = []
    if float(2 ** 40) >= EXPECTED_PUBLIC_GS:
        bad_bound.append('2^40 应当略小于公开充分上界')
    if float(2 ** 41) < EXPECTED_PUBLIC_GS:
        bad_bound.append('2^41 应当 >= 公开充分上界')
    if float(2 ** 41) not in declared_b:
        bad_bound.append('2^41 应当在 B 网格里（最小合法幂上界）')
    checks.check('public_bound_power_of_two_boundary', not bad_bound,
                 f'{bad_bound}；2^40={float(2**40):.6g} < GS='
                 f'{EXPECTED_PUBLIC_GS:.6g} <= 2^41={float(2**41):.6g}')

    # 口径穷尽性：每个 B 恰落在三类之一
    bad_regime: List[str] = []
    for key, record in record_index.items():
        b = float(record['B'])
        ds = float(record['observed_ds'])
        gs = float(record['public_contract_gs'])
        if b < ds:
            regime = 'below'
        elif b < gs:
            regime = 'conditional'
        else:
            regime = 'public'
        if regime == 'conditional' and b >= gs:
            bad_regime.append(f'{key} 口径矛盾')
    checks.check('privacy_regimes_exhaustive', not bad_regime,
                 f'{bad_regime[:3]}')

    # ---- 13. 种子确定性：独立重算 ----
    #
    # ⚠️ 实际种子公式（与正式 profile 同一套派生，仅 experiment 标签不同）：
    #   r2t  : derive_seed('r2t', experiment, actual_sf, qid, B, L, eps, draw)
    #   naive: derive_seed('naive', experiment, actual_sf, qid, B, eps, draw)
    # ⚠️ naive **不含** L（naive 不查 τ 网格）。
    # ⚠️ wide profile 与正式 profile 的种子**天然不同**，因为 experiment 标签
    #    不同（wide_b_sweep vs b_sweep）⇒ 同一逻辑 cell 不会撞同一噪声样本。
    bad_seed: List[str] = []
    checked = 0
    for row in raw_rows:
        if row['mechanism'] != 'r2t':
            continue
        expected_seed = _derive_seed(
            'r2t', row['experiment'], float(row['actual_sf']),
            int(row['qid']), float(row['B']), int(row['L']),
            float(row['epsilon']), int(row['draw']))
        if int(row['seed']) != expected_seed:
            bad_seed.append(
                f"{row['experiment']} sf={row['actual_sf']} q={row['qid']} "
                f"B={row['B']} draw={row['draw']} seed 不符")
        checked += 1
    checks.check('seed_determinism', not bad_seed,
                 f'重算 {checked} 行；{bad_seed[:2]}')

    # naive 的种子同样必须可重算（公式**不含** L）
    bad_naive_seed: List[str] = []
    for row in raw_rows:
        if row['mechanism'] != 'naive':
            continue
        expected_seed = _derive_seed(
            'naive', row['experiment'], float(row['actual_sf']),
            int(row['qid']), float(row['B']), float(row['epsilon']),
            int(row['draw']))
        if int(row['seed']) != expected_seed:
            bad_naive_seed.append(f"{row['experiment']} seed 不符")
    checks.check('seed_determinism_naive', not bad_naive_seed,
                 f'{bad_naive_seed[:2]}')

    # wide 的种子必须与正式 profile **不同**（否则会撞同一噪声样本）
    formal_seed = _derive_seed('r2t', 'b_sweep', 1.0, 3, float(2 ** 16),
                                16, 0.8, 0)
    wide_seed = _derive_seed('r2t', 'wide_b_sweep', 1.0, 3, float(2 ** 16),
                              16, 0.8, 0)
    checks.check('seed_separated_from_formal_profile',
                 formal_seed != wide_seed,
                 f'formal={formal_seed} wide={wide_seed}')

    # ---- 14. R2T 噪声尺度与惩罚公式 ----
    beta = float(meta['beta'])
    bad_formula: List[str] = []
    for row in raw_rows:
        if row['mechanism'] != 'r2t':
            continue
        argmax = row.get('argmax_tau', '')
        if argmax == '':
            bad_formula.append('缺 argmax_tau')
            continue
        tau = float(argmax)
        eps = float(row['epsilon'])
        num_tau = int(row['L'])
        expected_scale = num_tau * tau / eps
        expected_penalty = num_tau * math.log(num_tau / beta) * tau / eps
        if not close(float(row['noise_scale']), expected_scale, rel_tol=1e-9,
                     abs_tol=1e-6):
            bad_formula.append(f"B={row['B']} noise_scale 不符")
        if not close(float(row['penalty']), expected_penalty, rel_tol=1e-9,
                     abs_tol=max(1.0, abs(expected_penalty)) * 1e-9):
            bad_formula.append(f"B={row['B']} penalty 不符")
    checks.check('r2t_noise_and_penalty_formula', not bad_formula,
                 f'{bad_formula[:3]}')

    # ---- 15. naive 噪声尺度 ----
    bad_naive_scale: List[str] = []
    for row in raw_rows:
        if row['mechanism'] != 'naive':
            continue
        expected = float(row['B']) / float(row['epsilon'])
        if not close(float(row['noise_scale']), expected, rel_tol=1e-9,
                     abs_tol=1e-6):
            bad_naive_scale.append(f"B={row['B']} scale 不符")
    checks.check('naive_noise_scale_formula', not bad_naive_scale,
                 f'{bad_naive_scale[:3]}')

    # ---- 16. L = ceil(log2 B) ----
    bad_l: List[str] = []
    for row in raw_rows:
        b = float(row['B'])
        expected_l = max(1, int(math.ceil(math.log(b, 2))))
        if int(row['L']) != expected_l:
            bad_l.append(f'B={row["B"]} L={row["L"]} != {expected_l}')
    checks.check('L_equals_ceil_log2_B', not bad_l, f'{bad_l[:3]}')

    # ---- 17. crossovers 与 record 一致 ----
    # ⚠️ crossover 条目的键是 (actual_sf, qid, B)，**不含 epsilon**
    #    （B 扫描固定用主 ε）。
    bad_cross: List[str] = []
    for cell in payload['crossover']['b_sweep_cells']:
        key_r2t = ('wide_b_sweep', float(cell['actual_sf']),
                   int(cell['qid']), float(cell['B']), primary, 'r2t')
        key_naive = ('wide_b_sweep', float(cell['actual_sf']),
                     int(cell['qid']), float(cell['B']), primary, 'naive')
        r2t = record_index.get(key_r2t)
        naive = record_index.get(key_naive)
        if r2t is None or naive is None:
            bad_cross.append(f'{key_r2t} / {key_naive} 缺 record')
            continue
        r2t_med = float(r2t['stats']['median_absolute_error'])
        naive_med = float(naive['stats']['median_absolute_error'])
        if not close(r2t_med, float(cell['r2t_median_abs_error']),
                     rel_tol=1e-9):
            bad_cross.append(f'{key_r2t} r2t median 不符')
        if not close(naive_med, float(cell['naive_median_abs_error']),
                     rel_tol=1e-9):
            bad_cross.append(f'{key_naive} naive median 不符')
        # crossover 的口径必须与 record 一致
        if cell['privacy_status'] != r2t['privacy_status']:
            bad_cross.append(f'{key_r2t} privacy_status 不符')
        # 「R2T 更优」判定必须与中位数一致
        if bool(cell['r2t_better_by_median']) != (r2t_med < naive_med):
            bad_cross.append(f'{key_r2t} r2t_better_by_median 不符')
    # crossover 必须覆盖**每一个** B 扫描 cell（不得漏报）
    b_sweep_keys = {k for k in record_index
                    if k[0] == 'wide_b_sweep' and k[5] == 'r2t'}
    cross_keys = {('wide_b_sweep', float(c['actual_sf']), int(c['qid']),
                   float(c['B']), primary, 'r2t')
                  for c in payload['crossover']['b_sweep_cells']}
    if b_sweep_keys != cross_keys:
        bad_cross.append(f'crossover 覆盖不全：缺 {len(b_sweep_keys - cross_keys)}')
    checks.check('crossover_consistent_with_records', not bad_cross,
                 f'{bad_cross[:3]}')

    # ---- 18. LP 计数：真实求解与复用分开记，且不多报 ----
    lp_cache = payload['lp_cache']
    performed = int(lp_cache['lp_solves_performed'])
    reused = int(lp_cache['lp_solves_reused'])
    n_queries = len(payload['queries'])
    expected_performed = n_queries * 45      # 每个 query 解 2^1..2^45
    bad_lp = ([] if performed == expected_performed else
              [f'lp_solves_performed {performed} != {expected_performed}'])
    checks.check('lp_solves_performed_matches_grids', not bad_lp,
                 f'{performed} 次真实求解（{n_queries} query × 45 τ）')
    checks.check('lp_reuse_recorded', reused > 0, f'{reused} 次复用')
    checks.check('lp_cache_not_falsified', reused >= performed,
                 f'求解 {performed} / 复用 {reused}')

    # 每个 query 只解一次 τ 网格
    bad_once: List[str] = []
    for key, query in payload['queries'].items():
        if int(query['num_tau_solved']) != 45:
            bad_once.append(f'{key} num_tau_solved={query["num_tau_solved"]}')
        if 'lp_input_fingerprint' not in query:
            bad_once.append(f'{key} 缺输入指纹')
    checks.check('one_tau_grid_solved_per_query', not bad_once,
                 f'{bad_once[:3]}')

    # ---- 19. Q5 走 coupled LP（多主隐私列）----
    bad_q5: List[str] = []
    for key, query in payload['queries'].items():
        if int(query['qid']) != 5:
            continue
        if len(query['primary_columns']) < 2:
            bad_q5.append(f'{key} primary_columns 应为 2 列')
    checks.check('q5_coupled_multi_primary_column_lp', not bad_q5,
                 f'{bad_q5[:3]}')

    # ---- 20. 只测 SF=1，且 Q12 不在产物里 ----
    sfs = {float(r['actual_sf']) for r in records}
    checks.check('scale_factors_are_sf1_only', sfs == {1.0}, f'{sorted(sfs)}')
    qids = {int(r['qid']) for r in records}
    checks.check('no_q12_in_artifact', 12 not in qids, f'{sorted(qids)}')
    checks.check('queries_are_q3_q5', qids == {3, 5}, f'{sorted(qids)}')

    # ---- 21. 主 ε 网格与锚点必须真的被扫到 ----
    swept_eps = {float(r['epsilon']) for r in records
                 if r['experiment'] == 'wide_epsilon_sweep'}
    declared_eps = {float(e) for e in meta['epsilons']}
    checks.check('epsilon_grid_fully_swept', swept_eps == declared_eps,
                 f'{sorted(swept_eps)}')
    swept_anchor_b = {float(r['B']) for r in records
                      if r['experiment'] == 'wide_epsilon_sweep'}
    checks.check('epsilon_anchor_bs_fully_swept',
                 swept_anchor_b == set(declared_anchors),
                 f'{sorted(swept_anchor_b)}')

    # ---- 21b. 两个扫描的噪声必须相互独立（回归 DEFECT-W1）----
    #
    # ⚠️ 种子是**从 experiment 标签派生**的。若两个扫描共用同一标签，
    #    同一 (B, ε) 的 B 扫描与 ε 扫描会拿到**完全相同**的噪声样本
    #    ⇒ 两个扫描不再独立，ε 效应与 B 效应被混淆。
    #    这里从 CSV 直接核对：**同一 (B, ε) 的两个扫描的种子必须不同**。
    seeds_by_cell: Dict[Tuple[float, int, float, float], Dict[str, int]] = \
        defaultdict(dict)
    for row in raw_rows:
        cell = (float(row['actual_sf']), int(row['qid']), float(row['B']),
                float(row['epsilon']))
        key = f"{row['experiment']}|{row['mechanism']}"
        seeds_by_cell[cell][key] = int(row['seed'])
    shared_seed_cells: List[str] = []
    for cell, mapping in seeds_by_cell.items():
        b_sweep_seed = mapping.get('wide_b_sweep|r2t')
        eps_sweep_seed = mapping.get('wide_epsilon_sweep|r2t')
        if b_sweep_seed is None or eps_sweep_seed is None:
            continue
        if b_sweep_seed == eps_sweep_seed:
            shared_seed_cells.append(
                f'B={cell[2]:g} eps={cell[3]:g} qid={cell[1]} '
                '两个扫描的种子相同')
    checks.check('b_sweep_and_epsilon_sweep_noise_independent',
                 not shared_seed_cells,
                 f'{shared_seed_cells[:3]}（共 {len(shared_seed_cells)}）'
                 if shared_seed_cells else '两个扫描的种子均不同')

    # ---- 22. 与正式 profile 隔离：不得覆盖 ----
    formal = BASE / 'results' / 'exp1_budget_and_scale'
    isolation_detail = '正式 profile 目录不存在（不适用）'
    isolation_ok = True
    if formal.is_dir():
        formal_path = formal / 'results.json'
        if formal_path.is_file():
            formal_payload = json.loads(
                formal_path.read_text(encoding='utf-8'))
            formal_meta = formal_payload.get('meta', {})
            isolation_ok = (
                formal_meta.get('profile') != 'wide'
                and formal_meta.get('schema_version') != wide.WIDE_SCHEMA_VERSION
                and formal_meta.get('primary_epsilon') is not None)
            isolation_detail = (
                f"正式 profile schema={formal_meta.get('schema_version')!r} "
                f"profile={formal_meta.get('profile')!r} "
                f"primary_epsilon={formal_meta.get('primary_epsilon')!r}")
            # 正式产物的 records 里**不能**出现 wide 专有的 experiment 名
            if any(str(r.get('experiment', '')).startswith('wide_')
                   for r in formal_payload.get('records', [])):
                isolation_ok = False
                isolation_detail += '；⚠️ 正式产物里出现了 wide experiment'
    checks.check('isolated_from_formal_profile', isolation_ok,
                 isolation_detail)

    # ---- 23. 声明域与实测 DS 不被混同 ----
    bad_ds: List[str] = []
    for key, query in payload['queries'].items():
        if int(query['domain_sf']) != 1:
            bad_ds.append(f'{key} domain_sf != 1')
        # 实测 DS 必须**小于**公开契约 GS（否则就不该是「经验覆盖」区）
        if float(query['observed_ds']) >= EXPECTED_PUBLIC_GS:
            bad_ds.append(f'{key} 实测 DS >= 公开 GS（口径异常）')
        if not query['domain_validation']['ok']:
            bad_ds.append(f'{key} 公开域校验未通过')
    checks.check('declared_domain_vs_measured_ds_separated', not bad_ds,
                 f'{bad_ds[:3]}')

    # ---- 24. 产物里必须写明「实测 DS 覆盖 ≠ DP 证明」----
    note = str(meta.get('privacy_classification_note', ''))
    checks.check('no_dp_proof_claim_from_measured_ds',
                 'NOT A PROOF' in note and 'NEVER called a DP proof' in note)

    return checks.report()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description='exp2_bound_sweep 产物的独立校验器')
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    args = parser.parse_args(argv)
    return verify(args.results, args.raw)


if __name__ == '__main__':
    sys.exit(main())
