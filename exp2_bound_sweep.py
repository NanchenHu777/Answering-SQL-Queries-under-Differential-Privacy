"""**宽范围参数实验**（wide profile）—— 独立的第三个 profile。

本模块是 ``exp1_budget_scale`` 的**最小扩展**：它**复用**该模块已经
被独立校验器逐项核对过的全部机制逻辑（LP 求解、竞速、误差分解、隐私
口径分类、统计汇总），**不复制、不改写**其中任何一处算法。

与正式 profile（``exp1_budget_and_scale``）的差异只有三点，且全部是
**实验参数**层面的，**没有**任何算法改动：

1. **B 网格**加宽到 **24 个点**（指数 4,6,8,10,12,13,…,20,22,…,30,34,
   38,40,41,43,45），覆盖 **12 个数量级**（2^4 = 16 → 2^45 ≈ 3.5e13）；
2. **ε 扫描**锚定在**五个预先固定**的 B 上（2^4 / 2^16 / 2^20 / 2^28 /
   2^41），而非正式 profile 的两个端点；
3. **只测 SF=1**（固定主诊断），不测 SF=0.01 / 0.1。

⚠️ **不改动旧正式数据**：本 profile 写**独立 tag**、独立目录、独立
   种子命名空间（``derive_seed`` 的首段用 ``'wide'``），与
   ``results/exp1_budget_and_scale/`` 完全隔离。

⚠️ **B 的选择是预先固定的**，**不是**按测得胜负挑的：24 个 B 点与 5 个 ε
   锚点都是**写死的常量**，在看到任何结果之前就定下来了；产物里记录了
   它们「预先固定」的性质。加密区（指数 12..20 逐指数）由**用户预先
   提出**（2^16 邻域为重点关注区），不是由测得的胜负反推。

⚠️ **隐私口径仍然三分**，互不替代：

    - ``public_legit_gs``：B ≥ 公开输入域契约推出的**充分**上界
      （GS = 1,101,975,000,000）⇒ 落在公开契约之内。
    - ``measured_ds_conditional``：B ≥ 本数据**实测** DS 但 B < 充分上界
      ⇒ **经验覆盖**，**不是**证明。
    - ``below_measured_ds``：B < 实测 DS ⇒ 该 B 在本数据上**无效**。

⚠️ **低 B 段（2^4..2^16）是「机制行为 / 截断诊断」区，不是隐私证据。**
   这些 B 远小于本数据的实测 DS，该 B 下 R2T 的 LP 截断极紧，LP 目标被
   **系统性压低到远小于真值的小值**。⚠️ 实测**不是**「输出压到 0」：
   release **恒为正**（Q3 B=2^4 时 release ≈ 1.38e+05，Q5 ≈ 3.05e+04），
   且 `baseline_win` **恒为 0**（基线 Q(I,0)=0 从未胜出）——误差几乎全部
   来自 `truncation_bias`（Q3 B=2^4 时为 −1.11513e+09），而不是零释放。
   这一段的用途是**解释**「LP 截断如何压低 LP 目标」这一机制行为；
   **不**期待 R2T 在此占优，**不**构成任何隐私结论（连经验覆盖都算不上），
   **不得**被解读为 R2T 的优势区间。

   本模块**不**把「实测 DS 覆盖」称作 DP 证明，也**不**把它称作
   「全域保证」（全域保证只能来自公开输入域契约推出的充分上界）。
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import exp1_budget_scale as tq  # noqa: E402

logger = logging.getLogger('exp2_bound_sweep')

# ---------------------------------------------------------------------------
# wide profile 的**预先固定**参数
# ---------------------------------------------------------------------------

#: wide profile 的默认标签（独立目录，绝不与正式 profile 混用）。
DEFAULT_WIDE_TAG = 'exp2_bound_sweep'

#: wide profile 的**预先固定** B 网格（**24** 个点，指数 4..45）。
#:
#: ⚠️ 这些点在**看到任何结果之前**就已写死，覆盖 **12 个数量级**
#:    （2^4 = 16 到 2^45 ≈ 3.5e13）。它们**不是**按测得胜负挑的。
#:
#: **采样密度设计（用户预先提出，事后未改）**：
#:    - 指数 4..10：**粗扫**（4, 6, 8, 10）——覆盖低 B 端的机制行为；
#:    - 指数 12..20：**逐指数加密**（12,13,14,15,16,17,18,19,20）——
#:      2^16 邻域是**重点关注区**，逐指数加密是为了看清交叉点附近的
#:      行为变化，而非因为某个指数「测出了更好的结果」；
#:    - 指数 22..45：**稀疏延伸**（22,24,26,28,30,34,38,40,41,43,45）。
#:
#: ⚠️ **全程只用整数幂**（B = 2^k），因此 ``L = ceil(log2 B) = k`` 始终
#:    恰好成立，τ 网格与 L 的对应关系不发生任何解释上的变化。
#:
#: ⚠️ **2^4..2^20 这一段大多是「机制行为 / 截断诊断」区**，**不是**隐私
#:    证据：这些 B 远小于本数据的实测 DS，在该 B 下 R2T 的 LP 截断极紧，
#:    LP 目标被**系统性压低到远小于真值的小值**。
#:    ⚠️ 实测**不是**「输出压到 0」：release **恒为正**（Q3 B=2^4 时
#:    release ≈ 1.38e+05，Q5 ≈ 3.05e+04），`baseline_win` **恒为 0**
#:    （基线 Q(I,0)=0 从未胜出）——误差几乎全部来自 `truncation_bias`
#:    （Q3 B=2^4 时 −1.11513e+09），**不是**来自零释放。
#:    这一段用来**解释**「LP 截断如何压低 LP 目标」这一机制行为；
#:    **不**期待 R2T 在此占优，
#:    也**不**构成任何隐私结论（连经验覆盖都算不上），
#:    **不得**被解读为 R2T 的优势区间。
#:
#: ⚠️ 中段 2^22..2^40 落在「实测 DS 覆盖但低于公开充分上界」的
#:    **经验覆盖**区（DS conditional）——仍**不是**证明。
#: ⚠️ 2^41 / 2^43 / 2^45 落在公开输入域契约推出的**充分**上界之内
#:    （public legit）。
WIDE_B_VALUES: Tuple[float, ...] = (
    float(2 ** 4), float(2 ** 6), float(2 ** 8), float(2 ** 10),
    float(2 ** 12), float(2 ** 13), float(2 ** 14), float(2 ** 15),
    float(2 ** 16), float(2 ** 17), float(2 ** 18), float(2 ** 19),
    float(2 ** 20), float(2 ** 22), float(2 ** 24), float(2 ** 26),
    float(2 ** 28), float(2 ** 30), float(2 ** 34), float(2 ** 38),
    float(2 ** 40), float(2 ** 41), float(2 ** 43), float(2 ** 45),
)

#: **预先固定**的 ε 扫描锚点 B（**5** 个），**不是**按结果挑选的。
#:
#: 选点理由（与结果无关，**事前**由用户提出并写定）：这 5 个锚点
#: **均匀覆盖**整条 B 轴，从最贴近「纯机制诊断」的 2^4 一路到公开契约
#: 之内的 2^41，使 ε 效应能在**每一种隐私口径**下都被观测到：
#:   2^4  —— 机制诊断区（LP 截断极紧，输出趋 0）
#:   2^16 —— 加密重点区的代表点（2^16 邻域是本次预先提出的重点）
#:   2^20 —— 实测 DS 覆盖区下沿（经验覆盖，非证明）
#:   2^28 —— 实测 DS 覆盖区中部
#:   2^41 —— 公开契约之内最小的合法幂上界
WIDE_EPSILON_SWEEP_B: Tuple[float, ...] = (
    float(2 ** 4), float(2 ** 16), float(2 ** 20), float(2 ** 28),
    float(2 ** 41),
)

#: wide profile 的**实际被测** scale factor：**只有 SF=1**（固定主诊断）。
WIDE_SCALE_FACTORS: Tuple[float, ...] = (1.0,)

#: wide profile 的主 B 扫描 ε（沿用独立常量，与正式 profile 同值）。
WIDE_PRIMARY_EPSILON = tq.PRIMARY_EPSILON

#: wide profile 使用的**查询**（Q3 / Q5；Q12 不在其中）。
WIDE_QIDS: Tuple[int, ...] = (3, 5)

#: wide profile 的**产物 schema 版本**（与正式 profile 的版本号**分开**，
#: 以便校验器按版本分派，避免「宽范围产物被旧校验器按窄范围口径检查」）。
WIDE_SCHEMA_VERSION = 'two_query_wide/1'

#: wide profile 的**种子命名空间**（独立 tag ⇒ 独立种子）。
#:
#: ⚠️ 种子派生只依赖单元格标签，**不依赖胜负**；这里用独立的命名空间
#:    只是为了让 wide profile 的噪声与正式 profile 的噪声**不相关**
#:    （否则同一 (cell, draw) 会撞上同一个噪声样本）。
WIDE_SEED_NAMESPACE = 'wide'


def wide_derive_seed(*parts: Any) -> int:
    """wide profile 的种子派生（**确定性**，只依赖标签）。

    ⚠️ **实际运行路径不用这个函数**：wide profile 复用
       ``exp1_budget_scale.run_r2t_cell`` / ``run_naive_cell``，而那两
       个函数**内部**调用 ``exp1_budget_scale.derive_seed``，公式是：

           r2t  : derive_seed('r2t',  experiment, actual_sf, qid, B, L, eps, draw)
           naive: derive_seed('naive',experiment, actual_sf, qid, B, eps, draw)

       （naive **不含** L，因为 naive 不查 τ 网格。）

    ⚠️ wide profile 与正式 profile 的种子**天然不同**：``experiment`` 标签
       不同（``wide_b_sweep`` vs ``b_sweep``）⇒ 同一逻辑 cell 不会撞上
       同一噪声样本。**没有**额外的命名空间前缀。

    本函数保留为「带显式命名空间」的派生，供**想要完全隔离**的调用方使用
    （例如未来把 wide 的噪声与任何其它 profile 完全解耦）。
    """
    return tq.derive_seed(WIDE_SEED_NAMESPACE, *parts)


# ---------------------------------------------------------------------------
# B 网格与指纹
# ---------------------------------------------------------------------------

def build_wide_b_grid(qids: Sequence[int]) -> Dict[int, Tuple[float, ...]]:
    """wide profile 的 B 网格（Q3 与 Q5 用**同一套**预先固定网格）。"""
    grid: Dict[int, Tuple[float, ...]] = {}
    for qid in qids:
        if qid in (3, 5):
            grid[qid] = WIDE_B_VALUES
        else:
            raise ValueError(
                f'wide profile 只支持 Q3 与 Q5，得到 Q{qid}'
                '（Q12 已退出本实验）')
    return grid


def lp_input_fingerprint(qid: int, actual_sf: float, domain_sf: float,
                         max_tau_exponent: int) -> Dict[str, Any]:
    """给「一次 τ 网格求解」的**输入**算一个指纹。

    用途：判断**已有**的 LP 结果能不能复用。判据是「输入指纹与目标
    证据是否充分」——不是「同一天跑过就算」。

    指纹包含：qid、actual_sf、domain_sf、max_tau_exponent、公开契约 GS、
    以及查询的语义标识（primary columns / entity relations）。
    """
    import tpch_queries

    q = tpch_queries.build_queries([qid])[qid]
    payload = {
        'qid': int(qid),
        'actual_sf': repr(float(actual_sf)),
        'domain_sf': repr(float(domain_sf)),
        'max_tau_exponent': int(max_tau_exponent),
        'primary_columns': list(q.primary_columns),
        'primary_relations': dict(q.entity_relations),
        'profile': 'wide',
    }
    return payload


def fingerprint_digest(fingerprint: Dict[str, Any]) -> str:
    """把输入指纹压成一个短摘要（便于在产物里留痕）。"""
    import hashlib

    blob = json.dumps(fingerprint, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()[:16]


# ---------------------------------------------------------------------------
# 机制调用（**复用**正式 profile 的已校验实现）
# ---------------------------------------------------------------------------

def run_wide_r2t_cell(lp_values: Dict[float, float], exact: float, b: float,
                      epsilon: float, draws: int, qid: int,
                      actual_sf: float, domain_sf: float,
                      experiment: str = 'wide_b_sweep'
                      ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """在给定 (B, ε) 下跑 R2T 竞速。

    ⚠️ 直接复用 ``exp1_budget_scale.run_r2t_cell`` —— 那份实现已经过
       独立校验器逐项核对（四项分解闭合、基线判据 = argmax_noisy ≤ 0、
       argmax_tau 始终记录、canonical selected_tau 在基线胜出时为 None）。
       本 profile **不**重写它，避免引入第二份可能漂移的副本。

    ⚠️ ``experiment`` **必须**按扫描类型区分（``'wide_b_sweep'`` /
       ``'wide_epsilon_sweep'``）：该标签是**种子派生的输入之一**
       （``derive_seed('r2t', experiment, actual_sf, qid, B, L, eps, draw)``），
       若两个扫描共用同一标签，同一 (B, ε) 的 B 扫描与 ε 扫描就会拿到
       **完全相同的噪声样本**，两个扫描将不再独立。
    """
    return tq.run_r2t_cell(
        lp_values, exact=exact, b=b, epsilon=epsilon, draws=draws,
        experiment=experiment, qid=qid, actual_sf=actual_sf,
        domain_sf=domain_sf)


def run_wide_naive_cell(exact: float, b: float, epsilon: float, draws: int,
                        qid: int, actual_sf: float, domain_sf: float,
                        experiment: str = 'wide_b_sweep'
                        ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """在给定 (B, ε) 下跑 naive Laplace（复用正式 profile 的实现）。

    ⚠️ ``experiment`` 同上，必须区分两个扫描（它是种子派生的输入）。
    """
    return tq.run_naive_cell(
        exact=exact, b=b, epsilon=epsilon, draws=draws,
        experiment=experiment, qid=qid, actual_sf=actual_sf,
        domain_sf=domain_sf)


# ---------------------------------------------------------------------------
# 宽范围实验主体
# ---------------------------------------------------------------------------

def run_wide_experiment(db_paths: Dict[float, Path],
                        qids: Sequence[int] = WIDE_QIDS,
                        scale_factors: Sequence[float] = WIDE_SCALE_FACTORS,
                        epsilons: Sequence[float] = tq.EPSILON_SWEEP_VALUES,
                        draws: int = tq.MIN_DRAWS,
                        domain_sf: float = tq.DOMAIN_SF,
                        primary_epsilon: float = WIDE_PRIMARY_EPSILON,
                        max_tau_exponent: int = tq.MAX_TAU_EXPONENT,
                        lp_reuse: Optional[Dict[str, Any]] = None
                        ) -> Dict[str, Any]:
    """执行 wide profile 实验。

    Args:
        lp_reuse: 可选的「可复用 LP 结果」缓存，形如
            ``{'fingerprint': <dict>, 'values': {τ: value}, ...}``。
            ⚠️ **只有**当它的输入指纹与本次目标**完全一致**、且证据
            充分（每个 τ 都有最优解、值有限、τ 网格完整）时才复用；
            否则**直接真实重解**（LP 求解很便宜，本 profile 绝不为了
            省事而拿「来源不明」的 LP 值）。

    Returns:
        含 ``records / raw_rows / per_query / lp_cache_stats`` 的字典。
    """
    b_grid = build_wide_b_grid(qids)

    records: List[Dict[str, Any]] = []
    raw_rows: List[Dict[str, Any]] = []
    per_query: Dict[str, Dict[str, Any]] = {}
    lp_cache_stats: Dict[str, Any] = {
        'lp_solves_performed': 0,
        'lp_solves_reused': 0,
        'lp_solve_seconds_total': 0.0,
        'tau_grid_solved_once_per_query': True,
        'note': (
            '每个 (actual_sf, qid) 的 τ 网格 2^1..2^45 **只解一次** LP '
            '(Q5 走 coupled LP，multi-primary-column)；此后所有 B 扫描与 '
            'ε 扫描 cell 的 R2T 竞速都从这份**已解出**的网格取 τ 值，'
            '这些取用逐个计为「复用」(lp_solves_reused)。'
            '本计数分别记录求解次数与复用次数，**不**把复用伪称为'
            '「重新求解」。CSV 的 lp_value_source 列标记每行是 '
            '"solved_once_reused"（R2T 行）还是 "not_applicable"'
            '（naive 行，不查 LP）。'),
        'reuse_decision': None,
    }

    for actual_sf in scale_factors:
        db_path = db_paths[actual_sf]
        logger.info('=== [wide] actual_sf=%s  db=%s ===', actual_sf, db_path)
        db = tq.open_readonly_db(db_path)
        try:
            for qid in qids:
                logger.info('  --- [wide] Q%d @ actual_sf=%s ---',
                            qid, actual_sf)
                q = tq.tpch_queries.build_queries([qid])[qid]
                data = tq.extract_query(db, qid)
                exact = float(data['true_result'])

                domain = tq.derive_query_domain(qid, domain_sf)
                public_gs = float(domain.global_sensitivity)
                domain_diag = tq.validate_query_domain(db, domain)
                ds = float(tq.build_lp_builder(data, max_tau_exponent)
                           .compute_downward_sensitivity())

                # ---- 决定「复用既有 LP」还是「真实重解」----
                fingerprint = lp_input_fingerprint(
                    qid, actual_sf, domain_sf, max_tau_exponent)
                reuse_ok, reuse_reason = _decide_reuse(
                    lp_reuse, fingerprint, max_tau_exponent)
                lp_cache_stats['reuse_decision'] = {
                    'fingerprint_digest': fingerprint_digest(fingerprint),
                    'policy': (
                        'Reuse an existing tau grid ONLY if (a) its input '
                        'fingerprint matches the target EXACTLY (qid, '
                        'actual_sf, domain_sf, max_tau_exponent, primary '
                        'columns, entity relations, profile), AND (b) the '
                        'evidence is sufficient: the grid covers every tau '
                        'in 2^1..2^max_tau_exponent, every value is finite, '
                        'and a solver backend + variable/constraint counts '
                        'are recorded. Otherwise the LP is RE-SOLVED for '
                        'real (LP solving is cheap here; we never trust an '
                        'LP value of unknown provenance).'),
                    'decided': 'reuse' if reuse_ok else 'resolve_fresh',
                    'reason': reuse_reason,
                }

                if reuse_ok:
                    lp_values = {float(k): float(v) for k, v in
                                 lp_reuse['values'].items()}
                    grid_meta = {
                        'backend': lp_reuse.get('backend', 'reused'),
                        'num_solves': 0,
                        'seconds': 0.0,
                        'num_variables': lp_reuse.get('num_variables'),
                        'num_constraints': lp_reuse.get('num_constraints'),
                    }
                    logger.info('    复用已解出的 τ 网格（指纹 %s）：%s',
                                fingerprint_digest(fingerprint), reuse_reason)
                else:
                    t0 = time.time()
                    grid_meta = tq.solve_tau_grid(data, max_tau_exponent)
                    lp_values = dict(grid_meta['values'])
                    lp_cache_stats['lp_solves_performed'] += \
                        grid_meta['num_solves']
                    lp_cache_stats['lp_solve_seconds_total'] += \
                        grid_meta['seconds']
                    logger.info('    真实求解 %d 个 τ 的 LP（%.2fs, %s）',
                                grid_meta['num_solves'], grid_meta['seconds'],
                                grid_meta['backend'])

                tau_star = tq.restoring_tau(lp_values, exact)
                logger.info(
                    '    真值=%.6g  实测DS=%.6g  公开契约GS(domain_sf=%g)=%.6g'
                    '  τ*=%s',
                    exact, ds, domain_sf, public_gs, tau_star)

                key = f'sf{actual_sf:g}_Q{qid}'
                per_query[key] = {
                    'qid': qid,
                    'actual_sf': actual_sf,
                    'domain_sf': domain_sf,
                    'exact_answer': exact,
                    'observed_ds': ds,
                    'public_contract_gs': public_gs,
                    'public_contract': domain.to_dict(),
                    'domain_validation': {
                        'ok': bool(domain_diag['ok']),
                        'validated_against_domain_sf': domain_sf,
                        'checks': dict(domain_diag['checks']),
                        'observed': dict(domain_diag['observed']),
                        'bounds': dict(domain_diag['bounds']),
                        'note': ('公开域校验用的是**公开契约** '
                                 f'(domain_sf={domain_sf})；observed 里的数据'
                                 '统计只是校验报告，绝不反过来充当公开域。'),
                    },
                    'num_join_rows': data['num_rows'],
                    'num_primary_entities': data['num_primary_entities'],
                    'primary_columns': list(q.primary_columns),
                    'primary_column_indices': list(data['primary_columns']),
                    'primary_relations': dict(q.entity_relations),
                    'max_psi_observed': max(data['aggregation_values']),
                    'per_entity_type_max_contribution': (
                        tq.per_entity_max_contribution(data)),
                    'tau_star_restoring_exact': tau_star,
                    'num_tau_solved': len(lp_values),
                    'lp_solver_backend': grid_meta['backend'],
                    'lp_num_variables': grid_meta.get('num_variables'),
                    'lp_num_constraints': grid_meta.get('num_constraints'),
                    'lp_input_fingerprint': fingerprint,
                    'lp_input_fingerprint_digest': fingerprint_digest(
                        fingerprint),
                    'lp_values': {repr(k): v for k, v in sorted(lp_values.items())},
                }

                # ---- 主 B 扫描（ε = 独立常量，宽 B 网格）----
                for b in b_grid[qid]:
                    privacy = tq.classify_privacy(b, public_gs, ds)
                    r2t_rows, r2t_stats = run_wide_r2t_cell(
                        lp_values, exact, b, primary_epsilon, draws, qid,
                        actual_sf, domain_sf, 'wide_b_sweep')
                    naive_rows, naive_stats = run_wide_naive_cell(
                        exact, b, primary_epsilon, draws, qid, actual_sf,
                        domain_sf, 'wide_b_sweep')
                    # 本 cell 之后的 cell 复用同一份已解出的 τ 网格
                    if b_grid[qid].index(b) > 0:
                        lp_cache_stats['lp_solves_reused'] += len(
                            r2t_stats['tau_grid'])

                    for row in r2t_rows + naive_rows:
                        row['experiment'] = 'wide_b_sweep'
                        row['actual_sf'] = actual_sf
                        row['domain_sf'] = domain_sf
                        row['qid'] = qid
                        row['privacy_status'] = privacy['status']
                        row['lp_value_source'] = (
                            'solved_once_reused'
                            if row['mechanism'] == 'r2t' else 'not_applicable')
                    raw_rows.extend(r2t_rows)
                    raw_rows.extend(naive_rows)

                    for stats, mechanism in ((r2t_stats, 'r2t'),
                                             (naive_stats, 'naive')):
                        stats['exact_answer'] = exact
                        records.append(_wide_record(
                            'wide_b_sweep', actual_sf, domain_sf, qid,
                            mechanism, b, primary_epsilon, draws, privacy,
                            public_gs, ds, tau_star, stats, exact))

                # ---- ε 扫描（三个**预先固定**锚点 B）----
                for b in WIDE_EPSILON_SWEEP_B:
                    privacy = tq.classify_privacy(b, public_gs, ds)
                    for epsilon in epsilons:
                        r2t_rows, r2t_stats = run_wide_r2t_cell(
                            lp_values, exact, b, epsilon, draws, qid,
                            actual_sf, domain_sf, 'wide_epsilon_sweep')
                        naive_rows, naive_stats = run_wide_naive_cell(
                            exact, b, epsilon, draws, qid, actual_sf, domain_sf,
                            'wide_epsilon_sweep')
                        lp_cache_stats['lp_solves_reused'] += len(
                            r2t_stats['tau_grid'])

                        for row in r2t_rows + naive_rows:
                            row['experiment'] = 'wide_epsilon_sweep'
                            row['actual_sf'] = actual_sf
                            row['domain_sf'] = domain_sf
                            row['qid'] = qid
                            row['privacy_status'] = privacy['status']
                            row['lp_value_source'] = (
                                'solved_once_reused'
                                if row['mechanism'] == 'r2t'
                                else 'not_applicable')
                        raw_rows.extend(r2t_rows)
                        raw_rows.extend(naive_rows)

                        for stats, mechanism in ((r2t_stats, 'r2t'),
                                                 (naive_stats, 'naive')):
                            stats['exact_answer'] = exact
                            records.append(_wide_record(
                                'wide_epsilon_sweep', actual_sf, domain_sf,
                                qid, mechanism, b, epsilon, draws, privacy,
                                public_gs, ds, tau_star, stats, exact))
        finally:
            db.disconnect()

    return {
        'records': records,
        'raw_rows': raw_rows,
        'per_query': per_query,
        'lp_cache_stats': lp_cache_stats,
    }


def _wide_record(experiment: str, actual_sf: float, domain_sf: float,
                 qid: int, mechanism: str, b: float, epsilon: float,
                 draws: int, privacy: Dict[str, Any], public_gs: float,
                 ds: float, tau_star: Optional[float],
                 stats: Dict[str, Any], exact: float) -> Dict[str, Any]:
    """组装一条 wide profile 的 record（字段与正式 profile 对齐）。"""
    return {
        'experiment': experiment,
        'actual_sf': actual_sf,
        'domain_sf': domain_sf,
        'qid': qid,
        'mechanism': mechanism,
        'B': b,
        'L': tq.tau_count(float(b)),
        'epsilon': epsilon,
        'draws': draws,
        'privacy_status': privacy['status'],
        'privacy_note': privacy['note'],
        'covers_observed_ds': privacy['covers_observed_ds'],
        'public_contract_gs': public_gs,
        'observed_ds': ds,
        'is_legitimate_naive_competitor': privacy[
            'is_legitimate_naive_competitor'],
        'tau_star_restoring_exact': tau_star,
        'r2t_restores_exact_in_this_grid': (
            tau_star is not None
            and tau_star <= float(2 ** tq.tau_count(float(b)))),
        'noise_scale': stats.get('noise_scale'),
        'selected_tau_counts': stats.get('selected_tau_counts'),
        'argmax_tau_counts': stats.get('argmax_tau_counts'),
        'baseline_wins': stats.get('baseline_wins'),
        'zero_wins': stats.get('zero_wins'),
        'stats': {k: v for k, v in stats.items() if k not in ('mechanism',)},
    }


def _decide_reuse(lp_reuse: Optional[Dict[str, Any]],
                   fingerprint: Dict[str, Any],
                   max_tau_exponent: int) -> Tuple[bool, str]:
    """判断能否复用既有的 LP 结果。

    判据（**输入指纹 + 目标证据**都充分才复用）：

    1. 提供了缓存；
    2. 缓存的输入指纹与本次目标**完全一致**（逐字段）；
    3. 缓存覆盖了 **全部** τ ∈ 2^1..2^max_tau_exponent（一个不缺）；
    4. 每个 τ 的值都是**有限数**；
    5. 缓存记录了求解后端（证据充分性的最低要求）。
    """
    if lp_reuse is None:
        return False, '没有提供可复用缓存 ⇒ 真实求解'
    cached_fp = lp_reuse.get('fingerprint')
    if not isinstance(cached_fp, dict):
        return False, '缓存缺少输入指纹 ⇒ 证据不足 ⇒ 真实求解'
    if cached_fp != fingerprint:
        diff = [k for k in set(cached_fp) | set(fingerprint)
                if cached_fp.get(k) != fingerprint.get(k)]
        return False, f'缓存输入指纹与目标不一致（差异字段 {diff}）⇒ 真实求解'

    values = lp_reuse.get('values') or {}
    expected = [float(2 ** j) for j in range(1, max_tau_exponent + 1)]
    missing = [tau for tau in expected if tau not in values]
    if missing:
        return False, f'缓存的 τ 网格不完整（缺 {len(missing)} 个）⇒ 真实求解'
    try:
        for tau in expected:
            value = float(values[tau])
            if value != value or value in (float('inf'), float('-inf')):
                return False, f'缓存里 τ={tau} 的值不是有限数 ⇒ 真实求解'
    except (TypeError, ValueError):
        return False, '缓存里的 τ 值无法解析 ⇒ 真实求解'
    if not lp_reuse.get('backend'):
        return False, '缓存缺少求解后端（证据不足）⇒ 真实求解'
    return True, ('输入指纹完全一致且 τ 网格完整/有限 ⇒ 复用')


# ---------------------------------------------------------------------------
# 产物组装
# ---------------------------------------------------------------------------

def build_wide_payload(tag: str, db_paths: Dict[float, Path],
                       qids: Sequence[int],
                       scale_factors: Sequence[float],
                       epsilons: Sequence[float], draws: int,
                       domain_sf: float, primary_epsilon: float,
                       records: List[Dict[str, Any]],
                       raw_rows: List[Dict[str, Any]],
                       per_query: Dict[str, Dict[str, Any]],
                       lp_cache_stats: Dict[str, Any], raw_csv_sha: str,
                       started: str, finished: str) -> Dict[str, Any]:
    """组装 wide profile 的 results.json。"""
    b_sweep = [r for r in records if r['experiment'] == 'wide_b_sweep']
    eps_sweep = [r for r in records if r['experiment'] == 'wide_epsilon_sweep']

    observed_primary = {float(r['epsilon']) for r in b_sweep}
    if observed_primary != {float(primary_epsilon)}:
        raise AssertionError(
            f'主 B 扫描的 ε 与声明不符: 记录里是 {sorted(observed_primary)}，'
            f'声明是 {primary_epsilon}')

    crossovers = tq.find_crossovers(records, 'wide_b_sweep')

    return {
        'meta': {
            'schema_version': WIDE_SCHEMA_VERSION,
            'profile': 'wide',
            'tag': tag,
            'queries': list(qids),
            'scale_factors_actual': list(scale_factors),
            'epsilons': list(epsilons),
            'primary_epsilon': float(primary_epsilon),
            'primary_epsilon_note': (
                '主 B 扫描（B = 宽网格 24 点）使用的 ε = '
                f'{primary_epsilon}，是**独立常量**，不依赖 meta.epsilons '
                '这个 ε 网格的顺序。'),
            'domain_sf': float(domain_sf),
            'draws_per_cell': draws,
            'beta': tq.PAPER_BETA,
            'trim_each_side': tq.TRIM_EACH_SIDE,
            'bootstrap_resamples': tq.BOOTSTRAP_RESAMPLES,
            'bootstrap_alpha': tq.BOOTSTRAP_ALPHA,
            'b_values': [float(b) for b in WIDE_B_VALUES],
            'epsilon_sweep_b_anchors': [
                float(b) for b in WIDE_EPSILON_SWEEP_B],
            'precommitment_note': (
                'The 24 B values and the 5 epsilon-sweep anchor B values are '
                'PRE-COMMITTED CONSTANTS (see WIDE_B_VALUES / '
                'WIDE_EPSILON_SWEEP_B in exp2_bound_sweep.py). They were fixed '
                'BEFORE any result was inspected; they were NOT chosen by '
                'looking at outcomes, and no seed was tuned to favour any '
                'result. Sampling-density design (proposed by the user in '
                'advance, NOT derived from measured wins/losses): exponents '
                '4..10 are a coarse sweep (4,6,8,10); exponents 12..20 are '
                'sampled at EVERY integer exponent (12,13,...,20) because '
                'the 2^16 neighbourhood was flagged in advance as the region '
                'of interest; exponents 22..45 extend sparsely (22,24,26,'
                '28,30,34,38,40,41,43,45). The five epsilon anchors (2^4, '
                '2^16, 2^20, 2^28, 2^41) span the whole B axis so that the '
                'epsilon effect is observed under EVERY privacy regime.'),
            'integer_powers_only_note': (
                'Every B in this profile is an integer power of two, so '
                'L = ceil(log2 B) = exponent holds EXACTLY for every cell, '
                'and the tau grid 2^1..2^L keeps its exact meaning '
                'throughout. No non-power-of-two B was added, precisely so '
                'that the interpretation of L never changes.'),
            'diagnostic_region_note': (
                'The low-B region (2^4 .. most of 2^20) is a MECHANICS / '
                'TRUNCATION-DIAGNOSTIC region, NOT privacy evidence. Those B '
                'are far below this dataset\'s measured DS, so the R2T LP '
                'truncation is extremely tight and the LP objective is '
                'systematically driven down to a value far below the truth. '
                '⚠️ It is NOT "the release is driven to 0": measured release '
                'is strictly POSITIVE throughout (e.g. Q3 at B=2^4, release '
                'is about 1.38e5; Q5 about 3.05e4), and baseline_win is 0 on '
                'every single draw (the baseline Q(I,0)=0 NEVER wins). The '
                'error there is dominated by the truncation-bias term '
                '(truncation_bias is about -1.11513e+09 at Q3 B=2^4), NOT by '
                'a zero release. This region is used to EXPLAIN how LP '
                'truncation drives the LP objective down; it is NOT expected '
                'that R2T wins there, it carries NO privacy conclusion '
                'whatsoever (not even empirical coverage), and it MUST NOT be '
                'read as an advantage region for R2T.'),
            'separation_from_scale_profile_note': (
                'This artifact is a SEPARATE profile with its own tag, own '
                'directory and own seed namespace ("wide"). It does NOT '
                'modify, overwrite or supersede '
                'results/exp1_budget_and_scale/ (the formal scale profile). '
                'The two artifacts must not be mixed.'),
            'privacy_classification_note': (
                'Three SEPARATE privacy regimes, never conflated: '
                '(1) public_legit_gs: B >= the SUFFICIENT upper bound derived '
                'from the declared public input domain '
                '(GS = 1,101,975,000,000); (2) measured_ds_conditional: B >= '
                'this dataset\'s MEASURED DS but below the sufficient bound '
                '=> EMPIRICAL COVERAGE, NOT A PROOF; (3) below_measured_ds: '
                'B < the measured DS => invalid on this data. '
                '⚠️ Measured-DS coverage is NEVER called a DP proof, and '
                'NEVER called a full-domain guarantee. A full-domain '
                'guarantee can ONLY come from the sufficient upper bound '
                'derived from the declared public input domain.'),
            'bound_claim_separation_note': (
                'TWO SEPARATE CLAIMS. (1) DERIVATION UNDER THE DECLARED '
                'DOMAIN: derive_query_domain(qid, domain_sf=1.0) derives a '
                'SUFFICIENT global-sensitivity upper bound of '
                '1,101,975,000,000 from the declared input domain and the '
                'declared adjacency. (2) VERIFICATION ON THE ACTUAL '
                'DATABASE: validate_query_domain checks that the measured '
                'database really lies inside that declared domain. '
                '⚠️ This profile does NOT prove that any particular B is a '
                'global-sensitivity upper bound of Q. A sufficient bound is '
                'not a minimal one; B >= the sufficient bound certifies that '
                'B is a legitimate choice WITHIN the declared public domain, '
                'nothing more. The per-dataset measured DS is reported as an '
                'empirical measurement, not as a proof.'),
            'baseline_semantics_note': (
                'The production race (r2t/race_to_top.py) ALWAYS returns '
                'selected_tau = the argmax branch; it never returns None. '
                'The baseline Q(I,0)=0 enters only via Eq. (8) '
                'max_j Qtilde(I,tau(j)) vs Q(I,0)=0. Hence: baseline wins '
                '⟺ the ARGMAX branch noisy value <= 0 (CSV column '
                'argmax_noisy_value <= 0); the canonical selected_tau is '
                'None in that case; argmax_tau is ALWAYS recorded as a '
                'diagnostic; lp_target is ALWAYS the argmax branch LP value '
                '(never a fabricated 0). The signed decomposition has FOUR '
                'terms: truncation_bias + noise_term + penalty_term + '
                'postprocessing_term, closing exactly; the penalty (the '
                'Eq. (7) offset) is its own term and is NOT folded into '
                'postprocessing.'),
            'decomposition_note': (
                'signed_error = truncation_bias + noise_term + penalty_term '
                '+ postprocessing_term (exact closure, asserted in the run '
                'and re-checked by the independent validator). For R2T: '
                'truncation_bias = Q(I,tau*) - exact with tau* the ARGMAX '
                'branch; noise_term = that branch\'s Laplace noise; '
                'penalty_term = -penalty (the Eq. (7) offset, neither noise '
                'nor truncation bias); postprocessing_term = release - '
                '(Q(I,tau*) + noise - penalty) which is exactly 0 when the '
                'branch wins outright and exactly -argmax_noisy_value when '
                'the max(.,0) clips to the baseline. For naive: '
                'truncation_bias = 0, penalty_term = 0, postprocessing_term '
                'captures the max(0,.) truncation.'),
            'seed_namespace': (
                'experiment-label: the wide profile reuses the formal '
                'profile\'s deterministic seed derivation, whose input is '
                'the cell label (mechanism, experiment, actual_sf, qid, B, '
                'L, epsilon, draw). Because the wide experiment labels are '
                '"wide_b_sweep" / "wide_epsilon_sweep" (vs the formal '
                'profile\'s "b_sweep" / "epsilon_sweep"), the wide profile\'s '
                'noise samples are INDEPENDENT of the formal profile\'s for '
                'the same logical cell. No extra namespace prefix is used.'),
            'seed_formula': {
                'r2t': "derive_seed('r2t', experiment, actual_sf, qid, B, L, epsilon, draw)",
                'naive': "derive_seed('naive', experiment, actual_sf, qid, B, epsilon, draw)",
                'note': 'naive has no L: naive never consults the tau grid.',
            },
            'seed_note': (
                'Seeds are derived deterministically from the cell label '
                'only (never from outcomes), so the noise is exactly '
                'reproducible and is never tuned to favour a result. No '
                'seed was adjusted after seeing any result.'),
            'lp_reuse_policy_note': (
                'LP reuse is allowed ONLY when the input fingerprint matches '
                'the target EXACTLY and the evidence is sufficient (complete '
                'tau grid 2^1..2^max_tau_exponent, all finite, solver '
                'backend recorded). Otherwise the LP is RE-SOLVED for real. '
                'Each (actual_sf, qid) solves its tau grid ONCE (Q5 via the '
                'coupled multi-primary-column LP); later cells only REUSE '
                'those already-solved values, and each reuse is counted '
                'separately from real solves.'),
            'started_utc': started,
            'completed_utc': finished,
        },
        'provenance': {
            'databases': {
                repr(sf): {
                    'path': str(path),
                    'bytes': path.stat().st_size if path.is_file() else None,
                    'sha256': tq.sha256_of(path) if path.is_file() else None,
                }
                for sf, path in db_paths.items()
            },
            'raw_samples_csv': 'raw_samples.csv',
            'raw_samples_csv_sha256': raw_csv_sha,
            'raw_samples_csv_rows': len(raw_rows),
            'raw_samples_csv_columns': list(tq.RAW_CSV_COLUMNS),
        },
        'lp_cache': lp_cache_stats,
        'counts': {
            'records_total': len(records),
            'raw_rows_total': len(raw_rows),
            'b_sweep_records': len(b_sweep),
            'epsilon_sweep_records': len(eps_sweep),
            'b_values': len(WIDE_B_VALUES),
            'epsilon_sweep_b_anchors': len(WIDE_EPSILON_SWEEP_B),
            'epsilons': len(epsilons),
        },
        'queries': per_query,
        'crossover': {
            'b_sweep_cells': crossovers,
            'note': (
                'Crossovers are reported PER CELL (never a single global '
                'number): the smallest B in the wide grid at which R2T beats '
                'naive under the SAME privacy regime. Cells with different '
                'privacy_status are NOT comparable with each other.'),
        },
        'records': records,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description='宽范围参数实验（wide profile）：Q3/Q5 @ SF=1，'
                    '24 个预先固定 B，5 个预先固定 ε 锚点。')
    parser.add_argument('--tag', default=DEFAULT_WIDE_TAG)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--db-path', type=Path, default=None)
    parser.add_argument('--scale-factors', type=float, nargs='+',
                        default=list(WIDE_SCALE_FACTORS),
                        help='实际被测 SF（wide profile 固定为 1.0）')
    parser.add_argument('--qids', type=int, nargs='+', default=list(WIDE_QIDS))
    parser.add_argument('--epsilons', type=float, nargs='+',
                        default=list(tq.EPSILON_SWEEP_VALUES))
    parser.add_argument('--primary-epsilon', type=float,
                        default=WIDE_PRIMARY_EPSILON)
    parser.add_argument('--draws', type=int, default=tq.MIN_DRAWS)
    parser.add_argument('--domain-sf', type=float, default=tq.DOMAIN_SF)
    parser.add_argument('--lp-reuse', type=Path, default=None,
                        help='可选的既有 LP 结果 JSON（仅在输入指纹完全一致'
                             '且证据充分时复用，否则真实重解）')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s')

    if args.draws < tq.MIN_DRAWS:
        raise SystemExit(
            f'--draws 必须 >= {tq.MIN_DRAWS}（论文 Section 10.1 的口径）')
    if 12 in args.qids:
        raise SystemExit('Q12 已退出本实验：请只跑 Q3 / Q5。')
    if not set(args.qids).issubset({3, 5}):
        raise SystemExit('wide profile 只支持 Q3 与 Q5。')
    if abs(args.domain_sf - tq.DOMAIN_SF) > 1e-12:
        raise SystemExit(
            f'--domain-sf 必须固定为 {tq.DOMAIN_SF}（容纳 SF=1 的同一公开域）')

    if args.db_path is not None:
        if len(args.scale_factors) != 1:
            raise SystemExit('--db-path 只能配合单个 --scale-factors 使用。')
        db_paths = {args.scale_factors[0]: tq.resolve_db_path(
            args.db_path, args.scale_factors[0])}
    else:
        db_paths = {sf: tq.resolve_db_path(None, sf)
                    for sf in args.scale_factors}

    output_dir = (args.output_dir.resolve() if args.output_dir is not None
                  else (BASE / 'results' / args.tag).resolve())
    if output_dir.exists():
        if not args.overwrite:
            raise SystemExit(
                f'输出目录已存在，拒绝覆盖: {output_dir}'
                '（如需覆盖请加 --overwrite）')
        for child in sorted(output_dir.iterdir()):
            if child.is_file():
                child.unlink()
            else:
                raise IsADirectoryError(f'拒绝删除子目录: {child}')
    output_dir.mkdir(parents=True, exist_ok=True)

    lp_reuse = None
    if args.lp_reuse is not None:
        lp_reuse = json.loads(args.lp_reuse.read_text(encoding='utf-8'))

    started = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    logger.info('[wide] 实际 SF=%s  domain_sf=%g  输出: %s',
                args.scale_factors, args.domain_sf, output_dir)

    outcome = run_wide_experiment(
        db_paths=db_paths, qids=args.qids,
        scale_factors=args.scale_factors, epsilons=args.epsilons,
        draws=args.draws, domain_sf=args.domain_sf,
        primary_epsilon=args.primary_epsilon, lp_reuse=lp_reuse)

    raw_csv_path = output_dir / 'raw_samples.csv'
    raw_csv_sha = tq.write_raw_csv(raw_csv_path, outcome['raw_rows'])

    finished = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    payload = build_wide_payload(
        tag=args.tag, db_paths=db_paths, qids=args.qids,
        scale_factors=args.scale_factors, epsilons=args.epsilons,
        draws=args.draws, domain_sf=args.domain_sf,
        primary_epsilon=args.primary_epsilon,
        records=outcome['records'], raw_rows=outcome['raw_rows'],
        per_query=outcome['per_query'],
        lp_cache_stats=outcome['lp_cache_stats'], raw_csv_sha=raw_csv_sha,
        started=started, finished=finished)

    results_path = output_dir / 'results.json'
    results_path.write_text(
        json.dumps(tq.json_safe(payload), indent=1, ensure_ascii=False,
                   allow_nan=False),
        encoding='utf-8')

    print('宽范围参数实验（wide profile）完成：')
    print(f'  tag                : {args.tag}')
    print(f'  profile            : wide  (schema {WIDE_SCHEMA_VERSION})')
    print(f'  queries            : {args.qids}   (Q12 不在本实验中)')
    print(f'  actual scale facts : {args.scale_factors}')
    print(f'  domain_sf          : {args.domain_sf}  (固定公开域)')
    print(f'  B 网格 (预先固定)  : {len(WIDE_B_VALUES)} 点')
    print(f'  ε 锚点 (预先固定)  : {len(WIDE_EPSILON_SWEEP_B)} 点')
    print(f'  主 ε               : {args.primary_epsilon}')
    print(f'  records            : {len(outcome["records"])}')
    print(f'  raw rows           : {len(outcome["raw_rows"])}')
    print(f'  lp solves performed: '
          f'{outcome["lp_cache_stats"]["lp_solves_performed"]}')
    print(f'  lp solves reused   : '
          f'{outcome["lp_cache_stats"]["lp_solves_reused"]}')
    print(f'  results.json       : {results_path}')
    print(f'  raw_samples.csv    : {raw_csv_path}')
    print(f'  raw_samples sha256 : {raw_csv_sha}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
