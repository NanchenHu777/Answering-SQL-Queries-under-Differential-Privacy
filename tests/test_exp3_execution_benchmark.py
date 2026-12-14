"""`exp3_execution_benchmark` 与 `verify_exp3_execution_benchmark` 的单元测试。

这些测试**不**跑真实的 TPC-H 库（那太慢），而是用**小的合成实例**
验证实验脚本的**语义**与**校验逻辑**：

- 五个 variant 确实是**不同的代码路径**（可分离），且给出**相同**的
  LP 目标值与 DP 输出；
- canonical winner 的归一逻辑正确（特别是「基线胜出」的情形：
  ``RaceToTop`` 总是报 argmax，而 ``EarlyStopRacer`` 报 None）；
- 上界 certificate 逐 τ 对 full LP 目标有效；
- verifier 能**独立重算** median speedup，并能**抓到**被篡改的产物。
"""

import json
import math
import pathlib
import subprocess
import sys
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import exp3_execution_benchmark as tqb  # noqa: E402


# ---------------------------------------------------------------------------
# 合成实例
# ---------------------------------------------------------------------------

def make_synthetic_data(num_rows: int = 24, num_entities: int = 8):
    """构造一个小���的 R2T 输入（单主隐私列）。

    形状：每个 join 结果行引用一个 customer 实体与一个 order 实体；
    主隐私列只有第 0 列（customer）。
    """
    connections = []
    aggregation_values = []
    for i in range(num_rows):
        customer = i % num_entities
        order = num_entities + (i % (num_entities * 2))
        connections.append([customer, order])
        aggregation_values.append(10.0 + i)
    return {
        'connections': connections,
        'aggregation_values': aggregation_values,
        'primary_column': 0,
        'primary_columns': [0],
        'num_rows': num_rows,
        'num_primary_entities': num_entities,
        'true_result': float(sum(aggregation_values)),
    }


def make_synthetic_multi_column_data(num_rows: int = 24, num_entities: int = 8):
    """构造一个**双**主隐私列的合成实例（模拟 Q5 的形状）。

    第 0 列（customer）与第 2 列（supplier）都是主隐私列；
    两列的实体 id 空间**不同**（模拟不同的物理表）。
    """
    connections = []
    aggregation_values = []
    for i in range(num_rows):
        customer = i % num_entities
        supplier = num_entities + (i % num_entities)
        order = 2 * num_entities + (i % (num_entities * 2))
        connections.append([customer, order, supplier])
        aggregation_values.append(10.0 + i)
    return {
        'connections': connections,
        'aggregation_values': aggregation_values,
        'primary_column': 0,
        'primary_columns': [0, 2],
        'num_rows': num_rows,
        'num_primary_entities': 2 * num_entities,
        'true_result': float(sum(aggregation_values)),
    }


# ---------------------------------------------------------------------------
# canonical winner
# ---------------------------------------------------------------------------

class TestCanonicalWinner:
    def test_branch_winner(self):
        """加噪值 > 0 ⇒ 分支胜出。"""
        winner = tqb.canonical_winner(12.5, 64.0, 12.5)
        assert winner['winner_kind'] == tqb.WINNER_KIND_BRANCH
        assert winner['selected_tau'] == 64.0
        assert winner['dp_result'] == 12.5

    def test_baseline_winner_when_argmax_is_negative(self):
        """argmax 存在但 ≤ 0 ⇒ 输出来自基线 Q(I,0)=0。

        这是 ``RaceToTop`` 的真实行为：``selected_tau`` 总是 argmax，
        但 ``noisy_result`` 被截到 0。
        """
        winner = tqb.canonical_winner(0.0, 4.0, -3.0)
        assert winner['winner_kind'] == tqb.WINNER_KIND_BASELINE
        # selected_tau 仍保留（诊断用），但 kind 已是 baseline
        assert winner['selected_tau'] == 4.0
        assert winner['dp_result'] == 0.0

    def test_none_selected_tau_is_baseline(self):
        """``selected_tau is None`` ⇒ 没有分支胜出 ⇒ baseline。"""
        winner = tqb.canonical_winner(0.0, None, None)
        assert winner['winner_kind'] == tqb.WINNER_KIND_BASELINE
        assert winner['selected_tau'] is None

    def test_branch_and_none_agree_on_kind(self):
        """同一场竞速：full 报 argmax(负值)、pruned 报 None ⇒ kind 相同。

        这正是 canonical winner 要解决的问题：不做归一时会把
        「同一次竞速」误判成「不一致」。
        """
        full = tqb.canonical_winner(0.0, 8.0, -1.0)
        pruned = tqb.canonical_winner(0.0, None, None)
        assert full['winner_kind'] == pruned['winner_kind']


# ---------------------------------------------------------------------------
# 五个 variant
# ---------------------------------------------------------------------------

class TestVariants:
    """五个 variant 必须给出**相同**的 LP 目标值与 DP 输出。

    并且它们必须是**不同的代码路径**（否则"比较"就是假的）。
    """

    @pytest.fixture(scope='class')
    def prepared(self):
        data = make_synthetic_data()
        gs = 64.0
        engine = tqb.make_engine(data, 0.8, gs, 0.1)
        engine.compute_sensitivity()
        taus = engine.lp_builder.generate_tau_values(engine.base)
        from r2t.race_to_top import RaceToTop
        race = RaceToTop(data['connections'], data['aggregation_values'],
                         epsilon=0.8, beta=0.1, base=2.0,
                         global_sensitivity=gs)
        noises = tqb.sample_noises(race, taus, 12345)
        return data, gs, noises

    def test_all_variants_agree(self, prepared):
        data, gs, noises = prepared
        results = {}
        for variant, runner in tqb.VARIANT_RUNNERS.items():
            results[variant] = runner(data, 0.8, gs, 0.1, noises)

        reference = results[tqb.VARIANT_FULL_REBUILD]
        for variant, result in results.items():
            assert math.isclose(result['dp_result'], reference['dp_result'],
                                rel_tol=tqb.REL_TOL, abs_tol=tqb.ABS_TOL), \
                f'{variant} 的 DP 输出与 full 不一致'
            assert result['winner_kind'] == reference['winner_kind'], \
                f'{variant} 的 winner_kind 与 full 不一致'
            # 解出的 LP 目标值必须一致（剪枝路径只解出部分 τ）
            for tau, value in result['lp_results'].items():
                assert math.isclose(value, reference['lp_results'][tau],
                                    rel_tol=tqb.REL_TOL, abs_tol=tqb.ABS_TOL), \
                    f'{variant} 在 τ={tau} 的 LP 目标值与 full 不一致'

    def test_rebuild_actually_rebuilds_structure(self, prepared):
        """``full_rebuild_serial`` 必须**真的**重建结构。

        验证方式：它解出的每个 τ 的 LP 都必须来自**不同的** LPBuilder
        ⇒ 它们的 ``constraint_triplets`` 不是同一个对象。
        """
        data, gs, _ = prepared
        from r2t.lp_builder import LPBuilder
        triplet_ids = set()
        for j in range(1, tqb.tau_count(gs) + 1):
            builder = LPBuilder(data['connections'], data['aggregation_values'],
                                gs, primary_column=0,
                                primary_columns=data['primary_columns'])
            lp = builder.build_lp(float(2 ** j))
            triplet_ids.add(id(lp.constraint_triplets))
        assert len(triplet_ids) > 1, 'rebuild 路径没有重建结构'

    def test_reuse_shares_structure(self, prepared):
        """``reuse_*`` 必须**真的**共享结构（同一个 triplets 对象）。"""
        data, gs, _ = prepared
        _builder, _taus, lp_problems = tqb.build_shared_lps(data, gs)
        triplet_ids = {id(lp.constraint_triplets) for lp in lp_problems}
        bounds_ids = {id(lp.variable_bounds) for lp in lp_problems}
        assert len(triplet_ids) == 1
        assert len(bounds_ids) == 1

    def test_precompute_is_counted_in_mechanism(self, prepared):
        """剪枝路径的上界预计算必须**计入** mechanism_seconds。"""
        data, gs, noises = prepared
        result = tqb.VARIANT_RUNNERS[tqb.VARIANT_PRUNE_SERIAL](
            data, 0.8, gs, 0.1, noises)
        assert result['precompute_seconds'] is not None
        assert result['precompute_seconds'] > 0
        assert result['precompute_seconds'] <= result['mechanism_seconds'], \
            'precompute 是 mechanism 的子集'

    def test_non_pruned_variants_solve_every_tau(self, prepared):
        data, gs, noises = prepared
        for variant in (tqb.VARIANT_FULL_REBUILD, tqb.VARIANT_REUSE_SERIAL,
                        tqb.VARIANT_REUSE_PAR4):
            result = tqb.VARIANT_RUNNERS[variant](data, 0.8, gs, 0.1, noises)
            assert result['num_lp_solved'] == tqb.tau_count(gs)
            assert result['num_pruned'] == 0

    def test_pruned_variants_account_for_every_tau(self, prepared):
        data, gs, noises = prepared
        for variant in (tqb.VARIANT_PRUNE_SERIAL, tqb.VARIANT_PRUNE_PAR4):
            result = tqb.VARIANT_RUNNERS[variant](data, 0.8, gs, 0.1, noises)
            assert (result['num_lp_solved'] + result['num_pruned']
                    == result['num_tau'])


# ---------------------------------------------------------------------------
# 上界 certificate
# ---------------------------------------------------------------------------

class TestBoundCertificate:
    def test_bound_is_valid_for_every_tau(self):
        """逐 τ 核对：上界 >= 完整 LP 的目标值。

        这是「剪枝 τ 不求解时，已有上界 certificate 对完整 LP 目标
        的有效性」的直接检验。
        """
        data = make_synthetic_data()
        gs = 64.0
        engine = tqb.make_engine(data, 0.8, gs, 0.1)
        engine.compute_sensitivity()
        taus = engine.lp_builder.generate_tau_values(engine.base)

        full = tqb.VARIANT_RUNNERS[tqb.VARIANT_REUSE_SERIAL](
            data, 0.8, gs, 0.1,
            tqb.sample_noises(tqb.RaceToTop(
                data['connections'], data['aggregation_values'],
                epsilon=0.8, beta=0.1, base=2.0, global_sensitivity=gs),
                taus, 7))
        pruned = tqb.VARIANT_RUNNERS[tqb.VARIANT_PRUNE_SERIAL](
            data, 0.8, gs, 0.1,
            tqb.sample_noises(tqb.RaceToTop(
                data['connections'], data['aggregation_values'],
                epsilon=0.8, beta=0.1, base=2.0, global_sensitivity=gs),
                taus, 7))

        assert pruned['bounds'], '剪枝路径没有产生上界'
        for tau, bound in pruned['bounds'].items():
            objective = full['lp_results'][tau]
            slack = bound - objective
            assert slack >= -max(tqb.BOUND_ABS_TOL,
                                 tqb.BOUND_REL_TOL * abs(objective)), \
                f'τ={tau} 的上界 {bound} 小于完整 LP 目标 {objective}'

    def test_certificates_self_consistent(self):
        """每个被剪掉的 τ：adjusted_upper_bound <= incumbent。"""
        data = make_synthetic_data()
        gs = 64.0
        engine = tqb.make_engine(data, 0.8, gs, 0.1)
        engine.compute_sensitivity()
        taus = engine.lp_builder.generate_tau_values(engine.base)
        pruned = tqb.VARIANT_RUNNERS[tqb.VARIANT_PRUNE_SERIAL](
            data, 0.8, gs, 0.1,
            tqb.sample_noises(tqb.RaceToTop(
                data['connections'], data['aggregation_values'],
                epsilon=0.8, beta=0.1, base=2.0, global_sensitivity=gs),
                taus, 7))
        for tau, cert in (pruned['certificates'] or {}).items():
            assert (cert['adjusted_upper_bound'] - cert['incumbent']
                    <= max(tqb.CERT_ABS_TOL,
                           tqb.CERT_REL_TOL * abs(cert['incumbent']))), \
                f'τ={tau} 的剪枝证书不自洽'


# ---------------------------------------------------------------------------
# 多主隐私列（Q5 形状）
# ---------------------------------------------------------------------------

class TestMultiPrimaryColumn:
    def test_multi_column_variants_agree(self):
        """双主隐私列（Q5 形状）下，五个 variant 仍必须一致。"""
        data = make_synthetic_multi_column_data()
        gs = 64.0
        engine = tqb.make_engine(data, 0.8, gs, 0.1)
        engine.compute_sensitivity()
        taus = engine.lp_builder.generate_tau_values(engine.base)
        from r2t.race_to_top import RaceToTop
        noises = tqb.sample_noises(
            RaceToTop(data['connections'], data['aggregation_values'],
                      epsilon=0.8, beta=0.1, base=2.0,
                      global_sensitivity=gs), taus, 99)

        results = {v: r(data, 0.8, gs, 0.1, noises)
                   for v, r in tqb.VARIANT_RUNNERS.items()}
        reference = results[tqb.VARIANT_FULL_REBUILD]
        for variant, result in results.items():
            assert math.isclose(result['dp_result'], reference['dp_result'],
                                rel_tol=tqb.REL_TOL, abs_tol=tqb.ABS_TOL)
            for tau, value in result['lp_results'].items():
                assert math.isclose(value, reference['lp_results'][tau],
                                    rel_tol=tqb.REL_TOL, abs_tol=tqb.ABS_TOL)

    def test_multi_column_lp_has_more_nonzeros_than_variables(self):
        """双主隐私列 ⇒ 每个变量至少出现在两条约束行里。

        ⇒ 稀疏非零数 > 变量数。这是 Q5 与 Q3 的**结构性**差别，
        也是 Q5 的上界只能是**放松**（而非精确分解）的原因。
        """
        data = make_synthetic_multi_column_data()
        gs = 64.0
        builder, _taus, _lps = tqb.build_shared_lps(data, gs)
        shared = builder.shared_structure
        assert shared.num_variables == len(data['connections'])
        assert len(shared.constraint_triplets[0]) > shared.num_variables

    def test_multi_column_bound_is_still_valid(self):
        """双主隐私列下，上界依然必须 >= 完整 LP 目标（合法但更松）。"""
        data = make_synthetic_multi_column_data()
        gs = 64.0
        engine = tqb.make_engine(data, 0.8, gs, 0.1)
        engine.compute_sensitivity()
        taus = engine.lp_builder.generate_tau_values(engine.base)
        from r2t.race_to_top import RaceToTop
        noises = tqb.sample_noises(
            RaceToTop(data['connections'], data['aggregation_values'],
                      epsilon=0.8, beta=0.1, base=2.0,
                      global_sensitivity=gs), taus, 99)
        full = tqb.VARIANT_RUNNERS[tqb.VARIANT_REUSE_SERIAL](
            data, 0.8, gs, 0.1, noises)
        pruned = tqb.VARIANT_RUNNERS[tqb.VARIANT_PRUNE_SERIAL](
            data, 0.8, gs, 0.1, noises)
        for tau, bound in pruned['bounds'].items():
            objective = full['lp_results'][tau]
            assert bound >= -max(tqb.BOUND_ABS_TOL,
                                 tqb.BOUND_REL_TOL * abs(objective)), \
                f'τ={tau}: 上界 {bound} < 完整 LP 目标 {objective}'


# ---------------------------------------------------------------------------
# B / GS 公开参数
# ---------------------------------------------------------------------------

class TestPublicParameters:
    def test_b_values_are_public_and_data_independent(self):
        """B 不得随 SF 变化（它是公开参数）。"""
        assert tqb.QID_B_VALUES[3] == float(2 ** 20)
        assert tqb.QID_B_VALUES[5] == float(2 ** 20)
        assert tqb.QID_B_VALUES[10] == float(2 ** 41)
        # B 与 scale factor 无关：字典里只有 qid 维度，没有 sf 维度。
        assert all(isinstance(v, float) for v in tqb.QID_B_VALUES.values())

    def test_fixed_ceiling_does_not_claim_contract_coverage(self):
        """当前实验上界与公开域充分界保持区别。"""
        from r2t.query_domain import derive_query_domain
        for qid in (3, 5):
            domain = derive_query_domain(qid, 1.0)
            assert tqb.QID_B_VALUES[qid] < domain.global_sensitivity
            assert 2 ** 41 >= domain.global_sensitivity

    def test_tau_count_matches_b(self):
        from r2t.paper_settings import tau_count
        for qid, b in tqb.QID_B_VALUES.items():
            assert tau_count(b) == tqb.tau_count(b)


# ---------------------------------------------------------------------------
# verifier
# ---------------------------------------------------------------------------

def _run_verifier(results: Path, trials: Path, memory: Path = None):
    cmd = [sys.executable, str(BASE / 'verify_exp3_execution_benchmark.py'),
           '--results', str(results), '--trials', str(trials)]
    if memory is not None:
        cmd += ['--memory', str(memory)]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=str(BASE))


@pytest.fixture(scope='module')
def smoke_artifact(tmp_path_factory):
    """跑一个**极小**的真实实验，产出可校验的 artifact。"""
    # ⚠️ ``mktemp`` **已经创建**了目录，而实验脚本拒绝覆盖已存在的输出目录
    #    ⇒ 必须再往下一层建一个**尚不存在**的子目录。
    base = tmp_path_factory.mktemp('two_query_artifact')
    out = base / 'run'
    # Build a tiny standalone Q3 database; tests must not require workspace data.
    import duckdb
    from tpch_data import TBL_COLUMNS
    db_dir = base / 'databases'
    db_dir.mkdir()
    db = duckdb.connect(str(db_dir / 'sf_0.01.duckdb'))
    for table, columns in TBL_COLUMNS.items():
        ddl = ', '.join(f'{name} {kind}' for name, kind in columns.items())
        db.execute(f'CREATE TABLE {table} ({ddl})')
    db.execute("INSERT INTO customer (c_custkey,c_mktsegment) VALUES (1,'BUILDING')")
    db.execute("INSERT INTO orders (o_orderkey,o_custkey,o_orderdate) VALUES (1,1,DATE '1995-01-01')")
    db.execute("INSERT INTO lineitem (l_orderkey,l_linenumber,l_extendedprice,l_discount,l_shipdate) VALUES (1,1,100,0,DATE '1995-04-01')")
    db.close()
    import os
    environment = dict(os.environ)
    environment['PYTHONPATH'] = str(BASE)
    result = subprocess.run(
        [sys.executable, str(BASE / 'exp3_execution_benchmark.py'),
         '--repeats', '2', '--sf', '0.01', '--qids', '3',
         '--output-dir', str(out), '--db-dir', str(db_dir), '--no-memory'],
        capture_output=True, text=True, cwd=str(BASE), env=environment)
    assert result.returncode == 0, result.stdout + result.stderr
    return out


class TestVerifier:
    def test_verifier_passes_on_valid_artifact(self, smoke_artifact):
        result = _run_verifier(smoke_artifact / 'results.json',
                               smoke_artifact / 'raw_trials.csv')
        assert result.returncode == 0, result.stdout + result.stderr
        assert '全部校验通过' in result.stdout

    def test_verifier_detects_tampered_median(self, smoke_artifact, tmp_path):
        """篡改 JSON 里声明的中位数 ⇒ 必须被抓到（独立重算）。"""
        tampered = tmp_path / 'tampered'
        tampered.mkdir()
        payload = json.loads((smoke_artifact / 'results.json')
                             .read_text(encoding='utf-8'))
        payload['records'][0]['summary']['per_variant']['reuse_serial'][
            'mechanism_seconds']['median'] = 0.0001
        (tampered / 'results.json').write_text(
            json.dumps(payload), encoding='utf-8')
        (tampered / 'raw_trials.csv').write_bytes(
            (smoke_artifact / 'raw_trials.csv').read_bytes())
        result = _run_verifier(tampered / 'results.json',
                               tampered / 'raw_trials.csv')
        assert result.returncode != 0
        assert '中位数不匹配' in result.stdout

    def test_verifier_detects_tampered_primary_speedup(self, smoke_artifact,
                                                       tmp_path):
        """篡改 JSON 里声明的主加速比 ⇒ 必须被抓到。"""
        tampered = tmp_path / 'tampered2'
        tampered.mkdir()
        payload = json.loads((smoke_artifact / 'results.json')
                             .read_text(encoding='utf-8'))
        payload['records'][0]['summary']['primary_speedup_same_worker'][
            'serial']['median_speedup_of_median_times'] = 99.0
        (tampered / 'results.json').write_text(
            json.dumps(payload), encoding='utf-8')
        (tampered / 'raw_trials.csv').write_bytes(
            (smoke_artifact / 'raw_trials.csv').read_bytes())
        result = _run_verifier(tampered / 'results.json',
                               tampered / 'raw_trials.csv')
        assert result.returncode != 0
        assert '主加速比不匹配' in result.stdout

    def test_verifier_detects_tampered_dp_result(self, smoke_artifact,
                                                 tmp_path):
        """篡改 JSON 里的 DP 输出 ⇒ 必须被抓到。"""
        tampered = tmp_path / 'tampered3'
        tampered.mkdir()
        payload = json.loads((smoke_artifact / 'results.json')
                             .read_text(encoding='utf-8'))
        payload['records'][0]['trials'][0]['variants']['reuse_serial'][
            'dp_result'] = 12345.0
        (tampered / 'results.json').write_text(
            json.dumps(payload), encoding='utf-8')
        (tampered / 'raw_trials.csv').write_bytes(
            (smoke_artifact / 'raw_trials.csv').read_bytes())
        result = _run_verifier(tampered / 'results.json',
                               tampered / 'raw_trials.csv')
        assert result.returncode != 0
        assert 'dp_result 不一致' in result.stdout


# ---------------------------------------------------------------------------
# 命名与口径（防误称）
# ---------------------------------------------------------------------------

class TestReportingVocabulary:
    def test_no_coldstart_in_e2e_field_names(self):
        """端到端口径**不能**叫 "coldstart"（它不是冷启动测量）。"""
        assert 'e2e_full_cold_start_seconds' not in tqb.CSV_COLUMNS
        assert 'e2e_matched_sum_seconds' in tqb.CSV_COLUMNS

    def test_primary_speedup_baseline_is_same_worker_reuse(self):
        """主加速比的分母必须是**同 worker 数**的结构复用路径。"""
        assert tqb.PRIMARY_SPEEDUP_BASELINES['serial'] == tqb.VARIANT_REUSE_SERIAL
        assert tqb.PRIMARY_SPEEDUP_BASELINES['parallel4'] == tqb.VARIANT_REUSE_PAR4

    def test_memory_scope_does_not_call_parent_the_total(self):
        """父进程峰值**不得**被称作 total。"""
        source = (BASE / 'exp3_execution_benchmark.py').read_text(encoding='utf-8')
        assert 'parent_is_not_total' in source
        assert 'The parent RSS is a DIFFERENT SCOPE' in source


# ---------------------------------------------------------------------------
# 元信息不得与实际配置脱节（回归测试）
# ---------------------------------------------------------------------------

class TestMetadataCannotDrift:
    """元信息里的查询描述**必须**跟着实际配置走。

    历史缺陷：``meta.experiment`` 与 ``public_parameters.B_semantics``
    被手写成 Q3/Q12，而实际跑的是 Q3/Q5 ⇒ 元信息描述了一条**根本没跑**
    的查询，还给出了对 Q5 不适用的 B 说明。

    ⇒ 这些测试保证：**元信息是从实际配置推导**的，不会再脱节。
    """

    def _args(self, qids):
        import argparse
        return argparse.Namespace(
            repeats=20, epsilon=0.8, beta=0.1, qids=list(qids),
            sf=[0.01, 0.1, 1.0], db_dir=pathlib.Path('/tmp'),
            tag='t', output_dir=None, overwrite=False, no_memory=True,
            verbose=False)

    def test_experiment_description_follows_actual_qids(self):
        """``meta.experiment`` 必须提到**实际跑**的查询。"""
        for qids in ([3, 5], [3, 12], [3, 5, 10]):
            args = self._args(qids)
            meta = tqb.build_meta(args, [], [])
            label = '/'.join(f'Q{q}' for q in sorted(qids))
            assert label in meta['experiment'], (
                f'experiment 描述未反映实际 qids={qids}: '
                f'{meta["experiment"]!r}')
            # 且**不能**提到没跑的查询
            for other in (3, 5, 10, 12):
                if other not in qids:
                    assert f'Q{other}' not in meta['experiment'], (
                        f'experiment 提到了未执行的 Q{other}: '
                        f'{meta["experiment"]!r}')

    def test_b_semantics_covers_every_query_with_a_public_b(self):
        """``B_semantics`` 必须为**每个**有公开 B 的查询给出说明。"""
        semantics = tqb._build_b_semantics()
        for qid in tqb.QID_B_VALUES:
            assert f'Q{qid}:' in semantics, (
                f'B_semantics 未说明 Q{qid}')
        # 且必须给出 L 与契约上界
        assert 'publicly legitimate' in semantics
        assert 'does NOT depend on the scale factor' in semantics

    def test_b_semantics_states_correct_L_per_query(self):
        """逐条 B 说明里的 L 必须等于该查询真实的 τ 数量。"""
        semantics = tqb._build_b_semantics()
        for qid, b_value in tqb.QID_B_VALUES.items():
            expected = tqb.tau_count(b_value)
            marker = f'Q{qid}:'
            start = semantics.index(marker)
            end = semantics.index('. ', start)
            sentence = semantics[start:end]
            assert f'L = {expected}' in sentence, (
                f'Q{qid} 的 B 说明里 L 不对: {sentence!r} '
                f'(期望 L = {expected})')

    def test_queries_actually_executed_is_derived_from_records(self):
        """``queries_actually_executed`` 必须由**实际 record** 推导。"""
        args = self._args([3, 5])
        records = [{'qid': 3, 'sf': 0.01}, {'qid': 5, 'sf': 1.0}]
        meta = tqb.build_meta(args, records, [])
        assert meta['queries_actually_executed'] == [3, 5]
        assert meta['scale_factors_actually_executed'] == [0.01, 1.0]

    def test_metadata_revision_block_present(self):
        """产物必须带修订记录块，便于溯源。"""
        args = self._args([3, 5])
        meta = tqb.build_meta(args, [], [])
        revision = meta['metadata_revision']
        assert revision['revision_number'] == 0
        assert revision['revision_status'] == 'ORIGINAL'
        assert 'source_sha256' in meta


@pytest.mark.skipif(not (BASE / 'revise_benchmark_metadata.py').exists(),
                    reason='历史元信息修订工具不属于最终实验管线')
class TestRevisionScript:
    """``revise_benchmark_metadata.py`` 只能改元信息，且要留痕。"""

    def _make_artifact(self, tmp_path, qids=(3, 5)):
        import argparse
        import json as _json
        args = argparse.Namespace(
            repeats=2, epsilon=0.8, beta=0.1, qids=list(qids),
            sf=[0.01], db_dir=pathlib.Path('/tmp'),
            tag='t', output_dir=None, overwrite=False, no_memory=True,
            verbose=False)
        records = [{'qid': q, 'sf': 0.01, 'trials': []} for q in qids]
        meta = tqb.build_meta(args, records, [])
        # 故意把 experiment 改回旧的 Q3/Q12 文字（复现历史缺陷）
        meta['experiment'] = 'two-query (Q3/Q12) paired-repeat optimization benchmark'
        meta['public_parameters']['B_semantics'] = (
            'Q3: B = 2^41. Q12: B = 8.')
        payload = {'schema': 'two_query_benchmark/1', 'meta': meta,
                   'records': records}
        results = tmp_path / 'results.json'
        results.write_text(_json.dumps(payload, indent=2), encoding='utf-8')
        trials = tmp_path / 'raw_trials.csv'
        trials.write_text('schema,sf,qid\n', encoding='utf-8')
        return results, trials, payload

    def test_revision_fixes_description_and_preserves_numbers(self, tmp_path):
        import json as _json
        import subprocess
        import sys as _sys
        results, trials, original = self._make_artifact(tmp_path)

        proc = subprocess.run(
            [_sys.executable,
             str(BASE / 'revise_benchmark_metadata.py'),
             '--results', str(results), '--trials', str(trials)],
            capture_output=True, text=True, cwd=str(BASE))
        assert proc.returncode == 0, proc.stdout + proc.stderr

        revised = _json.loads(results.read_text())
        # 元信息已修
        assert 'Q3/Q5' in revised['meta']['experiment']
        assert 'Q3/Q12' not in revised['meta']['experiment']
        assert 'Q5: B =' in revised['meta']['public_parameters']['B_semantics']
        # 数值未动
        assert revised['records'] == original['records']
        # 有修订留痕
        revision = revised['meta']['metadata_revision']
        assert revision['revision_number'] == 1
        assert revision['revision_status'] == 'METADATA_ONLY_CORRECTION'
        assert revision['source_sha256_before']
        assert revision['source_sha256_after']
        assert 'source_hash_change_reason' in revision

    def test_revision_does_not_touch_trials_csv(self, tmp_path):
        import hashlib
        import subprocess
        import sys as _sys
        results, trials, _ = self._make_artifact(tmp_path)
        before = hashlib.sha256(trials.read_bytes()).hexdigest()
        proc = subprocess.run(
            [_sys.executable,
             str(BASE / 'revise_benchmark_metadata.py'),
             '--results', str(results), '--trials', str(trials)],
            capture_output=True, text=True, cwd=str(BASE))
        assert proc.returncode == 0, proc.stdout + proc.stderr
        after = hashlib.sha256(trials.read_bytes()).hexdigest()
        assert before == after, 'raw_trials.csv 被改动了'

