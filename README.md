# R2T-DP: Differentially Private Aggregation over SQL Joins with Foreign Keys

**Task**: Turn SQL aggregate queries (SUM) with foreign-key joins into an entity-level ε-differentially private release mechanism.
**Mechanism**: Race-to-the-Top (R2T, SIGMOD 2022): add noise to each of `log₂ B` truncated objectives, then take the maximum.
**Data**: The official TPC-H dbgen generator, at SF 0.01 / 0.1 / 1, with joins executed by DuckDB.

**Key results: three controlled-variable experiments, followed by performance optimisation**

Errors are trimmed mean relative errors over 100 noise draws, discarding 20 observations from each tail; `β=0.1` throughout.
Each sweep uses independent seeds. See §6–§7 for detailed settings and results.

- **Privacy budget ε: a larger budget reduces error.** With SF=1 and `B=2^20` fixed, increasing ε from 0.1 to 5
  reduces Q3 error from **30.37% to 1.25%** and Q5 error from **73.11% to 4.04%**;
  at ε=0.8, the errors are 6.40% / 15.39%, respectively.
- **Data scale SF: with budget and bound fixed, larger datasets have lower relative error.** With `B=2^20` and ε=0.8 fixed,
  increasing SF from 0.01 to 1 reduces Q3 error from **98.90% to 6.42%** and Q5 error from **100.00% to 16.08%**.
  This reflects the growth in answer magnitude for these datasets; storage size itself does not determine accuracy.
- **Bound B: R2T retains relatively low error when the bound covers the public domain.** With SF=1 and ε=0.8 fixed, at `B=2^41`,
  R2T errors for Q3/Q5 are **13.11% / 32.71%**, versus **8.34×10^4% / 2.76×10^5%** for naive Laplace.
  At `B=2^20`, naive Laplace lacks a proof that its sensitivity bound covers the public domain, so its results are reported separately as diagnostics (§4.2).
- **Performance optimisation: evaluate structural reuse, safe pruning, and parallel solving on top of the baseline R2T implementation (§7).**

  | Optimisation | What changes | Measured benefit (`B=2^20`) |
  | --- | --- | --- |
  | **Structural reuse** | Share one LP structure across 20 thresholds to avoid repeated construction | **1.18–1.73×** speedup over rebuilding at every threshold |
  | **Safe pruning (main improvement)** | Skip LPs that cannot change the output; median solve count **20 → 0–1** | A further **6.04–11.52×** speedup over the serial reuse baseline |
  | **Parallel solving** | Solve LPs concurrently with 4 workers | Effective without pruning; **no net benefit** after pruning |

  Optimised releases are bitwise identical to full solving; speedups cover only the mechanism stage, excluding SQL extraction.

---

## Code layout

```text
submission_code/
│
├─ Data and queries
│   ├── tpch_data.py              # Invoke official dbgen, generate .tbl files, import into DuckDB
│   └── tpch_queries.py           # Original Q3/Q5 SQL, public predicates, scalar rewrites, primary privacy columns
│
├─ Mechanism implementation: r2t/
│   ├── lp_builder.py             # One truncated LP per τ; sparse structure shared across thresholds
│   ├── race_to_top.py            # Noise scales, shift penalties, max(0,·) race
│   ├── r2t_engine.py             # End-to-end: JOIN output → sensitivity → batch solving → race
│   ├── early_stop.py             # Pre-solve pruning with relaxed upper bounds and certificates
│   ├── cplex_solver.py           # Backend dispatch (CPLEX/CBC/HiGHS), serial/thread-pool solving
│   ├── tpch_extractor.py         # JOIN output → (entity keys, weight)
│   ├── query_domain.py           # Public input-domain contract and per-table validation
│   ├── privacy.py                # Sensitivity, public contribution bounds, error bounds
│   ├── paper_settings.py         # Paper constants (GS, β, ε) and candidate-count conventions
│   ├── aggregation.py            # SUM / COUNT semantics
│   └── sql_parser.py             # General SQL structure parsing
│
├─ Three experiment entry points (number + experiment name; corresponding results directories)
│   ├── exp1_budget_scale.py        # Experiment 1: ε sweep + controlled SF sweep (fixed B=2^20)
│   ├── exp2_bound_sweep.py         # Experiment 2: B sweep (24 points, 2^4..2^45, SF=1)
│   ├── exp3_execution_benchmark.py # Experiment 3: paired repeated timings of five execution paths
│   └── run_experiment.py           # General entry point (manual single-query runs, outside the main report pipeline)
│
├─ Three independent verifiers (one per experiment)
│   ├── verify_exp1_budget_scale.py        # Recompute budget/SF statistics, check error decomposition bitwise
│   ├── verify_exp2_bound_sweep.py         # Recompute the 24-point B sweep, check privacy classifications
│   ├── verify_exp3_execution_benchmark.py # Five-path output agreement + pruning certificates
│   └── tests/                             # pytest unit and end-to-end tests
│
├─ Support
│   ├── db/connector.py           # DuckDB connection wrapper
│   ├── evaluation/accuracy.py    # Statistics and JSON serialisation
│   └── vendor/tpch-dbgen/        # Official dbgen source and EULA
│
└─ results/                       # Three sets of report evidence (mapped to scripts; see §10)
    ├── exp1_budget_and_scale/
    ├── exp2_bound_sweep/
    └── exp3_execution_benchmark/
```

Data flow:

```text
dbgen .tbl → DuckDB → rewritten SQL (remove only GROUP BY/ORDER BY; retain all joins and predicates)
          → per-row (entity keys, weight ψ) → L truncated LPs → noise + shift → maximum
```

The mechanism accepts JOIN output rather than SQL. SQL execution and LP solving are timed separately.

---

## 1. Background and problem

**Problem.** A relational `SUM` often joins several tables. Deleting one customer can cascade to that customer's orders and line items,
so the contribution of one entity can affect the total of hundreds or thousands of rows. Foreign keys therefore cause **contribution amplification**.
Under entity-level privacy, the query's global sensitivity (GS) can consequently be unbounded: a customer may theoretically have arbitrarily many orders.

A standard engineering approach first assumes a finite public bound `B` (for example, at most one million orders per customer,
as in Example 1.1 of the paper), then adds Laplace noise with scale `B/ε`. A conservative `B` can make noise overwhelm the answer;
a bound that is too small may fail to provide privacy. **This is why naive Laplace becomes ineffective in this project.**

**Related work and scope.** Existing approaches either address special cases such as graph-pattern counting (subgraph counts under node-DP),
or require complex and expensive implementations. Mechanisms such as Shifted Inverse offer another route but are not implemented here.
This project focuses on R2T: **under the same public bound, use multiple truncations and private selection to reduce both noise and truncation bias**.
We implement the complete SQL-join pipeline, then evaluate two engineering optimisations (structural reuse and pre-solve pruning) and parallel execution.

References:

- W. Dong, J. Fang, K. Yi, Y. Tao, A. Machanavajjhala. *R2T: Instance-optimal Truncation for
  Differentially Private Query Evaluation with Foreign Keys.* SIGMOD 2022.
- TPC-H Benchmark Specification v3.0.1 (dbgen and Q3/Q5 definitions).
- Dwork & Roth, *The Algorithmic Foundations of Differential Privacy* (ε-DP, basic composition, post-processing).

---

## 2. Environment setup

Requirements: Python 3.10+, a C compiler, and `make`. Run all commands from this directory.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` contains only `numpy`, `scipy`, `duckdb`, `sqlparse`, and `pytest`, with compatible version ranges rather than locked versions.
**LP solving defaults to HiGHS bundled with SciPy** (open source, without a model-size limit). Neither `pulp`/CBC nor the CPLEX
Python API is included in the dependencies; they can be selected automatically only if separately installed. Q3 at SF=1 has 30,519 variables and 8,643 constraints,
exceeding the 1,000-size limit of CPLEX Community Edition. The benchmark therefore uses HiGHS.

Only `dbgen` needs to be compiled; `qgen` is not required:

```bash
# macOS
make -C vendor/tpch-dbgen -f makefile.suite dbgen CC=clang MACHINE=LINUX WORKLOAD=TPCH \
     DATABASE=DBGEN CFLAGS='-g -DDBNAME="dss" -DLINUX -DDBGEN -DTPCH -DRNG_TEST -D_FILE_OFFSET_BITS=64 -D_POSIX_SOURCE -D_DARWIN_C_SOURCE'

# Linux: use CC=gcc and remove -D_DARWIN_C_SOURCE
```

See `vendor/tpch-dbgen/BUILD.md` for build details and self-checks. Use and redistribution are governed by `EULA.txt`.

---

## 3. Data source

All data is generated with **the official TPC-H dbgen**. It contains no real personal data, so exact answers can be disclosed for diagnostics.

| SF | DuckDB size | Customer | Supplier | Orders | Lineitem |
| --- | --- | --- | --- | --- | --- |
| 0.01 | 4.47 MB | 1,500 | 100 | 15,000 | 60,175 |
| 0.1 | 28.59 MB | 15,000 | 1,000 | 150,000 | 600,572 |
| 1 | 271.59 MB | 150,000 | 10,000 | 1,500,000 | 6,001,215 |

```bash
python tpch_data.py --sf 0.01     # → data/tpch/sf_0.01.duckdb
python tpch_data.py --sf 0.1      # → data/tpch/sf_0.1.duckdb
python tpch_data.py --sf 1        # → data/tpch/sf_1.duckdb
```

Without `--db-path`, the database is written to `data/tpch/sf_<SF>.duckdb`, the default lookup path used by all three experiment scripts.
Following this README from scratch therefore requires no additional path arguments. The first run invokes dbgen to generate `.tbl` files and imports each table;
existing databases are reused by default, and `--reload` forces reimport.
Generation and import are one-time offline costs, excluded from online mechanism time. After filtering at SF=1, Q3 has 30,519 rows and Q5 has
7,243 rows: **the stored dataset is much larger than the LP working set**.

---

## 4. Differential privacy principles

### 4.1 Adjacency model and sensitivity

Adjacency is **entity-level deletion**: neighbouring databases differ by one protected entity and its cascading records. Q3 protects customers;
deleting one customer removes all associated orders and line items. Q5 protects both customers and suppliers, but one adjacency step deletes **one** entity of either type.
Sensitivity is therefore the **maximum** over the two entity types, rather than their sum. Public lookup tables such as nation/region are not protected entities.

For query `Q`, sensitivity `GS_Q` is the maximum output change between adjacent inputs. Join amplification makes the original `SUM` sensitivity uncontrolled
(and potentially unbounded), so naive Laplace must calibrate to a public bound `B`: `Q(I) + Lap(B/ε)`.
**`B` must be public and independent of the data**; otherwise, the noise scale itself can leak information.

### 4.2 Why naive Laplace is insufficient

The public domain at SF=1 (1.5 million orders, at most 7 line items per order, revenue per row at most 104,950) gives the conservative sufficient bound

```text
104950 × 7 × 1,500,000 = 1.101975 × 10^12  ≈ 2^41
```

Noise on the scale of `B/ε` exceeds the true answer (about 1.1×10^9) by several orders of magnitude, making the answer impractical.
Reducing `B` to `2^20` improves naive Laplace's numerical accuracy, but **it is no longer a valid DP mechanism on this public domain**.
This is why the report labels naive results at `2^20` as numerical diagnostics.

### 4.3 R2T: truncation and a race

For each threshold `τ`, solve a **truncated LP** that caps each entity's contribution at `τ`:

```text
Q_τ(I) = max  Σ_k u_k
         s.t.  0 ≤ u_k ≤ ψ(q_k)
               Σ_{k ∈ C_e(I)} u_k ≤ τ    for every primary privacy entity e
```

- Truncated sensitivity is at most `τ`. A smaller `τ` reduces noise but loses more signal (truncation bias); a larger `τ` does the reverse.
- R2T does not select `τ` directly from the data. Instead, **each candidate receives noise and enters the race**:

```text
L = ceil(log2 B),  τ_j = 2^j,  j = 1..L
A(I) = max( 0,  max_j [ Q_τj(I) + Z_j − L·ln(L/β)·τ_j/ε ] ),   Z_j ~ Lap(L·τ_j/ε)
```

### 4.4 Why the mechanism satisfies ε-DP

1. **Branch sensitivity is at most τ_j**: deleting one entity removes only variables controlled by that entity's constraint, changing the objective by at most `τ_j`.
2. **Budget allocation**: split the total budget equally across `L` candidates (`ε/L` each), giving noise scale `L·τ_j/ε`.
   Basic composition makes the `L` branches jointly **ε-DP**.
3. **Shifting and maximisation are post-processing**: `L·ln(L/β)·τ_j/ε` is a public constant; subtracting it consumes no privacy budget.
   Neither `max` nor `max(·,0)` consumes budget. `β` affects only the utility bound (Theorem 5.1); **it is not a privacy failure probability**.

Additional points:

- The threshold grid and `B` must be **public and fixed**. A fixed smaller `B` (such as `2^20`) still gives ε-DP, but may fail
  to recover the full query and thus lose the corresponding utility guarantee.
- `Q(I,0)=0` is the fallback candidate: release 0 when noise and penalties push all branches below it. This is part of the mechanism definition
  and explains relative errors of 100% on small datasets.

The different constraint structures of the two queries are a central comparison:

| Query | Protected entities | Constraint structure | Pruning bound |
| --- | --- | --- | --- |
| Q3 Shipping Priority | customer | Each row belongs to one customer; constraint rows are disjoint | Tight; can equal the LP optimum |
| Q5 Local Supplier Volume | customer + supplier | Each row enters both types of constraints; more constraint rows than variables | Relaxed and relatively loose |

In Q5, the same variable occurs in both customer and supplier constraints. **It cannot be truncated independently twice and then added together**;
this is a key difficulty in handling foreign keys and self-joins in the paper. Fixed predicates for Q3/Q5 (`BUILDING`, `1995-03-15`; `ASIA`, year 1994)
come from the TPC-H definitions and are public parameters.

---

## 5. Parameter settings and rationale

| Parameter | Value | Meaning and rationale |
| --- | --- | --- |
| `ε` | `0.8` (sweep: 0.1–5) | Privacy budget. Uses the default in Section 10.1 of the paper for comparison; smaller values increase noise and shifts |
| `β` | `0.1` | Appears only in the shift term `ln(L/β)` and the utility bound; does not change privacy; paper default |
| `B` | `2^20` (main experiments) | **Public sensitivity bound**. A power of two gives `L=20` and the matching τ grid; same candidate count as the paper's `GS=10^6` (`ceil(log2)=20`) |
| Candidate count `L` | `ceil(log2 B)` = 20 | Determined by `B`, not the data; used in both noise and shifts |
| τ grid | `2^1 … 2^20` | Geometrically increasing thresholds, from very tight truncation to values near `B` |
| SF | `0.01 / 0.1 / 1` | Fixed public domain `domain_sf=1`; all three scales share the same public assumptions |
| Noise draws | `100` per cell | Draw noise on a fixed database; discard the 20 largest and 20 smallest errors and report mean relative error over the middle 60 |
| Parallelism | 1 or 4 workers | Outer thread pool; native solver and DuckDB threads fixed at 1 |

Three conventions for `B` must agree between the report and code:

- `2^20` is the **main experimental bound**. It does not cover the public-contract bound of `1.102×10^12` (first covered at `2^41`).
  R2T remains ε-DP with a fixed grid, but the utility guarantee for recovering the full query requires `B ≥` the true sensitivity bound.
- The B sweep therefore retains 24 points (`2^4 … 2^45`) to examine behaviour after covering the contract. Budget, scale, and performance experiments fix
  `B=2^20` to control per-run cost with 20 candidates.
- Each script determines `B` from **hard-coded public constants**, without adjusting it to the data or SF.

---

## 6. Main experimental results and findings

The following numbers are **trimmed mean relative errors** from repeated noise draws (discarding the 20 best and 20 worst draws).
Except for tables varying SF, settings are SF=1, `B=2^20`, `β=0.1`, and `ε=0.8`. The three experiments use **independently seeded batches**,
so overlapping settings (such as SF=1/ε=0.8) can differ by a few percent across tables; this is not an error.

**Finding 1: a larger budget improves accuracy, and Q5 is substantially harder than Q3.** (Experiment 1, ε sweep, fixed `B=2^20`.)

| ε | 0.1 | 0.2 | 0.5 | 0.8 | 1 | 2 | 5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q3 | 30.37% | 18.91% | 9.73% | **6.40%** | 5.07% | 2.72% | 1.25% |
| Q5 | 73.11% | 49.44% | 23.79% | **15.39%** | 12.71% | 7.76% | 4.04% |

Increasing the budget reduces both noise and shifts, and error decreases monotonically. Q5 is harder for two reasons:
its dual-entity constraints restrict each row from both sides, and contributions across its 7,243 rows are more dispersed, causing greater truncation loss.

**Finding 2: control SF by fixing `B=2^20` and `ε=0.8`, and reduce data scale from SF=1 to 0.01.**
(Experiment 1, SF sweep; a main experiment alongside Finding 1.)

| Query | SF | Joined rows | Exact answer | R2T error | Naive error | R2T zero releases |
| --- | --- | --- | --- | --- | --- | --- |
| Q3 | 0.01 | 356 | 1.24×10^7 | 98.90% | 7.62% | 5/100 |
| Q3 | 0.1 | 3,321 | 1.15×10^8 | 34.52% | 0.69% | 0/100 |
| Q3 | 1 | 30,519 | 1.12×10^9 | **6.42%** | 0.10% | 0/100 |
| Q5 | 0.01 | 103 | 3.39×10^6 | 100.00% | 32.28% | 91/100 |
| Q5 | 0.1 | 865 | 3.03×10^7 | 78.04% | 3.28% | 0/100 |
| Q5 | 1 | 7,243 | 2.62×10^8 | **16.08%** | 0.45% | 0/100 |

Key conclusion: **noise scale `L·τ/ε` is determined by public `B` and does not vary with SF, whereas the exact answer shrinks approximately linearly with SF**.
At smaller SF, the answer is smaller relative to `B`, useful τ values are smaller, and truncation bias becomes more prominent: Q3 error rises from 6.42% to
98.90%, and Q5 from 16.08% to 100% (91/100 runs directly release 0). R2T accuracy therefore depends on the answer magnitude relative to `B`,
with no monotonic causal relationship to storage size itself. Reducing dataset size while holding answer magnitude fixed does not automatically improve accuracy.
The 100% error at SF=0.01 is not a solver failure: it results from the `max(·,0)` fallback, with zero-release counts shown separately.

**Finding 3: bounds covering the public domain reveal R2T's value.** (Experiment 2, 24-point B sweep, SF=1.)

| B | Q3 R2T | Q3 naive | Q5 R2T | Q5 naive |
| --- | --- | --- | --- | --- |
| 2^20 (diagnostic) | 6.40% | 0.08% | 15.84% | 0.33% |
| 2^26 (diagnostic) | 8.59% | 5.89% | 20.05% | 22.96% |
| 2^28 (diagnostic) | 9.56% | 22.52% | 21.56% | 80.06% |
| 2^41 (covers contract) | 13.11% | 8.34×10^4% | 32.71% | 2.76×10^5% |
| 2^45 (covers contract) | 14.32% | 1.63×10^6% | 35.62% | 2.09×10^6% |

- With small `B`, naive Laplace has better numerical accuracy, but its noise scale is not justified by a public-domain proof: **the privacy guarantees are not comparable**.
- Once the contract is covered, naive error explodes, while Q3 R2T error increases only from 6.4% to 13.1%. This is the main conclusion.
- R2T also worsens as `B` grows (`L` and penalties increase), but the curve is not monotonic: increasing small bounds can reduce truncation.
  The first sampled numerical wins for R2T are Q3 at `2^28` and Q5 at `2^26`. If the adjacent sampled point still favours naive Laplace,
  the crossover lies between the two samples; it is not an exactly measured boundary.

**Finding 4: relative error on small datasets can saturate at 100%.** See the zero-release column in Finding 2: at SF=0.01, Q3 releases 0 in
5/100 draws and Q5 in 91/100. Zero release follows the mechanism definition (`Q(I,0)=0` fallback). The report gives zero counts to explain the 100% errors.

---

## 7. Performance optimisation on top of the baseline

R2T's online cost is dominated by `L` LPs (20 at `B=2^20`). The following three techniques do not change the threshold grid, budget allocation,
or penalty terms, so they do not affect privacy.

**1. Structural reuse across thresholds.** LP variable bounds, objective coefficients, and the sparse constraint matrix do not depend on `τ`;
only the right-hand sides of entity constraints vary. Construct the structure and common solver conversion once, then replace the rhs for each `τ`.

**2. Safe pre-solve pruning (the main optimisation in this project).** Entity groups give valid upper bounds `U_j ≥ Q_τj(I)`:
each group's contribution is at most `Σ min(τ, total weight in group)`, with disjoint groups; if coverage is incomplete, fall back to total weight.
Sort by `U_j + Z_j − P_j` and first solve the most promising candidate to establish an incumbent. If another candidate's optimistic value cannot exceed
the incumbent, its LP cannot change the output even when solved to optimality, so it is skipped. **Only solving is skipped; this is not an approximation**.
Pruning records upper-bound certificates, which the verifier checks against full solutions, including floating-point margins.

This differs from Section 9 of the paper: the paper tightens bounds through dual-iteration callbacks; this implementation uses a **one-shot static upper bound**
before solving. It is simpler, but does not obtain the additional benefits of iterative pruning.

**3. Parallel execution.** An outer `ThreadPoolExecutor` solves the `L` LPs concurrently, with native solver and DuckDB threads fixed at 1.

### 7.1 Measurements (Experiment 3, SF=1, 20 paired repeats, shared noise and one SQL extraction per repeat)

| Query | Full rebuild | Serial reuse | Serial pruning | Pruning with 4 workers |
| --- | --- | --- | --- | --- |
| Q3 median mechanism time | 1183.4 ms | 682.9 ms | **101.0 ms** | 100.6 ms |
| Q5 median mechanism time | 742.8 ms | 559.1 ms | **48.8 ms** | 48.7 ms |
| Q3 pruning speedup | — | — | **6.75×** | 4.71× |
| Q5 pruning speedup | — | — | **11.52×** | 4.80× |
| LPs actually solved | 20/20 | 20/20 | **1/20** | 1/20 |

Across the 12 query × SF × worker-count configurations, pruning speedups range from 3.92–11.52×; the six serial configurations range from
6.04–11.52×. Typically, only one LP is solved at the median (zero for Q5 at SF=0.01). Speedup compares against **the reuse path with the same worker count**,
rather than the deliberately expensive per-threshold rebuild baseline. Rebuilding is included only as an upper-cost reference, to avoid inflating the reported gain.

Measurement convention: times in the table are **median mechanism times**, whereas speedups are **medians of per-repeat paired ratios**, so they need not match
(Q3 at SF=1: 682.9/101.0 = 6.76×, versus a median paired ratio of 6.75×). Pruning does not change any released value:
`verify_exp3_execution_benchmark.py` checks DP outputs, per-τ LP optima, and pruning certificates for all six configurations.

### 7.2 Optimisation conclusions

1. **Structural reuse yields only 1.18–1.73×; its main role is to enable pruning.** It reduces common conversion work from 20 times to once,
   but `solve` still accounts for 96.5–99.0% of mechanism time (Q3 at SF=1: 660 ms of 683 ms goes to LP solving).
   Reuse alone cannot eliminate the cost of solving 20 LPs.
2. **Pruning gains come from solving fewer LPs, not solving each LP faster.** Serial reuse solves all 20; after pruning, the median is
   **one LP** (**zero** for Q5 at SF=0.01, where the static bound and zero baseline suffice to determine the output).
   Reducing solve count from 20 to 1 explains the 6–11× gain, with larger LPs benefiting more (most clearly Q5 at SF=1).
3. **Pruning runs outside the solver and is backend-independent.** Bounds need only group weight totals and the incumbent, without dual information
   or additional LP solves. Sorting candidates by optimistic value establishes a strong incumbent early and maximises opportunities to skip candidates.
   This is why the method works directly with HiGHS.
4. **Parallel execution helps on its own, but adds no net benefit after pruning.** Without pruning, 4 workers improve the reuse path:
   Q3 at SF=1 drops from 682.9 ms to 473.6 ms, and Q5 from 559.1 ms to 233.5 ms (31–58% faster).
   Pruning reduces the workload from 20 LPs to one, leaving three of four workers idle. Absolute times are essentially the same as serial pruning
   (Q3 at SF=1: 101.0 versus 100.6 ms; Q5: 48.8 versus 48.7 ms). Actual LP solve counts **never differ** between serial and parallel pruning across 120 paired repeats.
   The smaller speedup ratios do not mean fewer LPs were solved; they reflect **a changed baseline**: parallelism already accelerates the reuse path by 31–58%,
   while the pruned path no longer gets faster as workers increase. At this scale, choose **serial execution with pruning**;
   worker count matters only without pruning, rather than more workers always being better.

---

## 8. Quick start

```python
import random
from r2t import R2TEngine

random.seed(0)
connections, weights = [], []
for customer in range(400):                  # 400 customers, 4 rows each
    for _ in range(4):
        connections.append([customer])       # For Q5: [customer key, supplier key]
        weights.append(round(random.uniform(1000, 4000), 2))

engine = R2TEngine(
    connections=connections,
    aggregation_values=weights,              # Per-row weight ψ; must be nonnegative
    epsilon=1000,                            # High budget only to make the mechanism easy to observe
    beta=0.1,
    global_sensitivity=2**20,                # Public parameter; must not be derived from data
    primary_columns=[0],                     # Each index identifies a protected entity type
)
result = engine.run(num_workers=4)
print(result.true_result, result.dp_result, result.relative_error)
```

Indices in `primary_columns` refer to positions in `entity_columns` in `tpch_queries.py` (`[0,1]` for Q5).
Different physical tables use different identifiers to avoid incorrectly merging equal-valued keys. `ε` and `B` jointly determine noise magnitude:
on tiny datasets (such as two rows), ε=0.8 can produce a zero release. This is the `Q(I,0)=0` fallback, not a solver failure.
To reproduce the paper's `GS=10^6`, explicitly pass `--gs 1000000` to `run_experiment.py`.

---

## 9. Reproduction and verification from scratch

This is the full path from a fresh directory to three sets of raw samples and passing independent verifiers.
**Script names consist of a number and experiment name, with corresponding `results/` directory names**, making each artifact traceable to its experiment and producer.

### Step 1: compile dbgen (once)

```bash
make -C vendor/tpch-dbgen -f makefile.suite dbgen CC=clang MACHINE=LINUX WORKLOAD=TPCH \
     DATABASE=DBGEN CFLAGS='-g -DDBNAME="dss" -DLINUX -DDBGEN -DTPCH -DRNG_TEST -D_FILE_OFFSET_BITS=64 -D_POSIX_SOURCE -D_DARWIN_C_SOURCE'
```

### Step 2: generate datasets and import into DuckDB

```bash
python tpch_data.py --sf 0.01     # → data/tpch/sf_0.01.duckdb
python tpch_data.py --sf 0.1      # → data/tpch/sf_0.1.duckdb
python tpch_data.py --sf 1        # → data/tpch/sf_1.duckdb
```

All three experiment scripts look for databases at these paths by default, so **no additional arguments** are required when starting from scratch.

### Step 3: run experiments (one script = one experiment = one results directory)

| Script | Experiment | Default results directory | Report coverage |
| --- | --- | --- | --- |
| `exp1_budget_scale.py` | **Experiment 1**: ε sweep + **controlled SF sweep** | `results/exp1_budget_and_scale/` | §6 Findings 1 and 2 |
| `exp2_bound_sweep.py` | **Experiment 2**: 24-point B sweep (SF=1) | `results/exp2_bound_sweep/` | §6 Finding 3 |
| `exp3_execution_benchmark.py` | **Experiment 3**: paired timings of five execution paths | `results/exp3_execution_benchmark/` | §7 optimisations and speedups |

```bash
# Experiment 1: fixed B=2^20; ε ∈ {0.1..5} × SF ∈ {0.01, 0.1, 1}; 100 draws per cell
python exp1_budget_scale.py

# Experiment 2: SF=1; 24 B points from 2^4 to 2^45; 5 ε anchors
python exp2_bound_sweep.py

# Experiment 3: SF=1; 5 paths; 20 paired repeats, including separate memory measurements
python exp3_execution_benchmark.py --repeats 20
```

Use `--tag reproduce_exp1` or `--output-dir ...` to write elsewhere and **avoid overwriting archived evidence**.
If a directory already exists, the script refuses to write unless `--overwrite` is explicitly supplied.

### Step 4: independent verification (read artifacts without rerunning experiments)

Verifiers correspond **one-to-one** with experiments. They recompute statistics and check certificates without producing new measurements:

| Verifier | Checks | Check count |
| --- | --- | --- |
| `verify_exp1_budget_scale.py` | CSV hashes, bitwise error decomposition, consistency of `L` and `B`, public-domain consistency | 43 |
| `verify_exp2_bound_sweep.py` | 24-point grid, three privacy classifications, independent seeds, separation from Experiment 1 | 50 |
| `verify_exp3_execution_benchmark.py` | Agreement of five DP outputs, pruning certificates, CSV schema | 6 |

```bash
python verify_exp1_budget_scale.py \
    --results results/exp1_budget_and_scale/results.json \
    --raw     results/exp1_budget_and_scale/raw_samples.csv

python verify_exp2_bound_sweep.py \
    --results results/exp2_bound_sweep/results.json \
    --raw     results/exp2_bound_sweep/raw_samples.csv

python verify_exp3_execution_benchmark.py \
    --results results/exp3_execution_benchmark/results.json \
    --trials  results/exp3_execution_benchmark/raw_trials.csv \
    --memory  results/exp3_execution_benchmark/memory.csv
```

### Step 5: unit and end-to-end tests

```bash
python -m pytest tests -q
```

The package includes only tests for the main pipeline (13 files under `tests/`). All run when the SF 0.01/0.1/1 databases have been generated locally;
auxiliary tests depending on external workspace directories are excluded. If the databases have not yet been generated, tests requiring real databases
are automatically skipped, rather than failing. Use `pytest -rs` to inspect skip reasons.

New tags do not overwrite archived evidence. Avoid other heavy workloads during performance measurements. Versions, backend, thread settings, seeds,
and source-file hashes are recorded in `results.json` under `meta`, allowing checks that artifacts and code share the same provenance.

---

## 10. Mapping experimental artifacts to the report

| Directory | Contents | Report section |
| --- | --- | --- |
| `results/exp1_budget_and_scale/` | Raw ε-sweep and SF-sweep samples, `results.json` | §6 budget and SF tables |
| `results/exp2_bound_sweep/` | 24-point B-sweep samples, `results.json`, `SCHEMA.md` | §6 bound table and crossover points |
| `results/exp3_execution_benchmark/` | Paired trials, memory records, `results.json` | §7 execution times and pruning speedups |

Only these three **authoritative artifact sets** are distributed under `results/`. Superseded batches in the development workspace live under `_archive_*`
for auditing only; they are **neither referenced nor distributed**.
For each `(SF, query)`, the scale experiment actually solves the τ grid only once (270 solves and 840 reuses recorded in the archive).
Subsequent B/ε cells use values from that grid. The CSV column `lp_value_source` distinguishes values solved once and reused from naive rows that do not consult an LP;
reuse is not counted as another solve. Databases and `.tbl` files are not distributed.

---

## 11. Limitations and scope

- **Semantics**: only single-scalar SUM queries with nonnegative weights are supported. Negative weights, `GROUP BY` outputs, and multi-column aggregates are unsupported.
  Q10/Q12 engine code is retained but is outside the report's main experiments.
- **Guarantees**: ε-DP requires a public, fixed threshold grid and `B`, and correctly declared primary privacy columns. `2^20` covers observed contributions,
  but not the public contract; a fixed small grid does not provide the utility guarantee for recovering the full query.
- **Diagnostics**: downward sensitivity DS, exact answers, entity counts, and timings are engineering diagnostics, **not additional DP releases**.
  They should not be disclosed directly for real sensitive data.
- **Pruning**: the bound is relaxed for Q5. Gains primarily come from solving only one LP and penalties growing linearly with `τ`, rather than from a tight bound.
- **Timing**: measurements use one macOS arm64 machine (10 cores). Mechanism time excludes SQL extraction; mechanism-stage speedup is not cold-start end-to-end speedup.
- **Data**: synthetic TPC-H, SF ≤ 1, with LP working sets on the order of tens of thousands of rows. Results should not be extrapolated to larger joins or production concurrency.
- **Parallelism**: 4 workers help only without pruning (31–58% faster on the reuse path). After pruning, only one LP remains, so parallel execution adds no net benefit.
  The report therefore recommends serial execution with pruning and treats worker count as an evaluated option.
