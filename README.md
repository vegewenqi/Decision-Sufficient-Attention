# Decision-Sufficient Attention

Code for the paper

> **What History Does Control Actually Need? Decision-Sufficient Attention for MPC-RL**
> Wenqi Cai, Kai Wang, Muhammad Bakr Abdelghany, Kyriakos G. Vamvoudakis, Sébastien Gros, and Anthony Tzes.
> Submitted to *IEEE Transactions on Automatic Control*, 2026.

It contains everything needed to reproduce the numerical evaluation (Section VII): the estimator, MPC and attention implementation, the experiment configurations, the saved results behind every figure and table, and the scripts that turn those results into the paper's numbers and figures.

![Architecture of decision-sufficient history attention](docs/fig1_architecture.png)

*Fig. 1. Architecture of decision-sufficient history attention.*

## The idea

Long observation histories can reveal operating conditions (a degraded thruster, a drag change, a water current) that matter for a constrained controller, but re-processing all past data at every sampling instant is too slow for real-time MPC. Most history-compression schemes keep the data that best reconstructs the *state estimate*. This work instead lets **the controller decide which history it needs**: *MPC asks the history a control question*.

The selection is an attention mechanism in which query, key and value have explicit control-theoretic meaning:

- **Query (Q):** decision-relevant directions of the information state, obtained from the metric-normalized sensitivity of the current MPC decision (its first input, active-constraint multipliers and inactive-constraint margins).
- **Key (K):** a cached inverse-curvature influence of each historical factor on the information state.
- **Value (V):** the raw nonlinear factor itself, re-introduced into the estimator when retrieved (hard attention).

From this MPC-induced geometry the method derives an **omission certificate**: a computable bound on how much the factors left out can change the MPC decision. If the bound shows the current decision cell is preserved, the reduced-history action is released. Otherwise a **certify–expand** loop increases the query rank or retrieves more factors, and a verified backup handles deadline misses. Finally, the same selected-branch **KKT factorization** that produces the queries also yields the policy Jacobian with respect to MPC parameters, which gives a direct interface to **MPC-based reinforcement learning**.

## Experiments

| Paper item | Experiment | Script | Results |
|---|---|---|---|
| Sec. VII-A, Fig. 2 | Convex benchmark: Proposed vs. Recent-*k* vs. Est-*k* at equal support size, certificate audit | `scripts/run_convex_benchmark.py` | `results/convex_benchmark/` |
| Sec. VII-B, Fig. 3, Table I | ASV case study: Full / Arrival / Recent-*k* / Proposed, history lengths 200 / 800 / 3200 blocks | `scripts/run_asv_compare.py` | `results/asv/` |
| Sec. VII-C, Table II | Shared-KKT reuse: policy Jacobian with reused vs. fresh factorization | `scripts/run_kkt_reuse.py` | `results/kkt_reuse/` |
| Appendix, Table III | Experimental settings | `configs/convex_benchmark.json`, `configs/asv.json` | – |

All methods share the same estimator, MPC, solver settings, release verifier, backup and deadline; they differ only in how they handle history.

**Convex benchmark.** A sampled mass–spring–damper with two unknown parameters (damping and stiffness). The history holds 50 damping-informative factors, then 15 stiffness-informative ones, then weak factors. Two control contexts (regulation and set-point holding with a reversal) query the same history. The MPC-induced query switches to the stiffness block whenever the controller holds a displaced position, whereas an estimation-only ranking (Est-*k*) keeps the damping block. Since estimator and MPC are convex, the certificate is with respect to the global full-history action.

**ASV case study.** A planar autonomous surface vessel (6 states, 2 thrusters, 5 unknown regime parameters: current, drag multiplier, thruster gains) follows a channel with two narrow turns using a nonlinear MPC (CasADi/IPOPT). The history contains old maneuver blocks that carry the drag and thruster information needed in the turns, then blocks recorded under an unmodeled towline force that are later flagged invalid, then a long, nearly uninformative moored interval. A fixed recency window cannot reach the maneuver blocks, and an MHE arrival cost has already absorbed the invalid blocks before they are flagged. Here the certificate is local to the selected MPC branch, and its constants come from sampled envelopes (`configs/asv_envelopes_L*.json`).

### Main results

![Fig. 2: convex benchmark](results/convex_benchmark/fig2_convex.png)

- **Convex benchmark** (800 decisions, 10 test seeds × 2 contexts): 95th-percentile first-input error / δ<sub>u</sub> is 0.43 for Proposed, 11.3 for Est-*k* and 46.3 for Recent-*k*. Proposed certifies every decision while retaining a median 8.3 % of the factors. The bound always exceeds the realized error (median ratio 3.4, minimum 1.09), and the offline audit finds no violation.

![Fig. 3: ASV case study](results/asv/fig3_asv.png)

- **ASV** (10 paired test seeds, history length 3200 blocks):

  | Method | Retrieved (%) | P95 input error / δ<sub>u</sub> | P95 step time (ms) | Cost / Full | Backup (%) |
  |---|---|---|---|---|---|
  | Full (offline) | 100 | 0 | 75.9 | 1 | – |
  | Arrival | 0.25 | 3.46 | 11.3 | 1.161 ± 0.024 | 0.0 |
  | Recent-*k* | 0.25 | 1.71 | 10.1 | 1.069 ± 0.020 | 0.0 |
  | Proposed | 0.56 | 0.04 | 22.1 | 1.000 ± 0.000 | 0.2 |

  Proposed releases a certified reduced-history action at 99.8 % of the steps. Its P95 step time stays between 18 and 22 ms as the history grows from 200 to 3200 blocks, while that of Full grows from 18.0 to 75.9 ms. The selected-branch audit finds no violation among 2914 certified releases.
- **Shared-KKT reuse** (100 accepted ASV solutions): the policy Jacobian costs 0.052 ms with the reused factorization versus 0.48 ms with a fresh one (9.2× faster), with identical results.

## Installation

Python 3.12 on CPU. No GPU, MATLAB or separate IPOPT installation is needed (IPOPT ships with CasADi). `requirements-lock.txt` pins the versions used for the paper (NumPy 2.5, SciPy 1.18, OSQP 1.1, CasADi 3.8, Matplotlib, Pandas).

Linux / macOS:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pip install --no-build-isolation --no-deps -e .
.venv/bin/python scripts/check_environment.py
.venv/bin/python -m pytest
```

On Windows, `scripts/setup_environment.ps1` performs the same steps (use `.venv\Scripts\python.exe` in the commands below).

## Reproducing the paper

Run from the repository root. Timing results are sensitive to load, so run the experiments one at a time on an otherwise idle machine (the paper used one thread of an Intel Core i7-1165G7).

```bash
# 1. Convex benchmark: 10 test seeds x 2 contexts (about 1 minute)
.venv/bin/python scripts/run_convex_benchmark.py --seeds test --output results/convex_benchmark

# 2. (Optional) re-calibrate the ASV envelopes on the development seeds 101-103 (about 5 minutes).
#    The calibrated files are already in configs/. The paper uses the L=200 envelopes for all lengths,
#    because the moored interval that distinguishes the lengths carries almost no information.
.venv/bin/python scripts/calibrate_asv_envelopes.py --history-length 200
cp configs/asv_envelopes_L200.json configs/asv_envelopes_L800.json
cp configs/asv_envelopes_L200.json configs/asv_envelopes_L3200.json

# 3. ASV comparison: 10 test seeds x 3 history lengths x 4 methods (about 1.5 hours)
.venv/bin/python scripts/run_asv_compare.py --seeds test --output results/asv

# 4. Shared-KKT diagnostic (100 accepted points)
.venv/bin/python scripts/run_kkt_reuse.py

# 5. Print every number quoted in Section VII (also written to results/paper_numbers/)
.venv/bin/python scripts/export_paper.py
```

To redraw the figures from the saved results without re-running anything:

```bash
.venv/bin/python scripts/plot_fig2.py    # results/convex_benchmark/fig2_convex.{png,svg}
.venv/bin/python scripts/plot_fig3.py    # results/asv/fig3_asv.{png,svg}
```

`plot_fig2.py` also accepts `--context regulate` or `--seed 3` to show another context or test seed.

Each result folder contains `config.json` (the exact configuration used), `manifest.json` (environment, dependency versions, source hashes), `summary.json` (the statistics reported in the paper), per-step data (`steps.csv`, or `rows.csv` / `rows.pkl`) and the figure.

## Repository layout

```text
configs/
  convex_benchmark.json        convex benchmark settings (Table III, left)
  asv.json                     ASV settings (Table III, right)
  asv_envelopes_L*.json        sampled sensitivity envelopes for the ASV certificate
src/dsa/
  models/       convex_benchmark.py, convex.py   mass-spring-damper plant and history generator
                asv.py                           ASV dynamics, regression blocks, route, pre-history
  estimation/   factors.py, prior.py, solver.py  factorized-history estimator (damped Newton)
                history_cache.py, certified_cache.py, cache.py, nonlinear_cache.py
                                                 per-factor cached keys and Taylor envelopes
                asv_factors.py                   ASV factor variants
  control/      linear_mpc.py                    convex MPC (OSQP) with KKT sensitivities
                asv_mpc.py                       nonlinear ASV MPC (CasADi/IPOPT, multiple shooting)
                asv_kkt.py                       selected-branch KKT matrix and policy Jacobian
  attention/    geometry.py, asv_geometry.py     MPC-induced attention geometry (queries, bounds)
                certificate.py                   omission certificate
                selection.py                     key/query scoring, Est-k, certify-expand loop
  evaluation/   convex_benchmark.py              convex benchmark episodes and audit
                asv_methods.py                   ASV rollouts for all methods, execution interface, audit
                full_loop.py                     Full-history convex loop and run metadata
scripts/        experiment, plotting and export entry points (see above)
tests/          numerical checks: derivatives, envelope coverage, KKT finite differences,
                certificate validity, short end-to-end audits
results/        saved results used in the paper
docs/           README figures
```

## Citation

If you use this code, please cite the paper:

```bibtex
@article{cai2026decision,
  title   = {What History Does Control Actually Need? Decision-Sufficient Attention for {MPC-RL}},
  author  = {Cai, Wenqi and Wang, Kai and Abdelghany, Muhammad Bakr and Vamvoudakis, Kyriakos G. and Gros, S{\'e}bastien and Tzes, Anthony},
  journal = {Submitted to IEEE Transactions on Automatic Control},
  year    = {2026}
}
```
