# Decision-Sufficient Attention: 实验代码

本仓库对应论文 *What History Does Control Actually Need? Decision-Sufficient Attention for MPC-RL*，包含第 VII 节三个实验的完整代码、配置、原始结果，以及从结果自动生成论文数字和图表的流程：

| 论文位置 | 实验 | 入口脚本 | 正式结果目录 |
|---|---|---|---|
| Fig. 2 及凸算例正文 | 凸算例：Proposed / Recent-k / Est-k 等预算对照，遗漏证书审计 | `scripts/run_convex_benchmark.py` | `results/stage5_convex_test` |
| Fig. 3、Table I 及 ASV 正文 | ASV：Full / Arrival / Recent-k / Proposed，三档历史长度 | `scripts/run_asv_compare.py` | `results/stage5_asv_test` |
| Table II | Shared-KKT：复用分解 vs 重新分解求 `J_theta` | `scripts/run_kkt_reuse.py` | `results/stage5_kkt_reuse` |
| Table III、附录 | 配置与复现设置 | `configs/*.json` | – |

所有方法共用同一估计器、MPC、求解器设置、执行验证器、backup 和 deadline，只在历史处理方式上不同。

## 安装

已验证环境：Windows x64，Python 3.12，单线程数值库，CPU 为 Intel i7-1165G7。`requirements-lock.txt` 固定了实际使用的依赖版本（NumPy 2.5、SciPy 1.18、OSQP 1.1、CasADi 3.8 自带 IPOPT、Matplotlib、Pandas）。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
.\.venv\Scripts\python.exe scripts/check_environment.py
.\.venv\Scripts\python.exe -m pytest
```

也可以用 `scripts/setup_environment.ps1`。不需要 GPU、MATLAB，也不需要单独安装 IPOPT。

## 复现论文结果

在项目根目录按顺序运行。计时实验请串行运行，不要同时跑其他计算任务。

```powershell
$env:PYTHONPATH = "scripts"

# 1. 凸算例（10 个测试种子 × 2 个控制情境，约 1 分钟）
.\.venv\Scripts\python.exe scripts/run_convex_benchmark.py --seeds test --output results/stage5_convex_test

# 2. ASV 包络标定（只用开发种子 101–103，约 5 分钟）
.\.venv\Scripts\python.exe scripts/calibrate_asv_envelopes.py --history-length 200
Copy-Item configs/asv_envelopes_L200.json configs/asv_envelopes_L800.json
Copy-Item configs/asv_envelopes_L200.json configs/asv_envelopes_L3200.json

# 3. ASV 四方法对照（10 个测试种子 × 3 档历史 × 4 种方法，约 1.5 小时）
.\.venv\Scripts\python.exe scripts/run_asv_compare.py --seeds test --output results/stage5_asv_test

# 4. Shared-KKT 诊断（100 个接受点）
.\.venv\Scripts\python.exe scripts/run_kkt_reuse.py

# 5. 生成论文数字与图，回填稿件副本
.\.venv\Scripts\python.exe scripts/export_paper.py   # -> Paper/generated/numbers.tex, fig2_convex.pdf, fig3_asv.pdf
.\.venv\Scripts\python.exe scripts/fill_paper.py     # -> Paper/Attention_TAC2026_filled.tex（原稿不修改）
```

由于预历史中的空闲段几乎不含信息，三档历史长度下的度量相同，因此三档共用 L=200 标定出的包络。正文和表格里的实验数字都引用 `Paper/generated/numbers.tex` 中的宏，不是手工填写的。本机没有 LaTeX；`Paper/Attention_TAC2026_filled_overleaf.zip` 包含模板、参考文献、图片和生成文件，可以直接上传 Overleaf 编译。仓库 URL 是稿件中唯一剩下的 placeholder。

每个结果目录都包含 `config.json`（实际配置）、`manifest.json`（环境、依赖版本、源码哈希）、`summary.json`（论文统计量）、逐步数据（`steps.csv` 或 `rows.csv`/`rows.pkl`）和图。

## 只重画图（不重跑实验）

```powershell
.\.venv\Scripts\python.exe scripts/plot_fig2.py      # 默认读 results/stage5_convex_test
.\.venv\Scripts\python.exe scripts/plot_fig3.py      # 默认读 results/stage5_asv_test
```

两个脚本都直接读取已保存的结果，在结果目录写出 png/pdf，并把 pdf 复制到 `Paper/generated/`（回填稿件引用的就是这里）。必须用 `.venv` 里的 Python 运行，系统里没有全局 Python。`plot_fig2.py` 可以加 `--context regulate` 或 `--seed 3`，改为画其他情境或其他种子。

## 实验设计

### 凸算例（`configs/convex_benchmark.json`）

- 质量-弹簧-阻尼器，`A(eta)=A0+eta_1 A_damp+eta_2 A_stiff`，状态 2 维、输入 1 维，时域 10，四次损失 `alpha=0.2`，先验精度 0.05。
- 历史从旧到新为：阻尼信息块 50 个、刚度信息块 15 个、弱信息尾部 135 个，每步再到达一个弱因子。
- 两个情境：`regulate`（从 x1=2 回原点，速度约束激活）和 `setpoint`（保持 x1=1.8，之后切换到 -0.6）。保持位移时控制主要依赖刚度，快速运动时依赖阻尼。
- Recent-k 和 Est-k 使用 Proposed 当步实际的 `k_t`，属于离线检索诊断。
- 预测 key 取在到达锚点（先验均值）处，预测 query 取在上一步发布的估计处；`M_eta` 为初始记录的 Gauss–Newton 信息。
- 强正则半径和 `L_C` 来自加权 max-范数下的 Neumann 级数界（权重由 `|K^{-1}K_p|` 的 Perron 向量构造），是严格的上界。

### ASV（`configs/asv.json`）

- 平面 ASV，`n_x=6, n_u=2`，`eta=(v_cx, v_cy, d, kappa_L, kappa_R)` 在 rollout 内固定，左推进器退化到 0.65。前向 Euler 离散，`dt=0.2 s`，NMPC 用 CasADi/IPOPT 多重打靶求解，时域 20。航线有两个半宽 0.7 m 的窄弯，约束包括航道半平面、推力、航速和偏航率。
- 残差块对 `eta` 仿射，pseudo-Huber 损失 `delta=2`，每块包含 25 步转移，2% 为离群点。
- 预历史从旧到新为：
  1. 12 块机动数据（转向、变速、不对称推力）；
  2. 8 块突发未建模扰动段（20 N 拖曳力加偏航力矩），诊断在评价开始前将其**标记为无效**；
  3. 系泊段（推进器关闭、无定位修正、几乎不含信息）。三档历史 L=200/800/3200 只在系泊段长度上不同。
- 被标记的块会被 Full、Recent-k 和 Proposed 直接剔除。Arrival（固定窗 8 块 + 二次 arrival 项）在标记之前已经把它们吸收进 arrival 项，无法撤回。
- 证书相关：`M_eta` 为初始记录在其估计处的曲率；pseudo-Huber 缓存按残差分箱存储 Gauss–Newton 信息，用于球上的曲率下界；缓存在到达时建立，在被检索时刷新锚点。
- `L_C` 和强正则半径来自 `configs/asv_envelopes_L*.json`：在开发种子上对扰动后的信息状态重新求解 MPC，取逐行包络并乘以 2 倍膨胀系数。这是**采样验证**的结果，不是区间证明。
- 执行接口：验证器在 `eta` 外盒的顶点上做采样检查（不是可靠的鲁棒验证器）；backup 为平移一步后的上一发布计划；deadline 为 100 ms。Full 作为离线参考，不受 deadline 约束。
- 动作误差在相同的观测和 `chi_t` 下与离线 Full 动作比较；闭环代价用配对种子比较。

## 正式结果摘要

- **凸算例**（800 个决策）：P95 输入误差/δ_u 依次为 Proposed 0.43、Recent-k 46.3、Est-k 11.3；保留比例中位数 8.3%；100% 认证；界/实际中位数 3.4（最小 1.09）；审计 0 处不一致（`eps_num=1e-7`）。
- **ASV**（10 个测试种子，L=3200）：

  | 方法 | 加载 | P95 误差/δ_u | P95 时间 | 代价/Full |
  |---|---|---|---|---|
  | Full | 100% | 0 | 76 ms | 1 |
  | Arrival | 0.25% | 3.46 | 11 ms | 1.161 ± 0.024 |
  | Recent-k | 0.25% | 1.71 | 10 ms | 1.069 ± 0.020 |
  | Proposed | 0.56% | 0.04 | 22 ms | 1.000 ± 0.000 |

  Proposed 认证发布 99.8%，2914 个审计 0 处不一致，界/实际中位数 2.9（最小 1.13）。Full 的 P95 时间随 L=200/800/3200 依次为 18/27/76 ms，Proposed 为 19/18/22 ms。所有方法都没有越出航道。
- **Shared-KKT**：复用分解 0.052 ms，重新分解 0.48 ms（比值 9.2），差异为 0。

## 代码结构

```text
configs/   convex_benchmark.json, asv.json（正式），asv_envelopes_L*.json（标定结果）
src/dsa/
  estimation/  factors.py（仿射残差因子、GrowingFactors）, solver.py（阻尼 Newton）,
               history_cache.py（逐因子锚点 + 解析包络）, nonlinear_cache.py, asv_factors.py
  control/     linear_mpc.py（OSQP + KKT 敏感度）, asv_mpc.py（CasADi NMPC）, asv_kkt.py（选定分支 KKT、J_theta）
  attention/   certificate.py（遗漏证书）, geometry.py（凸 QP 几何与界）, asv_geometry.py（ASV 几何与包络）,
               selection.py（key/query、Est-k、certify-expand）
  models/      convex_benchmark.py, asv.py（模型、回归块、航线、预历史）
  evaluation/  convex_benchmark.py, asv_methods.py（四方法 rollout、执行接口、审计）
scripts/   见上方入口；plot_fig2.py / plot_fig3.py 绘图
tests/     39 项数值检查（导数、包络覆盖、KKT 有限差分、证书、短程审计）
```

## 开发过程中的其他文件（不进入论文）

- `configs/asv_moored.json`、`results/stage5_asv_test_moored`：上一版 ASV 场景，没有扰动段。在那个场景中 Arrival 与 Full 一样准确，因此被替换。
- `results/stage5_asv_test_infokey`：使用信息型 key 的同一批实验，与论文定义的梯度 key 结果等价。
- `configs/asv_relative.json`、`estimation/asv_factors.py`、`estimation/nonlinear_cache.py`：水流作用于相对水速（残差对 `eta` 非线性）的探索模型，包络已有测试覆盖。这个模型下 Arrival 依然准确，因此未采用。
- `results/stage2_convex_test`：第二阶段检查点时的凸算例运行，数字与正式结果 `results/stage5_convex_test` 相同，但已被后者取代。
- `configs/dev/`：开发种子上的场景调试配置。
- `scripts/run_asv_full.py`、`evaluation/asv_loop.py`：阶段 3 的 Full 基线脚本，不含扰动标记。
- `scripts/run_full_smoke.py`、`configs/convex_smoke.json`、`results/stage1_*`：阶段 1 的环境与最小闭环检查。
- `scripts/dev_stage2_scenario.py`、`results/dev_stage2_axes*`：前一个 agent 的早期诊断，已被 `run_convex_benchmark.py` 取代。
