"""Stage 6: write Paper/Attention_TAC2026_filled.tex from the original manuscript.

Experiment placeholders are replaced by macros from Paper/generated/numbers.tex
(scripts/export_paper.py) and by the generated figures. The original TeX file
is never modified.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REPLACEMENTS = [
    (r"\newcommand{\placeholder}[1]{\textcolor{blue}{[\textit{#1}]}}",
     r"\newcommand{\placeholder}[1]{\textcolor{blue}{[\textit{#1}]}}" + "\n" + r"\input{generated/numbers.tex}"),
    # Predictive anchor (Sec. V-A)
    (r"let $\eta_t^-\in\cZ$ be a predicted information-state anchor and let $H_t^-\succ0$ be a predictive curvature model obtained from an available lagged or updated estimator solution; both are fixed throughout sampling instant $t$.",
     r"let $\eta_t^-\in\cZ$ be a predicted information-state anchor, such as the minimizer of the arrival term $\phi_{t,0}$, and let $H_t^-\succ0$ be a predictive curvature model obtained from an available lagged or updated estimator solution; both are fixed throughout sampling instant $t$."),
    # Convex benchmark
    (r"Its fixed-$\eta$ input sequence is uniquely optimal. An informative early block is followed by weakly informative observations before a constraint becomes nearly active.",
     r"Its fixed-$\eta$ input sequence is uniquely optimal. The plant is a sampled mass--spring--damper whose two regime coordinates shift the damping and the stiffness. The oldest $50$ factors are informative about damping, the next $15$ about stiffness, and $135$ weak factors follow; one weak factor arrives per step. Two control contexts are used: regulation from a displaced state, which drives the velocity bound active, and set-point holding followed by a reversal. Holding a displaced position makes the first input depend mainly on stiffness, whereas fast motion makes it depend on damping. The predictive keys use the arrival anchor $\eta_t^-=\eta_0$, and the predictive query uses the previously released estimate. For the uncondensed QP with a fixed active set, $F_\omega$ is affine in $\eta$; the strong-regularity radius and $L_{\mathcal C,t}$ follow from a Neumann-series bound in a weighted max-norm whose weights are built from the Perron vector of the entrywise moduli of $F_\omega^{-1}D_\eta F_\omega$."),
    (r"The 95th-percentile first-input errors relative to \texttt{Full}, normalized by $\delta_{u,t}$, are \placeholder{value}, \placeholder{value}, and \placeholder{value}, respectively.",
     r"Over $\CvxDecisions$ decisions ($\CvxSeeds$ test seeds, two contexts), the 95th-percentile first-input errors relative to \texttt{Full}, normalized by $\delta_{u,t}$, are $\CvxErrProposed$, $\CvxErrRecent$, and $\CvxErrEst$, respectively. \texttt{Recent-$k$} retrieves only weak factors; \texttt{Est-$k$} keeps the damping block in every context and fails while the controller holds a displaced position, where \texttt{Proposed} switches to the stiffness block (Fig.~\ref{fig:oracle_retrieval}(a))."),
    (r"The median retained fraction is \placeholder{fraction}\%, and the observed gap between the error and its bound is \placeholder{description}. An offline audit of \placeholder{number} certified decisions records \placeholder{count} discrepancies in the estimator/signature bounds or active-set checks, using a prespecified numerical tolerance $\varepsilon_{\rm num}$.",
     r"The median retained fraction is $\CvxRetained$\%, and $\CvxCertified$\% of the decisions are certified at a reduced support. The bound exceeds the realized signature error by a median factor of $\CvxBoundRatioMedian$ (10th--90th percentiles $\CvxBoundRatioLow$--$\CvxBoundRatioHigh$) and never falls below it (minimum ratio $\CvxBoundRatioMin$). An offline audit of $\CvxAudited$ certified decisions records $\CvxDiscrepancies$ discrepancies in the estimator/signature bounds or active-set checks, using a prespecified numerical tolerance $\varepsilon_{\rm num}=\CvxEpsNum$."),
    ("\\fbox{\\parbox[c][1.02in][c]{0.91\\columnwidth}{\\centering\\small\n\\placeholder{(a) selected factor ages and early informative block; (b) realized signature error, omission bound, and acceptance threshold}}}\n\\caption{Convex benchmark. (a) Historical factors selected by \\texttt{Proposed}, \\texttt{Recent-$k$}, and \\texttt{Est-$k$} at matched budgets. (b) Realized signature error $e_{\\Psi,t}^{\\rm act}$, computed bound $\\bar E_t$, and acceptance threshold $1-\\beta_t$.}",
     "\\includegraphics[width=\\columnwidth]{generated/fig2_convex.pdf}\n\\caption{Convex benchmark, set-point context. (a) Historical factors selected by \\texttt{Proposed}, \\texttt{Est-$k$}, and \\texttt{Recent-$k$} at matched budgets; shaded bands mark the damping and stiffness blocks, and the weak tail is compressed. (b) Realized signature error $e_{\\Psi,t}^{\\rm act}$, computed bound $\\bar E_t$, and acceptance threshold $1-\\beta_t$. (c) First-input error relative to \\texttt{Full}, normalized by $\\delta_{u,t}$.}"),
    # ASV
    (r"The vessel follows a channel containing a constrained maneuver, with bounds on speed, yaw rate, and thrust. Earlier turning and asymmetric-thrust episodes supply information needed later on the route.",
     r"The vessel follows a channel with two narrow turns, with bounds on speed, yaw rate, and thrust; the left thruster is degraded. Each historical block stacks $25$ one-step transitions. The oldest $12$ blocks contain turning, speed-change, and asymmetric-thrust episodes that supply the drag and thruster information needed in the turns. They are followed by $8$ blocks recorded during a sudden unmodeled disturbance episode (a sustained $20$\,N surge force with a yaw moment, e.g., a towline or wave episode), which onboard diagnostics flag as invalid before the evaluation starts, and by a long moored interval with thrusters off and no georeferenced fix, which carries almost no information. The three history lengths differ only in the length of the moored interval. Methods that keep raw factors drop the flagged blocks; \texttt{Arrival} has already absorbed them into its quadratic arrival term by the time the flag arrives."),
    (r"Conservative derivative bounds are precomputed over validated operating regions. Online checks verify that each candidate ball lies in its validated region, together with estimator conditions, local decision margins, and \eqref{eq:decision_test}.",
     r"Row-wise envelopes on the variation of $D_\eta\Psi_t$ are precomputed on development rollouts by re-solving the MPC at perturbed information states within a validated radius and are inflated by a factor of two; they are sample-validated rather than interval bounds. Online checks verify that each candidate ball lies within the validated radius, together with estimator conditions, local decision margins, and \eqref{eq:decision_test}."),
    (r"Fig.~\ref{fig:asv_overview} reports one route at three history lengths with \placeholder{number} paired test trials. At $L_t=\placeholder{length}$, \texttt{Proposed} retains a median \placeholder{fraction}\% of factors and releases a certified reduced-history action in \placeholder{fraction}\% of sampling steps. Its 95th-percentile total time is \placeholder{time}\,ms, with \placeholder{fraction}\% deadline misses. The same-branch audit records \placeholder{count} discrepancies among \placeholder{number} certified releases at tolerance $\varepsilon_{\rm num}$. Table~\ref{tab:asv_results} relates computation and backup use to action error and closed-loop cost; the paired cost change relative to \texttt{Full} is \placeholder{fraction}\%, with \placeholder{count} observed hard-constraint violations.",
     r"Fig.~\ref{fig:asv_overview} reports one route at three history lengths ($L_t\in\{\AsvLengthA,\AsvLengthB,\AsvLengthC\}$ blocks) with $\AsvSeeds$ paired test trials. At $L_t=\AsvL$, \texttt{Proposed} retains a median $\AsvPropLoaded$\% of factors and releases a certified reduced-history action in $\AsvPropCertified$\% of sampling steps. Its 95th-percentile total time is $\AsvPropTime$\,ms, with $\AsvPropMiss$\% deadline misses, whereas the offline \texttt{Full} reference grows from $\AsvFullTimeA$ to $\AsvFullTimeC$\,ms over the three lengths. The same-branch audit records $\AsvDiscrepancies$ discrepancies among $\AsvAudited$ certified releases at tolerance $\varepsilon_{\rm num}=\AsvEpsNum$; where the reduced estimate differs from the full one, the bound exceeds the realized signature error by a median factor of $\AsvBoundRatioMedian$. Table~\ref{tab:asv_results} relates computation and backup use to action error and closed-loop cost; the paired cost change relative to \texttt{Full} is $\AsvCostChange$\%, with $\AsvViolations$ observed hard-constraint violations. \texttt{Recent-$k$} sees only the moored interval at the first turn and loses the early maneuver information. \texttt{Arrival} retains that information in its arrival term, but the flagged episode remains frozen in the same term and biases the drag and thruster estimates; it incurs the largest action error. The arrival accumulation is exact for quadratic factors and accurate when absorbed factors stay valid at their linearization points, so its deficit here stems from the irreversible absorption of later-invalidated data rather than from the loss nonlinearity."),
    ("\\fbox{\\parbox[c][1.12in][c]{0.90\\textwidth}{\\centering\\small\n\\placeholder{(a) ASV trajectory and retrieved historical blocks; (b) retained fraction and certified-release rate versus history length; (c) 95th-percentile total time versus history length}}}",
     "\\includegraphics[width=0.95\\textwidth]{generated/fig3_asv.pdf}"),
    (r"\caption{ASV case study. (a) Representative trajectory and the historical blocks retrieved at the constrained maneuver.",
     r"\caption{ASV case study. (a) Representative trajectories of \texttt{Arrival}, \texttt{Recent-$k$}, and \texttt{Proposed}; the circle marks the largest lateral excursion of \texttt{Proposed}."),
    (r"\caption{ASV results at $L_t=\placeholder{length}$.", r"\caption{ASV results at $L_t=\AsvL$."),
    ("\\texttt{Full} (offline) & 100 & 0 & \\placeholder{x} & 1 & -- \\\\\n\\texttt{Arrival} & \\placeholder{x} & \\placeholder{x} & \\placeholder{x} & \\placeholder{x $\\pm$ y} & \\placeholder{x} \\\\\n\\texttt{Recent-$k$} & \\placeholder{x} & \\placeholder{x} & \\placeholder{x} & \\placeholder{x $\\pm$ y} & \\placeholder{x} \\\\\n\\texttt{Proposed} & \\placeholder{x} & \\placeholder{x} & \\placeholder{x} & \\placeholder{x $\\pm$ y} & \\placeholder{x} \\\\",
     "\\texttt{Full} (offline) & 100 & 0 & \\AsvFullTime & 1 & -- \\\\\n\\texttt{Arrival} & \\AsvArrLoaded & \\AsvArrErr & \\AsvArrTime & $\\AsvArrCost$ & \\AsvArrBackup \\\\\n\\texttt{Recent-$k$} & \\AsvRecLoaded & \\AsvRecErr & \\AsvRecTime & $\\AsvRecCost$ & \\AsvRecBackup \\\\\n\\texttt{Proposed} & \\AsvPropLoaded & \\AsvPropErr & \\AsvPropTime & $\\AsvPropCost$ & \\AsvPropBackup \\\\"),
    # Shared KKT
    (r"The ratio of fresh-factorization time to reuse time is \placeholder{ratio}, with discrepancy \placeholder{value}.",
     r"Over $\KktPoints$ accepted points, the ratio of fresh-factorization time to reuse time is $\KktRatio$, with discrepancy $\KktErr$; both solves use the same sparse LU routine and agree to the last digit."),
    ("Reuse $F_\\omega$ & \\placeholder{x} & \\placeholder{x} \\\\\nRefactorize $F_\\omega$ & \\placeholder{x} & 0 \\\\",
     "Reuse $F_\\omega$ & \\KktReuse & \\KktErr \\\\\nRefactorize $F_\\omega$ & \\KktFresh & 0 \\\\"),
    # Appendix
    (r"The experiment package is \placeholder{repository URL, archived revision, and entry script}.",
     r"The experiment package is \placeholder{repository URL and archived revision}; the entry scripts are \texttt{run\_convex\_benchmark.py}, \texttt{run\_asv\_compare.py}, \texttt{run\_kkt\_reuse.py}, and \texttt{export\_paper.py}."),
    (r"Model, cost, and data files & \placeholder{convex file / ASV file} \\",
     r"Model, cost, and data files & \texttt{convex\_benchmark.json} / \texttt{asv.json} \\"),
    (r"$(n_x,n_u,n_\eta)$ & \placeholder{dimensions / dimensions} \\", r"$(n_x,n_u,n_\eta)$ & $(2,1,2)$ / $(6,2,5)$ \\"),
    (r"Sample time, horizon, deadline & \placeholder{$\Delta t,N,T_t^{\max}$ / values} \\",
     r"Sample time, horizon, deadline & $0.2$\,s, $10$, -- / $0.2$\,s, $20$, $\AsvDeadline$\,ms \\"),
    (r"History lengths; block size & \placeholder{$L_t$ grid; $n_r$ / values} \\",
     r"History lengths; block size & $200$--$240$; $1$ / $\{\AsvLengthA,\AsvLengthB,\AsvLengthC\}$; $125$ \\"),
    (r"Prior and loss parameters & \placeholder{$\lambda_0,\alpha$ / $\lambda_\eta,M_{\rm pr},\delta_h$} \\",
     r"Prior and loss parameters & $0.05$, $0.2$ / $1$, $\mathrm{diag}(\sigma_{\rm pr})^{-2}$, $2$ \\"),
    (r"Lag, $k$, rank/radius schedule & \placeholder{values and schedule identifier} \\",
     r"Lag, $k$, rank/radius schedule & -- / $8$, $8$ blocks; budgets $(4,8,\dots,128,L_t)$ / $(16,64,256,L_t)$, smallest self-consistent $R$ \\"),
    (r"$M_{\eta,t},\delta_{u,t},\beta_t$ & \placeholder{metric and threshold values} \\",
     r"$M_{\eta,t},\delta_{u,t},\beta_t$ & initial-record curvature; $0.02$, $0.2$ / $3$\,N, $0.2$ \\"),
    (r"Validation/test seeds; duration & \placeholder{seed lists and rollout steps} \\",
     r"Validation/test seeds; duration & $101$--$103$ / $1$--$10$; $40$ / up to $300$ steps \\"),
    (r"Solver and audit tolerances & \placeholder{primal, dual, $\varepsilon_{{\rm opt},t},\varepsilon_{\rm num}$} \\",
     r"Solver and audit tolerances & OSQP $10^{-9}$, IPOPT $10^{-8}$; $\varepsilon_{{\rm opt},t}$ measured; $\varepsilon_{\rm num}=\CvxEpsNum$ / $\AsvEpsNum$ \\"),
    (r"\texttt{Arrival} retains the most recent \placeholder{lag} raw blocks.", r"\texttt{Arrival} retains the most recent $8$ raw blocks."),
    (r"\texttt{Recent-$k$} uses \placeholder{budget} recent blocks.", r"\texttt{Recent-$k$} uses $8$ recent blocks."),
    (r"Cache anchors are refreshed by \placeholder{refresh rule}.",
     r"Each block is cached on arrival at the released estimate, and the caches of retrieved blocks are refreshed at the selected-factor estimate (refresh on retrieval)."),
    (r"The aggregate curvature bounds and the operating regions for $L_{\mathcal C,t}$ and $\rho_{\SR,t}$ are constructed by \placeholder{analytic or validated interval construction and region identifier}.",
     r"The aggregate curvature bound uses residual-binned Gauss--Newton information and the monotonicity of $\rho_{\delta_h}''$ on the candidate ball. $L_{\mathcal C,t}$ and $\rho_{\SR,t}$ come from the sample-validated row envelopes (\texttt{asv\_envelopes\_L*.json}, validated radius $8$ in the $M_{\eta,t}$ norm)."),
    (r"The common verifier and backup use \placeholder{uncertainty set, verification construction, and terminal/shift rule}.",
     r"The common verifier re-simulates the first five candidate inputs at the vertices of a box around $\widehat\eta_t$ and checks channel and thrust limits; this sampled-vertex check is not a sound robust verifier. The backup is the previously released plan shifted by one stage with its last input repeated."),
    (r"Runs use \placeholder{CPU, RAM, thread count}, \placeholder{language/version}, and \placeholder{solver/version}, with \placeholder{warm-start and warm-up policy}.",
     r"Runs use an Intel Core i7-1165G7 laptop CPU with 32\,GB RAM and one numerical thread, Python~3.12 with NumPy/SciPy, OSQP~1.1, and CasADi~3.8 with IPOPT, with warm starts from the shifted previous solution."),
    (r"cache initialization is \placeholder{charged per rollout or amortized over a stated number of steps}.",
     r"cache initialization of the pre-history is amortized and excluded, while per-step cache updates are charged."),
]


def main():
    text = (ROOT / "Paper" / "Attention_TAC2026.tex").read_text(encoding="utf-8")
    for old, new in REPLACEMENTS:
        if old not in text:
            raise SystemExit(f"anchor text not found: {old[:90]}")
        text = text.replace(old, new, 1)
    (ROOT / "Paper" / "Attention_TAC2026_filled.tex").write_text(text, encoding="utf-8")
    print("remaining \\placeholder uses:", text.count("\\placeholder{") - 1)


if __name__ == "__main__":
    main()
