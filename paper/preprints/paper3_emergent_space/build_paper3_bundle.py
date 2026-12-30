import os
import re
import shutil
import zipfile

OUT_DIR = "paper/preprints/paper3_emergent_space"
TEX_NAME = "paper3_emergent_u1_space_pre.tex"
ZIP_NAME = "Paper3_PRE_Overleaf_arXiv_Source.zip"

FIG_MAP = [
    ("p3_fig1.pdf", "figures/part39/monostring_kaggle_2d_3d_summary.pdf"),
    ("p3_fig2.pdf", "figures/part40/part40a_quantized_dim_and_defect_gravity.pdf"),
    ("p3_fig3.pdf", "figures/part40/part40b_kz_scaling_summary.pdf"),
    ("p3_fig4.pdf", "figures/part40/part40c_intensive_fss_and_zero_crystal.pdf"),
    ("p3_fig5.pdf", "figures/part42/part42_pi_flux_dirac_summary.pdf"),
    ("p3_fig6.pdf", "figures/part43/fig43_1_u1_flux_and_induced_qed3.pdf"),
    ("p3_fig7.pdf", "figures/part43/fig43_2_jb_phase_diagram_and_droplets.pdf"),
]

TEX_BODY = r"""\documentclass[aps,pre,reprint,superscriptaddress,amsmath,amssymb,floatfix]{revtex4-2}

\usepackage{graphicx}
\usepackage{dcolumn}
\usepackage{bm}
\usepackage{booktabs}
\usepackage{hyperref}
\usepackage[utf8]{inputenc}

\hypersetup{
    colorlinks=true,
    linkcolor=blue,
    citecolor=blue,
    urlcolor=blue
}

\begin{document}

\title{Self-Folding $U(1)$ Quantum Graphs: Dimension Quantization, Kibble--Zurek Crystallization, Staggered $\pi$-Flux Glue, and Induced $(2+1)$D Electrodynamics}

\author{Igor V. Lebedev}
\email{lebedev.igor.viktorovich@gmail.com}
\affiliation{Independent Researcher, ORCID: 0009-0007-8694-0771}

\date{December 29, 2026}

\begin{abstract}
We investigate the self-assembly of discrete geometric manifolds and emergent gauge fields from coordinate-free $U(1)$-bipartite quantum graphs whose dynamics is driven by half-filled fermionic vacuum energy, flat-face discrete curvature monogamy, and dynamical $U(1)$ link phases $J_{ij}=e^{i\theta_{ij}}$. Combining machine-checked Lean~4 proofs (pure core kernel without Mathlib), Christen--Fox delayed-acceptance quantum annealing, dual-GPU Kibble--Zurek quenches ($>6.9\times 10^7$ graph moves and $>1{,}050$ dynamical quenches), and exact $M\times M$ gauge-invariant Hessian spectroscopy, we establish four connected results. First, for $k$-regular triangle-free graphs satisfying the zero-curvature condition $\mathcal{R}_e=p_e-(k-2)=0$, the handshake count $q(u)=k(k-2)/2$ combines with a machine-checked Lean~4 parity proof to forbid all odd valences and restrict flat regular graphs to even valences $k=2d$; in the zero-flux sector, the 2D Van~Hove logarithmic singularity pushes $d=2$ off the convex hull and opens a $5.1\times$ wider 3D stability window. Second, $U(1)$ bipartiteness dissolves the 5-cycle disclination glass of symmetry-blind gluing and reproducibly self-crystallizes connected 2D ($N=36\text{--}144$) and bulk 3D ($N=216=6^3$) manifolds obeying dynamical Kibble--Zurek power laws ($\rho_{\mathrm{sq}}\propto\tau_Q^{-0.224\pm 0.005}$ in 2D, $R^2=0.997$; $\tau_Q^{-0.290\pm 0.018}$ in 3D, $R^2=0.989$), with zero-defect flat twisted 2D tori ($E=0$, eternal CHSH $=2\sqrt{2}$) at $N=36$ and a zero-parameter Kesten--McKay Casimir deepening of under-glued defect bonds ($+16.7\%$ in 2D, $+14.7\%$ in 3D, $p=10^{-4}$). Third, promoting links to $\mathbb{Z}_2$ $\pi$-flux Dirac fermions removes the 2D Van~Hove penalty, restores a strictly concave $\mathbb{Z}^d$ staircase, flips the Casimir bond law to $-12.2\%$ ($p=10^{-4}$), stabilizes topological dislocations with positive rest mass ($\Delta E_1=+0.22$ to $+0.34$), and yields $3.5\times$ stronger two-defect attraction. Fourth, under continuous $U(1)$ phases $J_{ij}=e^{i\theta_{ij}}$, random phases spontaneously quantize to $100\%$ $\pi$-flux on flat 2D/3D tori (including emergent $E=0$ crystals) yet spontaneously break time-reversal symmetry $\mathcal{T}$ on every Kibble--Zurek crystal---resolving topological $\mathbb{F}_2$ flux frustration in bulk 3D ($\mathrm{rank}_{\mathbb{F}_2}(C)=390/589$, $\dim\ker(C^T)=199$ 2-chain constraints, $\le 146/589$ frustrated plaquettes in $\mathbb{Z}_2$ simulated annealing; $-3.955$ lower energy). Integrating out the fermions induces a stable, gauge-invariant static $(2+1)$D Born--Oppenheimer electromagnetic response whose one-loop vacuum polarization reaches $\Pi(q)/q_{\mathrm{lat}}=0.2456$ ($98.2\%$ of exact continuum $\mathrm{QED}_3$, $N_f v_F/16=0.25$) at $m=0$ and local Sakharov--Maxwell stiffness at $m=1$, reproduced across $3{,}600$ verified Dirac strings by our coordinate-free emergent $N=100$ crystal to $98.5\%\text{--}99.5\%$ (raw) and $95.2\%\text{--}97.6\%$ after exact coordinate-free discrete Hodge projection of harmonic 1-forms ($\mathcal{H}^1=\ker C\cap\ker G_{\mathrm{vert}}^T$). Finally, a bare Wilson coupling $J_B\sum_p(1-\cos\Phi_p)$ unifies the $\pi$-flux and $0$-flux phases through an Affleck--Marston staggered chiral flux phase obeying $|I_e|=p_e J_B|\sin\Phi_0|$ to 8 digits, exhibiting a universal Zero-Casimir critical point ($J_{B,\mathrm{Cas}}\approx 0.073$) and a dislocation mass sign-flip, while a Cauchy--Schwarz spectral bound ($E_{\mathrm{vac}}/N\ge -\sqrt{k}/2=-1$, saturated by $K_{4,4}$ and $Q_4$, with integer-scaled algebraic bound and Hadamard witness machine-checked in Lean~4) shows that within the connected manifold sector flat 2D $\pi$-space is locally metastable at $\kappa_{\mathrm{surf}}=0$ and strictly beats local over-glued $Q_4/K_{4,4}$ droplets for $\kappa_{\mathrm{surf}}>\kappa_c^\infty=0.02095$ (while compactified $\mathrm{err}_2=0$ Kaluza--Klein nanotubes $C_{N/6}\square C_6$ remain an explicit global finite-circumference competitor).
\end{abstract}

\maketitle

% =============================================================================
\section{Introduction}
\label{sec:intro}
% =============================================================================

Whether smooth geometric locality, integer spatial dimensionality, and Abelian gauge fields can emerge spontaneously from a purely relational, background-independent quantum system remains a central problem at the intersection of statistical physics, condensed matter, and discrete quantum gravity. Graph-based approaches such as Quantum Graphity~\cite{Konopka2006,Konopka2008}, combinatorial random-graph models driven by Ollivier--Ricci curvature~\cite{Trugenberger2017,Kelly2019}, and Causal Dynamical Triangulations (CDT)~\cite{AJL2004} have demonstrated that local link-interaction Hamiltonians can drive high-temperature expander graphs into lower-dimensional geometric phases. In parallel, quantum-information programs have linked spatial connectivity and emergent metrics directly to bipartite entanglement structure~\cite{VanRaamsdonk2010,Maldacena2013,Cao2017}, while condensed-matter and lattice gauge theory have long established that half-filled bipartite fermions dynamically select magnetic $\pi$-flux per square plaquette~\cite{Lieb1994}, support staggered chiral flux phases~\cite{Affleck1988}, and induce continuum $(2+1)$D quantum electrodynamics ($\mathrm{QED}_3$) upon integrating out Dirac matter~\cite{Sakharov1968,Redlich1984,Pisarski1984,Appelquist1986,Wilson1974,Kogut1975}.

Yet three fundamental questions rarely meet within a single quantitatively audited model: (i)~When a coordinate-free graph is cooled without hard-coding a target dimensionality, what exact combinatorial and spectral mechanisms quantize its dimension and determine whether topological defects freeze out according to Kibble--Zurek scaling~\cite{Kibble1976,Zurek1985}?; (ii)~How do topological curvature defects reshape local vacuum energy, entanglement, and defect--defect forces in the zero-flux versus Lieb $\pi$-flux regimes?; and (iii)~When link variables are promoted from discrete signs to continuous $U(1)$ gauge phases $J_{ij}=e^{i\theta_{ij}}$ on a \emph{self-assembled curved graph} rather than a fixed regular lattice, does the emergent crystal dynamically support stable, gauge-invariant induced $\mathrm{QED}_3$, and what prevents bare fermionic glue from collapsing extended 2D space into zero-dimensional Hadamard or Clifford droplets?

In this work we answer these questions through an integrated analytical, formal-verification, and large-scale numerical study of self-folding $U(1)$-bipartite quantum graphs. We are careful throughout to separate established textbook physics (Lieb's flux theorem, the 2D Van~Hove singularity~\cite{VanHove1953}, Kesten--McKay tree spectra~\cite{Kesten1959,McKay1981}, Affleck--Marston staggered currents, and continuum $\mathrm{QED}_3$ vacuum polarization) from our specific original contributions: (1)~machine-checked pure-core Lean~4 proofs~\cite{Lean42021} of the discrete parity, $\mathbb{F}_2$/$\mathbb{Z}_3$ flux-obstruction, integer-list Cauchy--Schwarz, Hadamard $H_4 H_4^T=4I_4$, and Kirchhoff current-conservation sub-lemmas; (2)~coordinate-free 2D and bulk 3D ($N=216=6^3$) graph crystallization, dynamical Kibble--Zurek exponents, and exact $E=0$ flat twisted 2D tori; (3)~direct demonstration of Casimir sign reversal, algebraic $\mathbb{F}_2$ unsolvability in emergent 3D crystals, and continuum $\mathrm{QED}_3$ electrodynamics reproduced to $95.2\%\text{--}97.6\%$ (Hodge-projected) and $98.5\%\text{--}99.5\%$ (raw) on a self-assembled crystal; and (4)~a unified Wilson--Dirac phase diagram $(J_B)$ connecting zero-flux and $\pi$-flux emergent geometries via a universal Zero-Casimir critical point and fixed-valence dislocation mass inversion.

% =============================================================================
\section{Model, Symmetries, and Control Protocols}
\label{sec:model}
% =============================================================================

\subsection{Hamiltonian, Gauge Observables, and Free Energy}

Consider a simple undirected graph $G=(V,E)$ with $N=|V|$ vertices, $M=|E|$ edges, adjacency matrix $A$, and no background coordinates. Motivated by $1\to 2$ particle--antiparticle bipartition (which guarantees exact chiral symmetry and removes odd-cycle frustration), we partition $V = A_+ \cup B_-$ with $|A_+|=|B_-|=N/2$ and restrict edges strictly to $A_+ \leftrightarrow B_-$. Each oriented edge $e=(a,b)\in E$ carries a continuous $U(1)$ gauge phase $\theta_e \in [-\pi, \pi)$ (or a restricted $\mathbb{Z}_2$ sign $J_e=\pm 1$, or fixed zero-flux $\theta_e\equiv 0$). The single-particle tight-binding Dirac Hamiltonian with optional staggered mass $m\ge 0$ is
\begin{equation}
\label{eq:ham}
H[A,\theta] = \begin{pmatrix} +m I_{N/2} & B \\ B^\dagger & -m I_{N/2} \end{pmatrix},
\qquad B_{ab} = -A_{ab}\,e^{i\theta_{ab}}.
\end{equation}
By exact chiral symmetry, the spectrum is symmetric ($\pm\sqrt{s_k^2+m^2}$, where $s_k\ge 0$ are the singular values of $B = U\Sigma V^\dagger$), so the half-filled fermionic vacuum energy is the exact negative nuclear norm (at $m=0$):
\begin{equation}
\label{eq:evac}
E_{\mathrm{vac}}[A,\theta; m] = -\sum_{k=1}^{N/2}\sqrt{s_k^2 + m^2}.
\end{equation}
Defining the polar factor $W^{(m)} = U\,\mathrm{diag}\!\left(s_k/\sqrt{s_k^2+m^2}\right)V^\dagger$ and the gauge-invariant complex bond invariant $Z_e = (W^{(m)}_{ab})^* e^{i\theta_e}$, the Hellmann--Feynman theorem yields simultaneously the exact local bond energy and the exact persistent vacuum bond current:
\begin{align}
E_{\mathrm{bond}}(e) &= \mathrm{Re}(Z_e), \qquad \sum_{e\in E} E_{\mathrm{bond}}(e) \equiv E_{\mathrm{vac}}, \nonumber \\
I_{\mathrm{vac}}(e) &= \frac{\partial E_{\mathrm{vac}}}{\partial \theta_e} = -\mathrm{Im}(Z_e).
\label{eq:bond_current}
\end{align}
The exact two-point correlation matrix $C_{uv}=\langle c_u^\dagger c_v\rangle$ determines pairwise entanglement and mutual information $I(u:v) = S_u + S_v - S_{uv}$ via Peschel's free-fermion formula~\cite{Peschel2003}. To probe entanglement geometry we measure the correlation $r_{\mathrm{ent}}$ between graph distance $d_G(u,v)$ and $-\ln I(u:v)$, the spectral dimension $d_s(\sigma)=-2\,d\ln P(\sigma)/d\ln\sigma$ of the graph Laplacian, the Lieb--Robinson ballistic light-cone velocity $c_{\mathrm{eff}}$, the ER=EPR teleportation boost across antipodal nodes~\cite{Maldacena2013}, and the survival of a maximally entangled Bell pair~\cite{CHSH1969,CKW2000} injected into a newly bifurcated node pair ($\mathrm{CHSH}_{\max}=2\sqrt{2}$).

To govern graph topology and magnetic flux without background coordinates, we define the total free energy
\begin{align}
F[A,\theta] &= E_{\mathrm{vac}}[A,\theta] + T_0 M \nonumber \\
&\quad + \kappa_{\mathrm{surf}}\sum_{e\in E}(p_e - p_0)^2 + J_B \sum_{p\in\mathcal{P}_4}(1-\cos\Phi_p),
\label{eq:ftot}
\end{align}
where $T_0$ is the edge tension (chemical potential), $p_e$ is the number of elementary 4-cycles (plaquettes) containing edge $e$, $p_0 = 2(d-1)$ is the target flat-face coordination ($p_0=2$ in 2D, $p_0=4$ in 3D), $\mathcal{P}_4$ is the set of all distinct 4-cycles $(a_1,b_1,a_2,b_2)$, and $\Phi_p = \arg\exp[i(\theta_{a_1 b_1}-\theta_{a_2 b_1}+\theta_{a_2 b_2}-\theta_{a_1 b_2})]\in(-\pi,\pi]$ is the gauge-invariant Wilson plaquette flux~\cite{Wilson1974}. In our dimension-blind formulation (Sec.~\ref{sec:zero_flux}), $p_0$ is eliminated entirely in favor of the local discrete curvature
\begin{equation}
\label{eq:curv}
\mathcal{R}_{uv} = p_{uv} - \max\!\left(0, \frac{k_u + k_v}{2} - 2\right),
\end{equation}
which depends exclusively on local vertex degrees $k_u, k_v$ and plaquette counts $p_{uv}$. Up to a factor of $2$, Eq.~(\ref{eq:curv}) coincides identically with the unweighted Forman--Ricci curvature on a quadrangular 2-complex, $\mathrm{Ric}_F(e) = 2 p_{uv} - (k_u + k_v - 4) = 2\mathcal{R}_{uv}$~\cite{Forman2003,Tee2021}.

\subsection{Numerical Validation and Control Protocols}
\label{sec:controls}

Because discrete graph optimization and finite-torus spectral probes are notoriously vulnerable to algorithmic traps and finite-size confounders, we enforce five strict control protocols verified across all computations in \texttt{float64} precision:

\emph{1. Balanced moves, $U(1)$ bipartiteness, and Christen--Fox acceleration.}
Naive uniform edge toggling stalls in sparse regimes due to proposal asymmetry, linear cycle bonuses collapse graphs into cliques or fragment into hypercube-$Q_4$ clusters because the $Q_4$ threshold ($0.082$) lies below the 2D-torus-vs-expander threshold ($0.099$), and symmetry-blind gluing freezes into an odd 5-cycle disclination glass ($\sum(p_e-2)^2 = 30\text{--}36$ in 2D, $r_{\mathrm{ent}}=0.32$). Replacing linear bonuses with quadratic dual monogamy (node valence plus flat-face curvature) and enforcing $U(1)$ bipartiteness with exact symmetric local pivot 2/3-swaps eliminates odd cycles, cuts 2D defects $3\times$, and pairs cleanly with Parallel Tempering~\cite{Hukushima1996} and Christen--Fox delayed acceptance~\cite{Christen2005} (screening proposals via $O(1)$ geometric energy before exact \texttt{float64} diagonalization, yielding $\sim 100\times$ speedup). On Kaggle dual-T4 GPUs, cycle-sum updates ($\le 2^{24}$) use bit-exact integer \texttt{float32} batched matrix multiplication (\texttt{bmm}) followed by mandatory CPU \texttt{float64} verification.

\emph{2. Intensive quench normalization in finite-size scaling (FSS).}
Holding total quench steps $\tau_Q$ constant across system sizes $N=36\to 144$ shrinks the physical sweeps per bond $\tilde{\tau}_Q = \tau_Q/M$ by $4\times$ and exaggerates defect-density growth ($0.094\to 0.443$). All thermodynamic FSS runs therefore hold $\tilde{\tau}_Q = \tau_Q/M \equiv 400$ sweeps/bond constant.

\emph{3. Finite-torus antipodal Fermi echo control.}
In two-defect interaction measurements on an even 3D $8^3$ torus at $m=0$, placing a second dislocation at the exact antipode $(4,4,4)$ ($R=6.93$) yields a $360\times$ constructive wrap-around interference spike ($V=+0.2569$ vs $+0.0007$ at $z=4$) on the degenerate zero-flux Fermi surface. Turning on staggered Dirac mass $m$ exponentially quenches this echo ($0.257\to 0.085\to 0.017\to 0.0014$ at $m=1.2$), certifying it as a finite-torus artifact.

\emph{4. Finite-torus global holonomy projection on Dirac-string flux dipoles.}
When probing induced electrodynamics via exact zero-leakage dual-graph Dirac strings $v_{\mathrm{str}}$ connecting two plaquettes $(p_0, p_r)$ separated by $(dx, dy)$ on a periodic $L\times L$ torus, $v_{\mathrm{str}}$ carries an exact overlap $(dx^2+dy^2)/L^2$ with the two orthonormal global Aharonov--Bohm holonomy vectors $(\hat{v}_x,\hat{v}_y)$, injecting a spurious quadratic/linear-looking energy drift $\lambda_{\mathrm{hol}}(dx^2+dy^2)/L^2$ (up to $16\%$ of $V_{\mathrm{raw}}$ at antipodal separation; on $T^2_{8\times 8}$, $V(8)-V(7)=V(7)-V(6)=\lambda_{\mathrm{hol}}/8$ to 10 digits). On arbitrary coordinate-free graphs, the curl-free, divergence-free harmonic 1-form subspace is extracted via discrete Hodge decomposition~\cite{Lim2020}, $\mathcal{H}^1 = \ker(C)\cap\ker(G_{\mathrm{vert}}^T)$ (where $G_{\mathrm{vert}}$ is the vertex--edge incidence matrix). On $T^2_{10\times 10}$, $\dim\mathcal{H}^1=2$ and the Hodge projector matches $P_{\mathrm{coord}}=\hat{v}_x\hat{v}_x^T+\hat{v}_y\hat{v}_y^T$ to $5.0\times 10^{-16}$; projecting via $\mathcal{H}_{\mathrm{pure}} = P_\perp \mathcal{H} P_\perp$ flattens massive screening $10\times$ at $m=1.00$ and isolates pure local Maxwell interactions.

\emph{5. Mechanical gradient and gauge-invariance gates.}
Every analytic gradient $\nabla_\theta F$ is certified against centered finite differences ($\epsilon=10^{-6}$, max error $<4.8\times 10^{-9}$), SVD energies match full Hermitian \texttt{eigvalsh} to $<10^{-11}$, the single 4-cycle analytical stiffness matches $K_\square = \sqrt{2}/8 = 0.1767766953$ to relative error $2.49\times 10^{-11}$, and exact $M\times M$ Hessians satisfy $\max|\mathcal{H} G_{\mathrm{gauge}}| \le 2.9\times 10^{-10}$ with exactly $N-1$ gauge zero modes on all connected manifolds. Software engineering, script drafting, and Lean~4 proof structuring were assisted by Google Gemini under direct human specification, execution, and verification (see the AI Use Disclosure below).

% =============================================================================
\section{Formal Dimension Quantization and Zero-Flux Space Crystallization}
\label{sec:zero_flux}
% =============================================================================

\subsection{Lean 4 Proof of Integer Dimension Quantization and Van Hove 3D Selection}

On any triangle-free $k$-regular graph satisfying the dimension-blind zero-curvature equation $\mathcal{R}_{uv}=0$ of Eq.~(\ref{eq:curv}) ($p_e = k-2$ for $k\ge 2$), each vertex $u$ has $k$ incident edges, each belonging to $k-2$ squares; since every square incident to $u$ uses exactly $2$ edges at $u$, the number of plaquettes incident to $u$ must be the integer
\begin{equation}
\label{eq:qu}
q(u) = \frac{k(k-2)}{2} \in \mathbb{Z}_{\ge 0}.
\end{equation}
We note two explicit mathematical scope boundaries of Eq.~(\ref{eq:qu}): first, odd-valence prohibition requires $k$-regularity ($k_u=k_v=k$), since heterogeneous $(3,5)$-biregular graphs satisfy $\frac{3+5}{2}-2=2$ with integer vertex plaquette counts ($3\times 2/2=3$); second, restricting the 2-skeleton of Forman--Ricci curvature~\cite{Forman2003,Tee2021} strictly to 4-cycles excludes flat non-quadrangular bipartite lattices such as trivalent honeycomb graphene ($k=3$, girth 6, $p_e=0$, $\mathcal{R}_{uv}=-1$). Under $k$-regularity and triangle-freeness, the graph-theoretic handshake identity~(\ref{eq:qu}) reduces existence to parity, which we machine-checked in pure core Lean~4 (\texttt{EmergentSpaceTheorems.lean}, zero errors, zero \texttt{sorry}, no Mathlib, and at most the standard Lean~4 kernel axioms \texttt{[propext, Classical.choice, Quot.sound]}): theorems \texttt{odd\_valence\_forbids\_flat\_manifold} and \texttt{odd\_valence\_not\_divisible\_by\_two} verify $(k(k-2))\bmod 2 = 1$ and $\neg(2 \mid k(k-2))$ for all odd $k\ge 3$, whereas \texttt{even\_valence\_allows\_flat\_manifold} and \texttt{flat\_plaquettes\_per\_vertex} verify $q(u)=d(2d-2)=0, 4, 12, 24$ for $k=2d$ ($d=1,2,3,4$).

In the zero-flux sector ($\theta_e \equiv 0$), evaluating the thermodynamic vacuum energy per site $e_0(d)=E_{\mathrm{vac}}/N$ on $\mathbb{Z}^d$ gives $e_0(1)=-0.63662$, $e_0(2)=-0.81057$, $e_0(3)=-1.00242$, $e_0(4)=-1.14464$, and $e_0(5)=-1.27886$. Because the 2D tight-binding density of states possesses a logarithmic Van~Hove singularity at $E=0$~\cite{VanHove1953}, the energy gain from $1\mathrm{D}\to 2\mathrm{D}$ is anomalously suppressed:
\begin{align}
\Delta_{1\to 2} &= |e_0(2)| - |e_0(1)| = 0.17395, \nonumber \\
\Delta_{2\to 3} &= |e_0(3)| - |e_0(2)| = 0.19185 > \Delta_{1\to 2}, \label{eq:vanhove}\\
\Delta_{3\to 4} &= |e_0(4)| - |e_0(3)| = 0.14222. \nonumber
\end{align}
Consequently, $d=2$ lies strictly \emph{above} the convex hull of $e_0(d)+d\,T_0$: as tension $T_0$ decreases, the zero-flux ground state jumps directly from $1\mathrm{D}$ to $3\mathrm{D}$ at $T_0 = \frac{1}{2}(|e_0(3)|-|e_0(1)|) = 0.18290$, opening a wide 3D stability window $T_0 \in (0.14222, 0.18290)$ that is $5.1\times$ wider than the adjacent 4D window $(0.13422, 0.14222)$ (Fig.~\ref{fig:p3_fig2}).

\subsection{Coordinate-Free 2D and Bulk 3D Self-Crystallization}

\begin{table*}[t]
\caption{\label{tab:cryst}Zero-flux coordinate-free $U(1)$ self-crystallization metrics from Dual-T4 GPU Parallel Tempering ($6.94\times 10^7$ moves total across $N=64, 100, 216$) compared against exact flat tori and random $U(1)$ expanders. $n_{\square}$ denotes 4-cycle count; $\mathrm{err}_2 = \sum_e (p_e-p_0)^2$; $d_s^{\mathrm{peak}}$ is the spectral dimension peak; $c_{\mathrm{eff}}$ is the ballistic light-cone speed; $\mathrm{CHSH}$ is $1\to 2$ Bell survival; and Casimir/MI contrasts compare under-glued ($p_e<p_0$) versus flat ($p_e=p_0$) bonds.}
\begin{ruledtabular}
\begin{tabular}{lcccccccccc}
Graph & $N$ ($k_0,p_0$) & $E_{\mathrm{vac}}/N$ & $n_{\square}$ & $\mathrm{err}_2$ & Diam & $d_s^{\mathrm{peak}}$ & $c_{\mathrm{eff}}$ & CHSH & Casimir $\Delta E_b$ ($p$) & MI $\Delta I$ ($p$) \\
\colrule
Ref 2D Torus $8\times 8$ & 64 (4, 2) & $-0.79105$ & 64 & 0 & 8 & 2.435 & 2.851 & 2.828 & --- & --- \\
Rand $U(1)$ Expander & 64 (4, 2) & $-0.86501$ & 19 & 302 & 6 & 2.858 & 2.538 & --- & --- & --- \\
Emerg.\ 2D ($N=64$, GPU) & 64 (4, 2) & $-0.81271$ & 60\footnote{Core~i5 $8/8$ seed ensemble (\texttt{v5}) reached $62\text{--}63/64$ plaquettes ($\mathrm{err}_2=10\text{--}12$, $d_s^{\mathrm{peak}}=2.43\text{--}2.45$, $c_{\mathrm{eff}}=2.80\text{--}2.82$).} & 16 & 8 & 2.454 & 2.761 & 2.707 & $+13.77\%$ ($2\times 10^{-4}$) & $+28.68\%$ ($6\times 10^{-4}$) \\
Ref 2D Torus $10\times 10$ & 100 (4, 2) & $-0.79777$ & 100 & 0 & 10 & 2.435 & 2.736 & 2.828 & --- & --- \\
Emerg.\ 2D ($N=100$, GPU) & 100 (4, 2) & $-0.81616$ & 91 & 40 & 9 & 2.478 & 2.811 & 2.677 & $+16.68\%$ ($10^{-4}$) & $+36.67\%$ ($10^{-4}$) \\
Ref 3D Torus $6^3$ & 216 (6, 4) & $-1.00000$ & 648 & 0 & 9 & 3.636 & 4.291 & 2.828 & --- & --- \\
Emerg.\ 3D ($N=216$, GPU) & 216 (6, 4) & $-0.98862$ & 589 & 630 & 7 & 3.830 & 3.438 & 2.565 & $+14.70\%$ ($10^{-4}$) & $+31.43\%$ ($10^{-4}$) \\
\end{tabular}
\end{ruledtabular}
\end{table*}

\begin{figure*}[t]
\centering
\includegraphics[trim=0 0 0 30pt,clip,width=0.96\textwidth]{p3_fig1.pdf}
\caption{\label{fig:p3_fig1}Coordinate-free $U(1)$ self-crystallization of 2D ($N=64, 100$) and bulk 3D ($N=216=6^3$, strictly $p_0=4$) manifolds on dual-T4 GPUs ($6.94\times 10^7$ moves), demonstrating spectral dimension convergence, ballistic light cones, ER=EPR antipodal boosts, $1\to 2$ Bell CHSH survival, and universal zero-flux Casimir deepening on under-glued defect bonds.}
\end{figure*}

\begin{figure*}[t]
\centering
\includegraphics[trim=0 0 0 30pt,clip,width=0.96\textwidth]{p3_fig2.pdf}
\caption{\label{fig:p3_fig2}Zero-flux Van~Hove 3D selection (5.1$\times$ wider window than 4D), zero-parameter Kesten--McKay $L^2$ Casimir bond-energy law ($+0.0541$/plaq in 2D, $+0.0270$/plaq in 3D), and two-defect interaction versus separation showing transverse 3D attraction and the mass-quenched antipodal Fermi echo. In panel~(f), the dashed 3D torus reference ($d_s=3.34$) corresponds to the $N=64$ ($4^3$) lattice matching the $N=64$ dimension-blind runs (cf.\ the bulk $N=216=6^3$ torus $d_s^{\mathrm{peak}}=3.636$ in Table~\ref{tab:cryst}).}
\end{figure*}

Table~\ref{tab:cryst} and Fig.~\ref{fig:p3_fig1} summarize the coordinate-free self-crystallization campaign across $6.94\times 10^7$ GPU moves ($1.64\times 10^7$ for 2D $N=64$, $2.87\times 10^7$ for 2D $N=100$, and $2.43\times 10^7$ for bulk 3D $N=216=6^3$ with strictly bulk $p_0=4$). Crucially, in the zero-flux sector the random $U(1)$ expander has lower fermionic vacuum energy ($E_{\mathrm{vac}}/N=-0.86501$) than the flat 2D torus ($-0.79105$) because zero-flux 4-cycles pull eigenvalues toward $E=0$; thus zero-flux fermions oppose 2D quadrangulation (explaining why under-glued defects bind deeper below), and crystallization in Table~\ref{tab:cryst} is driven by the quadratic curvature penalty $\kappa_{\mathrm{surf}}$ (in sharp contrast to the $\pi$-flux sector of Sec.~\ref{sec:pi_flux}, where constructive Lieb interference drives 4-cycle assembly even at $\kappa_{\mathrm{surf}}=0$). Starting from unstructured random $U(1)$ expanders ($\mathrm{err}_2=302$ in 2D $N=64$, $\mathrm{err}_2=6{,}622$ in 3D $N=216$), every seed condenses into a single connected manifold (\texttt{GCC = 100\%}) reproducing the spectral dimension ($d_s=2.454\text{--}2.478$ vs $2.435$ in 2D; $3.830$ vs $3.636$ in 3D), ballistic light cone ($R^2=0.964\text{--}0.984$), ER=EPR antipodal mutual-information boost ($1.96\times 10^{15}\times$ at $N=64$, $145.8\times$ at $N=100$, $61.4\times$ in 3D), and $1\to 2$ Bell survival ($\mathrm{CHSH}=2.565\text{--}2.707$, well above the classical ceiling $2.0$).

Across all three emergent scales (2D $N=64, 100$ and 3D $N=216$), frozen Kibble--Zurek defect loops exhibit a \textbf{universal zero-flux Casimir and entanglement law}: under-glued defect bonds ($p_e < p_0$) bind $+13.8\%$ to $+16.7\%$ deeper and carry $+28.7\%$ to $+36.7\%$ excess mutual information ($p\le 6\times 10^{-4}$), whereas over-glued bonds ($p_e > p_0$) weaken monotonically (e.g.\ $-0.4099$ at $p=1$ to $-0.2222$ at $p=6$ in 3D $N=216$). Expanding the resolvent $(z-H)^{-1}$ in orthogonal Chebyshev/Kesten--McKay polynomials~\cite{Kesten1959,McKay1981} to third order gives a \textbf{zero-parameter analytical slope} $dE_{\mathrm{bond}}/dp_e = +0.05408$ in 2D ($k_0=4$) and $+0.02696$ in 3D ($k_0=6$), matching the empirical slopes directly (Fig.~\ref{fig:p3_fig2}). Conversely, direct spectral probing of frozen 10-node KZ loops (\texttt{Seed \#1, \#2}, $\mathrm{err}_2=10\text{--}12$) reveals \textbf{no Jackiw--Rebbi zero-mode localization}~\cite{Jackiw1976}: defects lift empty-torus zero modes ($14 \to 2\text{--}6$), low-mode weight on defect sites is actually slightly depleted ($0.61\times\text{--}0.70\times$, $p=0.31\text{--}0.54$), and free wavepackets scatter weakly ($P_\infty^{\mathrm{def}} = 0.93\text{--}0.94$).

\subsection{Dynamical Kibble--Zurek Scaling and Zero-Defect Twisted Tori}

\begin{figure*}[t]
\centering
\includegraphics[trim=0 0 0 30pt,clip,width=0.96\textwidth]{p3_fig3.pdf}
\caption{\label{fig:p3_fig3}Dynamical Kibble--Zurek scaling of residual curvature defect density $\rho_{\mathrm{sq}}=\mathrm{err}_2/M$ and defective bond fraction $f_{\mathrm{def}}$ on dual-T4 GPUs in 2D ($N=100$, $128$ universes per $\tau_Q$, $\beta_{\mathrm{2D}}=0.2240\pm 0.0054$, $R^2=0.9971$) and bulk 3D ($N=216=6^3$, $\beta_{\mathrm{3D}}=0.2901\pm 0.0181$, $R^2=0.9885$).}
\end{figure*}

\begin{figure*}[t]
\centering
\includegraphics[trim=0 0 0 27pt,clip,width=0.96\textwidth]{p3_fig4.pdf}
\caption{\label{fig:p3_fig4}Intensive quench-time finite-size scaling ($\tilde{\tau}_Q = \tau_Q/M = 400$ sweeps/bond across $N=36, 64, 100, 144$) and structural audit of spontaneously assembled exact zero-defect ($E=0$) flat twisted 2D tori at $N=36$ ($18.8\%\text{--}26.6\%$ yield, eternal $\mathrm{CHSH}=2\sqrt{2}$; panel~(b) shows a representative $E=0$ isomer with zero-flux $r_{\mathrm{ent}}=0.813$, rising to $0.912$ under $\pi$-flux in Sec.~\ref{sec:pi_flux}, while other $E=0$ isomers reach $r_{\mathrm{ent}}=0.861$).}
\end{figure*}

To test whether the frozen loops obey dynamical Kibble--Zurek freezing~\cite{Kibble1976,Zurek1985}, we ran linear cooling quenches across $2.8$ decades of quench time $\tau_Q$ on dual-T4 GPUs (Fig.~\ref{fig:p3_fig3}). In 2D ($N=100$, $128$ independent universes at each of 7 $\tau_Q\in[500, 320{,}000]$), the residual squared curvature density $\rho_{\mathrm{sq}}=\mathrm{err}_2/M$ drops cleanly from $1.0137\pm 0.0065$ to $0.2366\pm 0.0027$, obeying $\rho_{\mathrm{sq}} \propto \tau_Q^{-0.2240\pm 0.0054}$ ($R^2 = 0.9971$; defective bond fraction $f_{\mathrm{def}}\propto \tau_Q^{-0.1647\pm 0.0075}$, $R^2=0.9898$). In bulk 3D ($N=216=6^3$, $32$ universes per $\tau_Q$), $\rho_{\mathrm{sq}}\propto \tau_Q^{-0.2901\pm 0.0181}$ ($R^2=0.9885$; $f_{\mathrm{def}}\propto\tau_Q^{-0.0691\pm 0.0027}$, $R^2=0.9954$). We note candidly that power-law defect decay with $\beta_{\mathrm{2D}}\approx 0.224$ over $2.8$ decades is also compatible with curvature-driven domain coarsening ($\ell(t)\sim t^{1/z}$ with $1/z\approx 0.25$) across a weakly first-order crystallization transition; distinguishing true continuous Kibble--Zurek freeze-out ($\beta=d\nu/(1+z\nu)$) from coarsening requires independent equilibrium measurements of $\nu$ and $z$. Under intensive FSS normalization ($\tau_Q/M \equiv 400$, Fig.~\ref{fig:p3_fig4}), $\rho_{\mathrm{sq}}$ climbs with decaying increments across $N=36, 64, 100, 144$ ($0.1059, 0.2339, 0.3134, 0.3733$; steps $+0.128\to +0.080\to +0.060$), and at $N=36$ finite-size annihilation yields $18.75\%$ ($6/32$ at $\tau_Q=28{,}800$; $26.56\% = 17/64$ at $\tau_Q=50{,}000$) \textbf{exact zero-defect ($\mathrm{err}_2=0$) flat twisted 2D tori} (\texttt{diam=6}, $E_{\mathrm{vac}}/N=-0.7887$ to $-0.8101$, $r_{\mathrm{ent}}=0.813$ for the representative isomer in Fig.~\ref{fig:p3_fig4}(b) and up to $0.861$ across the $E=0$ ensemble, with non-decaying $\mathrm{CHSH}=2.8284$).

% =============================================================================
\section{Staggered $\pi$-Flux Dirac Fermions and Lieb's Quantum Glue}
\label{sec:pi_flux}
% =============================================================================

\begin{figure*}[t]
\centering
\includegraphics[trim=0 0 0 30pt,clip,width=0.96\textwidth]{p3_fig5.pdf}
\caption{\label{fig:p3_fig5}Staggered $\pi$-flux Dirac fermions ($\mathbb{Z}_2$ link signs): removal of the 2D Van~Hove skip yielding a strictly concave $\mathbb{Z}^d$ staircase, spontaneous bare ($\kappa_{\mathrm{surf}}=0$) nucleation of $\pi$-flux plaquettes, exact Casimir bond-energy and mutual-information sign-flip ($+16.7\%\to -12.2\%$, $p=10^{-4}$), and positive dislocation rest mass with $3.5\times$ enhanced two-defect attraction. In panel~(b), the $\pi$-flux 2D torus bar ($0.9577$) uses periodic boundary holonomy on $T^2_{8\times 8}$, compared with the optimal antiperiodic $T^2_{8\times 8}$ ground state ($0.96194$, Table~\ref{tab:u1}) and the thermodynamic limit ($0.95809$, Sec.~\ref{sec:pi_flux}).}
\end{figure*}

Promoting links to dynamical $\mathbb{Z}_2$ signs $J_{ij}\in\{\pm 1\}$ triggers Lieb's flux theorem~\cite{Lieb1994}, transforming the emergent phase diagram across four axes (Fig.~\ref{fig:p3_fig5}):

\emph{1. Concave $\mathbb{Z}^d$ staircase.} Putting $\pi$-flux on every square plaquette converts the 2D Van~Hove logarithmic peak into relativistic Dirac cones, lowering $E_{\mathrm{vac}}/N$ by $+18.20\%$ to $+22.03\%$ for $d=2\text{--}5$: $e_\pi(1)=-0.63662$, $e_\pi(2)=-0.95809$, $e_\pi(3)=-1.19380$, $e_\pi(4)=-1.38883$, and $e_\pi(5)=-1.55919$. The successive gains $\Delta_{d-1\to d} = 0.3215 > 0.2357 > 0.1950 > 0.1704$ become strictly decreasing, restoring a concave $1\mathrm{D}\to 2\mathrm{D}\to 3\mathrm{D}\to 4\mathrm{D}$ dimensional staircase.

\emph{2. Spontaneous bare quantum glue ($\kappa_{\mathrm{surf}}=0$).} Even with curvature penalty switched off ($\kappa_{\mathrm{surf}}=0.00$), joint annealing of $k=4$ bipartite graphs and $\mathbb{Z}_2$ link signs at $N=64$ spontaneously nucleates a connected (\texttt{GCC=100\%}) $64$-plaquette $100.0\%$ $\pi$-flux manifold (\texttt{diam=8}, $d_s^{\mathrm{peak}}=2.399$, $r_{\mathrm{ent}}=0.804$, $E_{\mathrm{vac}}/N=-0.9647$), while adding flat-face monogamy ($\kappa_{\mathrm{surf}}=0.35\text{--}0.70$) suppresses over-glued ripples ($p_{\mathrm{std}}: 1.12\to 0.51$) and lifts Bell survival to $\mathrm{CHSH}=2.55\text{--}2.60$. On the exact $N=36$ $E=0$ twisted rose, turning on $\pi$-flux boosts entanglement-geometry fidelity from $r_{\mathrm{ent}}=0.813$ to $0.912$ ($E_{\mathrm{vac}}/N: -0.8101\to -0.9706$, $\mathrm{CHSH}=2.8284$).

\emph{3. Exact Casimir sign-flip.} Applying optimal $\pi$-flux to the exact emergent crystals of Sec.~\ref{sec:zero_flux} reverses the sign of both bond-energy and mutual-information Casimir contrasts: on \texttt{Emerg 2D (N=100)} ($100\%$ $\pi$-plaquettes), the bond contrast flips from $+16.68\%$ to $\mathbf{-12.18\%}$ ($p=10^{-4}$) and the MI contrast flips from $+36.67\%$ to $\mathbf{-23.38\%}$ ($p=10^{-4}$); on \texttt{Seed \#4 (N=64, err10)} they flip from $+10.03\%$ to $-8.86\%$ ($p=0.0026$) and $+20.49\%$ to $-17.93\%$ ($p=0.0015$). In the $\pi$-flux vacuum, flat plaquettes bind deeper than defects because every 4-cycle carries constructive Lieb interference.

\emph{4. Positive dislocation rest mass and $3.5\times$ stronger attraction.} On $16\times 16$ (2D) and $8^3$ (3D) $\pi$-flux tori, creating a single fixed-valence dislocation switches from negative energy ($\Delta E_1 = -0.2932$ in 2D zero-flux) to a strictly \textbf{positive rest mass}: $\Delta E_1 = +0.2226$ ($m=0$) and $+0.2843$ ($m=0.25$) in 2D, and $\Delta E_1 = +0.2705$ ($m=0$) and $+0.3363$ ($m=0.25$) in 3D. Simultaneously, the 3D antipodal Fermi echo drops $9.4\times$ ($0.2569\to 0.0273$), and two-dislocation Casimir attraction strengthens $3.5\times$ to $V=-0.0465$ in 3D ($z=2, m=0.25$) and $V=-0.0746$ in 2D ($R=2, m=0.25$).

% =============================================================================
\section{Continuous $U(1)$ Gauge Phases, Induced $\mathrm{QED}_3$, and Unified $(J_B)$ Phase Diagram}
\label{sec:u1_qed3}
% =============================================================================

\subsection{Spontaneous $U(1)\to\mathbb{Z}_2$ Quantization vs.\ Curvature $\mathcal{T}$-Breaking and Algebraic $\mathbb{F}_2$ Obstructions}

\begin{table*}[t]
\caption{\label{tab:u1}Continuous $U(1)$ L-BFGS-B relaxation ($3\text{--}5$ random seeds per graph) versus exact $\mathbb{F}_2$ solvability ($C x=\mathbf{1}\bmod 2$), heavy $\mathbb{Z}_2$ simulated annealing ($E_{\mathbb{Z}_2\text{-SA}}$), and exact $M\times M$ Hessian stability ($m=0$; every manifold has $0$ negative modes). On all four flat manifolds continuous $U(1)$ quantizes to $100\%$ $\pi$-flux; on all four Kibble--Zurek crystals it spontaneously breaks time-reversal symmetry $\mathcal{T}$, resolving algebraic $\mathbb{F}_2$ unsolvability ($\dim\ker C^T = 199$) in bulk 3D. Parenthetical fractions $(r/n_{\square})$ in the $\mathrm{GF}(2)$ column denote $\mathrm{rank}_{\mathbb{F}_2}(C)/n_{\square}$; on the closed flat $N=36$ torus, $r=35<36$ reflects the single global surface constraint $\sum_p\Phi_p\equiv 0\pmod{2\pi}$, which is satisfied by $36\pi\equiv 0$ so all $36/36$ plaquettes achieve $\pi$-flux.}
\begin{ruledtabular}
\begin{tabular}{lccccccccc}
Graph & $N/M/n_{\square}$ & $E_0/N$ & $E_{\mathbb{Z}_2\text{-SA}}/N$ & $E_{U(1)}/N$ & $\mathrm{GF}(2)$ $\pi$ & $\Delta E_{U(1)-\mathbb{Z}_2}$ & $\langle|\sin\Phi|\rangle$ & $\max|\sin\Phi|$ & $\mathcal{H}$ zeros \\
\colrule
$C_4$ cycle & $4/4/1$ & $-0.50000$ & $-0.70711$ & $-0.70711$ & Yes & $0.00000$ & $0.0000$ & $0.0000$ & $3/3$ \\
$K_{2,3}$ frustrated & $5/6/3$ & $-0.48990$ & $-0.68284$ & $-0.69282$ & No & $-0.04989$ & $0.8660$ & $0.8660$ & $4/4$ \\
$K_{4,4}$ Hadamard & $8/16/36$ & $-0.50000$ & $-1.00000$ & $-1.00000$ & --- & $0.00000$ & $0.4399$ & $0.9899$ & $8/7$\footnote{Extra physical flat mode corresponds to the 1-parameter complex Hadamard family $F_4(a)$ on the $E/N=-1.000000$ ceiling.} \\
$Q_4$ Clifford & $16/32/24$ & $-0.75000$ & $-1.00000$ & $-1.00000$ & Yes & $0.00000$ & $0.0000$ & $0.0000$ & $15/15$ \\
$T^2_{8\times 8}$ flat & $64/128/64$ & $-0.79105$ & $-0.96194$ & $-0.96194$ & Yes & $0.00000$ & $0.0000$ & $0.0000$ & $63/63$ \\
$T^2_{10\times 10}$ flat & $100/200/100$ & $-0.79777$ & $-0.95995$ & $-0.95995$ & Yes & $0.00000$ & $0.0000$ & $0.0000$ & $99/99$ \\
$T^3_{6\times 6\times 6}$ flat & $216/648/648$ & $-1.00000$ & $-1.19841$ & $-1.19841$ & Yes & $0.00000$ & $0.0000$ & $0.0000$ & $215/215$ \\
Emerg.\ 2D $N=36$ ($E=0$) & $36/72/36$ & $-0.81010$ & $-0.97059$ & $-0.97059$ & Yes ($35/36$) & $0.00000$ & $0.0000$ & $0.0000$ & $35/35$ \\
Emerg.\ 2D $N=64$ err10 & $64/128/62$ & $-0.81571$ & $-0.95342$ & $-0.95832$ & Yes ($62/62$) & $-0.31326$ & $0.1066$ & $0.4461$ & $63/63$ \\
Emerg.\ 2D $N=64$ best & $64/128/60$ & $-0.81271$ & $-0.94855$ & $-0.95505$ & Yes ($60/60$) & $-0.41646$ & $0.1163$ & $0.4738$ & $63/63$ \\
Emerg.\ 2D $N=100$ best & $100/200/91$ & $-0.81616$ & $-0.94721$ & $-0.95154$ & Yes ($91/91$) & $-0.43218$ & $0.0519$ & $0.2513$ & $99/99$ \\
Emerg.\ 3D $N=216$ best & $216/648/589$ & $-0.98862$ & $-1.11569$ & $-1.13400$ & No (coker 199) & $-3.95523$ & $0.4841$ & $1.0000$ & $215/215$ \\
\end{tabular}
\end{ruledtabular}
\end{table*}

\begin{figure*}[t]
\centering
\includegraphics[width=0.96\textwidth]{p3_fig6.pdf}
\caption{\label{fig:p3_fig6}Continuous $U(1)$ gauge phases and induced $(2+1)$D electrodynamics: (a)~spontaneous $U(1)\to\mathbb{Z}_2$ quantization on flat space vs.\ curvature-driven $\mathcal{T}$-breaking on 2D and 3D KZ crystals ($\mathrm{GF}(2)$ unsolvable in 3D, $\dim\ker C^T=199$); (b)~finite-torus holonomy drift audit (raw vs.\ holonomy-subtracted dipoles on $T^2_{10\times 10}$); (c)~coordinate-free discrete Hodge-projected dipoles $V_{\mathrm{dip}}^{\mathrm{pure}}(r)$ of \texttt{Emerg 2D (N=100)} versus flat $T^2_{10\times 10}$ across $3{,}600$ verified Dirac strings ($95.2\%\text{--}97.6\%$ match, flat local Maxwell plateau at $m=1.00$); (d)~induced $\mathrm{QED}_3$ vacuum polarization $\Pi(q)/q$ on $T^2_{16\times 16}$ ($\Pi/q_{\mathrm{lat}}=0.246 = 98.2\%$) and $T^2_{24\times 24}$ ($0.253 = 101.3\%$) versus exact $0.250$.}
\end{figure*}

When $\theta_e\in[-\pi,\pi)$ is relaxed continuously via exact Hellmann--Feynman L-BFGS-B from random starts (Table~\ref{tab:u1}, Fig.~\ref{fig:p3_fig6}(a)), a striking dichotomy emerges between flat and curved emergent manifolds:
\begin{enumerate}
\item On all four flat manifolds---$T^2_{8\times 8}$, $T^2_{10\times 10}$, $T^3_{6\times 6\times 6}$ ($648$ plaquettes), and our self-folded zero-defect \texttt{Emerg 2D N=36 (E=0)}---continuous $U(1)$ phases spontaneously quantize to $100.0\%$ $\pi$-flux ($\max|\sin\Phi_p|\le 2.8\times 10^{-7}$, $\Delta E_{U(1)-\mathbb{Z}_2}=0.00000$).
\item On $K_{2,3}$ (three squares sharing two vertices, satisfying $\Phi_{12}+\Phi_{23}+\Phi_{31}\equiv 0\pmod{2\pi}$), Lean~4 proves (\texttt{k23\_no\_all\_pi\_z2} with \emph{zero axioms}, and inductive \texttt{odd\_cycle\_no\_all\_pi\_z2} in standard core) that $\mathbb{Z}_2$ cannot put $\pi$ on all three faces (or on any odd $2m+1$ closed plaquette chain), whereas the $\mathbb{Z}_3\subset U(1)$ subgroup (\texttt{k23\_z3\_resolution}) resolves the obstruction symmetrically at $\Phi=\pm 2\pi/3$ ($|\sin\Phi|=\sqrt{3}/2=0.866025$, lowering $E_{\mathrm{vac}}$ from $-3.41421$ to $-3.46410$). By Hellmann--Feynman Eq.~(\ref{eq:bond_current}), every unconstrained $J_B=0$ minimum nevertheless has identically vanishing vacuum currents ($\max|I_{\mathrm{vac}}|<4\times 10^{-6}$) despite broken $\mathcal{T}$.
\item On every emergent 2D KZ crystal (\texttt{N=64 err10}, \texttt{N=64 best}, \texttt{N=100 best}), Gaussian elimination over $\mathbb{F}_2$ proves that $C x=\mathbf{1}\bmod 2$ \emph{is} solvable (\texttt{100\%} $\pi$-plaquette $\mathbb{Z}_2$ solutions exist), yet continuous $U(1)$ still beats heavy $\mathbb{Z}_2$ simulated annealing by $\Delta E = -0.313$ to $-0.432$ via fractional $\mathcal{T}$-breaking flux ($\max|\sin\Phi_p|=0.251\text{--}0.474$) that relieves Lieb frustration on 6-, 8-, and 10-cycle KZ defect loops.
\item On the bulk 3D emergent crystal (\texttt{Emerg 3D N=216}), $\mathrm{GF}(2)$ elimination certifies exact algebraic unsolvability: $\mathrm{rank}_{\mathbb{F}_2}(C) = 390 < \mathrm{rank}_{\mathbb{F}_2}([C|\mathbf{1}]) = 391$ among $n_{\square}=589$ plaquettes, yielding a basis-invariant cokernel dimension $\dim_{\mathbb{F}_2}\ker(C^T) = 589 - 390 = \mathbf{199}$ independent plaquette 2-chain constraints containing odd-cardinality obstructions, analogous to the closed-volume $\mathbb{Z}_2$ flux obstructions of 3D Kitaev spin-liquid lattices~\cite{OBrien2016}. Consequently, all-$\pi$ $\mathbb{Z}_2$ flux is topologically forbidden ($\mathbb{Z}_2$-SA stalls at $75.2\%$, leaving an upper bound of $\le 146/589$ frustrated plaquettes), whereas continuous $U(1)$ resolves this frustration into a bulk 3D chiral flux state ($92.9\%$ $\mathcal{T}$-broken, $\max|\sin\Phi_p|=1.0000$, beating $\mathbb{Z}_2$-SA by $-3.955$).
\end{enumerate}

\subsection{Induced $(2+1)$D $\mathrm{QED}_3$ and Sakharov--Maxwell Electrodynamics on Emergent Space}

Evaluating the exact $M\times M$ Hessian $\mathcal{H}_{ee'}=\partial^2 E_{\mathrm{vac}}/\partial\theta_e\partial\theta_{e'}$ certifies exact gauge invariance ($N-1$ zero modes, residual $\le 2.9\times 10^{-10}$) and strict dynamic stability ($0$ tachyonic/negative modes, $\lambda_{\min}^{\mathrm{phys}}>0$) on all flat tori and all five emergent crystals (Table~\ref{tab:u1}).

To probe the induced electromagnetic action in real space without coordinates, we construct exact zero-leakage Dirac strings $v_{\mathrm{str}}$ along shortest paths in the $p_e=2$ dual graph ($\|C v_{\mathrm{str}} - (\hat{e}_{p_0}-\hat{e}_{p_r})\|<10^{-11}$) and evaluate the flux--antiflux dipole stiffness $V_{\mathrm{dip}}(r)=v_{\mathrm{str}}^T \mathcal{H} v_{\mathrm{str}}$. After projecting out the two global torus holonomies (Sec.~\ref{sec:controls}, Fig.~\ref{fig:p3_fig6}(b)), the massive $m=1.00$ potential on $T^2_{10\times 10}$ flattens $10\times$ into a pure local Maxwell plateau ($r=8\to 10$: $0.11244\to 0.11259$, $K_{\mathrm{self}}=0.0563$), while the massless $m=0$ potential tracks the conformal $\mathrm{QED}_3$ $1/r$ Coulomb law $V(r)\approx 0.226 - 0.080/r$. Applying the coordinate-free Hodge projector $\mathcal{H}^1=\ker(C)\cap\ker(G_{\mathrm{vert}}^T)$ directly to our self-folded crystals recovers exact genus-1 topology ($\dim\mathcal{H}^1=2$) on \texttt{Emerg 2D N=36 (E=0)} (collapsing its $r=6$ dipole variance to $1.3\times 10^{-10}$) and $\dim\mathcal{H}^1=10$ on \texttt{Emerg 2D (N=100)}. Because the boundary operator $C$ tracks only 4-cycles, these 10 modes comprise both the 2 global torus holonomies and 8 contractible local 6/8/10-cycle KZ defect polygons; projecting out $\mathcal{H}^1$ thus suppresses both global torus drift and local defect-core flux fluctuations, which is why we report both unprojected raw agreement and Hodge-projected agreement. Across $3{,}600$ verified Dirac strings (Fig.~\ref{fig:p3_fig6}(c)), \texttt{Emerg 2D (N=100)} reproduces the flat $T^2_{10\times 10}$ dipole profile to \textbf{$98.5\%\text{--}99.5\%$} (raw) and \textbf{$95.2\%\text{--}97.6\%$} after exact Hodge projection ($m=0$: $0.1442\text{--}0.1985$ vs $0.1477\text{--}0.2086$; $m=1.00$: flat local Maxwell plateau $0.1075\to 0.1081$ vs $0.1109\to 0.1118$, $96.7\%\text{--}97.6\%$ match).

In momentum space on $T^2_{L\times L}$ (using optimal antiperiodic global holonomies $(h_x,h_y)=(\pi,\pi)$ for $L\equiv 0\pmod 4$ to avoid exact Dirac-point zero modes; Fig.~\ref{fig:p3_fig6}(d)), the transverse gauge stiffness $K(q)$ yields the static spatial diamagnetic polarization $\Pi_\perp(q_0=0, q) = K(q) q_{\mathrm{lat}}^2$ ($q_{\mathrm{lat}}=2\sin(q/2)$). Because the entire Hamiltonian scales linearly with the Fermi velocity $v_F=2$ for $N_f=2$ spinless two-component cones ($E_\pm=\pm 2\sqrt{\cos^2 k_x+\cos^2 k_y}$), the static polarization scales linearly with $v_F$ relative to the $v_F=1$ covariant literature~\cite{Redlich1984,Pisarski1984,Appelquist1986}:
\begin{equation}
\label{eq:qed3_bubble}
\Pi_{\perp,\mathrm{cont}}(q_0=0, q) = \frac{N_f v_F}{16}\,|q| = 0.25000\,|q|.
\end{equation}
At the fundamental momentum $q_1=2\pi/L$ ($m=0$), we obtain $\Pi(q_1)/q_1 = 0.24405$ ($\Pi/q_{\mathrm{lat}} = \mathbf{0.24562} = \mathbf{98.25\%}$ of $0.25$) at $L=16$ and $\Pi(q_1)/q_1 = 0.25249$ ($\Pi/q_{\mathrm{lat}} = 0.25321 = 101.28\%$) at $L=24$ (following $L=8$: $0.2313$, $L=10$: $0.2339$, confirming the continuum coefficient $0.2500$ to within $\sim 1.3\%\text{--}1.8\%$). At $m=1.00$, $\Pi/q$ drops by $81\%$ to $0.0461$ as $K(q)$ saturates to a finite local Sakharov--Maxwell inverse coupling $g_{\mathrm{eff}}^{-2}\approx 0.1190$. Importantly, this Hessian calculation probes the \emph{static} ($q_0=0$) Born--Oppenheimer one-loop effective action around a classical saddle point $\theta^*$, linearizing compact $U(1)$ into $\mathbb{R}$; in a full Euclidean-time quantum compact-$\mathrm{QED}_3$ path integral with dynamical electric kinetics, non-perturbative Polyakov monopole-instantons~\cite{Polyakov1977} induce linear confinement at $m>0$ (and potentially chiral/monopole condensation at $N_f=2, m=0$).

\subsection{Unified $(J_B)$ Phase Diagram, Affleck--Marston Currents, and Zero-Casimir Critical Point}

\begin{figure*}[t]
\centering
\includegraphics[width=0.96\textwidth]{p3_fig7.pdf}
\caption{\label{fig:p3_fig7}Unified Wilson--Dirac phase diagram and Hadamard droplet bound: (a)~three phases versus $J_B$ ($\pi$-flux $\to$ staggered chiral $\to$ $0$-flux); (b)~live persistent currents obeying the exact Affleck--Marston law $|I_e|=p_e J_B|\sin\Phi_0|$ to 8 digits plus the delocalized Kirchhoff halo around KZ loops at $J_B=0.80$; (c)~universal Zero-Casimir crossing ($J_{B,\mathrm{Cas}}\approx 0.073$) and fixed-valence $k=4$ 2-swap dislocation rest-mass sign flip ($+0.155\to -0.045$); (d)~Cauchy--Schwarz droplet bound ($\kappa_c^\infty=0.02095$), flat-torus metastability at $\kappa_{\mathrm{surf}}=0$, and random-graph assembly scaling at $N=64, 100$.}
\end{figure*}

Sweeping the bare Wilson magnetic coupling $J_B \in [0, 0.80]$ bidirectionally (forward and backward continuation to monitor hysteresis) in Eq.~(\ref{eq:ftot}) unifies the zero-flux (Sec.~\ref{sec:zero_flux}) and $\pi$-flux (Sec.~\ref{sec:pi_flux}) regimes into a single three-phase diagram (Fig.~\ref{fig:p3_fig7}(a--c)):

\emph{Phase I: Quantized $\pi$-flux Lieb phase ($0\le J_B \le 0.04$).} On $T^2_{8\times 8}$, $\langle\cos\Phi_p\rangle = -1$, $I_{\mathrm{vac}} = 0$, Casimir defect contrast is negative ($-8.91\%$ on \texttt{N=64 err10}, $-9.72\%$ on \texttt{N=100 best}, $-7.40\%$ on a single $k=4$ 2-swap dislocation on $T^2_{10\times 10}$), and fixed-valence 2-swap dislocations carry positive rest mass ($\Delta E_1 = +0.1599$ on $8\times 8$, $+0.1551$ on $10\times 10$).

\emph{Phase II: Staggered chiral Affleck--Marston phase ($0.05 \lesssim J_B \lesssim 0.29$).} At $J_{B,c1}\in(0.04, 0.06)$, a sharp jump snaps $\langle\cos\Phi_p\rangle$ from $-1$ to $+0.106$ ($|\sin\Phi_p|=0.994$), followed by continuous melting to $0$-flux at $J_{B,c2}\approx 0.29$. Live persistent vacuum currents ignite across every bond, satisfying the exact checkerboard staggered-flux stationarity law~\cite{Affleck1988}
\begin{equation}
\label{eq:am_current}
|I_{\mathrm{vac}}(e)| = p_e\, J_B\, |\sin\Phi_0|,
\end{equation}
which follows exactly from $\nabla_\theta F = 0$ whenever all $p_e$ plaquettes around edge $e$ carry uniform staggered amplitude $|\sin\Phi_0|$ and is verified to \textbf{8 significant digits} on $T^2_{8\times 8}$ at $J_B=0.10$ ($2 J_B |\sin\Phi_0| = 0.13658044$ vs measured $0.13658045$; around inhomogeneous KZ defects it serves as an approximate local scaling, while Kirchhoff node conservation $\nabla\cdot\mathbf{I}=0$ is verified in Lean~4 \texttt{kirchhoff\_staggered\_zero}). Directly across the current peak, the Casimir bond contrast crosses zero universally at $J_{B,\mathrm{Cas}}\approx 0.071\text{--}0.077$ on all four tested geometries (\texttt{N=64 err10}: $-8.91\%\to +15.33\%$; \texttt{N=100 best}: $-9.72\%\to +17.37\%$; $T^2_{8\times 8}$ and $T^2_{10\times 10}$ 2-swaps: $-7.40\%\to +11.61\%$). Simultaneously, at $J_B=0.04\to 0.06$, the $k=4$ 2-swap dislocation rest mass $\Delta E_1$ plunges across zero ($+0.208\to -0.077$ on $8\times 8$, $+0.198\to -0.045$ on $10\times 10$, with $\Delta F_1 < 0$), rendering flat space dynamically unstable to dislocation proliferation inside the chiral window.

\emph{Phase III: Quantized $0$-flux Van~Hove phase ($J_B\gtrsim 0.30$).} On flat tori all currents vanish ($<2\times 10^{-8}$), whereas on emergent KZ crystals residual currents ($\max|I|=0.091\text{--}0.107$) survive even at $J_B=0.80$ due to unpenalized 6/8/10-cycle defect loops. A 10,000-permutation audit explicitly \textbf{falsifies} tight localization of these currents on under-glued defect edges: in Phase~II, under-glued edges ($p_e=1$) carry half the current of flat edges ($p_e=2$, ratio $0.48\times$ to $0.55\times$, $p=1.0$) precisely as mandated by Eq.~(\ref{eq:am_current}), while at $J_B=0.50\text{--}0.80$ the currents spread into a delocalized Kirchhoff screening halo ($\text{ratio}=0.83\times$ to $0.97\times$, $p=0.54\text{--}0.83$).

\subsection{Cauchy--Schwarz Hadamard Droplet Bound and Scaling Resolution of $\kappa_{\mathrm{surf}}=0$}

Why did bare $\kappa_{\mathrm{surf}}=0$ $\pi$-flux annealing in Sec.~\ref{sec:pi_flux} reach $E_{\mathrm{vac}}/N = -0.9647$, \emph{below} the flat 2D $\pi$-torus ($-0.9581$)? For any $k$-regular bipartite graph with arbitrary $U(1)$ link phases, $\mathrm{Tr}(H^2)=kN$ implies $\sum_{i=1}^{N/2} E_i^2 = \frac{k}{2}N$. By the Cauchy--Schwarz (McClelland) graph-energy bound~\cite{McClelland1971,Koolen2003},
\begin{equation}
\label{eq:cs_bound}
\frac{E_{\mathrm{vac}}}{N} = -\frac{1}{N}\sum_{i=1}^{N/2} E_i \ge -\frac{\sqrt{k}}{2} \xrightarrow{\;k=4\;} \mathbf{-1.000000},
\end{equation}
with equality if and only if $H^2 = k I_N$ (achieved for signed hypercubes $Q_d$ via Clifford anticommutation~\cite{Huang2019} and for Hadamard $K_{4,4}$). Because the homogeneous algebraic identity $n\sum x_i^2 - (\sum x_i)^2 = \sum_{i<j}(x_i-x_j)^2 \ge 0$ holds over any ordered ring, we machine-checked its general inductive \texttt{List Int} version (\texttt{cauchy\_schwarz\_list}, applicable to arbitrarily fine integer-scaled spectra), the $k=4$ algebraic ceiling (\texttt{k4\_vacuum\_energy\_ceiling}), and a constructive $K_{4,4}$ Hadamard witness (\texttt{hadamard4\_ortho}: $H_4 H_4^T = 4 I_4$) in core Lean~4 (\texttt{EmergentSpaceTheorems.lean}), while certifying the real $U(1)$ singular-value saturation numerically to 15 digits in \texttt{float64}. Both $K_{4,4}$ ($p_e=9$) and $Q_4$ ($p_e=3$) droplets saturate $E_{\mathrm{vac}}/N = -1.000000$ (Table~\ref{tab:u1}), beating the thermodynamic flat 2D $\pi$-torus ($e_\pi(2)=-0.958091$) by $0.041909$/site at $\kappa_{\mathrm{surf}}=0$. Including curvature monogamy ($M/N=2$ edges/site), the infinite flat 2D $\pi$-torus strictly beats over-glued $Q_4$ droplets whenever
\begin{equation}
\label{eq:ks_crit}
\kappa_{\mathrm{surf}} > \kappa_{c}^\infty = \frac{1 - 0.958091}{2(3-2)^2} = \mathbf{0.02095}
\end{equation}
(and beats $K_{4,4}$ for $\kappa_{\mathrm{surf}}>0.00043$; on the finite $T^2_{8\times 8}$ torus at $-0.961940$, the corresponding finite-size threshold is $\kappa_c(8\times 8) = 0.01903$). An important topological caveat applies if disconnected graphs ($n_{\mathrm{comp}}>1$) are unrestricted: small zero-curvature flat tori ($\mathrm{err}_2=0$, $p_e\equiv 2$, such as our $N=36$ twisted torus at $E_{\mathrm{vac}}/N = -0.97059$) carry negative finite-size Casimir energy below $-0.958091$ at \emph{any} $\kappa_{\mathrm{surf}}$. Even within the strictly \textbf{connected} ($\mathrm{GCC}=100\%$), zero-curvature ($\mathrm{err}_2\equiv 0$, $p_e\equiv 2$) sector, an explicit finite-circumference competitor exists whenever $6 \mid N$: the 1D Kaluza--Klein nanotube $C_{N/6}\square C_6$ has $p_e=2$ on every edge and achieves $E_{\mathrm{vac}}/N = -0.96454$ at $N=144$ versus $-0.95913$ for the isotropic 2D $\pi$-torus $T^2_{12\times 12}$ ($\Delta e = -0.00541$/site) via negative Casimir energy around the length-6 circle, beating $T^2_{12\times 12}$ for every $\kappa_{\mathrm{surf}}\ge 0$ (and under any strictly convex spectral heat-kernel term $+\alpha\mathrm{Tr}(e^{-s H^2})$ by Jensen's inequality; opening a self-consistent mean-field chiral mass gap $U_H=5\text{--}8$ suppresses this nanotube advantage by $87\%\text{--}99\%$, down to $-6\times 10^{-5}$/site). Thus $\kappa_{\mathrm{surf}} > \kappa_c^\infty$ strictly eliminates \emph{local over-glued $Q_4/K_{4,4}$ droplet collapse} ($p_e>2$), whereas global decompactification against compactified 1D nanotubes requires an additional IR or interaction mechanism.

Direct Monte Carlo audits (Fig.~\ref{fig:p3_fig7}(d)) resolve the dynamical role of $\kappa_{\mathrm{surf}}$ cleanly: (i)~a formed flat 2D $\pi$-torus ($T^2_{8\times 8}$) does \emph{not} melt even at $\kappa_{\mathrm{surf}}=0.000$ ($0/64$ defects over $3{,}500$ steps, \texttt{acc\_swap=1}), protected as a \textbf{locally metastable vacuum} by its $+0.160$ 2-swap dislocation barrier; and (ii)~during self-assembly from random $k=4$ graphs at $N=100$, bare $\kappa_{\mathrm{surf}}=0$ still nucleates $98.0\%$ $\pi$-plaquettes with \texttt{GCC=100\%} but stalls kinetically at $49/100$ plaquettes ($p_{\max}=4$, $\mathrm{err}_2=362$), whereas weak curvature monogamy above $\kappa_c$ eliminates $p_e\ge 4$ droplet nuclei, slashes $\mathrm{err}_2$ $3\times$ ($362\to 124$), and boosts assembly by $+69\%$ to $74/100$ ($\kappa_{\mathrm{surf}}=0.10$) and $83/100$ ($\kappa_{\mathrm{surf}}=0.50$).

% =============================================================================
\section{Discussion and Limitations}
\label{sec:discussion}
% =============================================================================

Taken together, our results assemble a coherent statistical-mechanical architecture for coordinate-free emergent geometry coupled to Abelian gauge fields: (1)~$U(1)$ bipartiteness and zero discrete curvature quantize flat emergent graphs into $k=2d$ integer dimensions (Lean~4 certified); (2)~dynamical cooling freezes Kibble--Zurek topological defect loops obeying clean power-law scaling in 2D and bulk 3D; (3)~bare Wilson magnetic coupling $J_B$ continuously interpolates between zero-flux Van~Hove 3D selection (negative defect mass, $+16.7\%$ Casimir deepening) and Lieb $\pi$-flux quantum glue (positive defect mass, $-12.2\%$ Casimir repulsion, $3.5\times$ defect attraction) through an Affleck--Marston staggered chiral phase with a universal Zero-Casimir critical point; (4)~continuous $U(1)$ phases resolve topological $\mathbb{F}_2$ unsolvability ($\dim\ker C^T = 199$) in curved emergent 3D space while dynamically inducing continuum $(2+1)$D $\mathrm{QED}_3$ ($98.2\%\text{--}101.3\%$ of exact $\Pi_\perp/|q|=0.25$ at $L=16\text{--}24$, matched $95.2\%\text{--}97.6\%$ after coordinate-free Hodge projection on self-folded 2D crystals); and (5)~the Cauchy--Schwarz Hadamard bound identifies the exact minimal flat-face monogamy ($\kappa_{\mathrm{surf}}>\kappa_c^\infty=0.02095$) required to suppress over-glued $Q_4/K_{4,4}$ droplets within the connected 2D manifold sector.

Several physical limitations define clear next steps. First, our fermionic sector is quadratic (non-interacting Dirac sea); introducing four-fermion Hubbard or Yukawa interactions will test whether emergent geometry survives dynamical chiral symmetry breaking and confinement. Second, our free energy is Euclidean/static rather than real-time Lorentzian metric back-reaction; promoting $\theta_e$ from a static Born--Oppenheimer background to fluctuating Euclidean-time quantum compact-$U(1)$ / Kogut--Susskind gauge fields (directly testing Polyakov monopole confinement~\cite{Polyakov1977} on emergent crystals) and identifying cycle-blind interaction mechanisms that decompactify $C_{N/6}\square C_6$ nanotubes remain key open frontiers. Third, extending our bulk 3D crystallization ($N=216$) and continuous $U(1)$ / non-Abelian $SU(2)$ gauge relaxation to larger lattices ($N\ge 512$) will sharpen the thermodynamic exponents $\beta_{\mathrm{3D}}$ and clarify whether 3D chiral flux states order glassily or form topological spin liquids.

% =============================================================================
\begin{acknowledgments}
The author is an independent researcher with no external grant funding and thanks the developers of the open-source Python, Numba, PyTorch, and Lean~4 ecosystems.
\end{acknowledgments}

\section*{Data Availability}
The data and code that support the findings of this article are openly available in Zenodo~\cite{LebedevZenodo2026} (release \texttt{v21.11.1}, \url{https://doi.org/10.5281/zenodo.18890266}) and on GitHub (\url{https://github.com/LebedevIV/monostring-hypothesis}), including all Python/Numba/PyTorch simulation scripts, raw JSON and adjacency-matrix datasets, figure-generation scripts, and the standalone Lean~4 formalization (\texttt{EmergentSpaceTheorems.lean}).

\section*{Conflicts of Interest}
The author declares no conflicts of interest.

\section*{AI Use Disclosure}
In accordance with APS policy on the appropriate use of AI tools, the author discloses the use of Google Gemini (Gemini Pro web/AI Studio models, December 2026 release) during this study. The AI tool assisted with drafting Python simulation and plotting scripts, structuring core Lean~4 proof tactics, checking algebraic manipulations, and editing English manuscript prose. All scientific hypotheses, model definitions, simulation executions on local hardware and Kaggle GPUs, independent floating-point numerical validations, live Lean~4 kernel verifications, and final physical interpretations were directed, executed, audited, and ratified exclusively by the human author, who assumes full responsibility for the accuracy and originality of the work.

% =============================================================================
\begin{thebibliography}{99}

\bibitem{Konopka2006}
T. Konopka, F. Markopoulou, and L. Smolin, ``Quantum Graphity,'' arXiv:hep-th/0611197 (2006).

\bibitem{Konopka2008}
T. Konopka, F. Markopoulou, and S. Severini, ``Quantum Graphity: A model of emergent locality,'' Phys. Rev. D \textbf{77}, 104029 (2008).

\bibitem{Trugenberger2017}
C. A. Trugenberger, ``Combinatorial quantum gravity: geometry from random bits,'' JHEP \textbf{09} (2017) 045.

\bibitem{Kelly2019}
C. Kelly, C. A. Trugenberger, and F. Biancalana, ``Self-assembly of geometric space from random graphs,'' Class. Quantum Grav. \textbf{36}, 125012 (2019).

\bibitem{AJL2004}
J. Ambj{\o}rn, J. Jurkiewicz, and R. Loll, ``Emergence of a 4D World from Causal Quantum Gravity,'' Phys. Rev. Lett. \textbf{93}, 131301 (2004).

\bibitem{VanRaamsdonk2010}
M. Van Raamsdonk, ``Building up spacetime with quantum entanglement,'' Gen. Relativ. Gravit. \textbf{42}, 2323 (2010).

\bibitem{Maldacena2013}
J. Maldacena and L. Susskind, ``Cool horizons for entangled black holes,'' Fortschr. Phys. \textbf{61}, 781 (2013).

\bibitem{Cao2017}
C. Cao, S. M. Carroll, and S. Michalakis, ``Space from Hilbert space: Recovering geometry from bulk entanglement,'' Phys. Rev. D \textbf{95}, 024031 (2017).

\bibitem{Lieb1994}
E. H. Lieb, ``Flux Phase of the Half-Filled Band,'' Phys. Rev. Lett. \textbf{73}, 2158 (1994).

\bibitem{Affleck1988}
I. Affleck and J. B. Marston, ``Large-$n$ limit of the Heisenberg-Hubbard model: Implications for high-$T_c$ superconductors,'' Phys. Rev. B \textbf{37}, 3774 (1988).

\bibitem{Sakharov1968}
A. D. Sakharov, ``Vacuum quantum fluctuations in curved space and the theory of gravitation,'' Sov. Phys. Dokl. \textbf{12}, 1040 (1968) [Dokl. Akad. Nauk SSSR \textbf{177}, 70 (1967)].

\bibitem{Redlich1984}
A. N. Redlich, ``Parity violation and gauge noninvariance of the effective gauge field action in three dimensions,'' Phys. Rev. D \textbf{29}, 2366 (1984).

\bibitem{Pisarski1984}
R. D. Pisarski, ``Chiral-symmetry breaking in three-dimensional electrodynamics,'' Phys. Rev. D \textbf{29}, 2423 (1984).

\bibitem{Appelquist1986}
T. W. Appelquist, M. Bowick, D. Karabali, and L. C. R. Wijewardhana, ``Spontaneous chiral-symmetry breaking in three-dimensional QED,'' Phys. Rev. D \textbf{33}, 3704 (1986).

\bibitem{Wilson1974}
K. G. Wilson, ``Confinement of quarks,'' Phys. Rev. D \textbf{10}, 2445 (1974).

\bibitem{Kogut1975}
J. Kogut and L. Susskind, ``Hamiltonian formulation of Wilson's lattice gauge theories,'' Phys. Rev. D \textbf{11}, 395 (1975).

\bibitem{Kibble1976}
T. W. B. Kibble, ``Topology of cosmic domains and strings,'' J. Phys. A: Math. Gen. \textbf{9}, 1387 (1976).

\bibitem{Zurek1985}
W. H. Zurek, ``Cosmological experiments in superfluid helium?,'' Nature \textbf{317}, 505 (1985).

\bibitem{VanHove1953}
L. Van Hove, ``The Occurrence of Singularities in the Elastic Frequency Distribution of a Crystal,'' Phys. Rev. \textbf{89}, 1189 (1953).

\bibitem{Kesten1959}
H. Kesten, ``Symmetric random walks on groups,'' Trans. Am. Math. Soc. \textbf{92}, 336 (1959).

\bibitem{McKay1981}
B. D. McKay, ``The expected eigenvalue distribution of a large regular graph,'' Linear Algebra Appl. \textbf{40}, 203 (1981).

\bibitem{Lean42021}
L. de Moura and S. Ullrich, ``The Lean 4 Theorem Prover and Programming Language,'' in \emph{Automated Deduction -- CADE 28}, Lecture Notes in Artificial Intelligence, Vol. 12699 (Springer, Cham, 2021), pp. 625--635.

\bibitem{Peschel2003}
I. Peschel, ``Calculation of reduced density matrices from correlation functions,'' J. Phys. A: Math. Gen. \textbf{36}, L205 (2003).

\bibitem{CHSH1969}
J. F. Clauser, M. A. Horne, A. Shimony, and R. A. Holt, ``Proposed Experiment to Test Local Hidden-Variable Theories,'' Phys. Rev. Lett. \textbf{23}, 880 (1969).

\bibitem{CKW2000}
V. Coffman, J. Kundu, and W. K. Wootters, ``Distributed entanglement,'' Phys. Rev. A \textbf{61}, 052306 (2000).

\bibitem{Hukushima1996}
K. Hukushima and K. Nemoto, ``Exchange Monte Carlo Method and Application to Spin Glass Simulations,'' J. Phys. Soc. Jpn. \textbf{65}, 1604 (1996).

\bibitem{Christen2005}
J. A. Christen and C. Fox, ``Markov chain Monte Carlo using an approximation,'' J. Comput. Graph. Stat. \textbf{14}, 795 (2005).

\bibitem{Jackiw1976}
R. Jackiw and C. Rebbi, ``Solitons with fermion number $1/2$,'' Phys. Rev. D \textbf{13}, 3398 (1976).

\bibitem{Forman2003}
R. Forman, ``Bochner's Method for Cell Complexes and Combinatorial Ricci Curvature,'' Discrete Comput. Geom. \textbf{29}, 323 (2003).

\bibitem{Tee2021}
P. Tee and C. A. Trugenberger, ``Enhanced Forman curvature and its relation to Ollivier curvature,'' EPL \textbf{133}, 60006 (2021).

\bibitem{McClelland1971}
B. J. McClelland, ``Properties of the latent roots of a matrix: The estimation of $\pi$-electron energies,'' J. Chem. Phys. \textbf{54}, 640 (1971).

\bibitem{Koolen2003}
J. H. Koolen and V. Moulton, ``Maximal energy bipartite graphs,'' Graphs Comb. \textbf{19}, 131 (2003).

\bibitem{Huang2019}
H. Huang, ``Induced subgraphs of hypercubes and a proof of the Sensitivity Conjecture,'' Ann. Math. \textbf{190}, 949 (2019).

\bibitem{Lim2020}
L.-H. Lim, ``Hodge Laplacians on Graphs,'' SIAM Rev. \textbf{62}, 685 (2020).

\bibitem{OBrien2016}
K. O'Brien, M. Hermanns, and S. Trebst, ``Classification of gapless $\mathbb{Z}_2$ spin liquids in three-dimensional Kitaev models,'' Phys. Rev. B \textbf{93}, 085101 (2016).

\bibitem{Polyakov1977}
A. M. Polyakov, ``Quark confinement and topology of gauge theories,'' Nucl. Phys. B \textbf{120}, 429 (1977); see also Phys. Lett. B \textbf{59}, 82 (1975).

\bibitem{LebedevZenodo2026}
I. V. Lebedev, ``The Monostring Hypothesis Repository (v21.11.1): Simulation Code, Dual-GPU Datasets, and Lean 4 Formal Proofs,'' Zenodo, \url{https://doi.org/10.5281/zenodo.18890266} (2026).

\end{thebibliography}

\end{document}
"""


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    tex_path = os.path.join(OUT_DIR, TEX_NAME)

    # Hygiene assertions before writing
    assert "\t" not in TEX_BODY, "Tab leak detected in TEX_BODY!"
    assert "**" not in TEX_BODY, "Leaked Markdown '**' detected in TEX_BODY!"

    # Check \bibitem vs \cite completeness
    bibkeys = re.findall(r"\\bibitem\{([^}]+)\}", TEX_BODY)
    cited = set()
    for grp in re.findall(r"\\cite\{([^}]+)\}", TEX_BODY):
        for k in grp.split(","):
            cited.add(k.strip())
    uncited = [k for k in bibkeys if k not in cited]
    undefined = [k for k in cited if k not in set(bibkeys)]
    assert not uncited, f"Uncited bibitems: {uncited}"
    assert not undefined, f"Undefined citations: {undefined}"

    # Check \label vs \ref completeness
    labels = set(re.findall(r"\\label\{([^}]+)\}", TEX_BODY))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", TEX_BODY))
    missing_lbl = [r for r in refs if r not in labels]
    assert not missing_lbl, f"Missing labels for refs: {missing_lbl}"

    with open(tex_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(TEX_BODY.lstrip("\n"))

    # Copy all 7 vector PDF figures & build source zip
    zip_path = os.path.join(OUT_DIR, ZIP_NAME)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(tex_path, arcname=TEX_NAME)
        for dst_name, src_path in FIG_MAP:
            assert os.path.exists(src_path), f"Missing figure: {src_path}"
            dst_path = os.path.join(OUT_DIR, dst_name)
            shutil.copy2(src_path, dst_path)
            zf.write(dst_path, arcname=dst_name)

    sz_kb = os.path.getsize(zip_path) / 1024.0
    print(f"[PASS] Wrote {tex_path} ({len(TEX_BODY)} chars, 0 tabs, 0 leaked '**')")
    print(f"[PASS] Citations: {len(bibkeys)}/{len(bibkeys)} bibitems cited, 0 undefined, 0 broken refs.")
    print(f"[PASS] Copied 7 vector PDFs -> bundled {zip_path} ({sz_kb:.1f} KB)")


if __name__ == "__main__":
    main()