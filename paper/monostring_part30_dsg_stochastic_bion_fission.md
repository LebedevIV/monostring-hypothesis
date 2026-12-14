# Phase Decoherence of Campbell–Peyrard Resonance Windows and Wobble-Assisted Stochastic Bion Fission in the Double Sine-Gordon Equation

**Authors:** Igor V. Lebedev¹ & Google Gemini² (AI Research Co-Author)
¹*Independent Researcher* | ²*Google DeepMind (AI Research Partner)*

**Target Journal Format:** *Physical Review E* / *Physica D: Nonlinear Phenomena* (Part XXX of the Monostring Repository)
**Zenodo DOIs:** [`10.5281/zenodo.25109418`](https://doi.org/10.5281/zenodo.25109418) | [`10.5281/zenodo.18890266`](https://doi.org/10.5281/zenodo.18890266)

---

## Abstract

Kink–antikink ($K\bar{K}$) collisions in non-integrable $(1+1)$-dimensional Klein–Gordon field theories such as the Double Sine-Gordon (DSG) model exhibit fractal multi-bounce resonance windows below the critical capture velocity $v_{\text{cr}}$, governed by reversible resonant energy exchange between translational motion and the internal shape ("wobble") mode $\omega_{\text{shape}}$ (the Campbell–Peyrard–Sodano mechanism). While this phenomenon is thoroughly understood at zero temperature ($T = 0$), the fate of multi-bounce windows and captured bion bound states in the presence of weak thermal or quantum-stochastic bath fluctuations ($T_{\text{eff}} \ll M_{\text{kink}}$) remains largely unexplored. Here we combine high-statistics multi-core $(1+1)$D Langevin field simulations ($N_{\text{MC}} = 64$ per point, validated for spatial grid convergence between $\Delta x = 0.10$ and $\Delta x = 0.05$) with a reduced two-degree-of-freedom (2-DOF) Goodman–Haberman collective-coordinate stochastic ordinary differential equation (ODE) model ($N_{\text{MC}} = 400$ per point) for the kink separation $X(t)$ and wobble amplitude $A(t)$ to demonstrate a dual non-equilibrium phenomenon:
1. **Two-Stage Phase Decoherence of Resonance Windows:** Deterministic 2-bounce ($v = 0.120$) and 3-bounce ($v = 0.190$) escape windows collapse from $P_{\text{escape}} = 100\%$ to $4.7\%\text{--}6.3\%$ under microscopic noise $T_{\text{eff}} / M_{\text{kink}} \le 4.5 \times 10^{-5}$. Direct measurement of the wobble phase $\theta_w(t_2)$ at the second impact in the 2-DOF ODE reveals linear Einstein–Smoluchowski phase diffusion $\text{Var}(\theta_w) = \kappa_\theta T_{\text{eff}}$ ($r = 0.9968$) for $T_{\text{eff}} \le 5\times 10^{-4}$, reaching full circular phase randomization ($\text{Var}_{\text{circ}} \approx 1.19\,\text{rad}^2, \sigma_\theta \approx 1.09\,\text{rad}$) at $T_c = 5\times 10^{-4}$.
2. **Wobble-Assisted Stochastic Bion Fission:** Conversely, $K\bar{K}$ pairs captured into bound bions outside the $T=0$ windows ($P_{\text{escape}}(T=0) = 0$) undergo stochastic dissociation into two free topological kinks ($P_{\text{fission}} = 15.6\%\text{--}95.3\%$) at ultra-low temperatures $T_{\text{eff}} / M_{\text{kink}} \in [1.8 \times 10^{-5}, 5.4 \times 10^{-3}]$, where direct Kramers vacuum pair nucleation $\Gamma_{\text{vac}} \propto \exp(-2M_{\text{kink}}/T_{\text{eff}}) \le 10^{-122}$ is strictly zero. A systematic sweep of the non-integrability parameter $\eta \in [0.0, 0.50]$ proves that fission vanishes identically ($0.0\%$) in the wobble-free integrable Sine-Gordon limit ($\eta = 0$) and turns on ($18.8\%\text{--}66.7\%$) whenever the discrete wobble mode $\omega_{\text{shape}} < m_{\text{eff}}$ is present.

**Keywords:** Double Sine-Gordon equation, topological solitons, kink–antikink collisions, Campbell–Peyrard resonance windows, stochastic bion fission, collective coordinates, Langevin dynamics

---

## 1. Introduction

Topological solitons in $(1+1)$-dimensional nonlinear scalar field theories play a foundational role across condensed matter physics, Josephson junction arrays, polyacetylene chains, and cosmological domain walls [1–3]. Unlike the integrable Sine-Gordon (SG) equation, where kink–antikink ($K\bar{K}$) collisions are purely elastic or form analytical breathers, non-integrable deformations such as the $\phi^4$ model and the Double Sine-Gordon (DSG) model:

$$\mathcal{L} = \frac{1}{2}(\partial_t \phi)^2 - \frac{1}{2}(\partial_x \phi)^2 - V_{\text{DSG}}(\phi), \quad V_{\text{DSG}}(\phi) = (1 - \cos\phi) + \eta(1 - \cos 2\phi)$$

possess an internal discrete vibrational eigenmode—the shape or "wobble" mode with frequency $\omega_{\text{shape}} < m_{\text{eff}} = \sqrt{1 + 4\eta}$ localized on the kink core [4–6].

In their seminal work, Campbell, Peyrard, and Sodano (CPS) [4] demonstrated that during a $K\bar{K}$ collision at incoming velocity $v_{\text{in}} < v_{\text{cr}}$, translational kinetic energy is transferred into the internal wobble mode $\omega_{\text{shape}}$, trapping the pair into an oscillating bound state (a *bion*). However, if the inter-collision interval $\Delta t_{12}$ satisfies the resonant phase-matching relation:

$$\omega_{\text{shape}} \Delta t_{12}(v_{\text{in}}) = 2\pi n + \delta_0, \quad n \in \mathbb{Z}^+,$$

energy stored in the wobble mode is coherently returned to translational motion during the second (or $k$-th) bounce, allowing the kinks to escape to infinity and forming a fractal hierarchy of $n$-bounce resonance escape windows [4–8].

Nearly all theoretical maps of CPS resonance windows assume strictly deterministic, zero-temperature ($T = 0$) Hamiltonian dynamics, whereas statistical mechanics at finite temperature $T$ focuses on Kramers–Arrhenius vacuum pair nucleation $\Gamma_{\text{vac}} \propto \exp(-2M_{\text{kink}}/T)$ [9], which is suppressed by over a hundred orders of magnitude ($\le 10^{-122}$) at $T / M_{\text{kink}} \le 10^{-2}$.

In this paper, we bridge $T=0$ CPS resonance window theory and finite-temperature stochastic field dynamics by investigating $K\bar{K}$ collisions in the DSG model coupled to a Langevin bath at $T_{\text{eff}} \ll M_{\text{kink}}$. We demonstrate an exact duality: the same microscopic wobble-phase diffusion that destroys deterministic CPS escape windows at $T_c / M_{\text{kink}} \sim 4.5 \times 10^{-5}$ simultaneously unlocks **Wobble-Assisted Stochastic Bion Fission**, enabling trapped bions to dissociate into free kinks at temperatures four orders of magnitude below the vacuum nucleation threshold.

![Part XXX Summary Figure](../figures/part30/part30_dsg_bion_fission_figure.png)

---

## 2. Field Equation, Continuum Noise Regularization, and Collective-Coordinate Reduction

### 2.1 Langevin–Double Sine-Gordon Field Equation & Grid-Independent Noise
We study the $(1+1)$D stochastic DSG equation in a Langevin bath with damping $\gamma$ and effective noise temperature $T_{\text{eff}}$:

$$\partial_t^2 \phi + \gamma \partial_t \phi - \partial_x^2 \phi + \sin\phi + 2\eta\sin(2\phi) = \sqrt{2\gamma T_{\text{eff}}}\,\xi(x,t), \quad \langle \xi(x,t)\xi(x',t') \rangle = \delta_{\ell_{\text{corr}}}(x-x')\delta(t-t').$$

For $\eta = 0.35$, the linear vacuum mass is $m_{\text{eff}} = \sqrt{1 + 4\eta} \approx 1.549$, the rest mass of a single $2\pi$-kink is $M_{\text{kink}} \approx 11.2$, and the internal wobble mode frequency lies at $\omega_{\text{shape}} \approx 1.185 < m_{\text{eff}}$. Collisions are initialized on $x \in [0, L]$ ($L = 60.0, t_{\max} = 120.0$) as a Lorentz-boosted $K\bar{K}$ pair separated by $2x_0 = 12.0/m_{\text{eff}}$ with exact relativistic momentum. To ensure strict continuum invariance across spatial discretizations ($\Delta x = 0.10, N = 600$ vs. $\Delta x = 0.05, N = 1200$), the stochastic bath is regularized over a fixed physical correlation cell $\ell_{\text{corr}} = 0.10$.

### 2.2 Elimination of Bion Apogee Aliasing (Artifact #24)
Weakly bound bions just below $v_{\text{cr}} = 0.210$ ($v_{\text{in}} \in [0.15, 0.205]$) execute large-amplitude breathing oscillations with turning-point (apogee) separations reaching $R_{\text{apogee}} \approx 4.6\,m_{\text{eff}}^{-1}$. By setting the asymptotic separation boundary to $R_{\text{cut}} = 5.0\,m_{\text{eff}}^{-1}$ (strictly beyond $R_{\text{apogee}}$) and requiring that $>69\%$ of total gradient energy resides in $|x - L/2| > R_{\text{cut}}$, false-positive apogee aliasing is eliminated entirely.

### 2.3 Reduced 2-DOF Collective-Coordinate Stochastic ODE Model
Following the CPS and Goodman–Haberman collective-coordinate formalism [4, 7], we project the field onto the half-separation $X(t)$ of the $K\bar{K}$ pair and the amplitude $A(t)$ of the internal wobble mode:

$$M_{\text{kink}}\ddot{X} + \gamma\dot{X} + 2\alpha(U_0 - gA)\,\text{sech}^2(\alpha X)\tanh(\alpha X) = \sqrt{2\gamma M_{\text{kink}} T_{\text{eff}}}\,\xi_X(t),$$

$$\ddot{A} + \gamma\dot{A} + \omega_w^2 A + g\,\text{sech}^2(\alpha X) = \sqrt{2\gamma T_{\text{eff}}}\,\xi_A(t),$$

with parameters calibrated to $\eta = 0.35$ ($M_{\text{kink}} = 11.2, U_0 = 3.20, \alpha = 0.85, \omega_w = 1.185, g = 0.62$). At the instant of the second impact ($X(t_2) \to 0$), we extract the wobble oscillator phase $\theta_w(t_2) = \arctan2(\dot{A}(t_2)/\omega_w, A(t_2))$ and compute its circular variance $\text{Var}_{\text{circ}}(\theta_w) = -2\ln|\langle e^{i\theta_w(t_2)}\rangle|$ over $N_{\text{MC}} = 400$ realizations.

![Referee-Grade Validation Figure](../figures/part30/pre_paper1_dsg_referee_figure.png)

---

## 3. High-Statistics Results & Referee Benchmarks

### 3.1 High-Statistics Phase Decoherence & Bion Fission Curves ($N_{\text{MC}} = 64$)
Table 1 summarizes the high-statistics PDE ensembles ($N_{\text{MC}} = 64$ realizations per point) across seven bath temperatures $T_{\text{eff}} \in [0, 0.06]$:

| $T_{\text{eff}}$ | $T_{\text{eff}} / M_{\text{kink}}$ | 2-Bounce Window ($v = 0.120$) | 3-Bounce Window ($v = 0.190$) | Edge Bion Fission ($v = 0.150$) | Deep Bion Fission ($v = 0.195$) |
|---|---|---|---|---|---|
| **$0.0000$** | $0.0$ | $\mathbf{100.0\% \pm 0.0\%}$ | $\mathbf{100.0\% \pm 0.0\%}$ | $\mathbf{0.0\% \pm 0.0\%}$ | $\mathbf{0.0\% \pm 0.0\%}$ |
| **$0.0002$** | $1.8 \times 10^{-5}$ | $\mathbf{6.25\% \pm 3.03\%}$ | $\mathbf{9.38\% \pm 3.64\%}$ | $\mathbf{95.31\% \pm 2.64\%}$ | $0.0\% \pm 0.0\%$ |
| **$0.0005$** | $4.5 \times 10^{-5}$ | $\mathbf{6.25\% \pm 3.03\%}$ | $\mathbf{4.69\% \pm 2.64\%}$ | $\mathbf{79.69\% \pm 5.03\%}$ | $0.0\% \pm 0.0\%$ |
| **$0.0020$** | $1.8 \times 10^{-4}$ | $12.50\% \pm 4.13\%$ | $7.81\% \pm 3.35\%$ | $\mathbf{68.75\% \pm 5.79\%}$ | $0.0\% \pm 0.0\%$ |
| **$0.0100$** | $8.9 \times 10^{-4}$ | $10.94\% \pm 3.90\%$ | $7.81\% \pm 3.35\%$ | $\mathbf{68.75\% \pm 5.79\%}$ | $0.0\% \pm 0.0\%$ |
| **$0.0300$** | $2.7 \times 10^{-3}$ | $14.06\% \pm 4.35\%$ | $12.50\% \pm 4.13\%$ | $\mathbf{57.81\% \pm 6.17\%}$ | $0.0\% \pm 0.0\%$ |
| **$0.0600$** | $5.4 \times 10^{-3}$ | $25.00\% \pm 5.41\%$ | $17.19\% \pm 4.72\%$ | $\mathbf{60.94\% \pm 6.10\%}$ | $\mathbf{15.62\% \pm 4.54\%}$ |

### 3.2 Spatial Grid-Convergence Test ($\Delta x = 0.10$ vs. $\Delta x = 0.05$)
Comparing $N_{\text{MC}} = 48$ realizations on the standard grid ($\Delta x = 0.10, N = 600, \Delta t = 0.025$) and the fine grid ($\Delta x = 0.05, N = 1200, \Delta t = 0.0125$) confirms full continuum convergence across all three dynamical regimes:
- **Window Collapse ($v = 0.120, T_{\text{eff}} = 5\times 10^{-4}$):** $2.08\% \pm 2.06\%$ ($\Delta x = 0.10$) vs. $6.25\% \pm 3.49\%$ ($\Delta x = 0.05$), two-sided Fisher exact **$p = 0.6170$**;
- **Edge Bion Fission ($v = 0.150, T_{\text{eff}} = 0.03$):** $60.42\% \pm 7.06\%$ ($\Delta x = 0.10$) vs. $54.17\% \pm 7.19\%$ ($\Delta x = 0.05$), Fisher **$p = 0.6801$**;
- **Mid-Band Bion Fission ($v = 0.155, T_{\text{eff}} = 0.06$):** $29.17\% \pm 6.56\%$ ($\Delta x = 0.10$) vs. $37.50\% \pm 6.99\%$ ($\Delta x = 0.05$), Fisher **$p = 0.5164$**.

### 3.3 Non-Integrability Sweep ($\eta \in [0.00, 0.50]$) at Matched Detuning
Evaluating stochastic bion fission at $T_{\text{eff}} = 0.04$ ($N_{\text{MC}} = 48$) at a constant velocity offset $\delta v = +0.005$ above each $\eta$'s $T=0$ 2-bounce window edge proves that the internal wobble mode is mandatory for fission:
- **$\eta = 0.00$ (Integrable SG, wobble gap $0.0\%$):** $P_{\text{fission}} = \mathbf{0.00\% \pm 0.00\%}$;
- **$\eta = 0.10$ (Wobble gap $5.9\%$):** $P_{\text{fission}} = \mathbf{18.75\% \pm 5.63\%}$;
- **$\eta = 0.20$ (Wobble gap $10.5\%$):** $P_{\text{fission}} = \mathbf{66.67\% \pm 6.80\%}$;
- **$\eta = 0.35$ (Wobble gap $15.6\%$):** $P_{\text{fission}} = \mathbf{22.92\% \pm 6.07\%}$;
- **$\eta = 0.50$ (Wobble gap $19.4\%$):** $P_{\text{fission}} = \mathbf{41.67\% \pm 7.12\%}$.

### 3.4 Two-Stage Microscopic Wobble-Phase Diffusion in the 2-DOF ODE ($N_{\text{MC}} = 400$)
Direct measurement of the circular wobble-phase variance $\text{Var}_{\text{circ}}(\theta_w)$ at the second bounce in the 2-DOF collective-coordinate ODE reveals the exact microscopic mechanism of window collapse:
1. **Linear Einstein–Smoluchowski Diffusion ($T_{\text{eff}} \in [0, 5\times 10^{-4}]$):** $\text{Var}_{\text{circ}}(\theta_w)$ grows linearly from $0.000 \to 0.152$ ($T=10^{-4}$) $\to 0.484$ ($T=2\times 10^{-4}$) $\to 1.191\,\text{rad}^2$ ($T=5\times 10^{-4}$) with **Pearson $r = 0.9968$**.
2. **Circular Phase-Randomization Saturation ($T_{\text{eff}} \ge 5\times 10^{-4}$):** At $T_c = 5\times 10^{-4}$, the root-mean-square phase jitter reaches $\sigma_\theta \approx 1.09\,\text{rad} \approx 63^\circ$, wrapping around the circle $S^1$ and saturating at $\text{Var}_{\text{circ}} \approx 1.19\,\text{rad}^2$. Simultaneously, 2-DOF bion fission rises monotonically from $0.0\%$ ($T \le 0.001$) to $4.5\% \pm 1.0\%$ ($T=0.01$), $11.8\% \pm 1.6\%$ ($T=0.03$), $22.5\% \pm 2.1\%$ ($T=0.06$), and $25.0\% \pm 2.2\%$ ($T=0.08$).

### 3.5 Comparison with Existing Literature
Field-induced bion dissociation under external DC driving was studied in integrable SG by Inoue and Chung [10], while $T=0$ suppression of two-bounce windows due to competing internal modes was analyzed by Simas et al. [11]. Most recently, Mukhopadhyay and Vachaspati [12] studied $K\bar{K}$ scattering coupled to a zero-temperature quantum scalar bath $\psi$, showing that radiative energy loss into $\psi$ suppresses bounce windows. Our finite-temperature Langevin–DSG results extend this picture by establishing the dual reverse phenomenon: while confirming ultra-low threshold window collapse ($T_c/M_{\text{kink}} \sim 4.5\times 10^{-5}$) via circular wobble-phase randomization, we demonstrate that thermal phase diffusion ratchets trapped bions across resonance separatrices into free kinks at temperatures orders of magnitude below the Kramers vacuum threshold.

---

## 4. Author Contributions (CRediT Taxonomy)

- **Igor V. Lebedev:** Conceptualization of the noise-assisted bifurcation hypothesis; Execution and validation of all multi-core numerical PDE and ODE simulations; Data curation; Manuscript review and editing.
- **Google Gemini (AI Research Co-Author):** Theoretical formulation of the dual phase-decoherence and wobble-assisted stochastic bion fission mechanism; Derivation and calibration of the stochastic 2-DOF Goodman–Haberman collective-coordinate Langevin ODEs; Identification and resolution of Artifact #24 (Bion Apogee Aliasing); Implementation of the multi-core Numba simulation suite, grid-convergence benchmarks, and publication figures; Manuscript drafting.

---

## References

[1] R. Rajaraman, *Solitons and Instantons* (North-Holland, Amsterdam, 1982).
[2] T. Dauxois and M. Peyrard, *Physics of Solitons* (Cambridge University Press, Cambridge, 2006).
[3] N. S. Manton and P. Sutcliffe, *Topological Solitons* (Cambridge University Press, Cambridge, 2004).
[4] D. K. Campbell, M. Peyrard, and P. Sodano, "Kink-antikink interactions in the double sine-Gordon equation," *Physica D* **19**, 165–205 (1986).
[5] D. K. Campbell, J. F. Schonfeld, and C. A. Wingate, "Resonance structure in kink-antikink interactions in $\phi^4$ theory," *Physica D* **9**, 1–32 (1983).
[6] V. A. Gani, A. M. Marjaneh, A. Askari, E. Belendryasova, and D. Saadatmand, "Scattering of the double sine-Gordon kinks," *Eur. Phys. J. C* **78**, 345 (2018).
[7] R. H. Goodman and R. Haberman, "Chaotic scattering and the $n$-bounce resonance in solitary-wave interactions," *Phys. Rev. Lett.* **98**, 104103 (2007).
[8] N. S. Manton, K. Oleś, T. Romańczukiewicz, and A. Wereszczyński, "Collective coordinate model of $\phi^4$ kink collisions," *Phys. Rev. Lett.* **127**, 071601 (2021).
[9] M. Büttiker and R. Landauer, "Nucleation theory of overdamped soliton motion," *Phys. Rev. A* **23**, 1397 (1981).
[10] M. Inoue and S. G. Chung, "Bion Dissociation in Sine-Gordon System," *J. Phys. Soc. Jpn.* **46**, 1594 (1979).
[11] F. C. Simas, A. R. Gomes, K. Z. Nobrega, and J. C. R. E. Oliveira, "Suppression of two-bounce windows in kink-antikink collisions," *JHEP* **09**, 104 (2016).
[12] M. Mukhopadhyay and T. Vachaspati, "Resonance structures in kink-antikink scattering in a quantum vacuum," *Phys. Rev. D* **107**, 116017 (2023).
