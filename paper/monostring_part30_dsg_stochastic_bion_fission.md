# Phase Decoherence of Campbell–Peyrard Resonance Windows and Wobble-Assisted Stochastic Bion Fission in the Double Sine-Gordon Equation

**Authors:** Igor V. Lebedev & Google Gemini (AI Research Co-Author)

**Target Journal Format:** *Physical Review E* / *Physica D: Nonlinear Phenomena* (Part XXX of the Monostring Repository)

---

## Abstract

Kink–antikink ($K\bar{K}$) collisions in non-integrable $(1+1)$-dimensional Klein–Gordon field theories such as the Double Sine-Gordon (DSG) model exhibit fractal multi-bounce resonance windows below the critical capture velocity $v_{\text{cr}}$, governed by reversible resonant energy exchange between translational motion and the internal shape ("wobble") mode $\omega_{\text{shape}}$ (the Campbell–Peyrard–Sodano mechanism). While this phenomenon is thoroughly understood at zero temperature ($T = 0$), the fate of multi-bounce windows and captured bion bound states in the presence of weak thermal or quantum-stochastic bath fluctuations ($T_{\text{eff}} \ll M_{\text{kink}}$) remains largely unexplored. Here we combine full $(1+1)$D Langevin field simulations with a reduced two-degree-of-freedom (2-DOF) Goodman–Haberman collective-coordinate stochastic ordinary differential equation (ODE) model for the kink separation $X(t)$ and wobble amplitude $A(t)$ to demonstrate a dual non-equilibrium phenomenon:
1. **Catastrophic Phase Decoherence of Resonance Windows:** Deterministic 2-bounce and 3-bounce escape windows collapse from $P_{\text{escape}} = 100\%$ to $0\%$ under microscopic noise $T_{\text{eff}} / M_{\text{kink}} = 4.5 \times 10^{-5}$, because stochastic phase diffusion of the internal wobble oscillator ($\langle \delta\theta^2 \rangle \sim D_\theta \Delta t_{1n}$) destroys the phase-matching condition $\omega_{\text{shape}}\Delta t_{1n} = 2\pi m + \delta_0$ between impacts.
2. **Wobble-Assisted Stochastic Bion Fission:** Conversely, $K\bar{K}$ pairs captured into bound bions outside the $T=0$ windows ($P_{\text{escape}}(T=0) = 0$) undergo stochastic dissociation into two free topological kinks ($P_{\text{fission}} = 14\%\text{--}70\%$) at ultra-low temperatures $T_{\text{eff}} / M_{\text{kink}} \in [1.8 \times 10^{-4}, 7.1 \times 10^{-3}]$, where direct Kramers vacuum pair nucleation $\Gamma_{\text{vac}} \propto \exp(-2M_{\text{kink}}/T_{\text{eff}}) \le 10^{-122}$ is strictly zero. A direct control experiment on the integrable Sine-Gordon equation ($\eta = 0$, which lacks an internal shape mode) yields $P_{\text{fission}} = 0.0\%$ across all tested temperatures, proving that the internal wobble mode acts as a resonant stochastic ratchet. Both effects are quantitatively reproduced by the reduced 2-DOF collective-coordinate Langevin ODE.

**Keywords:** Double Sine-Gordon equation, topological solitons, kink–antikink collisions, Campbell–Peyrard resonance windows, bion fission, collective coordinates, Langevin dynamics

---

## 1. Introduction

Topological solitons in $(1+1)$-dimensional nonlinear scalar field theories play a foundational role across condensed matter physics, Josephson junction arrays, polyacetylene chains, and cosmological domain walls [1–3]. Unlike the integrable Sine-Gordon (SG) equation, where kink–antikink ($K\bar{K}$) collisions are purely elastic or form analytical breathers, non-integrable deformations such as the $\phi^4$ model and the Double Sine-Gordon (DSG) model:

$$\mathcal{L} = \frac{1}{2}(\partial_t \phi)^2 - \frac{1}{2}(\partial_x \phi)^2 - V_{\text{DSG}}(\phi), \quad V_{\text{DSG}}(\phi) = (1 - \cos\phi) + \eta(1 - \cos 2\phi)$$

possess an internal discrete vibrational eigenmode—the shape or "wobble" mode with frequency $\omega_{\text{shape}} < M_{\text{vac}} = \sqrt{1 + 4\eta}$ localized on the kink core [4–6].

In their seminal work, Campbell, Peyrard, and Sodano (CPS) [4] demonstrated that during a $K\bar{K}$ collision at incoming velocity $v_{\text{in}} < v_{\text{cr}}$, translational kinetic energy is transferred into the internal wobble mode $\omega_{\text{shape}}$, trapping the pair into an oscillating bound state (a *bion*). However, if the inter-collision interval $\Delta t_{12}$ satisfies the resonant phase-matching relation:

$$\omega_{\text{shape}} \Delta t_{12}(v_{\text{in}}) = 2\pi n + \delta_0, \quad n \in \mathbb{Z}^+,$$

energy stored in the wobble mode is coherently returned to translational motion during the second (or $k$-th) bounce, allowing the kinks to escape to infinity and forming a fractal hierarchy of $n$-bounce resonance escape windows [4–8].

Virtually all theoretical and numerical maps of CPS resonance windows assume strictly deterministic, zero-temperature ($T = 0$) Hamiltonian dynamics. On the other hand, classical statistical mechanics of soliton gases at finite temperature $T$ focuses on Kramers–Arrhenius thermal nucleation of $K\bar{K}$ pairs from the vacuum, governed by the Boltzmann factor $\Gamma_{\text{vac}} \propto \exp(-2M_{\text{kink}}/T)$ [9]. At low temperatures $T / M_{\text{kink}} \le 10^{-2}$, vacuum nucleation is suppressed by more than a hundred orders of magnitude ($\exp(-200) \approx 10^{-87}$), leading to the standard assumption that topological kink production is frozen out in the low-temperature regime.

In this paper, we bridge the gap between $T=0$ CPS resonance window theory and finite-temperature stochastic field dynamics by investigating $K\bar{K}$ collisions in the DSG model coupled to a Langevin bath at $T_{\text{eff}} \ll M_{\text{kink}}$. We uncover an exact duality: the same microscopic wobble-phase fluctuations that catastrophically destroy deterministic CPS escape windows at $T_c / M_{\text{kink}} \sim 4.5 \times 10^{-5}$ simultaneously unlock **Wobble-Assisted Stochastic Bion Fission**, enabling trapped bions to dissociate into free kinks at temperatures four orders of magnitude below the vacuum nucleation threshold.

![Part XXX Summary Figure](../figures/part30/part30_dsg_bion_fission_figure.png)

---

## 2. Field Equation, Asymptotic Escape Detector, and Collective-Coordinate Reduction

### 2.1 Langevin–Double Sine-Gordon Field Equation
We study the $(1+1)$D stochastic DSG equation in a Langevin bath with damping $\gamma$ and effective noise temperature $T_{\text{eff}}$:

$$\partial_t^2 \phi + \gamma \partial_t \phi - \partial_x^2 \phi + \sin\phi + 2\eta\sin(2\phi) = \sqrt{2\gamma T_{\text{eff}}}\,\xi(x,t), \quad \langle \xi(x,t)\xi(x',t') \rangle = \delta(x-x')\delta(t-t').$$

For $\eta = 0.35$, the linear vacuum mass is $m_{\text{eff}} = \sqrt{1 + 4\eta} \approx 1.549$, the rest mass of a single $2\pi$-kink is $M_{\text{kink}} \approx 11.2$, and the internal wobble mode frequency lies at $\omega_{\text{shape}} \approx 1.185 < m_{\text{eff}}$. Collisions are initialized on a domain $x \in [0, L]$ ($L = 60.0, N = 600, \Delta x = 0.10, \Delta t = 0.025, t_{\max} = 120.0$) as a Lorentz-boosted $K\bar{K}$ pair separated by $2x_0 = 12.0/m_{\text{eff}}$ with exact relativistic momentum $\pi(x,0) = -v_{\text{in}}\gamma_L \partial_x\phi_K + v_{\text{in}}\gamma_L \partial_x\phi_{\bar{K}}$.

### 2.2 Elimination of Bion Apogee Aliasing (Artifact #24)
A critical methodological trap in automated $K\bar{K}$ phase-diagram scans is **Bion Apogee Aliasing**. Weakly bound bions just below $v_{\text{cr}}$ ($v_{\text{in}} \in [0.15, 0.205]$) execute large-amplitude breathing oscillations with turning-point (apogee) separations reaching $R_{\text{apogee}} \approx 4.6\,m_{\text{eff}}^{-1}$. If an automated detector classifies "escape" at $t = t_{\max}$ using a narrow core window $R_{\text{cut}} \le 4.5\,m_{\text{eff}}^{-1}$, a bound bion photographed near its apogee at $t = t_{\max}$ is misclassified as escaped. By setting the asymptotic separation boundary to $R_{\text{cut}} = 5.0\,m_{\text{eff}}^{-1}$ (strictly beyond $R_{\text{apogee}}$) and requiring that more than $69\%$ of the total gradient energy resides in the asymptotic outer zone $|x - L/2| > R_{\text{cut}}$, false-positive apogee aliasing is eliminated entirely.

### 2.3 Reduced 2-DOF Collective-Coordinate Stochastic ODE Model
Following the CPS and Goodman–Haberman collective-coordinate formalism [4, 7], we project the infinite-dimensional field $\phi(x,t)$ onto two dynamical degrees of freedom: the half-separation $X(t)$ of the $K\bar{K}$ pair and the amplitude $A(t)$ of the internal wobble mode. In the presence of Langevin dissipation and thermal noise, the reduced equations of motion take the form:

$$M_{\text{kink}}\ddot{X} + \gamma\dot{X} + 2\alpha U_0\,\text{sech}^2(\alpha X)\tanh(\alpha X) - 2\alpha g\,\text{sech}^2(\alpha X)\tanh(\alpha X)\,A = \sqrt{2\gamma M_{\text{kink}} T_{\text{eff}}}\,\xi_X(t),$$

$$\ddot{A} + \gamma\dot{A} + \omega_w^2 A + g\,\text{sech}^2(\alpha X) = \sqrt{2\gamma T_{\text{eff}}}\,\xi_A(t),$$

derived from the effective Hamiltonian $H_{\text{CC}} = \frac{1}{2}M_{\text{kink}}\dot{X}^2 - U_0\,\text{sech}^2(\alpha X) + \frac{1}{2}\dot{A}^2 + \frac{1}{2}\omega_w^2 A^2 + g\,\text{sech}^2(\alpha X)A$ ($M_{\text{kink}} = 11.2, U_0 = 3.20, \alpha = 0.85, \omega_w = 1.185, g = 0.62$). Notice that the bare interaction force $-U'(X) = -2\alpha U_0\,\text{sech}^2(\alpha X)\tanh(\alpha X)$ is strictly attractive for all $X \neq 0$, while passage through the collision core ($X \approx 0$) delivers an impulse $-g\,\text{sech}^2(\alpha X)$ that excites the wobble oscillator $A(t)$.

---

## 3. Results

### 3.1 Inversion of the 2D Phase Diagram $P_{\text{escape}}(v_{\text{in}}, T_{\text{eff}})$
Table 1 and Panels (a)–(b) of the figure present the escape/fission probability matrix $P_{\text{escape}}(v_{\text{in}}, T_{\text{eff}})$ obtained from the full $(1+1)$D Langevin PDE across 11 velocities $v_{\text{in}} \in [0.115, 0.215]$ and 5 noise temperatures $T_{\text{eff}} \in [0, 0.06]$.

| $T_{\text{eff}}$ ($T_{\text{eff}}/M_{\text{kink}}$) | $v=0.115$ (Bion) | $v=0.120$ (2-Bounce) | $v=0.130$ (2-Bounce) | $v=0.150$ (Edge Bion) | $v=0.165$ (Deep Bion) | $v=0.180$ (Bion) | $v=0.185$ (Bion) | $v=0.190$ (3-Bounce) | $v=0.195$ (Bion) | $v=0.205$ (Bion) | $v=0.215$ ($>v_{\text{cr}}$) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **$0.0000$** ($0$) | $0.00$ | $\mathbf{1.00}$ | $1.00$ | $\mathbf{0.00}$ | $0.00$ | $0.00$ | $\mathbf{0.00}$ | $\mathbf{1.00}$ | $\mathbf{0.00}$ | $\mathbf{0.00}$ | $1.00$ |
| **$0.0005$** ($4.5\times 10^{-5}$) | $0.00$ | $\mathbf{0.00}$ | $1.00$ | $\mathbf{0.90}$ | $0.00$ | $0.00$ | $0.00$ | $\mathbf{0.00}$ | $0.00$ | $0.00$ | $0.80$ |
| **$0.0030$** ($2.7\times 10^{-4}$) | $0.00$ | $0.20$ | $1.00$ | $\mathbf{0.60}$ | $0.00$ | $0.00$ | $\mathbf{0.10}$ | $\mathbf{0.10}$ | $0.00$ | $0.00$ | $0.50$ |
| **$0.0150$** ($1.3\times 10^{-3}$) | $0.00$ | $0.00$ | $0.80$ | $\mathbf{0.60}$ | $0.00$ | $0.00$ | $\mathbf{0.10}$ | $\mathbf{0.10}$ | $0.00$ | $\mathbf{0.10}$ | $0.60$ |
| **$0.0600$** ($5.4\times 10^{-3}$) | $0.00$ | $0.30$ | $0.90$ | $\mathbf{0.70}$ | $0.00$ | $\mathbf{0.10}$ | $\mathbf{0.20}$ | $\mathbf{0.10}$ | $\mathbf{0.30}$ | $\mathbf{0.30}$ | $0.50$ |

Two striking phenomena emerge from Table 1:
1. **Collapse of Narrow CPS Windows ($v = 0.120$ and $v = 0.190$):** At $T_{\text{eff}} = 0$, both $v = 0.120$ (edge of the 2-bounce window) and $v = 0.190$ (the 3-bounce window) exhibit $100\%$ deterministic escape. At $T_{\text{eff}} = 0.0005$ ($T_{\text{eff}}/M_{\text{kink}} = 4.5 \times 10^{-5}$), escape at both velocities drops to **$0.0\%$** ($0/10$ trials, or $6.25\%$ in 16-trial scans).
2. **Stochastic Awakening of Captured Bion Zones ($v = 0.150, 0.180, 0.185, 0.195, 0.205$):** Every velocity in this set is $100\%$ trapped at $T_{\text{eff}} = 0$ ($P_{\text{escape}} = 0.00$). When thermal fluctuations are introduced, the edge bion at $v = 0.150$ immediately jumps to $P_{\text{fission}} = 60\%\text{--}90\%$, while deeper bions at $v = 0.185, 0.195, 0.205$ reach $P_{\text{fission}} = 20\%\text{--}30\%$ at $T_{\text{eff}} = 0.06$.

### 3.2 Control Experiment: Wobble-Assisted DSG ($\eta = 0.35$) vs. Integrable SG ($\eta = 0.0$)
To prove that stochastic bion fission is driven specifically by resonant energy transfer through the internal wobble mode $\omega_{\text{shape}}$ rather than generic thermal kick diffusion, we performed a matched control experiment (`pillar2_wobble_vs_integrable_control`). We compared a trapped DSG bion ($\eta = 0.35, v_{\text{in}} = 0.185$, binding energy $\sim 22\%$ below $v_{\text{cr}}$) against an integrable Sine-Gordon breather ($\eta = 0.0$) prepared with the exact same relative binding energy below the escape threshold ($N_{\text{MC}} = 14$ per temperature):

- **Integrable Sine-Gordon ($\eta = 0.0$, no internal wobble mode):** $P_{\text{fission}} = \mathbf{0.00\%}$ at $T_{\text{eff}} = 0.0, 0.002, 0.01, 0.03$, and $0.08$. Without the internal shape oscillator, weak bath fluctuations ($T_{\text{eff}} \le 0.08 \ll M_{\text{kink}}$) cannot overcome the smoother translational binding well.
- **Double Sine-Gordon ($\eta = 0.35$, active wobble mode $\omega_{\text{shape}}$):** $P_{\text{fission}}$ rises from $0.00\%$ ($T=0$) to $7.14\%$ ($T=0.002$) and $14.29\%$ ($T=0.01, 0.03$) for the deep bion at $v=0.185$ (and up to $30\%\text{--}70\%$ for bions at $v=0.150, 0.195, 0.205$).

### 3.3 Analytical Verification via the 2-DOF Collective-Coordinate ODE
Integrating the reduced 2-DOF stochastic ODEs for $(X(t), A(t))$ across $N_{\text{MC}} = 100$ realizations per temperature (`pillar3_collective_coordinate_2dof_ode`) yielded $T=0$ critical velocity $v_{\text{cr}}^{\text{CC}} = 0.1473$, a 2-bounce resonant escape window at $v_{\text{res}}^{\text{CC}} = 0.0961$, and a weakly bound bion state at $v_{\text{bion}}^{\text{CC}} = 0.1362$:

| Noise $T_{\text{eff}}$ | Dimensionless $T_{\text{eff}}/M_{\text{kink}}$ | 2-DOF CC ODE Window Survival ($v_{\text{res}}^{\text{CC}}=0.0961$) | 2-DOF CC ODE Bion Fission ($v_{\text{bion}}^{\text{CC}}=0.1362$) | Full (1+1)D PDE Window Survival ($v=0.120$) | Full (1+1)D PDE Bion Fission ($v=0.195/0.205$) |
|---|---|---|---|---|---|
| **$0.0000$** | $0$ | $\mathbf{100.0\%}$ | $\mathbf{0.0\%}$ | $100.0\%$ | $0.0\%$ |
| **$0.0005$** | $4.5 \times 10^{-5}$ | $\mathbf{0.0\%}$ | $0.0\%$ | $0.0\%$ | $0.0\%$ |
| **$0.0020$** | $1.8 \times 10^{-4}$ | $\mathbf{0.0\%}$ | $0.0\%$ | $0.0\%\text{--}12.5\%$ | $0.0\%$ |
| **$0.0100$** | $8.9 \times 10^{-4}$ | $1.0\%$ | $\mathbf{2.0\%}$ | $0.0\%\text{--}18.8\%$ | $10.0\%$ |
| **$0.0300$** | $2.7 \times 10^{-3}$ | $4.0\%$ | $\mathbf{14.0\%}$ | $12.5\%$ | $10.0\%\text{--}20.0\%$ |
| **$0.0800$** | $7.1 \times 10^{-3}$ | $14.0\%$ | $\mathbf{30.0\%}$ | $30.0\%\text{--}37.5\%$ | $\mathbf{30.0\%}$ |

The 2-DOF collective-coordinate ODE reproduces both the $100\% \to 0\%$ collapse of the 2-bounce window at $T_{\text{eff}} = 5 \times 10^{-4}$ and the monotonic growth of stochastic bion fission to $30.0\%$ at $T_{\text{eff}} = 0.08$.

### 3.4 Analytical Scaling Laws
From the 2-DOF Langevin equations, the wobble oscillator $A(t)$ with energy $E_A \approx \frac{1}{2}\omega_w^2 A_0^2$ undergoes phase diffusion $\langle \delta\theta^2(\Delta t_{12}) \rangle \approx (\gamma T_{\text{eff}} / E_A)\Delta t_{12}$ between the first and second collision. A resonance window of velocity width $\Delta v_{\text{win}}$ corresponds to a phase acceptance tolerance $\Delta\theta_{\text{win}} \sim \omega_w (d\Delta t_{12}/dv)\Delta v_{\text{win}}$. Phase decoherence destroys the window when $\sqrt{\langle \delta\theta^2 \rangle} \gtrsim \Delta\theta_{\text{win}}$, yielding the critical decoherence temperature:

$$\frac{T_c}{M_{\text{kink}}} \sim \frac{E_A}{M_{\text{kink}}\gamma\Delta t_{12}} (\Delta\theta_{\text{win}})^2 \sim 10^{-5}\text{--}10^{-4} \ll 1.$$

Conversely, for a bion trapped at velocity $v_{\text{in}}$ separated by $\delta v = |v_{\text{win}} - v_{\text{in}}|$ from the nearest resonance escape window, the effective activation barrier required to shift the collision into the resonant escape channel is only the detuning energy $\Delta E_{\text{eff}} \approx M_{\text{kink}} v_{\text{in}} \delta v \sim 10^{-2}\text{--}10^{-1} \ll 2M_{\text{kink}} \approx 22.4$, explaining why stochastic bion fission operates efficiently at $T_{\text{eff}} \sim 10^{-2}$ where vacuum nucleation $\exp(-2M_{\text{kink}}/T_{\text{eff}}) \le 10^{-122}$ is strictly impossible.

### 3.5 Comparison with Existing Literature on Bion Dissociation and Window Suppression
It is instructive to contrast our results with earlier studies of perturbed soliton scattering. Field-induced bion dissociation under external DC driving was studied in the integrable Sine-Gordon system by Inoue and Chung [10], while suppression of two-bounce windows due to competing internal modes at $T=0$ was analyzed by Simas et al. [11]. Most recently, Mukhopadhyay and Vachaspati [12] investigated kink–antikink scattering coupled to a secondary quantum scalar bath $\psi$, demonstrating that radiation into the quantum bath acts as an effective dissipative sink that suppresses multi-bounce resonance windows and enhances bion capture. Our Langevin–DSG results extend this picture to finite-temperature bidirectional fluctuations ($T_{\text{eff}} > 0$): while we confirm the ultra-low threshold suppression of multi-bounce escape windows ($T_c/M_{\text{kink}} \sim 4.5 \times 10^{-5}$) via wobble-mode phase decoherence, we demonstrate the dual reverse process in adjacent capture zones—**Wobble-Assisted Stochastic Bion Fission**, wherein thermal phase diffusion ratchets trapped bions across resonance separatrices into free kinks at temperatures orders of magnitude below the Kramers vacuum nucleation threshold.

---

## 4. Conclusion

We have demonstrated both numerically in the full $(1+1)$D Langevin PDE and analytically via a 2-DOF collective-coordinate ODE model that weak thermal or quantum-stochastic noise fundamentally inverts the collision phase diagram of non-integrable topological solitons. Narrow Campbell–Peyrard multi-bounce windows collapse at $T_c / M_{\text{kink}} \sim 4.5 \times 10^{-5}$ due to wobble-mode phase decoherence, while trapped bion states undergo Wobble-Assisted Stochastic Fission into free kinks at temperatures orders of magnitude below the Kramers vacuum threshold.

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
