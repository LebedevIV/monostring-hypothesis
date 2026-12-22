---
name: soliton-pde-collective-coords
description: Implements relativistic (1+1)D and (2+1)D soliton PDEs (Sine-Gordon, Double Sine-Gordon, Ginzburg-Landau vortices), Lorentz-contracted kink initial conditions, apogee-safe escape detectors, gauge-invariant plaquette phase winding, and 2-DOF Goodman-Haberman collective-coordinate Langevin ODEs. Use when simulating kinks, bions, bounce windows, or topological vortices.
license: MIT
metadata:
  author: Igor V. Lebedev & Google Gemini
  version: "20.2.0"
---

# Relativistic Soliton PDEs, Plaquette Topology & Collective Coordinates

## Instructions
1. **Lorentz-Contracted Kink Boost (Artifact #20):** Initialize colliding kinks with $\gamma = (1 - v_{\text{in}}^2)^{-1/2}$, $\xi = m_{\text{eff}}\gamma(x - x_0)$, and exact momentum $\pi(x,0) = -v_{\text{in}}\partial_x\phi_K + v_{\text{in}}\partial_x\phi_{\bar{K}}$.
2. **Eliminate Bion Apogee Aliasing (Artifact #24):** Weakly bound bions ($v_{\text{in}} \in [0.15, 0.205]$) reach turning-point separations $R_{\text{apogee}} \approx 4.6/m_{\text{eff}}$. Always set the asymptotic escape window to $R_{\text{cut}} \ge 5.0/m_{\text{eff}}$ at $L = 60, t_{\max} = 120$.
3. **2D Plaquette Winding Detection (Artifact #23):** Never use node amplitude thresholds ($|\psi_{i,j}|^2 < \epsilon$) to count 2D vortices. Always compute gauge-invariant plaquette phase winding $w_{i,j} = \frac{1}{2\pi}\sum_{e \in \square_{i,j}} \arg(\psi_{\text{end}}\psi_{\text{start}}^*) \in \mathbb{Z}$.
4. **2-DOF Goodman–Haberman ODE:** Use strictly attractive force $-U'(X) = -2\alpha U_0\,\text{sech}^2(\alpha X)\tanh(\alpha X)$ coupled to wobble oscillator $\ddot{A} + \omega_w^2 A = -g\,\text{sech}^2(\alpha X)$.

## 5. Part XXXVIII Upgrades: Phase-Immune Classifiers, Exact CM Variance & Relativistic Boosts (Artifacts #32–#33)
- **NEVER use single-time amplitude indicators like $\int_{|x|>r_c}\sin^4(\phi/2)\,dx$ on DSG below $v_{\mathrm{cr}}$ (Artifact #33):** At $\eta=0.75$, collisions emit breathing 2- and 3-oscillon states (Gani et al. *EPJC* 2018), causing $\sin^4(\phi/2)$ to oscillate between `0.0006` and `1.71` and mimic both bounce windows and stochastic resonance! ALWAYS classify via **bath-subtracted conserved energy** (using exact lattice forward difference `(phi[i+1]-phi[i])/dx` matching Störmer–Verlet!) plus topological plateau verification (`|x| > L/2 - 30`).
- **Always Match Control Breather Binding Energy & Test Aged Bions (Artifact #32):** Never compare a fresh super-threshold colliding pair ($E > 2M_{\mathrm{kink}}$) solely against a deeply bound SG breather ($\omega_b=0.25$); always test shallow equi-energy breathers ($\omega_b=0.02$) and aged bions ($t_{\mathrm{age}} \ge 100$).
- **Exact CM-Frame Impact Variance & 2-DOF Quadrature Law:** Two independent thermal kinks ($v_1, v_2$) have CM impact velocity variance $\operatorname{Var}(v_{\mathrm{imp}}) = \frac{T}{2 M_{\mathrm{kink}}}$ (NOT $T/M$!). Thermalized internal Pöschl–Teller shape modes add an equal variance via linear bounce interference: $\sigma_{\mathrm{eff}}^{\mathrm{2DOF}} = \sqrt{\frac{T}{2M}(1 + \frac{E_b}{M v_{\mathrm{in}}^2})} \approx \sqrt{\frac{T}{M}} = \sqrt{2}\,\sigma_{v_{\mathrm{imp}}}^{\mathrm{eq}}$.
- **Exact Relativity-of-Simultaneity Boost for Localized Shape Modes:** When initializing a boosted oscillating shape mode at lab time $t=0$, ALWAYS evaluate at rest-frame time $t_1' = -\gamma_1 v_1(x+x_0)$ (moving $+v_1$) and $t_2' = +\gamma_2 v_2(x-x_0)$ (moving $-v_2$). A naive $t'=0$ slice injects a $19.2\%$ spurious momentum kick and drops energy to $0.87\,T$, whereas exact $t'$ slashes momentum error $87\times$ to $0.22\%$!
