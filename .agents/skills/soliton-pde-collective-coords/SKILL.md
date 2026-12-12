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
