# Skill 02: Relativistic Soliton PDEs, Plaquette Topology & Collective Coordinates

## 1. Relativistic Kink–Antikink Initialization (Artifact #20)
Always initialize colliding kinks with exact Lorentz contraction $\gamma = (1 - v_{\text{in}}^2)^{-1/2}$:
- $\xi_1 = m_{\text{eff}}\gamma(x - x_1)$, $\xi_2 = m_{\text{eff}}\gamma(x - x_2)$
- $\pi(x,0) = -v_{\text{in}}\partial_x\phi_K(\xi_1) + v_{\text{in}}\partial_x\phi_{\bar{K}}(\xi_2)$.

## 2. Asymptotic Escape Detection Without Bion Apogee Aliasing (Artifact #24)
Weakly bound bions ($v_{\text{in}} \in [0.15, 0.205]$) reach turning-point separations $R_{\text{apogee}} \approx 4.6/m_{\text{eff}}$.
- Set the core/outer boundary to $R_{\text{cut}} \ge 5.0/m_{\text{eff}}$ at $L = 60, t_{\max} = 120$ so bound bions at apogee are never misclassified as escaped free kinks.

## 3. 2D Topological Vortex Detection via Plaquette Phase Winding (Artifact #23)
Never use node amplitude cutoffs ($|\psi_{i,j}|^2 < \epsilon$) on discrete 2D grids, as vortex zeros fall inside lattice cells. Always compute gauge-invariant plaquette winding:
$$w_{i,j} = \frac{1}{2\pi}\sum_{e \in \square_{i,j}} \arg(\psi_{\text{end}}(e)\psi_{\text{start}}^*(e)) \in \mathbb{Z}.$$

## 4. 2-DOF Goodman–Haberman Collective-Coordinate ODE
Use the strictly attractive potential $U(X) = -U_0\,\text{sech}^2(\alpha X)$ with force $-U'(X) = -2\alpha U_0\,\text{sech}^2(\alpha X)\tanh(\alpha X)$ and core wobble coupling $H_{\text{int}} = g\,\text{sech}^2(\alpha X)A$.
