---
name: popperian-falsification
description: Enforces Popperian falsification controls, subspace-matched null models, symplectic checks, and guards against the 26 documented numerical artifacts in emergent spacetime and dynamical systems simulations. Use whenever designing new experiments, analyzing statistical anomalies, or reviewing claims in this repository.
license: MIT
metadata:
  author: Igor V. Lebedev & Google Gemini
  version: "20.2.0"
---

# Popperian Falsification & Null-Control Protocol

## Instructions
1. **Symplectic Check (Artifacts #1–#5):** Never claim dimensional reduction from a dissipative map ($\det J < 1$). Always benchmark against the canonical volume-preserving symplectic map ($\det J = 1$).
2. **Weyl Subspace-Matched Nulls (Theorem 1 & 12, Artifact #21):** Any Lie algebra with Coxeter exponents $m_i + m_{r+1-i} = h$ confines orbits to a subtorus $T^{\lceil r/2 \rceil} \subset T^r$. Null models MUST enforce identical frequency pairing ($\tilde{\omega}_i = \tilde{\omega}_{r+1-i}$), never unpaired $r$-dimensional random frequencies.
3. **Graph & Lattice Controls (Artifacts #6–#19):** Control for Cartan/Dynkin vertex degrees ($\rho = -0.949$), test scaling as $N \to \infty$, and fit lattice QFT spectra against $2\sin(\pi k/N)$ rather than raw $k/N$.
4. **Kac–Rice Threshold Trap (Artifact #26):** Never use static instantaneous amplitude cutoffs ($|\psi|^2 + B > E_{\text{cut}}$) to sample wave probabilities; use cumulative action-flux integration ($\dot{\mathcal{A}} = |\psi|^2(1+B)$ modulo $h$).
