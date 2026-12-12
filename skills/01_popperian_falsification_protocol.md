# Skill 01: Popperian Falsification & Null-Control Protocol

## Core Principle
Every numerical anomaly ($p < 0.01$, dimensional reduction, spectral gap, or power-law slope) MUST be tested against a structure-matched null model before any physical claim is made.

## Mandatory Checklist Against Artifacts #1–#26
1. **Symplectic / Volume-Preserving Check (Artifacts #1–#5):** Never claim dimensional reduction from a dissipative map ($\det J < 1$). Always test the canonical symplectic counterpart ($\det J = 1$).
2. **Subspace-Matched Null Models (Theorem 1 & 12, Artifact #21):** Any Lie algebra with Coxeter exponents $m_i + m_{r+1-i} = h$ lives on a Weyl-paired subtorus $T^{\lceil r/2 \rceil} \subset T^r$. Null controls MUST enforce identical frequency pairing ($\tilde{\omega}_i = \tilde{\omega}_{r+1-i}$), never unpaired $r$-dimensional random frequencies.
3. **Graph Degree & Finite-$N$ Controls (Artifacts #6–#12):** Control for Cartan/Dynkin vertex degree correlations and test scaling as $N \to \infty$.
4. **Lattice Dispersion Correction (Artifact #19):** Always fit lattice QFT power spectra against $2\sin(\pi k/N)$ rather than raw $k/N$ to eliminate the $-2.000 \to -1.885$ dispersion shift.
5. **Kac–Rice Threshold Trap (Artifact #26):** Never use instantaneous amplitude thresholding ($|\psi|^2 + B > E_{\text{cut}}$) to sample wave probabilities; use cumulative action-flux integration ($\dot{\mathcal{A}} = |\psi|^2(1+B)$ modulo $h$).
