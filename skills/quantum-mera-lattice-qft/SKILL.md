---
name: quantum-mera-lattice-qft
description: Executes fast pure-state tensor contractions for 16-qubit MERA branching networks, period-4 unit-cell averaging, Page-Wootters zero-energy relational time simulations, and exact diagonalization of the (1+1)D Kogut-Susskind Lattice Schwinger Model (QED2). Use when working on Quantum Monism, emergent AdS2 geometry, or lattice quark confinement.
license: MIT
metadata:
  author: Igor V. Lebedev & Google Gemini
  version: "20.2.0"
---

# Quantum MERA Tensor Networks & Lattice QFT Exact Diagonalization

## Instructions
1. **Fast Pure-State Partial Trace ($\dim\mathcal{H} = 65,536$):** Never form full $2^N \times 2^N$ density matrices. Compute $\rho_A$ on `keep_indices` (length $k$) via `perm = np.moveaxis(psi, keep_indices, list(range(k))).reshape(2**k, -1)` and `rho_A = perm @ perm.conj().T`.
2. **Period-4 MERA Unit-Cell Averaging (Artifact #25):** Average $d_{\text{info}}(r)$ and $S(\ell_A)$ over all 4 sites of the elementary unit cell `for i in range(4):` (never `range(0, N, 2)`). Formulate hierarchical locality penalties in $O(1)$ logarithmic distances $d_r = -\ln(I(r)/I_0)$.
3. **Kogut–Susskind $\text{QED}_2$ Neutral Sector ($N=12, \dim\mathcal{H}_{\text{phys}}=924$):** Filter basis states by `s.bit_count() == N // 2`, map spins to staggered quark charges $q_j = (z_j + (-1)^j)/2$, and compute electric flux via Gauss's law $E_j = L_{\text{ext}}(j) + \sum_{k\le j} q_k$.
