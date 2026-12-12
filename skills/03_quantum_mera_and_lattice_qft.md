# Skill 03: Quantum MERA Tensor Networks & Lattice QFT Exact Diagonalization

## 1. Fast Pure-State Partial Trace for $N = 16$ Qubits ($\dim\mathcal{H} = 65,536$)
Never form the full $2^N \times 2^N$ density matrix. For a pure state tensor `psi` of shape `(2,)*N`, compute the reduced density matrix on `keep_indices` (length $k$) in milliseconds via:
```python
perm = np.moveaxis(psi, keep_indices, list(range(k)))
mat = perm.reshape(2 ** k, -1)
rho_A = mat @ mat.conj().T
```

## 2. Period-4 Unit-Cell Averaging on Binary MERA Rings (Artifact #25)
A 4-layer binary MERA ring ($N = 16$) has exact translation period 4 (`i = 0, 1, 2, 3`).
- Always average $d_{\text{info}}(r) = -\ln(I(i:i+r)/I_0)$ and block entropies $S(\ell_A)$ over the complete 4-site unit cell `for i in range(4):` (never `range(0, N, 2)`, which skips odd bonds!).
- Express hierarchical locality penalties in $O(1)$ logarithmic distances $d_r = -\ln(I(r)/I_0)$ rather than exponentially small raw mutual information $I(r)$.

## 3. Kogut–Susskind $\text{QED}_2$ Neutral-Sector Diagonalization ($N = 12, \dim\mathcal{H}_{\text{phys}} = 924$)
Restrict the $2^{12} = 4096$ qubit space to states with `s.bit_count() == N // 2` ($\binom{12}{6} = 924$ states). Map spins to staggered quark charges $q_j = (z_j + (-1)^j)/2$ and integrate out the electric flux string via Gauss's law $E_j = L_{\text{ext}}(j) + \sum_{k=0}^j q_k$.
```

---
