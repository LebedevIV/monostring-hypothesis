# Skill 03: Quantum MERA Tensor Networks & Lattice QFT Exact Diagonalization

## 1. Fast Pure-State Partial Trace for $N = 16$ Qubits ($\dim\mathcal{H} = 65,536$)
Never form the full $2^N \times 2^N$ density matrix. For a pure state tensor `psi` of shape `(2,)*N`, compute the reduced density matrix on `keep_indices` (length $k$) in milliseconds via:
```python
perm = np.moveaxis(psi, keep_indices, list(range(k)))
mat = perm.reshape(2 ** k, -1)
rho_A = mat @ mat.conj().T
