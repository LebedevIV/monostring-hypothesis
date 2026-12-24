#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Part XXXVI (Stage 2 — Kaggle Dual-GPU T4 x2, Native FP64):
1. PyTorch Analytic-Autograd Precision Ceiling for N=16 U(1) 1-Root MERA Fractal
   (Depth-1 & Depth-2 vs. Exact Massless/Massive Dirac Electron Vacuum).
2. 100% FULLY QUANTIZED Two-Field QFT (Dirac Electrons + Quantized Bosons a_j, a_j^dag)
   via Matrix-Free DVR GPU Lanczos up to dim H = 1,638,400 (N=6, d_bos=4)
   + Exact Fock-Cutoff Convergence Audit on N=4 (d_bos = 3, 4, 5, 6):
     - Exact Virtual-Boson Binding Energy E_bind = E(2e) - 2E(1e) + E(vac)
     - Direct Inter-Field Quantum Entanglement S_ent(Electrons : Bosons)
     - Quantum Bimodal Splitting of the Boson Field Distribution P(Phi)
     - Local Short-Range Two-Electron Pairing Correlation C_pair(r=0) vs C_pair(r=2)
       (tested at both m_0 = 0.0 and m_0 = 0.05 to eliminate Z_2 cat-state artifacts).

Hardware: Kaggle GPU T4 x2 (strict torch.float64 / torch.complex128).
Authors: Igor V. Lebedev & Google Gemini (AI Research Co-Author)
"""

import json
import math
import time
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import eigsh
from scipy.stats import pearsonr

torch.set_default_dtype(torch.float64)


def check_gpus():
    n_gpu = torch.cuda.device_count()
    print(f"Detected CUDA GPUs: {n_gpu}")
    for i in range(n_gpu):
        props = torch.cuda.get_device_properties(i)
        print(f"  cuda:{i} -> {props.name} ({props.total_memory / 1e9:.1f} GB)")
    if n_gpu == 0:
        raise RuntimeError("No CUDA GPU detected! Select Accelerator -> GPU T4 x2.")
    return n_gpu


# ============================================================================
# PART A: PYTORCH FP64 ANALYTIC AUTOGRAD FOR N=16 U(1) 1-ROOT MERA FRACTAL
# ============================================================================

def exact_dirac_n16_np(m_e):
    N = 16
    states = np.array([s for s in range(1 << N) if s.bit_count() == N // 2], dtype=np.int32)
    dim = len(states)
    lookup = np.full(1 << N, -1, dtype=np.int32)
    lookup[states] = np.arange(dim, dtype=np.int32)

    H_sp = lil_matrix((dim, dim), dtype=np.float64)
    for idx, s in enumerate(states):
        if abs(m_e) > 1e-15:
            diag = 0.0
            for j in range(N):
                bit = (int(s) >> (N - 1 - j)) & 1
                diag += -0.5 * m_e * (1.0 if (j % 2 == 0) else -1.0) * (1.0 - 2.0 * bit)
            H_sp[idx, idx] = diag
        for j in range(N):
            jn = (j + 1) % N
            sh1, sh2 = N - 1 - j, N - 1 - jn
            if ((int(s) >> sh1) & 1) != ((int(s) >> sh2) & 1):
                H_sp[idx, int(lookup[int(s) ^ (1 << sh1) ^ (1 << sh2)])] = 0.5
    evals, evecs = eigsh(H_sp.tocsr(), k=1, which="SA", tol=1e-12)
    psi_full = np.zeros(1 << N, dtype=np.complex128)
    psi_full[states] = evecs[:, 0]
    return float(evals[0]), psi_full.reshape((2,) * N)


def measure_geom_np(psi_tensor, N=16):
    def vn(rho):
        v = np.linalg.eigvalsh(rho)
        v = v[v > 1e-15]
        return float(-np.sum(v * np.log(v)))

    def ptrace(t, keep):
        k = len(keep)
        m = np.moveaxis(t, keep, list(range(k))).reshape(1 << k, -1)
        return m @ m.conj().T

    s_blocks = []
    for ell in range(1, N // 2 + 1):
        vals = [vn(ptrace(psi_tensor, [(i0 + k) % N for k in range(ell)])) for i0 in range(4)]
        s_blocks.append(float(np.mean(vals)))
    ells = np.arange(1, N // 2 + 1, dtype=np.float64)
    chords = np.log((N / np.pi) * np.sin(np.pi * ells / N))
    slope, _ = np.polyfit(chords, s_blocks, 1)
    c_eff = float(3.0 * slope)
    r_rt = float(pearsonr(chords, s_blocks)[0]) if np.std(s_blocks) > 1e-10 else 0.0

    s1 = [vn(ptrace(psi_tensor, [i])) for i in range(N)]
    d_prof = []
    i0_ref = 2.0 * np.log(2.0)
    for r in range(1, N // 2 + 1):
        mis = [max(s1[i0] + s1[(i0 + r) % N] - vn(ptrace(psi_tensor, [i0, (i0 + r) % N])), 1e-14)
               for i0 in range(4)]
        d_prof.append(float(-np.log(np.mean(mis) / i0_ref)))
    r_ads = float(pearsonr(chords, d_prof)[0]) if np.std(d_prof) > 1e-10 else 0.0
    return {"s_block_profile": s_blocks, "c_eff": c_eff, "r_RT": r_rt,
            "d_info_profile": d_prof, "r_AdS": r_ads}


def u1_gate_torch(theta, beta, delta, phi_z):
    zero = torch.zeros((), dtype=torch.complex128, device=theta.device)
    em = torch.exp(-1j * delta.to(torch.complex128))
    ep = torch.exp(+1j * delta.to(torch.complex128))

    ax = 2.0 * theta
    ay = -2.0 * beta
    az = 2.0 * phi_z
    r = torch.sqrt(ax * ax + ay * ay + az * az + 1e-24)
    cr = torch.cos(r).to(torch.complex128)
    sr = (torch.sin(r) / r).to(torch.complex128)

    u11 = ep * (cr - 1j * sr * az)
    u22 = ep * (cr + 1j * sr * az)
    u12 = ep * (-1j * sr * (ax - 1j * ay))
    u21 = ep * (-1j * sr * (ax + 1j * ay))

    row0 = torch.stack([em, zero, zero, zero])
    row1 = torch.stack([zero, u11, u12, zero])
    row2 = torch.stack([zero, u21, u22, zero])
    row3 = torch.stack([zero, zero, zero, em])
    return torch.stack([row0, row1, row2, row3])


def apply_2q_torch(psi, U4, i, j):
    n = psi.ndim
    perm = [i, j] + [k for k in range(n) if k != i and k != j]
    inv_perm = [0] * n
    for pos, ax in enumerate(perm):
        inv_perm[ax] = pos
    t = psi.permute(perm)
    orig_shape = t.shape
    out = (U4 @ t.reshape(4, -1)).reshape(orig_shape)
    return out.permute(inv_perm)


def build_u1_mera_torch(params, depth_per_scale=1):
    """
    1-Root U(1) Charge-Conserving Pair-Doubling MERA (1->2->4->8->16).
    depth_per_scale=1 -> 32 params (exact Stage 1 ansatz);
    depth_per_scale=2 -> 60 params (Vidal 2-round disentangler/isometry per scale).
    """
    dev = params.device
    idx = 0
    a0 = params[idx]; idx += 1
    zero = torch.zeros((), dtype=torch.complex128, device=dev)
    psi = torch.stack([zero, torch.cos(a0).to(torch.complex128),
                       torch.sin(a0).to(torch.complex128), zero]).reshape(2, 2)

    for n_cur in (2, 4, 8):
        ag = params[idx]; idx += 1
        pair = torch.stack([zero, torch.cos(ag).to(torch.complex128),
                            torch.sin(ag).to(torch.complex128), zero])
        n_pairs = n_cur // 2
        psi_p = psi.reshape((4,) * n_pairs)
        new_p = pair
        for _ in range(n_pairs - 1):
            new_p = torch.einsum("...i,j->...ij", new_p, pair)
        combined = torch.einsum(
            "abcd,efgh->aebfcgdh" if n_pairs == 4 else (
                "ab,cd->acbd" if n_pairs == 2 else "a,b->ab"
            ),
            psi_p, new_p
        )
        n_new = 2 * n_cur
        psi = combined.reshape((2,) * n_new)

        for _ in range(depth_per_scale):
            U_crs = u1_gate_torch(params[idx], params[idx + 1], params[idx + 2], params[idx + 3]); idx += 4
            U_int = u1_gate_torch(params[idx], params[idx + 1], params[idx + 2], params[idx + 3]); idx += 4
            for k in range(1, n_new, 2):
                psi = apply_2q_torch(psi, U_crs, k, (k + 1) % n_new)
            for k in range(0, n_new, 2):
                psi = apply_2q_torch(psi, U_int, k, k + 1)

    U_fin = u1_gate_torch(params[idx], params[idx + 1], params[idx + 2], params[idx + 3])
    for k in range(1, 16, 2):
        psi = apply_2q_torch(psi, U_fin, k, (k + 1) % 16)
    return psi


def dirac_energy_torch(psi, m_e):
    N = 16
    e_kin = torch.zeros((), dtype=torch.float64, device=psi.device)
    for j in range(N - 1):
        p = psi.reshape(1 << j, 4, 1 << (N - 2 - j))
        e_kin = e_kin + torch.real(torch.sum(torch.conj(p[:, 1, :]) * p[:, 2, :]))
    perm = [N - 1, 0] + list(range(1, N - 1))
    pw = psi.permute(perm).reshape(4, -1)
    e_kin = e_kin + torch.real(torch.sum(torch.conj(pw[1, :]) * pw[2, :]))

    e_mass = torch.zeros((), dtype=torch.float64, device=psi.device)
    if abs(m_e) > 1e-15:
        for j in range(N):
            p = psi.reshape(1 << j, 2, 1 << (N - 1 - j))
            p0 = torch.sum(torch.abs(p[:, 0, :]) ** 2)
            p1 = torch.sum(torch.abs(p[:, 1, :]) ** 2)
            sgn = 1.0 if (j % 2 == 0) else -1.0
            e_mass = e_mass - 0.5 * m_e * sgn * (p0 - p1)
    return e_kin + e_mass


def run_partA_gpu_mera(device="cuda:0"):
    print("\n" + "=" * 78)
    print("[PART A] PyTorch FP64 Analytic-Autograd Ceiling for N=16 U(1) 1-Root MERA")
    print("=" * 78)
    out = {}
    for m_e, tag in [(0.0, "m0"), (0.70, "m070")]:
        e_ex, psi_ex_np = exact_dirac_n16_np(m_e)
        psi_ex_t = torch.tensor(psi_ex_np.ravel(), dtype=torch.complex128, device=device)
        out[f"exact_{tag}"] = {"E_exact": e_ex, "geometry": measure_geom_np(psi_ex_np)}

        for depth in (1, 2):
            n_params = 1 + 3 * (1 + 8 * depth) + 4
            best = None
            for seed in (42, 137):
                torch.manual_seed(seed)
                p = (0.2 * torch.randn(n_params, dtype=torch.float64, device=device))
                p[0] = -math.pi / 4.0
                for g in range(3):
                    p[1 + g * (1 + 8 * depth)] = -math.pi / 4.0
                p = p.clone().detach().requires_grad_(True)

                opt = torch.optim.Adam([p], lr=0.06)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=350, eta_min=0.002)
                for step in range(350):
                    opt.zero_grad()
                    psi = build_u1_mera_torch(p, depth_per_scale=depth)
                    loss = dirac_energy_torch(psi, m_e)
                    loss.backward()
                    opt.step()
                    sched.step()

                # Final L-BFGS polish
                lbfgs = torch.optim.LBFGS([p], lr=0.5, max_iter=80, history_size=25, line_search_fn="strong_wolfe")
                def closure():
                    lbfgs.zero_grad()
                    psi = build_u1_mera_torch(p, depth_per_scale=depth)
                    loss = dirac_energy_torch(psi, m_e)
                    loss.backward()
                    return loss
                lbfgs.step(closure)

                with torch.no_grad():
                    psi_fin = build_u1_mera_torch(p, depth_per_scale=depth)
                    e_fin = float(dirac_energy_torch(psi_fin, m_e).item())
                    fid = float((torch.abs(torch.vdot(psi_ex_t, psi_fin.ravel())) ** 2).item())
                    if best is None or e_fin < best["E_mera"]:
                        best = {
                            "depth_per_scale": depth,
                            "n_params": n_params,
                            "E_exact": e_ex,
                            "E_mera": e_fin,
                            "energy_recovery_ratio": float(e_fin / e_ex),
                            "manybody_fidelity_12870D": fid,
                            "geometry": measure_geom_np(psi_fin.cpu().numpy()),
                        }
            key = f"u1_mera_{tag}_depth{depth}"
            out[key] = best
            print(f"  [{key:20s}] params={best['n_params']:2d} | E={best['E_mera']:.6f}/{e_ex:.6f} "
                  f"({100*best['energy_recovery_ratio']:.3f}%) | Fid={best['manybody_fidelity_12870D']:.5f} "
                  f"| c={best['geometry']['c_eff']:.3f} | r_RT={best['geometry']['r_RT']:.4f}")
    return out


# ============================================================================
# PART B & C: 100% FULLY QUANTIZED TWO-FIELD QFT (MATRIX-FREE DVR GPU LANCZOS)
# ============================================================================

def build_fermion_sector_ops(N, N_f, bc_sign):
    """
    Exact fermionic many-body hopping matrix H_kin and site occupation table n_occ
    in the fixed-particle-number sector (dim = C(N, N_f)).
    Includes exact Jordan-Wigner fermion anticommutation sign (-1)^(N_f - 1) on wrap-around bond.
    """
    basis = list(combinations(range(N), N_f))
    dim = len(basis)
    idx_map = {st: i for i, st in enumerate(basis)}

    n_occ = np.zeros((dim, N), dtype=np.float64)
    for i, st in enumerate(basis):
        for site in st:
            n_occ[i, site] = 1.0

    H_kin = np.zeros((dim, dim), dtype=np.float64)
    wrap_ferm_sign = (-1.0) ** (N_f - 1) * bc_sign

    for i, st in enumerate(basis):
        st_set = set(st)
        for j in range(N):
            jn = (j + 1) % N
            sgn = wrap_ferm_sign if (j == N - 1) else 1.0
            # Hop j -> jn or jn -> j
            if (j in st_set) and (jn not in st_set):
                new_st = tuple(sorted((st_set - {j}) | {jn}))
                H_kin[idx_map[new_st], i] += 0.5 * sgn
            if (jn in st_set) and (j not in st_set):
                new_st = tuple(sorted((st_set - {jn}) | {j}))
                H_kin[idx_map[new_st], i] += 0.5 * sgn

    return H_kin, n_occ


def build_boson_dvr_1site(d_bos, omega_B):
    """
    Exact unitary rotation from truncated Fock basis {|0>,...,|d-1>} to DVR eigenbasis
    of Phi_hat = (a + a^dag) / sqrt(2 * omega_B), where Phi_hat is strictly DIAGONAL!
    """
    a = np.zeros((d_bos, d_bos), dtype=np.float64)
    for n in range(d_bos - 1):
        a[n, n + 1] = math.sqrt(n + 1)
    X_fock = (a + a.T) / math.sqrt(2.0 * omega_B)
    H_osc_fock = np.diag(omega_B * (np.arange(d_bos, dtype=np.float64) + 0.5))
    # Exact local kinetic part: K_fock = H_osc_fock - 0.5 * omega_B^2 * X_fock^2
    K_fock = H_osc_fock - 0.5 * (omega_B ** 2) * (X_fock @ X_fock)

    phi_vals, U = np.linalg.eigh(X_fock)
    K_dvr = U.T @ K_fock @ U
    # Verify unitary equivalence to machine precision
    H_recon = U @ (K_dvr + 0.5 * (omega_B ** 2) * np.diag(phi_vals ** 2)) @ U.T
    assert np.max(np.abs(H_recon - H_osc_fock)) < 1e-13, "DVR unitary check failed!"
    return phi_vals, K_dvr, U


def solve_fully_quantized_sector_gpu(
    N, N_up, N_dn, d_bos, g, m0=0.0, omega_B=1.0, c_B=1.0, device="cuda:0",
    n_lanczos=65, n_restarts=3, tol=1e-10
):
    """
    Exact matrix-free Thick-Restart / Full-Reorthogonalization Lanczos in native FP64
    for the 100% fully quantized 2-field QFT:
      H = H_kin_up + H_kin_dn + sum_j (-1)^j (m0 + g*Phi_j) (n_up_j + n_dn_j - 1)
          + sum_j [K_dvr_j + 0.5*omega_B^2*Phi_j^2 + 0.5*c_B^2*(Phi_{j+1}-Phi_j)^2].
    Exact Hilbert space dim = C(N, N_up) * C(N, N_dn) * (d_bos ** N).
    """
    bc_sign = -1.0 if (N % 4 == 0) else +1.0
    H_up_np, n_up_np = build_fermion_sector_ops(N, N_up, bc_sign)
    H_dn_np, n_dn_np = build_fermion_sector_ops(N, N_dn, bc_sign)
    phi_vals_np, K_dvr_np, U_dvr_np = build_boson_dvr_1site(d_bos, omega_B)

    D_up = H_up_np.shape[0]
    D_dn = H_dn_np.shape[0]
    D_bos = d_bos ** N
    D_tot = D_up * D_dn * D_bos

    dev = torch.device(device)
    H_up = torch.tensor(H_up_np, dtype=torch.float64, device=dev)
    H_dn = torch.tensor(H_dn_np, dtype=torch.float64, device=dev)
    K_dvr = torch.tensor(K_dvr_np, dtype=torch.float64, device=dev)
    phi_vals = torch.tensor(phi_vals_np, dtype=torch.float64, device=dev)
    stag = torch.tensor([1.0 if (j % 2 == 0) else -1.0 for j in range(N)], dtype=torch.float64, device=dev)

    # Precompute 1D boson potential diagonal V_bos of shape (D_bos,)
    grid_axes = [phi_vals] * N
    Phi_grid = torch.stack(torch.meshgrid(*grid_axes, indexing="ij"), dim=-1).reshape(D_bos, N)  # (D_bos, N)
    dPhi = torch.roll(Phi_grid, shifts=-1, dims=1) - Phi_grid
    V_bos = 0.5 * (omega_B ** 2) * torch.sum(Phi_grid ** 2, dim=1) + 0.5 * (c_B ** 2) * torch.sum(dPhi ** 2, dim=1)

    # Precompute fermion chiral density S_f(u, d, j) = (-1)^j * (n_up[u,j] + n_dn[d,j] - 1)
    n_up_t = torch.tensor(n_up_np, dtype=torch.float64, device=dev)  # (D_up, N)
    n_dn_t = torch.tensor(n_dn_np, dtype=torch.float64, device=dev)  # (D_dn, N)
    # S_chiral shape (D_up, D_dn, N)
    S_chiral = (n_up_t[:, None, :] + n_dn_t[None, :, :] - 1.0) * stag[None, None, :]
    V_m0 = m0 * torch.sum(S_chiral, dim=2)  # (D_up, D_dn)

    # For fast memory-efficient matvec, apply Yukawa term via small-rank sum over N sites!
    # Yukawa: g * sum_j S_chiral[u,d,j] * Phi_grid[b, j]
    # No giant (D_up, D_dn, D_bos) V_diag allocation needed (saves VRAM at D_tot=1.64M)!
    bos_shape = (d_bos,) * N

    def matvec(v_flat):
        psi = v_flat.reshape(D_up, D_dn, D_bos)
        out = torch.empty_like(psi)

        # 1. Pure boson potential V_bos + bare mass V_m0 (diagonal)
        out.copy_(psi)
        out.mul_(V_bos[None, None, :] + V_m0[:, :, None])

        # 2. Exact Quantum Yukawa Interaction: g * sum_j S_chiral[:,:,j] * Phi_grid[:,j] * psi
        if abs(g) > 1e-15:
            for j in range(N):
                out.addcmul_(psi, S_chiral[:, :, j, None] * (g * Phi_grid[None, None, :, j]))

        # 3. Fermion kinetic hopping (up and down)
        # H_up: (D_up, D_up) x (D_up, D_dn*D_bos)
        out += (H_up @ psi.reshape(D_up, -1)).reshape(D_up, D_dn, D_bos)
        # H_dn: contract along axis 1
        out += torch.einsum("ab,ubk->uak", H_dn, psi)

        # 4. Exact local quantum boson kinetic energy K_dvr on each of N boson sites
        psi_b = psi.reshape((D_up * D_dn,) + bos_shape)
        out_b = out.reshape((D_up * D_dn,) + bos_shape)
        for j in range(N):
            # Move boson axis 1+j to last axis, multiply by K_dvr, move back
            ax = 1 + j
            tmp = psi_b.movedim(ax, -1)
            res = torch.matmul(tmp, K_dvr.T)
            out_b += res.movedim(-1, ax)

        return out.reshape(D_tot)

    # Full-reorthogonalization restarted Lanczos in native FP64
    torch.manual_seed(2026 + N * 100 + N_up * 10 + N_dn)
    v = torch.randn(D_tot, dtype=torch.float64, device=dev)
    v /= torch.linalg.norm(v)

    E0 = 0.0
    res_norm = 1.0
    for restart in range(n_restarts):
        m_max = min(n_lanczos, D_tot)
        Q = torch.empty((m_max, D_tot), dtype=torch.float64, device=dev)
        alphas = np.zeros(m_max, dtype=np.float64)
        betas = np.zeros(m_max, dtype=np.float64)
        Q[0] = v
        actual_m = 0

        for k in range(m_max):
            w = matvec(Q[k])
            alpha = float(torch.dot(Q[k], w).item())
            alphas[k] = alpha
            # Full double Gram-Schmidt reorthogonalization (zero ghost eigenvalues!)
            coeffs = Q[: k + 1] @ w
            w -= coeffs @ Q[: k + 1]
            coeffs2 = Q[: k + 1] @ w
            w -= coeffs2 @ Q[: k + 1]

            beta = float(torch.linalg.norm(w).item())
            actual_m = k + 1
            if beta < 1e-13 or k == m_max - 1:
                break
            betas[k] = beta
            Q[k + 1] = w / beta

        # Diagonalize Krylov tridiagonal matrix
        T_mat = np.diag(alphas[:actual_m])
        if actual_m > 1:
            off = betas[: actual_m - 1]
            T_mat += np.diag(off, 1) + np.diag(off, -1)
        evals_T, evecs_T = np.linalg.eigh(T_mat)
        E0 = float(evals_T[0])
        c0 = torch.tensor(evecs_T[:, 0], dtype=torch.float64, device=dev)
        v = c0 @ Q[:actual_m]
        v /= torch.linalg.norm(v)

        # Residual check
        Hv = matvec(v)
        E0 = float(torch.dot(v, Hv).item())
        res_norm = float(torch.linalg.norm(Hv - E0 * v).item())
        del Q
        if res_norm < tol:
            break

    # --- Compute Exact Quantum Two-Field Observables directly from |Omega> ---
    psi_mat = v.reshape(D_up * D_dn, D_bos)

    # 1. Exact Inter-Field Entanglement Entropy S_ent(Electrons : Bosons)
    rho_ferm = psi_mat @ psi_mat.T  # tiny (D_up*D_dn, D_up*D_dn) <= (400, 400)!
    eig_f = torch.linalg.eigvalsh(rho_ferm).cpu().numpy()
    eig_f = eig_f[eig_f > 1e-15]
    s_ent_interfield = float(-np.sum(eig_f * np.log(eig_f)))

    # 2. Exact Quantum Boson Field Observables: <Phi>, <Phi^2>, <bar_Phi^2>, <n_bos_site>, P(Phi_0)
    prob_bos = torch.sum(psi_mat ** 2, dim=0)  # (D_bos,)
    phi_mean = float(torch.sum(prob_bos * torch.mean(Phi_grid, dim=1)).item())
    phi_bar = torch.mean(Phi_grid, dim=1)
    phi_bar_sq = float(torch.sum(prob_bos * (phi_bar ** 2)).item())
    phi_local_sq = float(torch.sum(prob_bos * torch.mean(Phi_grid ** 2, dim=1)).item())

    # Marginal probability distribution of site-0 boson field P(Phi_0) at the d_bos DVR nodes
    p_phi0 = torch.sum(prob_bos.reshape(bos_shape), dim=tuple(range(1, N))).cpu().numpy()

    # Mean Fock boson number per site <n_0> via rotating site-0 reduced density matrix back to Fock
    psi_s0 = v.reshape(D_up * D_dn, d_bos, -1)
    rho_bos0_dvr = torch.einsum("aik,ajk->ij", psi_s0, psi_s0).cpu().numpy()
    rho_bos0_fock = U_dvr_np @ rho_bos0_dvr @ U_dvr_np.T
    mean_n_bos_per_site = float(np.sum(np.diag(rho_bos0_fock) * np.arange(d_bos)))
    top_fock_prob = float(rho_bos0_fock[d_bos - 1, d_bos - 1])

    # 3. Exact Electron-Electron Spatial Pairing Correlation C_pair(r)
    # C(r) = (1/N) sum_j (<n_up_j n_dn_{j+r}> - <n_up_j><n_dn_{j+r}>)
    prob_ferm = torch.sum(psi_mat ** 2, dim=1).reshape(D_up, D_dn)  # (D_up, D_dn)
    p_up_marg = torch.sum(prob_ferm, dim=1)  # (D_up,)
    p_dn_marg = torch.sum(prob_ferm, dim=0)  # (D_dn,)
    avg_n_up = (p_up_marg @ n_up_t)  # (N,)
    avg_n_dn = (p_dn_marg @ n_dn_t)  # (N,)
    # <n_up_i n_dn_j> = n_up_t.T @ prob_ferm @ n_dn_t  -> (N, N)
    corr_mat = (n_up_t.T @ prob_ferm @ n_dn_t) - torch.outer(avg_n_up, avg_n_dn)
    c_pair_r = []
    for r in range(N // 2 + 1):
        val = sum(float(corr_mat[j, (j + r) % N].item()) for j in range(N)) / N
        c_pair_r.append(val)

    del psi_mat, Phi_grid, V_bos, S_chiral, v, Hv
    torch.cuda.empty_cache()

    return {
        "dim_hilbert": int(D_tot),
        "E0": E0,
        "lanczos_residual": res_norm,
        "S_ent_electron_boson": s_ent_interfield,
        "boson_mean_Phi": phi_mean,
        "boson_global_PhiBar_sq": phi_bar_sq,
        "boson_local_Phi_sq": phi_local_sq,
        "boson_mean_quanta_per_site": mean_n_bos_per_site,
        "boson_top_fock_prob_audit": top_fock_prob,
        "boson_dvr_nodes": phi_vals_np.tolist(),
        "boson_P_Phi0": p_phi0.tolist(),
        "electron_pairing_C_r": c_pair_r,
    }


def run_twofield_scan_point(args):
    N, d_bos, g, m0, dev = args
    n_half = N // 2
    r_vac = solve_fully_quantized_sector_gpu(N, n_half, n_half, d_bos, g, m0=m0, device=dev)
    r_1e = solve_fully_quantized_sector_gpu(N, n_half + 1, n_half, d_bos, g, m0=m0, device=dev)
    r_2e = solve_fully_quantized_sector_gpu(N, n_half + 1, n_half + 1, d_bos, g, m0=m0, device=dev)
    e_bind = float(r_2e["E0"] - 2.0 * r_1e["E0"] + r_vac["E0"])
    e_1e_mass = float(r_1e["E0"] - r_vac["E0"])
    return {
        "N": N,
        "d_bos": d_bos,
        "g": float(g),
        "m0": float(m0),
        "E_vac": r_vac["E0"],
        "E_1e": r_1e["E0"],
        "E_2e": r_2e["E0"],
        "dressed_electron_mass_E1_minus_Evac": e_1e_mass,
        "virtual_boson_binding_energy_Ebind": e_bind,
        "vac": r_vac,
        "two_electron": r_2e,
    }


def main():
    t0 = time.time()
    n_gpu = check_gpus()
    dev0 = "cuda:0"
    dev1 = "cuda:1" if n_gpu >= 2 else "cuda:0"

    # ------------------------------------------------------------------
    # PART A: GPU Autograd MERA Ceiling (N=16)
    # ------------------------------------------------------------------
    partA = run_partA_gpu_mera(device=dev0)

    # ------------------------------------------------------------------
    # PART B: Fock-Cutoff Convergence Audit on N=4 (d_bos = 3, 4, 5, 6)
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("[PART B] Exact Fock-Cutoff Convergence Audit (N=4, d_bos = 3, 4, 5, 6, g=0.90)")
    print("=" * 78)
    # First certify exact g=0 null control (E_bind == 0 to 1e-10!)
    chk_g0 = run_twofield_scan_point((4, 4, 0.0, 0.05, dev0))
    print(f"  [NULL AUDIT N=4, g=0.0] E_bind={chk_g0['virtual_boson_binding_energy_Ebind']:.2e} "
          f"| S_ent={chk_g0['vac']['S_ent_electron_boson']:.2e} "
          f"| C_pair(0)={chk_g0['two_electron']['electron_pairing_C_r'][0]:.2e}")
    assert abs(chk_g0["virtual_boson_binding_energy_Ebind"]) < 1e-9, "g=0 binding audit failed!"
    assert chk_g0["vac"]["S_ent_electron_boson"] < 1e-9, "g=0 entanglement audit failed!"

    partB_conv = []
    for d_bos in (3, 4, 5, 6):
        res = run_twofield_scan_point((4, d_bos, 0.90, 0.05, dev0))
        partB_conv.append(res)
        print(f"  [N=4, d_bos={d_bos}, dim={res['vac']['dim_hilbert']:6d}] "
              f"E_bind={res['virtual_boson_binding_energy_Ebind']:+.6f} "
              f"| m_dressed={res['dressed_electron_mass_E1_minus_Evac']:.5f} "
              f"| S_ent(vac)={res['vac']['S_ent_electron_boson']:.5f} "
              f"| top_Fock_P={res['vac']['boson_top_fock_prob_audit']:.2e}")

    # ------------------------------------------------------------------
    # PART C: 1.64M-D Exact Two-Field QFT on N=6 (d_bos=4, Dual-GPU T4 x2)
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("[PART C] 1,638,400-D Fully Quantized Two-Field QFT (N=6, d_bos=4, Dual-GPU)")
    print("=" * 78)

    g_list = [0.0, 0.30, 0.55, 0.75, 0.90, 1.10]
    # Run BOTH m0 = 0.05 (single Higgs branch, eliminates Z_2 cat correlation!)
    # AND m0 = 0.00 (exact Z_2 chiral symmetry, quantum bimodal P(Phi) splitting!)
    tasks_m005 = [(6, 4, g, 0.05, dev0 if (i % 2 == 0) else dev1) for i, g in enumerate(g_list)]
    with ThreadPoolExecutor(max_workers=2 if n_gpu >= 2 else 1) as ex:
        partC_m005 = list(ex.map(run_twofield_scan_point, tasks_m005))

    print("  --- N=6, d_bos=4, m0=0.05 (Unique Higgs Branch, dim=1,638,400) ---")
    for r in partC_m005:
        c2e = r["two_electron"]["electron_pairing_C_r"]
        print(f"    g={r['g']:4.2f} | E_bind={r['virtual_boson_binding_energy_Ebind']:+.6f} "
              f"| m_e*={r['dressed_electron_mass_E1_minus_Evac']:.4f} "
              f"| S_ent(e:Phi)={r['vac']['S_ent_electron_boson']:.4f} "
              f"| <Phi^2>={r['vac']['boson_global_PhiBar_sq']:.4f} "
              f"| C_pair(r=0,1,2,3)=[{c2e[0]:+.4f},{c2e[1]:+.4f},{c2e[2]:+.4f},{c2e[3]:+.4f}] "
              f"| topP={r['vac']['boson_top_fock_prob_audit']:.1e}")

    # Also test exact Z_2 symmetric m0 = 0.00 at g = 0.0, 0.75, 1.10 (quantum bimodal P(Phi)!)
    tasks_m000 = [(6, 4, g, 0.0, dev0 if (i % 2 == 0) else dev1) for i, g in enumerate([0.0, 0.75, 1.10])]
    with ThreadPoolExecutor(max_workers=2 if n_gpu >= 2 else 1) as ex:
        partC_m000 = list(ex.map(run_twofield_scan_point, tasks_m000))

    print("  --- N=6, d_bos=4, m0=0.00 (Exact Z_2 Chiral Symmetry, Bimodal P(Phi)) ---")
    for r in partC_m000:
        p0 = [round(x, 4) for x in r["vac"]["boson_P_Phi0"]]
        print(f"    g={r['g']:4.2f} | E_bind={r['virtual_boson_binding_energy_Ebind']:+.6f} "
              f"| S_ent(e:Phi)={r['vac']['S_ent_electron_boson']:.4f} "
              f"| <PhiBar^2>={r['vac']['boson_global_PhiBar_sq']:.4f} | P(Phi_0)={p0}")

    # Also verify d_bos=3 vs d_bos=4 at N=6, g=0.90, m0=0.05
    n6_d3_chk = run_twofield_scan_point((6, 3, 0.90, 0.05, dev0))
    print(f"  [N=6 Fock Check g=0.90] d=3 E_bind={n6_d3_chk['virtual_boson_binding_energy_Ebind']:+.6f} "
          f"vs d=4 E_bind={[r for r in partC_m005 if abs(r['g']-0.90)<1e-6][0]['virtual_boson_binding_energy_Ebind']:+.6f}")

    results = {
        "runtime_seconds": float(time.time() - t0),
        "partA_gpu_autograd_mera_N16": partA,
        "partB_fock_convergence_N4": {
            "null_audit_g0": chk_g0,
            "cutoff_sweep_g090": partB_conv,
        },
        "partC_fully_quantized_twofield_N6": {
            "m0_005_unique_branch_d4": partC_m005,
            "m0_000_chiral_symmetric_d4": partC_m000,
            "fock_check_g090_d3": n6_d3_chk,
        },
    }

    out_path = "kaggle_t4x2_part36_stage2_quantum_twofield.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nALL STAGE 2 BENCHMARKS COMPLETE in {time.time() - t0:.2f}s! Saved {out_path}")


if __name__ == "__main__":
    main()
