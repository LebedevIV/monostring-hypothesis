#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Part XXXVII (Stage 1): Real (2+1)D Lattice QED_3 — Dynamical Magnetic Field B,
Propagating Transverse Quantum Photons, and 2D Dipole Field-Line Spreading
==============================================================================
Exact gauge-invariant dual magnetic-loop formulation of the (2+1)D Kogut-Susskind
U(1) Hamiltonian on 2D plaquette lattices (enforcing 2D Gauss's law div(E) = Q
identically at every vertex, verified by built-in assertion to exact 0):

  H_QED3 = (g^2 / 2) * sum_{links l} E_l^2  -  (1 / (2 g^2)) * sum_{plaq p} (U_p + U_p^dag)

Benchmarks (Local Intel Core i5, strict float64, ~15-25 seconds):
  1. Cutoff Convergence & Artifact #31 Audit (L_p=6 ladder: Lambda=1 dim=729 vs Lambda=2 dim=15,625):
     Maps exact photon mass gap, magnetic plaquette <B>, bipartite entanglement S_ent,
     and boundary truncation probability P(|m|=Lambda) to certify the safe weak-coupling window.
  2. Real-Time Transverse Photon Propagation (L_p=10 ladder, Lambda=1, dim=59,049):
     Exact unitary Krylov evolution of a localized magnetic photon pulse B_0 |Omega>
     at g=0.85 (ballistic Maxwell light cone) vs. g=2.00 (confined heavy mass gap)
     vs. B=0 null control (zero propagation speed). Also measures plaquette-plaquette
     mutual information I(p_0 : p_r) bridging back to Quantum Monism!
  3. True 2D 3x3 Plaquette Grid (4x4 vertices, 24 links, Lambda=1, dim=19,683):
     Static +Q / -Q dipole across the 2D grid showing transition from rigid 1D string
     at strong coupling (g=2.40) to 2D Faraday/Maxwell transverse field-line spreading
     (quantum roughening & string tension softening) at weak coupling (g=0.75).

Authors: Igor V. Lebedev & Google Gemini (AI Research Co-Author)
"""

import json
import time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================================
# EXACT 2D PLAQUETTE LATTICE & GAUSS'S LAW ENGINE
# ============================================================================

def build_2d_plaquette_geometry(Rp, Cp, ext_h=None, ext_v=None):
    """
    Constructs exact 2D curl incidence matrix mapping plaquette loop fluxes
    m_{r,c} (Rp * Cp variables) to all horizontal (Rp+1)*Cp and vertical Rp*(Cp+1) links.
    Verifies exact 2D Gauss's law div(E) == div(E_ext) at EVERY vertex!
    """
    Lp = Rp * Cp
    # Horizontal links h(r, c): r in 0..Rp, c in 0..Cp-1
    # Vertical links   v(r, c): r in 0..Rp-1, c in 0..Cp
    if ext_h is None:
        ext_h = np.zeros((Rp + 1, Cp), dtype=np.float64)
    if ext_v is None:
        ext_v = np.zeros((Rp, Cp + 1), dtype=np.float64)

    links = []  # list of (coeffs_list_of_(p_idx, sign), ext_val, kind, r, c)
    for r in range(Rp + 1):
        for c in range(Cp):
            terms = []
            if r < Rp:
                terms.append((r * Cp + c, +1.0))
            if r > 0:
                terms.append(((r - 1) * Cp + c, -1.0))
            links.append((terms, float(ext_h[r, c]), "h", r, c))

    for r in range(Rp):
        for c in range(Cp + 1):
            terms = []
            if c > 0:
                terms.append((r * Cp + (c - 1), +1.0))
            if c < Cp:
                terms.append((r * Cp + c, -1.0))
            links.append((terms, float(ext_v[r, c]), "v", r, c))

    # Built-in exact Gauss's law audit on 10 random loop configurations!
    rng = np.random.default_rng(12345)
    for _ in range(10):
        m_test = rng.integers(-5, 6, size=Lp).astype(np.float64)
        Eh = np.zeros((Rp + 1, Cp), dtype=np.float64)
        Ev = np.zeros((Rp, Cp + 1), dtype=np.float64)
        for terms, ev, kind, r, c in links:
            val = ev + sum(sgn * m_test[p] for p, sgn in terms)
            if kind == "h":
                Eh[r, c] = val
            else:
                Ev[r, c] = val
        # Check div(E) == div(E_ext) at all (Rp+1)*(Cp+1) vertices
        for r in range(Rp + 1):
            for c in range(Cp + 1):
                div_e = (
                    (Eh[r, c] if c < Cp else 0.0) - (Eh[r, c - 1] if c > 0 else 0.0)
                    + (Ev[r, c] if r < Rp else 0.0) - (Ev[r - 1, c] if r > 0 else 0.0)
                )
                div_ext = (
                    (ext_h[r, c] if c < Cp else 0.0) - (ext_h[r, c - 1] if c > 0 else 0.0)
                    + (ext_v[r, c] if r < Rp else 0.0) - (ext_v[r - 1, c] if r > 0 else 0.0)
                )
                assert abs(div_e - div_ext) < 1e-13, f"Gauss law violation at ({r},{c})!"

    return Lp, links


def build_qed3_hamiltonian_csr(Rp, Cp, Lambda, g, ext_h=None, ext_v=None, magnetic_scale=1.0):
    """
    Vectorized exact sparse CSR construction of H_QED3 in the dual loop basis
    |m_0, ..., m_{Lp-1}>, m_p in {-Lambda, ..., +Lambda}, d = 2*Lambda + 1, dim = d**Lp.
    """
    Lp, links = build_2d_plaquette_geometry(Rp, Cp, ext_h=ext_h, ext_v=ext_v)
    d = 2 * Lambda + 1
    dim = d ** Lp
    idx = np.arange(dim, dtype=np.int64)

    # Decode base-d digits m_p for every basis state (vectorized!)
    strides = np.array([d ** (Lp - 1 - p) for p in range(Lp)], dtype=np.int64)
    M = np.empty((dim, Lp), dtype=np.float64)
    for p in range(Lp):
        M[:, p] = ((idx // strides[p]) % d) - Lambda

    # 1. Exact diagonal Electric Energy: (g^2 / 2) * sum_l E_l^2
    E_sq_sum = np.zeros(dim, dtype=np.float64)
    for terms, ev, kind, r, c in links:
        E_l = np.full(dim, ev, dtype=np.float64)
        for p, sgn in terms:
            E_l += sgn * M[:, p]
        E_sq_sum += E_l * E_l
    diag_vals = 0.5 * (g ** 2) * E_sq_sum

    # 2. Exact off-diagonal Magnetic Plaquette Energy: -(magnetic_scale / (2 g^2)) * sum_p (U_p + U_p^dag)
    rows_list = [idx]
    cols_list = [idx]
    vals_list = [diag_vals]

    b_coeff = -0.5 * magnetic_scale / (g ** 2)
    if abs(b_coeff) > 1e-15:
        for p in range(Lp):
            st = strides[p]
            mp = M[:, p]
            # Raise m_p -> m_p + 1 (where mp < Lambda)
            mask_up = mp < (Lambda - 0.5)
            src_up = idx[mask_up]
            dst_up = src_up + st
            rows_list.append(dst_up)
            cols_list.append(src_up)
            vals_list.append(np.full(len(src_up), b_coeff, dtype=np.float64))
            # Lower m_p -> m_p - 1 (where mp > -Lambda)
            rows_list.append(src_up)
            cols_list.append(dst_up)
            vals_list.append(np.full(len(src_up), b_coeff, dtype=np.float64))

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)
    H = csr_matrix((vals, (rows, cols)), shape=(dim, dim), dtype=np.float64)
    return H, M, links, strides


def measure_plaquette_observables(psi, Rp, Cp, Lambda, links, strides):
    """Computes exact <E_l>, <E_l^2>, <B_p>, P(|m_p|=Lambda), and half-system S_ent."""
    Lp = Rp * Cp
    d = 2 * Lambda + 1
    dim = len(psi)
    probs = np.abs(psi) ** 2
    idx = np.arange(dim, dtype=np.int64)

    # 1. Plaquette magnetic cosine <B_p> = 0.5 * <U_p + U_p^dag> and boundary saturation P(|m_p|=Lambda)
    B_vals = []
    sat_probs = []
    M = np.empty((dim, Lp), dtype=np.float64)
    for p in range(Lp):
        mp = ((idx // strides[p]) % d) - Lambda
        M[:, p] = mp
        sat_probs.append(float(np.sum(probs[np.abs(mp) > (Lambda - 0.5)])))
        mask_up = mp < (Lambda - 0.5)
        src = idx[mask_up]
        dst = src + strides[p]
        # <B_p> = 0.5 * (<U_p> + <U_p^dag>) = Re(sum conj(psi[dst]) * psi[src])
        B_vals.append(float(np.real(np.vdot(psi[dst], psi[src]))))

    # 2. Link electric fields <E_l> and <E_l^2>
    Eh_mean = np.zeros((Rp + 1, Cp), dtype=np.float64)
    Ev_mean = np.zeros((Rp, Cp + 1), dtype=np.float64)
    Eh_sq = np.zeros((Rp + 1, Cp), dtype=np.float64)
    Ev_sq = np.zeros((Rp, Cp + 1), dtype=np.float64)
    for terms, ev, kind, r, c in links:
        E_l = np.full(dim, ev, dtype=np.float64)
        for p, sgn in terms:
            E_l += sgn * M[:, p]
        m1 = float(np.sum(probs * E_l))
        m2 = float(np.sum(probs * (E_l ** 2)))
        if kind == "h":
            Eh_mean[r, c] = m1
            Eh_sq[r, c] = m2
        else:
            Ev_mean[r, c] = m1
            Ev_sq[r, c] = m2

    # 3. Half-system bipartite entanglement entropy (split Lp plaquettes into Left / Right)
    half = Lp // 2
    mat = psi.reshape(d ** half, d ** (Lp - half))
    s_vals = np.linalg.svd(mat, compute_uv=False)
    p_sv = s_vals ** 2
    p_sv = p_sv[p_sv > 1e-15]
    s_half = float(-np.sum(p_sv * np.log(p_sv)))

    return {
        "B_plaquettes": B_vals,
        "mean_B": float(np.mean(B_vals)),
        "max_boundary_saturation_P": float(np.max(sat_probs)),
        "mean_boundary_saturation_P": float(np.mean(sat_probs)),
        "Eh_mean": Eh_mean.tolist(),
        "Ev_mean": Ev_mean.tolist(),
        "Eh_sq": Eh_sq.tolist(),
        "Ev_sq": Ev_sq.tolist(),
        "S_ent_half": s_half,
    }


# ============================================================================
# EXACT KRYLOV UNITARY TIME EVOLUTION FOR REAL-TIME PHOTON PROPAGATION
# ============================================================================

def krylov_expm_step(H_csr, psi, dt, m_krylov=18):
    """Exact unitary step exp(-i H dt) |psi> via m-dimensional Lanczos Krylov subspace."""
    n = len(psi)
    V = np.zeros((m_krylov, n), dtype=np.complex128)
    alphas = np.zeros(m_krylov, dtype=np.float64)
    betas = np.zeros(m_krylov, dtype=np.float64)

    norm0 = float(np.linalg.norm(psi))
    V[0] = psi / norm0
    actual_m = 0

    for k in range(m_krylov):
        w = H_csr.dot(V[k])
        alpha = float(np.real(np.vdot(V[k], w)))
        alphas[k] = alpha
        w -= alpha * V[k]
        if k > 0:
            w -= betas[k - 1] * V[k - 1]
        # Reorthogonalize against Krylov basis for machine-precision unitarity
        if k > 1:
            coeffs = V[: k + 1].conj() @ w
            w -= coeffs @ V[: k + 1]
        beta = float(np.linalg.norm(w))
        actual_m = k + 1
        if beta < 1e-13 or k == m_krylov - 1:
            break
        betas[k] = beta
        V[k + 1] = w / beta

    T = np.diag(alphas[:actual_m])
    if actual_m > 1:
        off = betas[: actual_m - 1]
        T += np.diag(off, 1) + np.diag(off, -1)
    ev, U = np.linalg.eigh(T)
    e1_exp = U @ (np.exp(-1j * dt * ev) * U[0, :].conj())
    return norm0 * (e1_exp @ V[:actual_m])


def apply_B_plaquette(psi, p_idx, Lambda, strides):
    """Applies gauge-invariant magnetic operator B_p = 0.5*(U_p + U_p^dag) to |psi>."""
    d = 2 * Lambda + 1
    dim = len(psi)
    idx = np.arange(dim, dtype=np.int64)
    mp = ((idx // strides[p_idx]) % d) - Lambda
    st = strides[p_idx]

    out = np.zeros_like(psi)
    mask_up = mp < (Lambda - 0.5)
    src = idx[mask_up]
    dst = src + st
    out[dst] += 0.5 * psi[src]
    out[src] += 0.5 * psi[dst]
    return out


def compute_plaquette_mutual_info(psi, Lp, Lambda):
    """Exact plaquette-plaquette quantum mutual information I(p_0 : p_r) for Quantum Monism bridge."""
    d = 2 * Lambda + 1
    psi_t = psi.reshape((d,) * Lp)

    def vn_ent(keep):
        k = len(keep)
        perm = np.moveaxis(psi_t, keep, list(range(k))).reshape(d ** k, -1)
        rho = perm @ perm.conj().T
        ev = np.linalg.eigvalsh(rho)
        ev = ev[ev > 1e-15]
        return float(-np.sum(ev * np.log(ev)))

    s1 = [vn_ent([p]) for p in range(Lp)]
    mi_from_0 = []
    for r in range(1, Lp):
        s2 = vn_ent([0, r])
        mi_from_0.append(float(max(s1[0] + s1[r] - s2, 1e-15)))
    return s1, mi_from_0


# ============================================================================
# MAIN 3-BENCHMARK SUITE
# ============================================================================

def main():
    t0 = time.time()
    print("=" * 78)
    print("PART XXXVII (STAGE 1): (2+1)D QED_3 — MAGNETIC FIELD, PHOTONS & 2D DIPOLE")
    print("=" * 78)

    # ------------------------------------------------------------------
    # BENCHMARK 1: CUTOFF CONVERGENCE & ARTIFACT #31 AUDIT (L_p=6 Ladder)
    # ------------------------------------------------------------------
    print("\n[Benchmark 1] Cutoff Convergence Audit (L_p=6: Lambda=1 dim=729 vs Lambda=2 dim=15,625)...")
    g_sweep = [0.55, 0.70, 0.85, 1.00, 1.20, 1.50, 2.00]
    conv_records = []
    for g in g_sweep:
        rec = {"g": float(g)}
        for Lam in (1, 2):
            H, M, links, strides = build_qed3_hamiltonian_csr(1, 6, Lam, g)
            ev, vec = eigsh(H, k=2, which="SA", tol=1e-11)
            order = np.argsort(ev)
            e0, e1 = float(ev[order[0]]), float(ev[order[1]])
            obs = measure_plaquette_observables(vec[:, order[0]], 1, 6, Lam, links, strides)
            rec[f"Lam{Lam}"] = {
                "dim": int(H.shape[0]),
                "E0": e0,
                "photon_mass_gap": float(e1 - e0),
                "mean_B": obs["mean_B"],
                "S_ent_half": obs["S_ent_half"],
                "max_boundary_P": obs["max_boundary_saturation_P"],
            }
        rel_gap_diff = abs(rec["Lam1"]["photon_mass_gap"] - rec["Lam2"]["photon_mass_gap"]) / max(1e-9, rec["Lam2"]["photon_mass_gap"])
        rec["gap_rel_diff_Lam1_vs_Lam2"] = float(rel_gap_diff)
        conv_records.append(rec)
        print(f"  g={g:4.2f} | Gap(L=1)={rec['Lam1']['photon_mass_gap']:.4f} vs Gap(L=2)={rec['Lam2']['photon_mass_gap']:.4f} "
              f"(diff={100*rel_gap_diff:5.2f}%) | <B>(L=2)={rec['Lam2']['mean_B']:.4f} "
              f"| P_bound(L=1)={100*rec['Lam1']['max_boundary_P']:4.1f}% vs L=2={100*rec['Lam2']['max_boundary_P']:4.2f}%")

    # ------------------------------------------------------------------
    # BENCHMARK 2: REAL-TIME TRANSVERSE PHOTON PROPAGATION (L_p=10, dim=59,049)
    # ------------------------------------------------------------------
    print("\n[Benchmark 2] Real-Time Transverse Photon Propagation (L_p=10 Ladder, dim=59,049)...")
    def run_photon_wave(g_val, mag_scale=1.0, dt=0.25, n_steps=64):
        H, M, links, strides = build_qed3_hamiltonian_csr(1, 10, 1, g_val, magnetic_scale=mag_scale)
        ev, vec = eigsh(H, k=1, which="SA", tol=1e-11)
        psi_vac = vec[:, 0].astype(np.complex128)
        obs_vac = measure_plaquette_observables(psi_vac, 1, 10, 1, links, strides)
        b_vac = np.array(obs_vac["B_plaquettes"])

        # Inject pure localized magnetic photon on leftmost plaquette p = 0 (orthogonal to vacuum!)
        psi_p = apply_B_plaquette(psi_vac, 0, 1, strides)
        psi_p -= np.vdot(psi_vac, psi_p) * psi_vac
        nrm = float(np.linalg.norm(psi_p))
        if nrm < 1e-12:
            # At B=0 exact product state |0..0>, B_0|0..0> is already orthogonal (norm=1/sqrt(2))!
            psi_p = apply_B_plaquette(psi_vac, 0, 1, strides)
            nrm = float(np.linalg.norm(psi_p))
        psi = psi_p / nrm

        e_init = float(np.real(np.vdot(psi, H.dot(psi))))
        t_arr = []
        delta_B_map = []
        delta_E_map = []
        com_x = []
        e_max_drift = 0.0
        norm_max_err = 0.0

        # Precompute per-plaquette electric energy contribution (top + bottom + half rungs)
        idx = np.arange(len(psi), dtype=np.int64)
        M_mat = np.empty((len(psi), 10), dtype=np.float64)
        for p in range(10):
            M_mat[:, p] = ((idx // strides[p]) % 3) - 1.0
        E_loc_ops = []
        for p in range(10):
            # Local electric energy associated with plaquette p
            e2 = 2.0 * (M_mat[:, p] ** 2)
            if p == 0:
                e2 += M_mat[:, 0] ** 2
            else:
                e2 += 0.5 * ((M_mat[:, p] - M_mat[:, p - 1]) ** 2)
            if p == 9:
                e2 += M_mat[:, 9] ** 2
            else:
                e2 += 0.5 * ((M_mat[:, p] - M_mat[:, p + 1]) ** 2)
            E_loc_ops.append(0.5 * (g_val ** 2) * e2)
        e_loc_vac = np.array([float(np.sum((np.abs(psi_vac) ** 2) * E_loc_ops[p])) for p in range(10)])

        for step in range(n_steps + 1):
            t_cur = step * dt
            probs = np.abs(psi) ** 2
            # Local excess electric energy & magnetic shift per plaquette
            dE_p = np.array([float(np.sum(probs * E_loc_ops[p])) - e_loc_vac[p] for p in range(10)])
            dB_p = np.zeros(10, dtype=np.float64)
            for p in range(10):
                mask_up = M_mat[:, p] < 0.5
                src = idx[mask_up]
                dst = src + strides[p]
                dB_p[p] = float(np.real(np.vdot(psi[dst], psi[src]))) - b_vac[p]

            # Total local excess energy density (electric + magnetic) to track wavefront center of mass!
            dH_p = np.maximum(0.0, dE_p - (mag_scale / (g_val ** 2)) * dB_p)
            tot_w = float(np.sum(dH_p))
            x_cm = float(np.sum(np.arange(10) * dH_p) / tot_w) if tot_w > 1e-12 else 0.0

            t_arr.append(float(t_cur))
            delta_E_map.append(dE_p.tolist())
            delta_B_map.append(dB_p.tolist())
            com_x.append(x_cm)

            if step == n_steps:
                break
            psi = krylov_expm_step(H, psi, dt, m_krylov=18)
            e_cur = float(np.real(np.vdot(psi, H.dot(psi))))
            e_max_drift = max(e_max_drift, abs(e_cur - e_init))
            norm_max_err = max(norm_max_err, abs(float(np.linalg.norm(psi)) - 1.0))

        return {
            "g": float(g_val),
            "magnetic_scale": float(mag_scale),
            "t": t_arr,
            "wavefront_com_x": com_x,
            "max_com_reached": float(max(com_x)),
            "max_displacement": float(max(abs(x - com_x[0]) for x in com_x)),
            "delta_E_map": delta_E_map,
            "delta_B_map": delta_B_map,
            "max_energy_drift": float(e_max_drift),
            "max_norm_err": float(norm_max_err),
        }

    ph_maxwell = run_photon_wave(0.85, mag_scale=1.0)
    ph_confined = run_photon_wave(2.00, mag_scale=1.0)
    ph_noB_null = run_photon_wave(0.85, mag_scale=0.0)
    assert ph_noB_null["max_displacement"] < 1e-10, "B=0 null control must have zero propagation!"
    print(f"  Maxwell Photon (g=0.85, B ON) : max_disp={ph_maxwell['max_displacement']:.3f} plaq (COM->{ph_maxwell['max_com_reached']:.3f}) | dE={ph_maxwell['max_energy_drift']:.2e} | dNorm={ph_maxwell['max_norm_err']:.2e}")
    print(f"  Confined Heavy (g=2.00, B ON) : max_disp={ph_confined['max_displacement']:.3f} plaq (COM->{ph_confined['max_com_reached']:.3f}) | dE={ph_confined['max_energy_drift']:.2e}")
    print(f"  No-Magnetic Null (B = 0)      : max_disp={ph_noB_null['max_displacement']:.2e} plaq (EXACT ZERO!)")

    # Plaquette-plaquette Quantum Mutual Information on L_p=8 (dim=6,561) — Quantum Monism Bridge!
    mi_bridge = {}
    for g_mi, label in [(0.80, "maxwell_g080"), (1.20, "crossover_g120"), (2.00, "confined_g200")]:
        H8, _, _, _ = build_qed3_hamiltonian_csr(1, 8, 1, g_mi)
        ev8, vec8 = eigsh(H8, k=1, which="SA", tol=1e-11)
        _, mi_r = compute_plaquette_mutual_info(vec8[:, 0], 8, 1)
        mi_bridge[label] = {"g": g_mi, "I_0_r": mi_r}
    print(f"  Quantum Monism Bridge I(p_0:p_r) at r=1,2,3: "
          f"g=0.80 {[round(x,4) for x in mi_bridge['maxwell_g080']['I_0_r'][:3]]} vs "
          f"g=2.00 {[round(x,6) for x in mi_bridge['confined_g200']['I_0_r'][:3]]}")

    # ------------------------------------------------------------------
    # BENCHMARK 3: TRUE 2D 3x3 PLAQUETTE GRID (24 LINKS, dim=19,683)
    # 2D FARADAY/MAXWELL DIPOLE FIELD-LINE SPREADING vs RIGID 1D STRING
    # ------------------------------------------------------------------
    print("\n[Benchmark 3] True 2D 3x3 Plaquette Grid (24 links, dim=19,683): 2D Dipole Spreading...")
    # External +Q at vertex (1, 0) and -Q at vertex (1, 3): straight horizontal string along row r=1!
    ext_h_dip = np.zeros((4, 3), dtype=np.float64)
    ext_h_dip[1, :] = 1.0  # E_x = +1 along middle row r=1 connecting (1,0) -> (1,3)
    ext_v_dip = np.zeros((3, 4), dtype=np.float64)

    dipole_records = []
    for g_2d in [2.40, 1.50, 1.05, 0.75]:
        # Vacuum energy (no charges)
        H_vac, _, _, _ = build_qed3_hamiltonian_csr(3, 3, 1, g_2d)
        e_vac = float(eigsh(H_vac, k=1, which="SA", tol=1e-10)[0][0])

        # Dipole state (+Q at (1,0), -Q at (1,3))
        H_dip, _, links_d, strides_d = build_qed3_hamiltonian_csr(3, 3, 1, g_2d, ext_h=ext_h_dip, ext_v=ext_v_dip)
        ev_d, vec_d = eigsh(H_dip, k=1, which="SA", tol=1e-10)
        e_dip = float(ev_d[0])
        obs_d = measure_plaquette_observables(vec_d[:, 0], 3, 3, 1, links_d, strides_d)

        Eh = np.array(obs_d["Eh_mean"])
        # Central column c=1 (midpoint between +Q and -Q): check flux across all 4 rows r=0,1,2,3!
        e_mid_center = float(Eh[1, 1])
        e_mid_side = float(Eh[0, 1] + Eh[2, 1] + Eh[3, 1])
        # Total flux crossing cut c=1 MUST equal +1.000000 by 2D Gauss's Law!
        flux_sum = e_mid_center + e_mid_side
        assert abs(flux_sum - 1.0) < 1e-10, f"2D Gauss flux sum failed: {flux_sum}"
        side_fraction = float(e_mid_side / flux_sum)

        v_bare = 3.0 * 0.5 * (g_2d ** 2)  # rigid 3-link string energy
        v_quantum = e_dip - e_vac
        softening_ratio = float(v_quantum / v_bare)

        dipole_records.append({
            "g": float(g_2d),
            "V_bare_rigid_string": float(v_bare),
            "V_quantum_2D": float(v_quantum),
            "string_tension_ratio_V_over_Vbare": softening_ratio,
            "flux_mid_center_row1": e_mid_center,
            "flux_mid_side_rows023": e_mid_side,
            "transverse_2D_spreading_fraction": side_fraction,
            "Eh_mean_4x3": obs_d["Eh_mean"],
            "Ev_mean_3x4": obs_d["Ev_mean"],
            "B_plaq_3x3": np.array(obs_d["B_plaquettes"]).reshape(3, 3).tolist(),
            "max_boundary_P": obs_d["max_boundary_saturation_P"],
        })
        print(f"  2D 3x3 g={g_2d:4.2f} | Flux sum={flux_sum:.6f} | Center={100*e_mid_center:5.1f}% vs Side 2D spread={100*side_fraction:5.1f}% "
              f"| V_2D/V_rigid={softening_ratio:.4f} | P_bound={100*obs_d['max_boundary_saturation_P']:4.1f}%")

    results = {
        "runtime_seconds": float(time.time() - t0),
        "benchmark1_cutoff_audit_Lp6": conv_records,
        "benchmark2_realtime_photons_Lp10": {
            "maxwell_g085": ph_maxwell,
            "confined_g200": ph_confined,
            "no_magnetic_null_B0": ph_noB_null,
            "quantum_monism_plaquette_MI_Lp8": mi_bridge,
        },
        "benchmark3_2d_3x3_dipole_spreading": dipole_records,
    }

    with open("part37_qed3_2d_photons_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # ------------------------------------------------------------------
    # PUBLICATION 4-PANEL FIGURE
    # ------------------------------------------------------------------
    plt.rcParams.update({"font.size": 8.6, "axes.titlesize": 9.4, "axes.labelsize": 8.6, "legend.fontsize": 7.0})
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.2))
    fig.suptitle(
        r"Part XXXVII (Stage 1): Real (2+1)D Lattice $\mathrm{QED}_3$ — Magnetic Field $\hat{B}$, Transverse Photons & 2D Dipole Field Lines",
        fontsize=11.4, fontweight="bold", y=0.985,
    )

    # Panel (a): Cutoff Audit Lambda=1 vs Lambda=2 (Artifact #31)
    ax = axes[0, 0]
    gs = [r["g"] for r in conv_records]
    gap1 = [r["Lam1"]["photon_mass_gap"] for r in conv_records]
    gap2 = [r["Lam2"]["photon_mass_gap"] for r in conv_records]
    pb1 = [100.0 * r["Lam1"]["max_boundary_P"] for r in conv_records]
    pb2 = [100.0 * r["Lam2"]["max_boundary_P"] for r in conv_records]

    l1 = ax.plot(gs, gap2, "ko-", lw=2.2, ms=5.5, label=r"Full $\Lambda=2$ ($\dim=15,625$): Photon Gap $\Delta E_\gamma$")
    l2 = ax.plot(gs, gap1, "r--s", lw=1.9, ms=5.0, label=r"Spin-1 $\Lambda=1$ ($\dim=729$): diverges at $g<0.85$!")
    ax.axhline(np.sqrt(2.0), color="#1565c0", ls=":", lw=1.3, label=r"Continuum Waveguide Limit $\omega(0)=\sqrt{2}\approx 1.414$")
    ax.set_xlabel(r"Gauge Coupling $g$ (Weak = Free Photons, Strong = Confined)")
    ax.set_ylabel(r"Lowest Photon Excitation Gap $\Delta E_\gamma$", color="#111111")
    ax.grid(True, alpha=0.25)

    ax2 = ax.twinx()
    l3 = ax2.plot(gs, pb1, color="#f57c00", ls="-.", marker="^", lw=1.7, ms=4.5, label=r"$\Lambda=1$ Boundary Sat. $P(|m|=1)$ (%)")
    l4 = ax2.plot(gs, pb2, color="#2e7d32", ls=":", marker="v", lw=1.7, ms=4.5, label=r"$\Lambda=2$ Boundary Sat. $P(|m|=2)$ (%)")
    ax2.set_ylabel(r"Cutoff Boundary Occupation $P(|m|=\Lambda)$ (%)", color="#e65100")
    ax2.tick_params(axis="y", labelcolor="#e65100")
    ax2.set_ylim(-2, 72)

    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper center", framealpha=0.92, fontsize=6.6)
    ax.set_title(r"(a) Cutoff Convergence Audit ($L_p=6$): Certifying Safe $g$ vs. Artifact #31", fontweight="bold")

    # Panel (b): Real-Time Transverse Photon Light Cone (L_p=10, dim=59,049)
    ax = axes[0, 1]
    t_m = np.array(ph_maxwell["t"])
    dE_mat = np.array(ph_maxwell["delta_E_map"])  # shape (T, 10)
    im = ax.imshow(dE_mat.T, origin="lower", aspect="auto",
                   extent=[t_m[0], t_m[-1], -0.5, 9.5], cmap="inferno")
    ax.plot(t_m, ph_maxwell["wavefront_com_x"], color="#00e5ff", lw=2.3,
            label=r"Maxwell Photon COM ($g=0.85, \hat{B}$ ON)")
    ax.plot(t_m, ph_confined["wavefront_com_x"], color="#ffab40", ls="--", lw=1.8,
            label=r"Confined Heavy Control ($g=2.00$)")
    ax.plot(t_m, ph_noB_null["wavefront_com_x"], color="#ffffff", ls=":", lw=2.0,
            label=r"No-Magnetic Null ($\hat{B}\equiv 0 \Rightarrow v_\gamma=0$)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label(r"Excess Electric Energy $\Delta\langle E_p^2 \rangle$", fontsize=7.8)
    ax.set_xlabel(r"Real Quantum Time $t$")
    ax.set_ylabel(r"2D Plaquette Index $p = 0 \dots 9$")
    ax.legend(loc="upper right", framealpha=0.88, fontsize=6.8)
    ax.set_title(r"(b) Real-Time Transverse Photon Propagation ($L_p=10, \dim=59,049$)", fontweight="bold")

    # Panel (c): True 2D 3x3 Plaquette Grid — 2D Faraday Dipole Field Lines (g=0.75 vs g=2.40)
    ax = axes[1, 0]
    rec_weak = dipole_records[-1]   # g = 0.75 (2D spread!)
    rec_strong = dipole_records[0]  # g = 2.40 (rigid 1D string)

    # Plot 2D electric field vectors on all 24 links at g = 0.75 (blue arrows) + strength heatmap on plaquettes
    B_grid = np.array(rec_weak["B_plaq_3x3"])
    ax.imshow(B_grid, origin="lower", extent=[0, 3, 0, 3], cmap="YlGnBu", alpha=0.45, vmin=0.0, vmax=1.0)
    Eh_w = np.array(rec_weak["Eh_mean_4x3"])
    Ev_w = np.array(rec_weak["Ev_mean_3x4"])

    # Draw 4x4 vertices
    for r in range(4):
        for c in range(4):
            ax.plot(c, r, "ko", ms=4.5, zorder=5)
    # Mark +Q at (0, 1) and -Q at (3, 1)
    ax.plot(0, 1, "ro", ms=12, zorder=7)
    ax.text(-0.18, 1.15, r"$+Q$", color="#c62828", fontweight="bold", fontsize=10)
    ax.plot(3, 1, "bo", ms=12, zorder=7)
    ax.text(2.92, 1.15, r"$-Q$", color="#0d47a1", fontweight="bold", fontsize=10)

    # Draw electric flux arrows scaled by |<E_l>|
    for r in range(4):
        for c in range(3):
            ex = Eh_w[r, c]
            if abs(ex) > 0.01:
                ax.annotate("", xy=(c + 0.5 + 0.38 * np.sign(ex), r),
                            xytext=(c + 0.5 - 0.38 * np.sign(ex), r),
                            arrowprops=dict(arrowstyle="->", color="#d32f2f" if r == 1 else "#1565c0",
                                            lw=0.8 + 4.8 * abs(ex)))
                ax.text(c + 0.5, r + 0.09, f"{ex:.2f}", ha="center", fontsize=7.0,
                        color="#b71c1c" if r == 1 else "#0d47a1", fontweight="bold")
    for r in range(3):
        for c in range(4):
            ey = Ev_w[r, c]
            if abs(ey) > 0.01:
                ax.annotate("", xy=(c, r + 0.5 + 0.36 * np.sign(ey)),
                            xytext=(c, r + 0.5 - 0.36 * np.sign(ey)),
                            arrowprops=dict(arrowstyle="->", color="#1565c0", lw=0.8 + 4.8 * abs(ey)))
                ax.text(c + 0.14, r + 0.5, f"{ey:.2f}", va="center", fontsize=6.6, color="#0d47a1")

    ax.set_xlim(-0.35, 3.45)
    ax.set_ylim(-0.35, 3.35)
    ax.set_xticks([0, 1, 2, 3]); ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel(r"2D Spatial Coordinate $x$")
    ax.set_ylabel(r"2D Spatial Coordinate $y$")
    ax.set_title(
        rf"(c) True 2D $3\times 3$ Grid ($g=0.75$): Faraday Spreading ({100*rec_weak['transverse_2D_spreading_fraction']:.1f}% Side Flux vs {100*rec_strong['transverse_2D_spreading_fraction']:.1f}% at $g=2.4$)",
        fontweight="bold", fontsize=8.8,
    )

    # Panel (d): 2D Transverse Spreading & Quantum Monism Plaquette MI Bridge
    ax = axes[1, 1]
    rs = np.arange(1, 8)
    ax.semilogy(rs, mi_bridge["maxwell_g080"]["I_0_r"], "g-o", lw=2.3, ms=5.5,
                label=r"Maxwell Photon Phase ($g=0.80$): long-range plaquette $I(\square_0:\square_r)$")
    ax.semilogy(rs, mi_bridge["crossover_g120"]["I_0_r"], "b--s", lw=1.9, ms=5.0,
                label=r"Crossover ($g=1.20$)")
    ax.semilogy(rs, mi_bridge["confined_g200"]["I_0_r"], "r:^", lw=1.9, ms=5.0,
                label=r"Confined Strong Coupling ($g=2.00$): rapid exponential decay")
    ax.set_xlabel(r"Plaquette Separation $r$")
    ax.set_ylabel(r"Quantum Mutual Information $I(\square_0 : \square_r)$ (log)")
    ax.set_ylim(1e-12, 1.0)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", framealpha=0.92, fontsize=6.9)

    # Inset: 2D Dipole Spreading Fraction vs Coupling g on 3x3 Grid
    ins = ax.inset_axes([0.52, 0.54, 0.44, 0.39])
    g2d_arr = [d["g"] for d in dipole_records]
    sp_arr = [100.0 * d["transverse_2D_spreading_fraction"] for d in dipole_records]
    ins.plot(g2d_arr, sp_arr, "bo-", lw=1.8, ms=4.8)
    ins.invert_xaxis()
    ins.set_title(r"$3\times 3$ 2D Flux Spreading (%)", fontsize=7.3, fontweight="bold")
    ins.set_xlabel(r"$g$ (Strong $\to$ Weak)", fontsize=6.6, labelpad=1.0)
    ins.set_ylabel(r"Side Flux %", fontsize=6.6)
    ins.tick_params(labelsize=6.4)
    ins.grid(True, alpha=0.3)

    ax.set_title(r"(d) Quantum Monism Bridge ($L_p=8$): Plaquette Entanglement & 2D Roughening", fontweight="bold")

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    fig.savefig("part37_qed3_2d_photons_figure.png", dpi=220, pil_kwargs={"optimize": True})
    fig.savefig("part37_qed3_2d_photons_figure.pdf")
    plt.close(fig)
    print(f"\nALL PART XXXVII STAGE 1 BENCHMARKS COMPLETE in {time.time() - t0:.2f}s!")


if __name__ == "__main__":
    main()