#!/usr/bin/env python3
"""
Part XLII-B: Long-Anneal X-Ray of Pure Z_2-Phase Self-Assembly (Clifford Trap vs Flat 2D pi-Torus)
==================================================================================================
Tests on N=64, k0=4 (0 hidden coordinates, 60,000 steps per run with local pivot + global 2-swaps
and Z_2 sign flips):
  - Pure Z_2 (ks = 0.00, 2 seeds): Does bare Dirac vacuum energy E_vac[J] collapse into disconnected
    4D Clifford hypercubes Q_4 / Hadamard K_{4,4} (E/N -> -1.000, small D, high p_std) or form 2D?
  - Z_2 + Flat Faces (ks = 0.30, 0.60): When E_vac[J] and sum(p_e-2)^2 cooperate as ALLIES, what
    emergent manifold crystallizes (Diam, d_s, pi-flux r_ent, light cone, Bell CHSH(5), X-ray)?
  - Bonus check: Lieb pi-flux vacuum on our real N=36 E=0 twisted 2D torus from Part XL-C!

Strict float64 throughout. Outputs JSON + 4-panel PNG/PDF to results/part42/ & figures/part42/.
"""

import json
import math
import os
import time
from collections import deque

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# =============================================================================
# 1. Exact Benchmarks & Signed Graph Diagnostics (strict float64)
# =============================================================================

def make_2d_torus_pi_flux_B(L: int) -> np.ndarray:
    A_pts = [(x, y) for x in range(L) for y in range(L) if (x + y) % 2 == 0]
    B_pts = [(x, y) for x in range(L) for y in range(L) if (x + y) % 2 == 1]
    am = {p: i for i, p in enumerate(A_pts)}; bm = {p: i for i, p in enumerate(B_pts)}
    h = len(A_pts)
    B = np.zeros((h, h), dtype=np.float64)
    for x, y in A_pts:
        u = am[(x, y)]
        B[u, bm[((x + 1) % L, y)]] = 1.0
        B[u, bm[((x - 1) % L, y)]] = 1.0
        sy = 1.0 if (x % 2 == 0) else -1.0
        B[u, bm[(x, (y + 1) % L)]] = sy
        B[u, bm[(x, (y - 1) % L)]] = sy
    return B


def make_four_Q4_pi_flux_B() -> np.ndarray:
    B = np.zeros((32, 32), dtype=np.float64)
    A_loc = [v for v in range(16) if bin(v).count("1") % 2 == 0]
    B_loc = [v for v in range(16) if bin(v).count("1") % 2 == 1]
    am = {v: i for i, v in enumerate(A_loc)}; bm = {v: i for i, v in enumerate(B_loc)}
    for blk in range(4):
        off = blk * 8
        for v in A_loc:
            u = off + am[v]
            for bit in range(4):
                w = v ^ (1 << bit)
                sgn = 1.0 if (bin(v & ((1 << bit) - 1)).count("1") % 2 == 0) else -1.0
                B[u, off + bm[w]] = sgn
    return B


def make_random_u1_signed_B(half=32, k0=4, seed=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    B = np.zeros((half, half), dtype=np.float64)
    edges = []
    for s in range(k0):
        for u in range(half):
            v = (u + s) % half
            B[u, v] = 1.0
            edges.append((u, v))
    ne = len(edges)
    for _ in range(30 * ne):
        e1, e2 = int(rng.integers(0, ne)), int(rng.integers(0, ne))
        if e1 == e2:
            continue
        u1, v1 = edges[e1]; u2, v2 = edges[e2]
        if u1 == u2 or v1 == v2 or B[u1, v2] > 0.5 or B[u2, v1] > 0.5:
            continue
        B[u1, v1] = B[u2, v2] = 0.0; B[u1, v2] = B[u2, v1] = 1.0
        edges[e1] = (u1, v2); edges[e2] = (u2, v1)
    for u, v in edges:
        B[u, v] = 1.0 if rng.random() < 0.5 else -1.0
    return B


def block_to_full_signed(B: np.ndarray) -> np.ndarray:
    h = B.shape[0]
    J = np.zeros((2 * h, 2 * h), dtype=np.float64)
    J[:h, h:] = B; J[h:, :h] = B.T
    return J


def shortest_path_matrix(A_abs: np.ndarray) -> np.ndarray:
    N = A_abs.shape[0]
    adj = [np.where(A_abs[i] > 0.5)[0].tolist() for i in range(N)]
    D = np.full((N, N), -1, dtype=np.int32)
    for s in range(N):
        D[s, s] = 0
        q = deque([s])
        while q:
            u = q.popleft(); du = D[s, u] + 1
            for w in adj[u]:
                if D[s, w] == -1:
                    D[s, w] = du; q.append(w)
    return D


def binary_entropy(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-15, 1.0 - 1e-15)
    return -(pc * np.log(pc) + (1.0 - pc) * np.log(1.0 - pc))


def full_signed_diagnostics(name: str, B_signed: np.ndarray, k0: int = 4):
    h = B_signed.shape[0]
    N = 2 * h
    J = block_to_full_signed(B_signed)
    A = np.abs(J)
    Au = np.abs(B_signed)

    # Exact 4-cycles & pi-flux fraction
    triv = float(2 * k0 - 1)
    us, vs = np.where(Au > 0.5)
    p_e = np.round(((Au @ Au.T) @ Au - triv)[us, vs]).astype(np.int32)
    q_e = np.round((B_signed * ((B_signed @ B_signed.T) @ B_signed) - triv)[us, vs]).astype(np.int32)
    n_4cyc = float(np.sum(p_e)) / 4.0
    n_pi = float(np.sum(0.5 * (p_e - q_e))) / 4.0
    pi_frac = (n_pi / n_4cyc) if n_4cyc > 0.5 else 0.0
    err2 = float(np.sum((p_e - 2.0) ** 2))

    # Connectivity & Diameter
    D_mat = shortest_path_matrix(A)
    comp_sizes = np.sum(D_mat >= 0, axis=1)
    gcc = float(np.max(comp_sizes)) / float(N)
    vis = np.zeros(N, dtype=bool); comp_list = []
    for i in range(N):
        if not vis[i]:
            mask = D_mat[i] >= 0
            vis[mask] = True
            comp_list.append(int(np.sum(mask)))
    comp_list.sort(reverse=True)
    diam = int(np.max(D_mat)) if np.any(D_mat > 0) else 0

    # Spectral dimension d_s(t) on unsigned topology A
    L_mat = np.diag(np.sum(A, axis=1)) - A
    mu = np.maximum(np.linalg.eigvalsh(L_mat), 0.0)
    t_ds = np.logspace(-0.8, 0.8, 80)
    ds_vals = []
    for t in t_ds:
        w = np.exp(-mu * t); P = float(np.sum(w))
        ds_vals.append((2.0 * t * float(np.sum(mu * w)) / P) if P > 1e-300 else 0.0)
    ds_peak = float(max(ds_vals))

    # Exact pi-flux Dirac vacuum E_vac & entanglement geometry r(d_ent, d_graph)
    evals, evecs = np.linalg.eigh(-J)
    tol = 1e-9
    occ = np.zeros(N)
    below = evals < -tol; at0 = np.abs(evals) <= tol
    occ[below] = 1.0
    if np.any(at0):
        occ[at0] = float(N // 2 - int(np.sum(below))) / float(np.sum(at0))
    E_vac_pn = float(np.sum(evals * occ)) / float(N)
    C = (evecs * occ[None, :]) @ evecs.T
    Cd = np.diag(C); S1 = binary_entropy(Cd)
    Tr = Cd[:, None] + Cd[None, :]; Diff = Cd[:, None] - Cd[None, :]
    Disc = np.sqrt(np.maximum(0.0, Diff * Diff + 4.0 * C * C))
    S2 = binary_entropy(0.5 * (Tr + Disc)) + binary_entropy(0.5 * (Tr - Disc))
    I_mat = np.maximum(0.0, S1[:, None] + S1[None, :] - S2)
    np.fill_diagonal(I_mat, 0.0)
    iu, ju = np.triu_indices(N, k=1)
    mv = (D_mat[iu, ju] > 0) & (I_mat[iu, ju] > 1e-10)
    r_ent = float(np.corrcoef(D_mat[iu, ju][mv].astype(np.float64), -np.log(I_mat[iu, ju][mv]))[0, 1]) if np.sum(mv) > 5 else 0.0

    # Quantum light cone on signed Hamiltonian H = -J
    gcc_nodes = np.where(comp_sizes == np.max(comp_sizes))[0]
    origins = gcc_nodes[::max(1, len(gcc_nodes) // 12)][:12]
    t_lc = np.linspace(0.0, 3.5, 71)
    r_mean = np.zeros_like(t_lc)
    for v0 in origins:
        c0 = evecs[v0, :]
        dv = D_mat[v0, :].astype(np.float64); val = dv >= 0
        for ti, t in enumerate(t_lc):
            psi = evecs @ (np.exp(-1j * evals * t) * c0)
            r_mean[ti] += float(np.sum((np.abs(psi[val]) ** 2) * dv[val]))
    r_mean /= float(len(origins))
    rmax = float(np.max(r_mean))
    tsat = max(3, min(int(np.argmax(r_mean >= 0.65 * rmax)), len(t_lc) - 1)) if rmax > 1e-6 else 3
    slope, ic = np.polyfit(t_lc[:tsat + 1], r_mean[:tsat + 1], 1)
    pred = slope * t_lc[:tsat + 1] + ic
    r2_lc = 1.0 - float(np.sum((r_mean[:tsat + 1] - pred) ** 2)) / max(float(np.sum((r_mean[:tsat + 1] - np.mean(r_mean[:tsat + 1])) ** 2)), 1e-15)

    # Bell CHSH(t=5.0) survival for 1->2 divided pair with face-curvature defect coupling
    deg = np.sum(A, axis=1)
    p_mat = np.where(A > 0.5, (A @ A) @ A - deg[:, None] - deg[None, :] + 1.0, 0.0)
    p_node = np.sum(p_mat, axis=1) / np.maximum(deg, 1.0)
    V_def = 0.65 * (0.5 * (p_node - float(np.mean(p_node))))
    u0 = int(gcc_nodes[0]); v0_b = int(np.where(A[u0] > 0.5)[0][0])
    eu, Uu = np.linalg.eigh(-J + np.diag(V_def)); ed, Ud = np.linalg.eigh(-J - np.diag(V_def))
    phu, phd = np.exp(-1j * eu * 5.0), np.exp(-1j * ed * 5.0)
    coh = abs(np.vdot(Ud @ (phd * Ud[u0]), Uu @ (phu * Uu[u0])) * np.vdot(Uu @ (phu * Uu[v0_b]), Ud @ (phd * Ud[v0_b])))
    chsh5 = 2.0 * math.sqrt(1.0 + coh * coh)

    return {
        "name": name, "E_vac_pn": E_vac_pn, "err2": err2, "n_4cyc": n_4cyc, "pi_frac": pi_frac,
        "p_mean": float(np.mean(p_e)), "p_std": float(np.std(p_e)),
        "gcc": gcc, "n_comp": len(comp_list), "comp_sizes": comp_list,
        "diam": diam, "ds_peak": ds_peak, "c_eff": float(slope), "r2_lc": r2_lc,
        "r_ent": r_ent, "chsh5": chsh5,
    }


def anneal_z2_long(half=32, k0=4, kappa_surf=0.0, p0=2.0, n_steps=55000, seed=42):
    """Long 55k-step annealing with Z_2 sign flips (45%), local pivot 2-swaps (35%), global 2-swaps (20%)."""
    rng = np.random.default_rng(seed)
    B = make_random_u1_signed_B(half, k0, seed + 1000)
    us, vs = np.where(np.abs(B) > 0.5)
    edges = list(zip(us.tolist(), vs.tolist()))
    M = len(edges)

    def eval_F(Bm):
        Ev = float(-np.sum(np.linalg.svd(Bm, compute_uv=False)))
        if kappa_surf == 0.0:
            return Ev
        A = np.abs(Bm)
        P = (A @ A.T) @ A - float(2 * k0 - 1)
        uu, vv = np.where(A > 0.5)
        return Ev + kappa_surf * float(np.sum((P[uu, vv] - p0) ** 2))

    F_curr = eval_F(B)
    B_best = B.copy(); F_best = F_curr
    T_hi, T_lo = 1.6, 0.003
    log_r = math.log(T_lo / T_hi)

    for step in range(n_steps):
        temp = T_hi * math.exp(log_r * (step / max(1, n_steps - 1)))
        mv = rng.random()
        if mv < 0.45:
            ei = int(rng.integers(0, M))
            u, v = edges[ei]
            B[u, v] = -B[u, v]
            F_new = eval_F(B)
            dF = F_new - F_curr
            if dF <= 0.0 or rng.random() < math.exp(-dF / temp):
                F_curr = F_new
                if F_curr < F_best:
                    F_best = F_curr; B_best = B.copy()
            else:
                B[u, v] = -B[u, v]
        else:
            # Pick two edges (local pivot or global)
            if mv < 0.80:
                # Local pivot in B: pick w, 2 neighbors u1, u2 in A, and other neighbors v1, v2
                w = int(rng.integers(0, half))
                nbs = np.where(np.abs(B[:, w]) > 0.5)[0]
                i1 = int(rng.integers(0, k0))
                i2 = int(rng.integers(0, k0 - 1))
                if i2 >= i1:
                    i2 += 1
                u1, u2 = int(nbs[i1]), int(nbs[i2])
                nb1 = [int(z) for z in np.where(np.abs(B[u1]) > 0.5)[0] if int(z) != w]
                nb2 = [int(z) for z in np.where(np.abs(B[u2]) > 0.5)[0] if int(z) != w]
                v1 = nb1[int(rng.integers(0, len(nb1)))]
                v2 = nb2[int(rng.integers(0, len(nb2)))]
                if u1 == u2 or v1 == v2 or abs(B[u1, v2]) > 0.5 or abs(B[u2, v1]) > 0.5:
                    continue
                e1 = edges.index((u1, v1))
                e2 = edges.index((u2, v2))
            else:
                e1 = int(rng.integers(0, M))
                e2 = int(rng.integers(0, M - 1))
                if e2 >= e1:
                    e2 += 1
                u1, v1 = edges[e1]; u2, v2 = edges[e2]
                if u1 == u2 or v1 == v2 or abs(B[u1, v2]) > 0.5 or abs(B[u2, v1]) > 0.5:
                    continue

            s1o, s2o = B[u1, v1], B[u2, v2]
            s1n = 1.0 if rng.random() < 0.5 else -1.0
            s2n = 1.0 if rng.random() < 0.5 else -1.0
            B[u1, v1] = 0.0; B[u2, v2] = 0.0
            B[u1, v2] = s1n; B[u2, v1] = s2n
            F_new = eval_F(B)
            dF = F_new - F_curr
            if dF <= 0.0 or rng.random() < math.exp(-dF / temp):
                F_curr = F_new
                edges[e1] = (u1, v2); edges[e2] = (u2, v1)
                if F_curr < F_best:
                    F_best = F_curr; B_best = B.copy()
            else:
                B[u1, v2] = 0.0; B[u2, v1] = 0.0
                B[u1, v1] = s1o; B[u2, v2] = s2o

    return B_best, F_best


def spectral_xy(B_signed: np.ndarray):
    A = np.abs(block_to_full_signed(B_signed))
    L = np.diag(np.sum(A, axis=1)) - A
    ev, U = np.linalg.eigh(L)
    nz = np.where(ev > 1e-8)[0]
    if len(nz) >= 2:
        return U[:, nz[0]], U[:, nz[1]]
    ang = np.linspace(0, 2 * math.pi, A.shape[0], endpoint=False)
    return np.cos(ang), np.sin(ang)


def main():
    t0 = time.perf_counter()
    os.makedirs("results/part42", exist_ok=True)
    os.makedirs("figures/part42", exist_ok=True)

    hdr = (
        f"{'Manifold / Run':<24} | {'E/N':>8} | {'err2':>4} | {'4cyc':>4} | {'pi%':>5} | "
        f"{'p_e(m+-sd)':>10} | {'GCC(nc)':>7} | {'D':>2} | {'ds':>4} | {'r_ent':>5} | {'CHSH5':>5}"
    )
    print("=" * len(hdr))
    print("PART XLII-B: LONG-ANNEAL X-RAY — PURE Z_2 CLIFFORD TRAP (ks=0) vs FLAT 2D pi-TORUS (ks>0)")
    print("=" * len(hdr))

    def prow(st):
        print(
            f"{st['name']:<24} | {st['E_vac_pn']:8.5f} | {st['err2']:4.0f} | {st['n_4cyc']:4.0f} | "
            f"{st['pi_frac']*100:5.1f} | {st['p_mean']:4.2f}+-{st['p_std']:4.2f} | "
            f"{st['gcc']:4.2f}({st['n_comp']:1d}) | {st['diam']:2d} | {st['ds_peak']:4.2f} | "
            f"{st['r_ent']:5.3f} | {st['chsh5']:5.3f}"
        )

    print(hdr)
    print("-" * len(hdr))
    refs = [
        full_signed_diagnostics("Ref: 2D 8x8 pi-Torus", make_2d_torus_pi_flux_B(8)),
        full_signed_diagnostics("Ref: 4x Q4 Clifford", make_four_Q4_pi_flux_B()),
        full_signed_diagnostics("Ref: Rand U(1) Z2 Exp", make_random_u1_signed_B(32, 4, 707)),
    ]
    for r in refs:
        prow(r)
    print("-" * len(hdr))

    runs_cfg = [
        ("Pure Z2 (ks=0.00) #1", 0.00, 42101),
        ("Pure Z2 (ks=0.00) #2", 0.00, 42102),
        ("Z2 + Flat (ks=0.35)", 0.35, 42103),
        ("Z2 + Flat (ks=0.70)", 0.70, 42104),
    ]
    run_stats = []
    run_Bs = {}
    for lbl, ks, sd in runs_cfg:
        Bm, Fm = anneal_z2_long(half=32, k0=4, kappa_surf=ks, p0=2.0, n_steps=55000, seed=sd)
        st = full_signed_diagnostics(lbl, Bm, k0=4)
        run_stats.append(st)
        run_Bs[lbl] = Bm
        prow(st)

    # Bonus: Check Lieb pi-flux on our real exact E=0 N=36 twisted 2D torus from Part XL-C!
    p36 = "results/part40/A_2d_N36_exact_zero_defect.npy"
    bonus36 = None
    if os.path.isfile(p36):
        A36 = np.load(p36).astype(np.float64)
        B36_0 = A36[:18, 18:]
        # Optimize Lieb signs on fixed N=36 E=0 twisted torus
        rng36 = np.random.default_rng(3636)
        B36 = B36_0.copy()
        u36, v36 = np.where(B36 > 0.5)
        e36 = list(zip(u36.tolist(), v36.tolist()))
        for u, v in e36:
            B36[u, v] = 1.0 if rng36.random() < 0.5 else -1.0
        Ec = float(-np.sum(np.linalg.svd(B36, compute_uv=False)))
        Bb, Eb = B36.copy(), Ec
        for step in range(4000):
            tp = 0.6 * math.exp(math.log(0.002 / 0.6) * (step / 3999.0))
            ei = int(rng36.integers(0, len(e36)))
            u, v = e36[ei]; B36[u, v] = -B36[u, v]
            En = float(-np.sum(np.linalg.svd(B36, compute_uv=False)))
            if En <= Ec or rng36.random() < math.exp(-(En - Ec) / tp):
                Ec = En
                if Ec < Eb:
                    Eb = Ec; Bb = B36.copy()
            else:
                B36[u, v] = -B36[u, v]
        st36_0 = full_signed_diagnostics("N=36 E=0 Rose (0-Flux)", B36_0, k0=4)
        st36_pi = full_signed_diagnostics("N=36 E=0 Rose (pi-Flux)", Bb, k0=4)
        print("-" * len(hdr))
        prow(st36_0)
        prow(st36_pi)
        bonus36 = {"zero_flux": st36_0, "pi_flux": st36_pi}

    out_json = {
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "refs": refs,
        "runs": run_stats,
        "bonus_N36_twisted_rose": bonus36,
    }
    json_path = "results/part42/part42b_z2_xray_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)

    # 4-Panel X-Ray Comparison Figure
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 10.6))
    fig.suptitle(
        r"Part XLII-B: Long-Anneal Spectral X-Ray — Pure $\mathbb{Z}_2$ Clifford Collapse ($k_s=0$) vs Flat $\pi$-Flux 2D Space ($k_s>0$)",
        fontsize=12.2, fontweight="bold", y=0.98,
    )

    plot_items = [
        (axes[0, 0], "Pure Z2 (ks=0.00) #1", "(a)"),
        (axes[0, 1], "Pure Z2 (ks=0.00) #2", "(b)"),
        (axes[1, 0], "Z2 + Flat (ks=0.35)", "(c)"),
        (axes[1, 1], "Z2 + Flat (ks=0.70)", "(d)"),
    ]
    stat_by_name = {s["name"]: s for s in run_stats}

    for ax, nm, tag in plot_items:
        Bm = run_Bs[nm]
        st = stat_by_name[nm]
        x, y = spectral_xy(Bm)
        us, vs = np.where(np.abs(Bm) > 0.5)
        for u, v in zip(us, vs):
            sgn = Bm[u, v]
            col = "#2266aa" if sgn > 0 else "#cc4444"
            ls = "-" if sgn > 0 else "--"
            ax.plot([x[u], x[32 + v]], [y[u], y[32 + v]], ls, color=col, alpha=0.52, lw=1.15)
        ax.scatter(x[:32], y[:32], s=32, color="#ff00aa", edgecolors="k", lw=0.5, zorder=5)
        ax.scatter(x[32:], y[32:], s=32, color="#00b4d8", edgecolors="k", lw=0.5, zorder=5)
        ax.set_title(
            rf"{tag} {nm}: $E/N={st['E_vac_pn']:.4f}, \pi={st['pi_frac']*100:.0f}\%, D={st['diam']}, r_{{\mathrm{{ent}}}}={st['r_ent']:.2f}, \mathrm{{CHSH}}={st['chsh5']:.2f}$",
            fontsize=9.3,
        )
        ax.set_xlabel(r"Fiedler Mode $v_1$"); ax.set_ylabel(r"Mode $v_2$")
        ax.set_aspect("equal", adjustable="datalim"); ax.grid(alpha=0.20)

    plt.tight_layout(rect=[0, 0.0, 1, 0.95])
    png_path = "figures/part42/part42b_z2_clifford_vs_flat_xray.png"
    pdf_path = "figures/part42/part42b_z2_clifford_vs_flat_xray.pdf"
    fig.savefig(png_path, dpi=210, pil_kwargs={"optimize": True})
    fig.savefig(pdf_path)
    plt.close(fig)

    print(f"\n[DONE] Elapsed: {time.perf_counter() - t0:.1f}s | Saved JSON & FIG to results/part42 & figures/part42")


if __name__ == "__main__":
    main()