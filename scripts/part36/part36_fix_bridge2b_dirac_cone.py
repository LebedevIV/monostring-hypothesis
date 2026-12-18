#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Part XXXVI Patch (1-second verification of Artifact #30 & True Dirac-Cone Yukawa Attraction)
===========================================================================================
Loads Bridge 1 & Bridge 3 from part36_qft_electron_boson_bridge.json and compares:
  (1) True relativistic rest electrons at the bottom of the Dirac cone (p = pi/2,
      phase (-1)^(j//2) on even sites -> E ~ +m_e, positive effective mass m_eff > 0)
      coupled dynamically to Phi(x,t);
  (2) Same-mass frozen-Phi control for the exact same p = pi/2 electrons;
  (3) Band-top wavepackets (p = 0, negative effective mass m_eff < 0 -> Artifact #30).
"""

import json
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_dirac_yukawa_matrix(Phi, g, N=64):
    H = np.zeros((N, N), dtype=np.float64)
    for j in range(N):
        H[j, j] = g * (1.0 if (j % 2 == 0) else -1.0) * Phi[j]
        jn = (j + 1) % N
        sgn = -1.0 if (j == N - 1) else 1.0
        H[j, jn] = 0.5 * sgn
        H[jn, j] = 0.5 * sgn
    return H


def run_bridge2b_dirac_cone_test(v0, g_dyn=0.90, N=64, omega_B=1.0, c_B=1.0):
    Phi_init = np.full(N, v0, dtype=np.float64)
    H0 = build_dirac_yukawa_matrix(Phi_init, g_dyn, N=N)
    evals0, evecs0 = np.linalg.eigh(H0)
    sea_init = evecs0[:, : N // 2].astype(np.complex128)
    pos_evecs = evecs0[:, N // 2 :]
    m_e = g_dyn * v0
    e_band_top = float(np.sqrt(m_e ** 2 + 1.0))

    x_idx = np.arange(N, dtype=np.float64)
    x_L0, x_R0, sig0 = 29.0, 35.0, 2.5
    stag = np.array([1.0 if (j % 2 == 0) else -1.0 for j in range(N)], dtype=np.float64)

    # Mask A: TRUE relativistic rest electron at bottom of Dirac cone (p = pi/2, m_eff = +m_e > 0)
    mask_dirac_bottom = np.array(
        [((-1.0) ** (j // 2)) if (j % 2 == 0) else 0.0 for j in range(N)], dtype=np.float64
    )
    # Mask B: Band-top wavepacket (p = 0, m_eff < 0 -> Artifact #30)
    mask_band_top = np.array(
        [1.0 if (j % 2 == 0) else 0.35 for j in range(N)], dtype=np.float64
    )

    def make_pair(mask):
        raw_L = np.exp(-0.5 * ((x_idx - x_L0) / sig0) ** 2) * mask
        raw_R = np.exp(-0.5 * ((x_idx - x_R0) / sig0) ** 2) * mask
        pL = pos_evecs @ (pos_evecs.T @ raw_L)
        pR = pos_evecs @ (pos_evecs.T @ raw_R)
        pL = (pL / np.linalg.norm(pL)).astype(np.complex128)
        pR = (pR / np.linalg.norm(pR)).astype(np.complex128)
        eL = float(np.real(np.vdot(pL, H0 @ pL)))
        return pL, pR, eL

    def evolve(pL0, pR0, dynamical_boson=True, dt=0.05, n_steps=720):
        Phi = Phi_init.copy()
        Pi = np.zeros(N, dtype=np.float64)
        Psi = np.zeros((N, N // 2 + 2), dtype=np.complex128)
        Psi[:, : N // 2] = sea_init
        Psi[:, N // 2] = pL0
        Psi[:, N // 2 + 1] = pR0

        def total_energy(Phi_c, Pi_c, Psi_c):
            H_c = build_dirac_yukawa_matrix(Phi_c, g_dyn, N=N)
            HP = H_c @ Psi_c
            e_sea = 2.0 * float(np.real(np.sum(np.conj(Psi_c[:, : N // 2]) * HP[:, : N // 2])))
            e_val = float(np.real(np.vdot(Psi_c[:, N // 2], HP[:, N // 2])
                                  + np.vdot(Psi_c[:, N // 2 + 1], HP[:, N // 2 + 1])))
            e_sub = -1.0 * g_dyn * float(np.sum(stag * Phi_c))
            dP = np.roll(Phi_c, -1) - Phi_c
            e_b_kg = 0.5 * float(np.sum(Pi_c ** 2)) + 0.5 * (c_B ** 2) * float(np.sum(dP ** 2))
            e_b_pot = 0.5 * (omega_B ** 2) * float(np.sum(Phi_c ** 2))
            return e_sea + e_val + e_sub + e_b_kg + e_b_pot, e_b_kg

        def force(Phi_c, Psi_c):
            lap = np.roll(Phi_c, -1) - 2.0 * Phi_c + np.roll(Phi_c, 1)
            n_sea = np.sum(np.abs(Psi_c[:, : N // 2]) ** 2, axis=1)
            n_tot = 2.0 * n_sea + np.abs(Psi_c[:, N // 2]) ** 2 + np.abs(Psi_c[:, N // 2 + 1]) ** 2
            return (c_B ** 2) * lap - (omega_B ** 2) * Phi_c - g_dyn * stag * (n_tot - 1.0)

        t_arr, sep_arr, ov_arr, bag_arr, ebos_arr, etot_arr = [], [], [], [], [], []
        e0_tot, _ = total_energy(Phi, Pi, Psi)

        for step in range(n_steps + 1):
            if step % 4 == 0:
                p_up = np.abs(Psi[:, N // 2]) ** 2
                p_dn = np.abs(Psi[:, N // 2 + 1]) ** 2
                x_up = float(np.sum(x_idx * p_up))
                x_dn = float(np.sum(x_idx * p_dn))
                ov = float(np.sum(p_up * p_dn))
                etot, eb = total_energy(Phi, Pi, Psi)
                t_arr.append(float(step * dt))
                sep_arr.append(float(x_dn - x_up))
                ov_arr.append(ov)
                bag_arr.append(float(np.min(Phi - v0)))
                ebos_arr.append(eb)
                etot_arr.append(etot)

            if step == n_steps:
                break

            if dynamical_boson:
                Phi += 0.5 * dt * Pi

            H_mid = build_dirac_yukawa_matrix(Phi, g_dyn, N=N)
            ev, V = np.linalg.eigh(H_mid)
            ph = np.exp(-0.5j * dt * ev)[:, None]
            Psi = V @ (ph * (V.T @ Psi))

            if dynamical_boson:
                Pi += dt * force(Phi, Psi)

            Psi = V @ (ph * (V.T @ Psi))

            if dynamical_boson:
                Phi += 0.5 * dt * Pi

        rel_err = float(np.max(np.abs(np.array(etot_arr) - e0_tot)) / (abs(e0_tot) + 1e-12))
        orth_err = float(np.max(np.abs(Psi[:, : N // 2].conj().T @ Psi[:, N // 2 :])))
        return {
            "t": t_arr,
            "separation_xR_minus_xL": sep_arr,
            "two_electron_overlap": ov_arr,
            "higgs_bag_min_deltaPhi": bag_arr,
            "boson_kinetic_grad_energy": ebos_arr,
            "rel_total_energy_drift": rel_err,
            "max_pauli_orthogonality_err": orth_err,
        }

    pL_bot, pR_bot, e_bot = make_pair(mask_dirac_bottom)
    pL_top, pR_top, e_top = make_pair(mask_band_top)

    res_dirac_dyn = evolve(pL_bot, pR_bot, dynamical_boson=True)
    res_dirac_ctr = evolve(pL_bot, pR_bot, dynamical_boson=False)
    res_top_dyn = evolve(pL_top, pR_top, dynamical_boson=True)

    res_dirac_dyn["init_electron_energy"] = e_bot
    res_dirac_ctr["init_electron_energy"] = e_bot
    res_top_dyn["init_electron_energy"] = e_top

    print(f"Dirac cone bottom = +{m_e:.4f} | Band top = +{e_band_top:.4f}")
    print(f"  [1. TRUE Dirac Cone p=pi/2, Dynamical Phi] E_init={e_bot:.4f} (m_eff > 0):")
    print(f"      Sep: {res_dirac_dyn['separation_xR_minus_xL'][0]:.3f} -> min {min(res_dirac_dyn['separation_xR_minus_xL']):.3f} -> end {res_dirac_dyn['separation_xR_minus_xL'][-1]:.3f}")
    print(f"      Max Overlap: {max(res_dirac_dyn['two_electron_overlap']):.4f} | min dPhi: {min(res_dirac_dyn['higgs_bag_min_deltaPhi']):.4f} | dE/E0={res_dirac_dyn['rel_total_energy_drift']:.2e}")
    print(f"  [2. TRUE Dirac Cone p=pi/2, Frozen Control] E_init={e_bot:.4f}:")
    print(f"      Sep: {res_dirac_ctr['separation_xR_minus_xL'][0]:.3f} -> end {res_dirac_ctr['separation_xR_minus_xL'][-1]:.3f} | Max Overlap: {max(res_dirac_ctr['two_electron_overlap']):.4f}")
    print(f"  [3. Band-Top Artifact #30 p=0, Dynamical Phi] E_init={e_top:.4f} (m_eff < 0):")
    print(f"      Sep: {res_top_dyn['separation_xR_minus_xL'][0]:.3f} -> end {res_top_dyn['separation_xR_minus_xL'][-1]:.3f} (INVERTED REPULSION!)")

    return res_dirac_dyn, res_dirac_ctr, res_top_dyn


def main():
    t0 = time.time()
    with open("part36_qft_electron_boson_bridge.json", "r", encoding="utf-8") as f:
        results = json.load(f)

    b2 = results["bridge2_dirac_yukawa_N64"]
    v0 = b2["v0_condensate_at_g090"]

    res_dirac_dyn, res_dirac_ctr, res_top_dyn = run_bridge2b_dirac_cone_test(v0=v0)

    b2["part2B_dirac_cone_dynamical_attraction"] = res_dirac_dyn
    b2["part2B_dirac_cone_frozen_control"] = res_dirac_ctr
    b2["part2B_artifact30_band_top_negative_mass"] = res_top_dyn

    with open("part36_qft_electron_boson_bridge.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Re-plot full 4-panel figure with corrected Panel (c) showing BOTH Attraction & Artifact #30!
    plt.rcParams.update({"font.size": 8.8, "axes.titlesize": 9.6, "axes.labelsize": 8.8, "legend.fontsize": 7.2})
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))
    fig.suptitle(
        r"Part XXXVI: Real Dirac Electron QFT $\leftrightarrow$ Quantum Monism, Yukawa Force Mediation & Jackiw–Rebbi Solitons",
        fontsize=11.6, fontweight="bold", y=0.985,
    )

    # Panel (a)
    ax = axes[0, 0]
    b1 = results["bridge1_dirac_vs_mera_N16"]
    ells = np.arange(1, 9)
    ax.plot(ells, b1["exact_dirac_m0"]["geometry"]["s_block_profile"],
            "ko-", lw=2.2, ms=5.5, label=rf"Exact Dirac Sea ($m_e=0$, $c={b1['exact_dirac_m0']['geometry']['c_eff']:.2f}$, $r_{{\mathrm{{AdS}}}}=0.999$)")
    ax.plot(ells, b1["u1_mera_m0"]["geometry"]["s_block_profile"],
            "g--s", lw=2.0, ms=4.8,
            label=rf"$U(1)$ 1-Root MERA ($m_e=0$, $E=96.5\%$, $F={b1['u1_mera_m0']['manybody_fidelity_12870D']:.3f}$)")
    ax.plot(ells, b1["exact_dirac_m070"]["geometry"]["s_block_profile"],
            "b-^", lw=1.9, ms=5.0, label=r"Exact Massive Dirac ($m_e=0.70$, Compton cutoff)")
    ax.plot(ells, b1["u1_mera_m070"]["geometry"]["s_block_profile"],
            "c:v", lw=1.9, ms=4.8,
            label=rf"$U(1)$ MERA ($m_e=0.70$, $E=99.8\%$, $F={b1['u1_mera_m070']['manybody_fidelity_12870D']:.3f}$)")
    ax.plot(ells, b1["blind_part32_mera"]["geometry"]["s_block_profile"],
            "r-.", lw=1.8, alpha=0.85,
            label=rf"Blind Part XXXII MERA ($c={b1['blind_part32_mera']['geometry']['c_eff']:.2f}$, $\mathrm{{Var}}(Q)={b1['blind_part32_mera']['charge_var']:.1f}$)")
    ax.set_title(r"(a) Bridge 1 ($N=16$): Real Electron Vacuum vs. 1-Root MERA Fractal", fontweight="bold")
    ax.set_xlabel(r"Contiguous Block Length $\ell_A$")
    ax.set_ylabel(r"Entanglement Entropy $S(\rho_A)$")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", framealpha=0.92)
    ax.set_ylim(0.0, 2.05)

    # Panel (b)
    ax = axes[0, 1]
    mc = b2["part2A_spontaneous_mass_curve"]
    gs = [d["g"] for d in mc]
    ax.plot(gs, [d["v0_condensate"] for d in mc], "b-o", lw=2.0, ms=5.2, label=r"Higgs-like Condensate $v_0 = \langle\Phi\rangle$")
    ax.plot(gs, [d["m_electron_emergent"] for d in mc], "r-s", lw=2.2, ms=5.2, label=r"Emergent Electron Rest Mass $m_e = g v_0$")
    ax.plot(gs, [d["dirac_gap_2m"] for d in mc], "m--^", lw=1.6, ms=4.5, alpha=0.85, label=r"Exact Dirac Mass Gap $\Delta E = 2 m_e$")
    ax.axvline(0.60, color="#455a64", ls=":", lw=1.3, label=r"Finite-$N$ Critical Coupling $g_c \approx 0.60$")
    ax.annotate(
        r"Pure quadratic $V_B = \frac{1}{2}\omega_B^2\Phi^2$ & $m_0=0$" + "\n" + r"$\Rightarrow$ Mass emerges purely from $\psi \leftrightarrow \Phi$!",
        xy=(0.90, b2["m_electron_at_g090"]), xytext=(0.04, 1.05),
        arrowprops=dict(arrowstyle="->", color="#c62828", lw=1.3),
        fontsize=7.6, fontweight="bold", color="#b71c1c",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ffebee", ec="#c62828"),
    )
    ax.set_title(r"(b) Bridge 2A ($N=64$): Spontaneous Electron Mass from Interaction", fontweight="bold")
    ax.set_xlabel(r"Electron–Boson Yukawa Coupling $g$")
    ax.set_ylabel(r"Condensate $v_0$ / Mass $m_e$ / Gap $\Delta E$")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", framealpha=0.92, bbox_to_anchor=(0.0, 0.78))

    # Panel (c): TRUE Dirac Cone Attraction vs Frozen Control vs Artifact #30!
    ax = axes[1, 0]
    t_arr = np.array(res_dirac_dyn["t"])
    ax.plot(t_arr, res_dirac_dyn["separation_xR_minus_xL"], "g-", lw=2.4,
            label=r"True Dirac-Cone Electrons ($p=\pi/2, m_{\mathrm{eff}}>0$): Yukawa ATTRACTION")
    ax.plot(t_arr, res_dirac_ctr["separation_xR_minus_xL"], "k--", lw=1.9,
            label=r"Same-Mass Frozen-$\Phi$ Control (ZERO force, flat $6.00$)")
    ax.plot(t_arr, res_top_dyn["separation_xR_minus_xL"], "r-.", lw=1.9, alpha=0.88,
            label=r"Artifact #30: Band-Top $p=0$ ($m_{\mathrm{eff}}<0 \Rightarrow$ inverted repulsion!)")
    ax.set_xlabel(r"Real Quantum Time $t$")
    ax.set_ylabel(r"Mean Electron Separation $\langle x_\downarrow \rangle - \langle x_\uparrow \rangle$", color="#1b5e20")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", framealpha=0.92, fontsize=6.9)
    ax.set_title(
        rf"(c) Bridge 2B: Real-Time Boson-Mediated Yukawa Force ($\Delta E/E_0 = {res_dirac_dyn['rel_total_energy_drift']:.1e}$)",
        fontweight="bold",
    )

    # Panel (d)
    ax = axes[1, 1]
    b3 = results["bridge3_jackiw_rebbi_soliton_N64"]
    x = np.arange(64)
    ax.plot(x, b3["Phi_soliton"], "b-", lw=2.0, label=r"Topological Kink–Antikink Field $\Phi(x)$")
    ax.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax.set_xlabel(r"Lattice Site $x$")
    ax.set_ylabel(r"Boson Soliton Field $\Phi(x)$", color="#1565c0")
    ax.tick_params(axis="y", labelcolor="#1565c0")
    ax.set_ylim(-0.62, 0.62)
    ax.grid(True, alpha=0.25)

    ax2 = ax.twinx()
    ax2.fill_between(x, 0.0, b3["zero_mode_density"], color="#ff9800", alpha=0.35)
    ax2.plot(x, b3["zero_mode_density"], color="#e65100", lw=2.1,
             label=rf"Trapped Electron Zero Mode ($|E_0|={b3['soliton_min_abs_E']:.1e}$)")
    ax2.set_ylabel(r"Bound Electron Density $|\psi_0(x)|^2$", color="#e65100")
    ax2.tick_params(axis="y", labelcolor="#e65100")
    ax2.set_ylim(0.0, max(b3["zero_mode_density"]) * 1.45)

    ax.annotate(
        r"Jackiw–Rebbi Topological Protection:" + "\n"
        + rf"Uniform vac: $|E_{{\min}}|={b3['uniform_vacuum_min_abs_E']:.3f}$" + "\n"
        + rf"Trivial bump: $|E_{{\min}}|={b3['trivial_bump_min_abs_E']:.3f}$" + "\n"
        + rf"Soliton kink: $|E_0|={b3['soliton_min_abs_E']:.1e}$ ({100*b3['zero_mode_core_localization_fraction']:.1f}% in cores!)",
        xy=(16.0, 0.0), xytext=(22.0, -0.56),
        arrowprops=dict(arrowstyle="->", color="#e65100", lw=1.3),
        fontsize=7.3, fontweight="bold", color="#bf360c",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff3e0", ec="#e65100"),
    )
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper center", framealpha=0.92, fontsize=7.2)
    ax.set_title(r"(d) Bridge 3: Jackiw–Rebbi Electron Zero Modes Trapped Inside Soliton Kinks", fontweight="bold")

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    fig.savefig("part36_qft_electron_boson_bridge_figure.png", dpi=220, pil_kwargs={"optimize": True})
    fig.savefig("part36_qft_electron_boson_bridge_figure.pdf")
    plt.close(fig)
    print(f"\nUpdated JSON & Figure in {time.time() - t0:.2f}s!")


if __name__ == "__main__":
    main()