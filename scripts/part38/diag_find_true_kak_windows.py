#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
20-second Phase-Immune Ground-Truth Map Finder:
  1. Classic phi^4 model (true textbook K+AK 2-bounce/3-bounce windows!)
  2. Double Sine-Gordon at eta = 0.15 (no metastable pi-minimum), 0.35, and 0.75
Uses ONLY conserved asymptotic energy E_outer and field excursion (ZERO phase aliasing!).
"""
import math
import numpy as np

def scan_model(name, model, eta=0.0, v_list=None, L=120.0, t_max=140.0, dx=0.10, dt=0.025):
    N = int(round(L / dx))
    x = np.linspace(-0.5 * L, 0.5 * L - dx, N)
    inv_dx2 = 1.0 / (dx * dx)
    outer = np.abs(x) > 12.0
    core = np.abs(x) <= 12.0

    if model == "phi4":
        m_kink = 2.0 * math.sqrt(2.0) / 3.0  # 0.94281
        x0 = 6.0
    else:
        cs = np.linspace(0.0, 1.0, 5001)
        m_kink = float(np.trapezoid(8.0 * np.sqrt(1.0 + 4.0 * eta * cs * cs), cs))
        x0 = 6.0
        m_eff = math.sqrt(1.0 + 4.0 * eta)

    print(f"\n=== {name} (M_kink={m_kink:.4f}, 2*M={2*m_kink:.4f}) ===")
    counts = {"TRUE_K+AK": 0, "2-OSC": 0, "3-OSC": 0, "BION": 0}
    sample_windows = []
    for v_in in v_list:
        gam = 1.0 / math.sqrt(1.0 - v_in * v_in)
        if model == "phi4":
            # K(-1 -> +1) at -x0 moving right, AK(+1 -> -1) at +x0 moving left
            xi1 = np.clip(gam * (x + x0) / math.sqrt(2.0), -30.0, 30.0)
            xi2 = np.clip(gam * (x - x0) / math.sqrt(2.0), -30.0, 30.0)
            phi = np.tanh(xi1) - np.tanh(xi2) - 1.0
            dk1 = (gam / math.sqrt(2.0)) / (np.cosh(xi1) ** 2)
            dk2 = (gam / math.sqrt(2.0)) / (np.cosh(xi2) ** 2)
            pi = -v_in * (dk1 + dk2)
        else:
            xi1 = np.clip(m_eff * gam * (x + x0), -30.0, 30.0)
            xi2 = np.clip(m_eff * gam * (x - x0), -30.0, 30.0)
            s1, c1 = np.sinh(xi1), np.cosh(xi1)
            s2, c2 = np.sinh(xi2), np.cosh(xi2)
            phi = (np.pi + 2.0 * np.arctan(s1 / m_eff)) - (np.pi + 2.0 * np.arctan(s2 / m_eff))
            dk1 = (2.0 * m_eff * m_eff * c1) / (m_eff * m_eff + s1 * s1)
            dk2 = (2.0 * m_eff * m_eff * c2) / (m_eff * m_eff + s2 * s2)
            pi = -v_in * gam * (dk1 + dk2)

        def get_acc(p):
            lap = (np.roll(p, -1) - 2.0 * p + np.roll(p, 1)) * inv_dx2
            if model == "phi4":
                return lap - (p * p * p - p)
            return lap - np.sin(p) - 2.0 * eta * np.sin(2.0 * p)

        acc = get_acc(phi)
        n_steps = int(round(t_max / dt))
        mid = N // 2
        bounces = 0
        was_low = False
        last_b = -1000
        for s in range(1, n_steps + 1):
            pi += 0.5 * dt * acc
            phi += dt * pi
            acc = get_acc(phi)
            pi += 0.5 * dt * acc
            if s > int(15.0 / dt):
                if model == "phi4":
                    now_low = phi[mid] < 0.0
                else:
                    now_low = phi[mid] > 2.5
                if now_low and not was_low and (s - last_b) > int(4.0 / dt):
                    bounces += 1
                    last_b = s
                was_low = now_low

        dpx = (np.roll(phi, -1) - np.roll(phi, 1)) / (2.0 * dx)
        if model == "phi4":
            V = 0.25 * (phi * phi - 1.0) ** 2
        else:
            V = (1.0 - np.cos(phi)) + eta * (1.0 - np.cos(2.0 * phi))
        ed = 0.5 * pi * pi + 0.5 * dpx * dpx + V
        E_out = float(np.sum(ed[outer]) * dx)
        E_core = float(np.sum(ed[core]) * dx)
        if model == "phi4":
            is_true_kak = (E_out > 1.65 * m_kink) and (E_core < 0.35 * m_kink) and (abs(phi[mid]) > 0.75)
        else:
            is_true_kak = (E_out > 1.65 * m_kink) and (E_core < 0.35 * m_kink) and (max(abs(phi.min()), abs(phi.max())) > 4.5)

        if is_true_kak:
            kind = "TRUE_K+AK"
            sample_windows.append((round(v_in, 4), bounces))
        elif E_out > 0.90 * m_kink and E_core < 0.35 * m_kink:
            kind = "2-OSC"
        elif E_out > 0.40 * m_kink and E_core > 0.40 * m_kink:
            kind = "3-OSC"
        else:
            kind = "BION"
        counts[kind] += 1

    print(f"  Summary: {counts}")
    if sample_windows:
        print(f"  TRUE K+AK (v, bounces) sample: {sample_windows[:18]}")

if __name__ == "__main__":
    scan_model("Classic phi^4 (1983 CSW benchmark)", "phi4",
               v_list=np.round(np.arange(0.180, 0.270, 0.002), 4), L=100.0, t_max=150.0)
    scan_model("DSG eta=0.15 (4*eta<1, no metastable pi)", "dsg", eta=0.15,
               v_list=np.round(np.arange(0.100, 0.320, 0.005), 4), L=120.0, t_max=160.0)
    scan_model("DSG eta=0.35 (exact Bogomolny)", "dsg", eta=0.35,
               v_list=np.round(np.arange(0.100, 0.280, 0.005), 4), L=120.0, t_max=160.0)
    scan_model("DSG eta=0.75 (exact Bogomolny, Gani 2018 oscillon zone)", "dsg", eta=0.75,
               v_list=np.round(np.arange(0.080, 0.240, 0.005), 4), L=120.0, t_max=160.0)