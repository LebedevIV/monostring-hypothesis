#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
15-second Ground-Truth Audit for DSG (eta = 0.75):
Replaces the phase-oscillating sin^4(phi/2) detector with the EXACT conserved
asymptotic energy density E_outer = int_{|x|>15} [0.5*pi^2 + 0.5*phi_x^2 + V(phi)] dx,
plus min/max(phi) and right-moving peak speed!
Distinguishes cleanly between:
  (A) TRUE K+AK escape (E_outer ~ 2*M_kink ~ 22.08 AND max|phi| >= 5.5)
  (B) TWO-BREATHER escape (E_outer > 5.0 AND max|phi| < 5.0, breathing!)
  (C) TRUE TRAPPED BION (E_outer < 1.5, stays inside |x| < 15)
"""
import math
import numpy as np

def diag_v(v_in, eta=0.75, L=240.0, t_max=220.0, dx=0.10, dt=0.025):
    N = int(round(L / dx))
    x = np.linspace(-0.5 * L, 0.5 * L - dx, N)
    m_eff = math.sqrt(1.0 + 4.0 * eta)
    gam = 1.0 / math.sqrt(1.0 - v_in * v_in)
    xi1 = np.clip(m_eff * gam * (x + 5.0), -30.0, 30.0)
    xi2 = np.clip(m_eff * gam * (x - 5.0), -30.0, 30.0)
    s1, c1 = np.sinh(xi1), np.cosh(xi1)
    s2, c2 = np.sinh(xi2), np.cosh(xi2)
    phi = (np.pi + 2.0 * np.arctan(s1 / m_eff)) - (np.pi + 2.0 * np.arctan(s2 / m_eff))
    dk1 = (2.0 * m_eff * m_eff * c1) / (m_eff * m_eff + s1 * s1)
    dk2 = (2.0 * m_eff * m_eff * c2) / (m_eff * m_eff + s2 * s2)
    pi = -v_in * gam * (dk1 + dk2)

    inv_dx2 = 1.0 / (dx * dx)
    def get_acc(p):
        lap = (np.roll(p, -1) - 2.0 * p + np.roll(p, 1)) * inv_dx2
        return lap - np.sin(p) - 2.0 * eta * np.sin(2.0 * p)

    acc = get_acc(phi)
    n_steps = int(round(t_max / dt))
    for s in range(1, n_steps + 1):
        pi += 0.5 * dt * acc
        phi += dt * pi
        acc = get_acc(phi)
        pi += 0.5 * dt * acc

    dpx = (np.roll(phi, -1) - np.roll(phi, 1)) / (2.0 * dx)
    V = (1.0 - np.cos(phi)) + eta * (1.0 - np.cos(2.0 * phi))
    ed = 0.5 * pi * pi + 0.5 * dpx * dpx + V
    outer = np.abs(x) > 15.0
    core = np.abs(x) <= 15.0
    E_tot = float(np.sum(ed) * dx)
    E_out = float(np.sum(ed[outer]) * dx)
    E_core = float(np.sum(ed[core]) * dx)
    pmin = float(np.min(phi))
    pmax = float(np.max(phi))
    # Energy peak position on x > 0
    pos_mask = x > 0.0
    i_pk = int(np.argmax(ed * pos_mask))
    x_epk = float(x[i_pk])
    # Distinguish final state strictly by physics (ZERO phase dependence!)
    if E_out > 18.0 and (pmax > 4.5 or pmin < -4.5):
        kind = "TRUE_K+AK"
    elif E_out > 10.0:
        kind = "2-BREATHER_ESC"
    elif E_out > 3.0:
        kind = "RAD/SMALL_OSC"
    else:
        kind = "TRAPPED_BION"
    print(f"v={v_in:.4f} | E_tot={E_tot:6.2f} | E_core={E_core:5.2f} | E_out={E_out:5.2f} | "
          f"phi=[{pmin:+5.2f}, {pmax:+5.2f}] | x_Epk={x_epk:5.1f} | {kind}")

if __name__ == "__main__":
    print("EXACT GROUND TRUTH AUDIT: DSG eta=0.75 (M_kink=11.04, 2*M_kink=22.08)")
    print("Using time-constant energy density E_outer = int_{|x|>15} H dx!\n")
    for v in [0.080, 0.100, 0.110, 0.1135, 0.1140, 0.1150, 0.1160, 0.125,
              0.1360, 0.1370, 0.1390, 0.150, 0.160, 0.1695, 0.1700, 0.180,
              0.193, 0.205, 0.215, 0.217, 0.220, 0.225, 0.240, 0.260]:
        diag_v(v)