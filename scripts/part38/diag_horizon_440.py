#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""10-second CPU diagnostic: Why did v=0.1370, T=0 give esc=1 at t=220 and esc=0 at t=440?"""
import math
import numpy as np

def run_diag(v_in, L=480.0, t_max=440.0, dx=0.10, dt=0.025, eta=0.75):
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
    outer = np.abs(x) > 15.0
    pos_half = x > 0.0
    n_steps = int(round(t_max / dt))
    print(f"\n=== v_in = {v_in:.4f}, L = {L}, t_max = {t_max} ===")
    for s in range(1, n_steps + 1):
        pi += 0.5 * dt * acc
        phi += dt * pi
        acc = get_acc(phi)
        pi += 0.5 * dt * acc
        if s % int(round(40.0 / dt)) == 0 or s == int(round(220.0 / dt)):
            t = s * dt
            s4 = np.sin(0.5 * phi) ** 4
            sig_out = float(np.sum(s4[outer]) * dx)
            sig_tot = float(np.sum(s4) * dx)
            i_pk = int(np.argmax(s4 * pos_half))
            x_pk = float(x[i_pk])
            phi_mid = float(phi[N // 2])
            print(f"  t={t:5.1f} | phi(0)={phi_mid:+6.2f} | x_right_pk={x_pk:6.2f} | S_outer={sig_out:.4f} | S_tot={sig_tot:.4f} | esc={int(sig_out > 1.20)}")

if __name__ == "__main__":
    run_diag(0.1370)
    run_diag(0.1140)
    run_diag(0.1160)