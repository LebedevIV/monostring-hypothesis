import json
import os
import time
from collections import deque

import numpy as np
from scipy.optimize import minimize


# =============================================================================
# 1. Graph constructors & loaders
# =============================================================================

def make_cycle(n):
    A = np.zeros((n, n), dtype=np.int8)
    for i in range(n):
        j = (i + 1) % n
        A[i, j] = A[j, i] = 1
    return A


def make_complete_bipartite(na, nb):
    n = na + nb
    A = np.zeros((n, n), dtype=np.int8)
    A[:na, na:] = 1
    A[na:, :na] = 1
    return A


def make_hypercube(d):
    n = 1 << d
    A = np.zeros((n, n), dtype=np.int8)
    for i in range(n):
        for b in range(d):
            j = i ^ (1 << b)
            A[i, j] = 1
    return A


def make_torus_2d(L):
    n = L * L
    A = np.zeros((n, n), dtype=np.int8)
    for x in range(L):
        for y in range(L):
            u = x * L + y
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                v = ((x + dx) % L) * L + ((y + dy) % L)
                A[u, v] = 1
    return A


def make_torus_3d(L):
    n = L * L * L
    A = np.zeros((n, n), dtype=np.int8)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                u = (x * L + y) * L + z
                for dx, dy, dz in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)):
                    v = (((x + dx) % L) * L + ((y + dy) % L)) * L + ((z + dz) % L)
                    A[u, v] = 1
    return A


def load_saved_graph(path):
    A = np.load(path)
    A = (A > 0).astype(np.int8)
    np.fill_diagonal(A, 0)
    assert np.array_equal(A, A.T), f"Non-symmetric adjacency: {path}"
    return A


# =============================================================================
# 2. Bipartite structure, plaquettes (4-cycles), spanning tree & gauge basis
# =============================================================================

class BipartiteGraph:
    def __init__(self, A, name, p0=2):
        self.name = name
        self.A = A.astype(np.int8)
        self.N = A.shape[0]
        self.p0 = p0

        # BFS 2-coloring
        color = np.full(self.N, -1, dtype=np.int8)
        n_comp = 0
        for s in range(self.N):
            if color[s] != -1:
                continue
            n_comp += 1
            color[s] = 0
            q = deque([s])
            while q:
                u = q.popleft()
                for v in np.flatnonzero(self.A[u]):
                    if color[v] == -1:
                        color[v] = 1 - color[u]
                        q.append(v)
                    elif color[v] == color[u]:
                        raise ValueError(f"Graph {name} is NOT bipartite!")
        self.n_comp = n_comp
        self.color = color
        self.partA = np.flatnonzero(color == 0)
        self.partB = np.flatnonzero(color == 1)
        self.NA = len(self.partA)
        self.NB = len(self.partB)

        idxA = np.full(self.N, -1, dtype=np.int32)
        idxB = np.full(self.N, -1, dtype=np.int32)
        idxA[self.partA] = np.arange(self.NA, dtype=np.int32)
        idxB[self.partB] = np.arange(self.NB, dtype=np.int32)

        # Oriented edges: always A -> B
        ea_list, eb_list = [], []
        self.edge_map = {}
        for ia, u in enumerate(self.partA):
            for v in np.flatnonzero(self.A[u]):
                ib = idxB[v]
                eid = len(ea_list)
                ea_list.append(ia)
                eb_list.append(ib)
                self.edge_map[(ia, ib)] = eid
        self.ea = np.array(ea_list, dtype=np.int32)
        self.eb = np.array(eb_list, dtype=np.int32)
        self.M = len(ea_list)
        self.b1 = self.M - self.N + self.n_comp

        # Spanning forest (for gauge fixing / chord-only Z2 flips)
        visited = np.zeros(self.N, dtype=bool)
        is_tree = np.zeros(self.M, dtype=bool)
        adj_e = [[] for _ in range(self.N)]
        for eid in range(self.M):
            u = self.partA[self.ea[eid]]
            v = self.partB[self.eb[eid]]
            adj_e[u].append((v, eid))
            adj_e[v].append((u, eid))
        for s in range(self.N):
            if visited[s]:
                continue
            visited[s] = True
            q = deque([s])
            while q:
                u = q.popleft()
                for v, eid in adj_e[u]:
                    if not visited[v]:
                        visited[v] = True
                        is_tree[eid] = True
                        q.append(v)
        self.is_tree = is_tree
        self.chord_ids = np.flatnonzero(~is_tree)
        self.adj_e = adj_e

        # Enumerate ALL 4-cycles (plaquettes): (a1 < a2, b1 < b2)
        # Orientation: a1 -> b1 -> a2 -> b2 -> a1
        # Flux = +theta(a1,b1) - theta(a2,b1) + theta(a2,b2) - theta(a1,b2)
        adjA_sets = [set(self.eb[self.ea == ia].tolist()) for ia in range(self.NA)]
        plaq_edges = []
        plaq_signs = []
        edge_plaq_count = np.zeros(self.M, dtype=np.int32)
        for a1 in range(self.NA):
            s1 = adjA_sets[a1]
            for a2 in range(a1 + 1, self.NA):
                common = sorted(s1.intersection(adjA_sets[a2]))
                nc = len(common)
                if nc < 2:
                    continue
                for i in range(nc):
                    b1 = common[i]
                    for j in range(i + 1, nc):
                        b2 = common[j]
                        e0 = self.edge_map[(a1, b1)]
                        e1 = self.edge_map[(a2, b1)]
                        e2 = self.edge_map[(a2, b2)]
                        e3 = self.edge_map[(a1, b2)]
                        plaq_edges.append((e0, e1, e2, e3))
                        plaq_signs.append((1.0, -1.0, 1.0, -1.0))
                        edge_plaq_count[e0] += 1
                        edge_plaq_count[e1] += 1
                        edge_plaq_count[e2] += 1
                        edge_plaq_count[e3] += 1

        self.n_plaq = len(plaq_edges)
        self.plaq_edges = np.array(plaq_edges, dtype=np.int32) if self.n_plaq > 0 else np.zeros((0, 4), dtype=np.int32)
        self.plaq_signs = np.array(plaq_signs, dtype=np.float64) if self.n_plaq > 0 else np.zeros((0, 4), dtype=np.float64)
        self.edge_plaq_count = edge_plaq_count

        # Classify plaquettes by local curvature p_e vs p0
        # 0 = flat (all 4 edges have p_e == p0)
        # 1 = under-glued (min < p0 and max <= p0)
        # 2 = over-glued (max > p0)
        self.plaq_class = np.zeros(self.n_plaq, dtype=np.int8)
        for p in range(self.n_plaq):
            pe = edge_plaq_count[self.plaq_edges[p]]
            if np.max(pe) > p0:
                self.plaq_class[p] = 2
            elif np.min(pe) < p0:
                self.plaq_class[p] = 1
            else:
                self.plaq_class[p] = 0

        # Plaquette-edge incidence matrix C (n_plaq x M)
        self.C = np.zeros((self.n_plaq, self.M), dtype=np.float64)
        for p in range(self.n_plaq):
            for k in range(4):
                self.C[p, self.plaq_edges[p, k]] = self.plaq_signs[p, k]

    def plaquette_fluxes(self, theta):
        if self.n_plaq == 0:
            return np.zeros(0, dtype=np.float64)
        raw = self.C @ theta
        return np.angle(np.exp(1j * raw))

    def gauge_fix_tree(self, theta):
        """Gauge-transform theta so all spanning-forest edges have angle 0."""
        chi = np.zeros(self.N, dtype=np.float64)
        visited = np.zeros(self.N, dtype=bool)
        for s in range(self.N):
            if visited[s]:
                continue
            visited[s] = True
            q = deque([s])
            while q:
                u = q.popleft()
                for v, eid in self.adj_e[u]:
                    if not visited[v] and self.is_tree[eid]:
                        visited[v] = True
                        # Edge eid goes from partA[ea] to partB[eb] with phase theta[eid]
                        # Under theta_new(a,b) = theta(a,b) + chi[a] - chi[b] = 0:
                        if self.color[u] == 0:
                            # u in A, v in B: chi[v] = chi[u] + theta[eid]
                            chi[v] = chi[u] + theta[eid]
                        else:
                            # u in B, v in A: chi[v] = chi[u] - theta[eid]
                            chi[v] = chi[u] - theta[eid]
                        q.append(v)
        theta_new = theta + chi[self.partA[self.ea]] - chi[self.partB[self.eb]]
        return np.angle(np.exp(1j * theta_new))

    def energy_and_grad(self, theta, mass=0.0):
        """Exact vacuum energy E_vac and exact Hellmann-Feynman gradient (= bond current I_uv)."""
        B = np.zeros((self.NA, self.NB), dtype=np.complex128)
        exp_t = np.exp(1j * theta)
        B[self.ea, self.eb] = -exp_t
        u, s, vh = np.linalg.svd(B, full_matrices=False)
        if mass == 0.0:
            E = -float(np.sum(s))
            w_s = np.where(s > 1e-12, 1.0, 0.0)
        else:
            assert self.NA == self.NB, "Massive staggered formula requires NA == NB"
            E_modes = np.sqrt(s * s + mass * mass)
            E = -float(np.sum(E_modes))
            w_s = s / E_modes
        W = (u * w_s[None, :]) @ vh
        grad = np.imag(W[self.ea, self.eb] * np.conj(exp_t))
        return E, grad

    def energy_only(self, theta, mass=0.0):
        B = np.zeros((self.NA, self.NB), dtype=np.complex128)
        B[self.ea, self.eb] = -np.exp(1j * theta)
        s = np.linalg.svd(B, compute_uv=False)
        if mass == 0.0:
            return -float(np.sum(s))
        assert self.NA == self.NB
        return -float(np.sum(np.sqrt(s * s + mass * mass)))


# =============================================================================
# 3. Verification self-tests (H-005 mechanical gate)
# =============================================================================

def run_self_tests():
    rng = np.random.default_rng(20261229)

    # Test 1: Analytic gradient vs centered FD (m=0 on K23 and m=0.25 on 2D 4x4)
    for g, mass in ((BipartiteGraph(make_complete_bipartite(2, 3), "K23"), 0.0),
                    (BipartiteGraph(make_torus_2d(4), "T2_4x4"), 0.0),
                    (BipartiteGraph(make_torus_2d(4), "T2_4x4_m"), 0.25)):
        th = rng.uniform(-np.pi, np.pi, size=g.M)
        E0, grad_a = g.energy_and_grad(th, mass=mass)
        eps = 1e-6
        grad_fd = np.zeros(g.M)
        for e in range(g.M):
            tp = th.copy(); tp[e] += eps
            tm = th.copy(); tm[e] -= eps
            grad_fd[e] = (g.energy_only(tp, mass=mass) - g.energy_only(tm, mass=mass)) / (2 * eps)
        err = float(np.max(np.abs(grad_a - grad_fd)))
        assert err < 1e-8, f"Gradient test failed on {g.name}: max_err={err}"

        # Also check SVD energy vs full Hermitian eigvalsh
        H = np.zeros((g.N, g.N), dtype=np.complex128)
        for i in range(g.NA):
            H[g.partA[i], g.partA[i]] = mass
        for j in range(g.NB):
            H[g.partB[j], g.partB[j]] = -mass
        for eid in range(g.M):
            u = g.partA[g.ea[eid]]
            v = g.partB[g.eb[eid]]
            val = -np.exp(1j * th[eid])
            H[u, v] = val
            H[v, u] = np.conj(val)
        evals = np.linalg.eigvalsh(H)
        E_full = float(np.sum(evals[evals < -1e-12]))
        assert abs(E0 - E_full) < 1e-11, f"SVD vs eigh mismatch on {g.name}: {E0} vs {E_full}"

        # Check gauge fixing preserves fluxes and energy
        th_gf = g.gauge_fix_tree(th)
        assert np.max(np.abs(th_gf[g.is_tree])) < 1e-12
        assert abs(g.energy_only(th_gf, mass=mass) - E0) < 1e-12
        if g.n_plaq > 0:
            f1 = g.plaquette_fluxes(th)
            f2 = g.plaquette_fluxes(th_gf)
            assert np.max(np.abs(np.cos(f1) - np.cos(f2))) < 1e-12

    # Test 2: Exact isolated 4-cycle analytical Maxwell stiffness K = sqrt(2)/8
    g4 = BipartiteGraph(make_cycle(4), "C4")
    th_pi = np.array([np.pi, 0.0, 0.0, 0.0])
    E_pi = g4.energy_only(th_pi)
    assert abs(E_pi - (-2.0 * np.sqrt(2.0))) < 1e-12
    H4 = compute_hessian(g4, th_pi, mass=0.0)
    K_c4 = float(H4[0, 0])
    K_exact = np.sqrt(2.0) / 8.0
    assert abs(K_c4 - K_exact) < 1e-8, f"C4 stiffness mismatch: {K_c4} vs {K_exact}"
    return {"grad_check": "PASS (<1e-8)", "svd_eigh_check": "PASS (<1e-11)",
            "c4_K_meas": K_c4, "c4_K_exact": float(K_exact),
            "c4_K_rel_err": abs(K_c4 - K_exact) / K_exact}


# =============================================================================
# 4. U(1) L-BFGS-B relaxation & Z2 baseline optimization
# =============================================================================

def relax_u1(g, n_seeds=5, maxiter=250, seed0=100):
    best_E = 1e30
    best_th = None
    best_gnorm = 1e30
    all_E = []
    for s in range(n_seeds):
        rng = np.random.default_rng(seed0 + 137 * s)
        th0 = rng.uniform(-np.pi, np.pi, size=g.M)
        res = minimize(
            lambda x: g.energy_and_grad(x, mass=0.0),
            th0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": maxiter, "ftol": 1e-14, "gtol": 1e-9},
        )
        E_val, grad = g.energy_and_grad(res.x, mass=0.0)
        all_E.append(float(E_val))
        if E_val < best_E:
            best_E = float(E_val)
            best_th = g.gauge_fix_tree(res.x)
            best_gnorm = float(np.max(np.abs(grad)))
    return best_E, best_th, best_gnorm, all_E


def greedy_z2_polish(g, theta_init, max_sweeps=15):
    """Greedy steepest-descent single-chord Z2 phase flips."""
    th = theta_init.copy()
    E_cur = g.energy_only(th, mass=0.0)
    chords = g.chord_ids
    for _ in range(max_sweeps):
        improved = False
        for eid in chords:
            old = th[eid]
            th[eid] = 0.0 if abs(old) > 1.5 else np.pi
            E_try = g.energy_only(th, mass=0.0)
            if E_try < E_cur - 1e-11:
                E_cur = E_try
                improved = True
            else:
                th[eid] = old
        if not improved:
            break
    return E_cur, th


def optimize_z2_baseline(g, th_u1, n_restarts=4, max_sweeps=12, seed0=777):
    best_E = 1e30
    best_th = None

    # Candidate 0: tree-gauge-fixed U(1) optimum rounded to {0, pi} + greedy polish
    th_round = np.where(np.cos(th_u1) >= 0.0, 0.0, np.pi)
    th_round[g.is_tree] = 0.0
    E0, t0 = greedy_z2_polish(g, th_round, max_sweeps=max_sweeps)
    best_E, best_th = E0, t0

    # Random Z2 restarts
    for r in range(n_restarts):
        rng = np.random.default_rng(seed0 + 91 * r)
        th_r = np.zeros(g.M, dtype=np.float64)
        th_r[g.chord_ids] = rng.choice([0.0, np.pi], size=len(g.chord_ids))
        Er, tr = greedy_z2_polish(g, th_r, max_sweeps=max_sweeps)
        if Er < best_E:
            best_E, best_th = Er, tr
    return float(best_E), best_th


# =============================================================================
# 5. Exact M x M Hessian & Dual-Sheet Dirac-String Flux-Dipole Law
# =============================================================================

def compute_hessian(g, theta, mass=0.0, eps=1e-5):
    H = np.zeros((g.M, g.M), dtype=np.float64)
    for e in range(g.M):
        tp = theta.copy(); tp[e] += eps
        tm = theta.copy(); tm[e] -= eps
        _, gp = g.energy_and_grad(tp, mass=mass)
        _, gm = g.energy_and_grad(tm, mass=mass)
        H[:, e] = (gp - gm) / (2.0 * eps)
    return 0.5 * (H + H.T)


def analyze_hessian_spectrum(g, H_mat):
    evals = np.linalg.eigvalsh(H_mat)
    n_zero = int(np.sum(np.abs(evals) < 1e-7))
    n_neg = int(np.sum(evals < -1e-7))
    phys = evals[evals >= 1e-7]
    # Exact gauge subspace check: for each vertex u, gauge vector g_u has +1 on A->B leaving u, -1 entering u
    G_mat = np.zeros((g.M, g.N), dtype=np.float64)
    for eid in range(g.M):
        G_mat[eid, g.partA[g.ea[eid]]] = 1.0
        G_mat[eid, g.partB[g.eb[eid]]] = -1.0
    gauge_resid = float(np.max(np.abs(H_mat @ G_mat)))
    return {
        "n_zero_modes": n_zero,
        "expected_gauge_zeros": int(g.N - g.n_comp),
        "n_neg_modes": n_neg,
        "min_eval": float(evals[0]),
        "min_phys_eval": float(phys[0]) if len(phys) > 0 else 0.0,
        "median_phys_eval": float(np.median(phys)) if len(phys) > 0 else 0.0,
        "max_eval": float(evals[-1]),
        "gauge_invariance_max_resid": gauge_resid,
    }


def measure_dirac_string_dipoles(g, H_mat, max_pairs_per_r=400, seed=42):
    """
    Build dual graph strictly on flat edges (p_e == 2) so every BFS shortest path
    creates an EXACT zero-leakage flux-antiflux dipole (+1 at p0, -1 at pr).
    """
    # Map each p_e == 2 edge to its pair of plaquettes
    edge_to_plaqs = [[] for _ in range(g.M)]
    for p in range(g.n_plaq):
        for k in range(4):
            edge_to_plaqs[g.plaq_edges[p, k]].append(p)

    dual_adj = [[] for _ in range(g.n_plaq)]
    for eid in range(g.M):
        plist = edge_to_plaqs[eid]
        if len(plist) == 2:
            p1, p2 = plist
            dual_adj[p1].append((p2, eid))
            dual_adj[p2].append((p1, eid))

    # For each source plaquette, BFS in dual graph
    by_r = {}
    rng = np.random.default_rng(seed)
    sources = np.arange(g.n_plaq)
    if len(sources) > 40:
        sources = rng.choice(sources, size=40, replace=False)

    verified_count = 0
    for p0 in sources:
        dist = np.full(g.n_plaq, -1, dtype=np.int32)
        parent_p = np.full(g.n_plaq, -1, dtype=np.int32)
        parent_e = np.full(g.n_plaq, -1, dtype=np.int32)
        dist[p0] = 0
        q = deque([int(p0)])
        while q:
            u = q.popleft()
            for v, eid in dual_adj[u]:
                if dist[v] == -1:
                    dist[v] = dist[u] + 1
                    parent_p[v] = u
                    parent_e[v] = eid
                    q.append(v)

        for pr in range(g.n_plaq):
            r = int(dist[pr])
            if r <= 0:
                continue
            # Reconstruct dual path p0 -> ... -> pr
            path_p = []
            path_e = []
            cur = pr
            while cur != p0:
                path_p.append(cur)
                path_e.append(int(parent_e[cur]))
                cur = int(parent_p[cur])
            path_p.append(int(p0))
            path_p.reverse()
            path_e.reverse()

            # Build exact Dirac string vector v_str in R^M
            v_str = np.zeros(g.M, dtype=np.float64)
            # Step 0: make delta_Phi(p0) = +1
            e0 = path_e[0]
            s_cur = 1.0 / g.C[path_p[0], e0]
            v_str[e0] = s_cur
            # Intermediate plaquettes: cancel incoming shift exactly
            for idx in range(1, len(path_e)):
                p_mid = path_p[idx]
                e_prev = path_e[idx - 1]
                e_next = path_e[idx]
                incoming = g.C[p_mid, e_prev] * v_str[e_prev]
                v_str[e_next] = -incoming / g.C[p_mid, e_next]

            # Strict zero-leakage verification
            dphi = g.C @ v_str
            nz = np.flatnonzero(np.abs(dphi) > 1e-11)
            if len(nz) != 2 or abs(abs(dphi[p0]) - 1.0) > 1e-11 or abs(abs(dphi[pr]) - 1.0) > 1e-11:
                continue
            verified_count += 1
            val = float(v_str @ (H_mat @ v_str))
            by_r.setdefault(r, []).append(val)

    summary = {}
    for r in sorted(by_r.keys()):
        arr = np.array(by_r[r], dtype=np.float64)
        summary[str(r)] = {
            "n_pairs": int(len(arr)),
            "V_dip_mean": float(np.mean(arr)),
            "V_dip_std": float(np.std(arr)),
            "K_eff_half": float(0.5 * np.mean(arr)),
        }
    return {"verified_dirac_strings": verified_count, "by_r": summary}


# =============================================================================
# 6. Flux diagnostics & main campaign
# =============================================================================

def summarize_fluxes(g, theta):
    flux = g.plaquette_fluxes(theta)
    if len(flux) == 0:
        return {"n_plaq": 0}
    cos_f = np.cos(flux)
    abs_sin = np.abs(np.sin(flux))
    pi_frac = float(np.mean(cos_f < -0.99))
    zero_frac = float(np.mean(cos_f > 0.99))
    frac_T_broken = float(np.mean(abs_sin > 0.05))

    classes = {}
    for cid, cname in ((0, "flat"), (1, "under_glued"), (2, "over_glued")):
        mask = (g.plaq_class == cid)
        cnt = int(np.sum(mask))
        if cnt > 0:
            classes[cname] = {
                "count": cnt,
                "mean_cos": float(np.mean(cos_f[mask])),
                "pi_frac": float(np.mean(cos_f[mask] < -0.99)),
                "mean_abs_sin": float(np.mean(abs_sin[mask])),
                "max_abs_sin": float(np.max(abs_sin[mask])),
                "frac_T_broken": float(np.mean(abs_sin[mask] > 0.05)),
            }
    return {
        "n_plaq": int(g.n_plaq),
        "mean_cos": float(np.mean(cos_f)),
        "pi_frac": pi_frac,
        "zero_frac": zero_frac,
        "mean_abs_sin": float(np.mean(abs_sin)),
        "max_abs_sin": float(np.max(abs_sin)),
        "frac_T_broken": frac_T_broken,
        "by_class": classes,
    }


def main():
    t0 = time.time()
    os.makedirs("results/part43", exist_ok=True)

    print("=== PART 43A: Continuous U(1) Fluxes, Hadamard Ceiling & Induced Maxwell Action ===")
    selftest = run_self_tests()
    print(f"[SELF-TEST] grad={selftest['grad_check']}, svd/eigh={selftest['svd_eigh_check']}, "
          f"C4 K_meas={selftest['c4_K_meas']:.8f} vs exact sqrt(2)/8={selftest['c4_K_exact']:.8f}")

    # Build graph suite
    suite = [
        ("C4_cycle", make_cycle(4), 1, False),
        ("C6_cycle", make_cycle(6), 1, False),
        ("K23_frustrated", make_complete_bipartite(2, 3), 2, False),
        ("K44_Hadamard", make_complete_bipartite(4, 4), 2, False),
        ("Q4_Clifford", make_hypercube(4), 2, False),
        ("T2_8x8_flat", make_torus_2d(8), 2, True),
        ("T2_10x10_flat", make_torus_2d(10), 2, True),
        ("T3_6x6x6_flat", make_torus_3d(6), 4, False),
        ("Cryst_2D_N36_E0", load_saved_graph("results/part40/A_2d_N36_exact_zero_defect.npy"), 2, True),
        ("Cryst_2D_N64_err10", load_saved_graph("results/part39/A_crystal_seed4_err10.npy"), 2, True),
        ("Cryst_2D_N64_best", load_saved_graph("results/part39/A_2d_N64_best.npy"), 2, True),
        ("Cryst_2D_N100_best", load_saved_graph("results/part39/A_2d_N100_best.npy"), 2, True),
        ("Cryst_3D_N216_best", load_saved_graph("results/part39/A_3d_N216_best.npy"), 4, False),
    ]

    results = {"self_test": selftest, "graphs": {}, "massive_maxwell_scan": {}}

    print("\n--- TABLE 1: Continuous U(1) vs Z2 vs 0-Flux Relaxation ---")
    hdr = (f"{'Graph':20s} | {'N':3s} {'M':3s} {'Plaq':4s} | {'E0/N':8s} {'EZ2/N':8s} {'EU1/N':8s} | "
           f"{'dU1-Z2':8s} | {'pi%':5s} {'<|sin|>':7s} {'max|sin|':8s} {'max|I|':8s}")
    print(hdr)
    print("-" * len(hdr))

    u1_optima = {}
    graph_objs = {}

    for name, A, p0, do_dipoles in suite:
        g = BipartiteGraph(A, name, p0=p0)
        graph_objs[name] = g
        E_zero = g.energy_only(np.zeros(g.M), mass=0.0)

        n_seeds = 3 if g.N > 120 else 5
        maxiter = 200 if g.N > 120 else 280
        E_u1, th_u1, max_I, all_E = relax_u1(g, n_seeds=n_seeds, maxiter=maxiter, seed0=100)
        u1_optima[name] = th_u1

        n_z2 = 2 if g.N > 120 else 4
        sw_z2 = 5 if g.N > 120 else 12
        E_z2, th_z2 = optimize_z2_baseline(g, th_u1, n_restarts=n_z2, max_sweeps=sw_z2)

        fsum = summarize_fluxes(g, th_u1)
        fsum_z2 = summarize_fluxes(g, th_z2)

        # Hessian at m=0 for stability & gauge zero-mode certification
        hess_info = None
        dipole_info = None
        if g.N <= 100 or name in ("T3_6x6x6_flat", "Cryst_3D_N216_best"):
            H_mat = compute_hessian(g, th_u1, mass=0.0, eps=1e-5)
            hess_info = analyze_hessian_spectrum(g, H_mat)
            if do_dipoles and g.n_plaq > 0:
                dipole_info = measure_dirac_string_dipoles(g, H_mat)

        d_u1_z2 = E_u1 - E_z2
        pi_pct = 100.0 * fsum.get("pi_frac", 0.0)
        m_sin = fsum.get("mean_abs_sin", 0.0)
        x_sin = fsum.get("max_abs_sin", 0.0)
        print(f"{name:20s} | {g.N:3d} {g.M:3d} {g.n_plaq:4d} | "
              f"{E_zero/g.N:8.5f} {E_z2/g.N:8.5f} {E_u1/g.N:8.5f} | "
              f"{d_u1_z2:+8.5f} | {pi_pct:5.1f} {m_sin:7.4f} {x_sin:8.4f} {max_I:8.1e}")

        results["graphs"][name] = {
            "N": g.N, "NA": g.NA, "NB": g.NB, "M": g.M, "b1": g.b1, "p0": p0,
            "E_zero": E_zero, "E_zero_per_N": E_zero / g.N,
            "E_z2": E_z2, "E_z2_per_N": E_z2 / g.N,
            "E_u1": E_u1, "E_u1_per_N": E_u1 / g.N,
            "delta_E_u1_minus_z2": d_u1_z2,
            "u1_seed_energies": all_E,
            "max_vac_current_I": max_I,
            "u1_flux": fsum,
            "z2_flux": fsum_z2,
            "hessian_m0": hess_info,
            "dipoles_m0": dipole_info,
        }

    # Detailed flat vs defect breakdown for emergent crystals
    print("\n--- TABLE 2: Flat vs Defect Plaquette Flux Breakdown (Curvature -> T-Breaking?) ---")
    for name in ("K23_frustrated", "Cryst_2D_N36_E0", "Cryst_2D_N64_err10",
                 "Cryst_2D_N64_best", "Cryst_2D_N100_best", "Cryst_3D_N216_best"):
        by_c = results["graphs"][name]["u1_flux"].get("by_class", {})
        parts = []
        for cname in ("flat", "under_glued", "over_glued"):
            if cname in by_c:
                c = by_c[cname]
                parts.append(f"{cname}({c['count']}): pi={100*c['pi_frac']:.1f}%, <|sin|>={c['mean_abs_sin']:.4f}, max={c['max_abs_sin']:.4f}")
        print(f"  {name:20s} -> " + " | ".join(parts))

    # Hessian stability summary
    print("\n--- TABLE 3: Exact M x M Gauge-Invariant Hessian Spectrum (m = 0) ---")
    for name in ("T2_8x8_flat", "T2_10x10_flat", "T3_6x6x6_flat",
                 "Cryst_2D_N36_E0", "Cryst_2D_N64_err10", "Cryst_2D_N64_best",
                 "Cryst_2D_N100_best", "Cryst_3D_N216_best"):
        hi = results["graphs"][name]["hessian_m0"]
        if hi is None:
            continue
        print(f"  {name:20s} | zeros={hi['n_zero_modes']:3d}/{hi['expected_gauge_zeros']:3d} "
              f"neg={hi['n_neg_modes']:2d} | min_phys={hi['min_phys_eval']:.5f} "
              f"med_phys={hi['median_phys_eval']:.5f} max={hi['max_eval']:.5f} | "
              f"gauge_res={hi['gauge_invariance_max_resid']:.1e}")

    # Massive Sakharov/QED3 Maxwell scan on T2_10x10_flat & Cryst_2D_N100_best & Cryst_2D_N64_best
    print("\n--- TABLE 4: Induced Maxwell Stiffness & Flux-Dipole Law V_dip(r) vs Mass m ---")
    for name in ("T2_10x10_flat", "Cryst_2D_N36_E0", "Cryst_2D_N64_best", "Cryst_2D_N100_best"):
        g = graph_objs[name]
        th = u1_optima[name]
        results["massive_maxwell_scan"][name] = {}
        print(f"\n  [{name}]")
        for mass in (0.0, 0.15, 0.30, 0.60, 1.00):
            Hm = compute_hessian(g, th, mass=mass, eps=1e-5)
            dips = measure_dirac_string_dipoles(g, Hm)
            # Also local single-bond stiffness (r=1 mean) and max-r asymptotic K_self = 0.5*V_dip(r_max)
            by_r = dips["by_r"]
            r_keys = sorted(int(k) for k in by_r.keys())
            line = [f"r={r}:{by_r[str(r)]['V_dip_mean']:.5f}" for r in r_keys[:6]]
            print(f"    m={mass:4.2f} (strings={dips['verified_dirac_strings']:4d}): " + ", ".join(line))
            results["massive_maxwell_scan"][name][f"{mass:.2f}"] = dips

    elapsed = time.time() - t0
    results["elapsed_sec"] = elapsed
    out_path = "results/part43/part43a_u1_maxwell_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nDone in {elapsed:.1f}s -> saved {out_path}")


if __name__ == "__main__":
    main()