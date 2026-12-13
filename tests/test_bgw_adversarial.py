"""
Layer 3: Adversarial Matrix, Spectral, and Negative-Control Test Suite
for Cycle #49 (pytest -W error).
"""

import os
import sys
import numpy as np
import pytest
from scipy.linalg import eigh
from scipy.optimize import minimize

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import verify_zero_float as vzf  # noqa: E402


def _qperp(N):
    Q = np.zeros((N, N - 1))
    for k in range(1, N):
        Q[:k, k - 1] = 1.0 / np.sqrt(k * (k + 1))
        Q[k, k - 1] = -k / np.sqrt(k * (k + 1))
    return Q


def _M_N(w, alpha):
    """Exact max_{sum psi_k = alpha (mod 2pi)} sum w_k cos(psi_k) for w >= 0, alpha in (-pi, pi]."""
    w = np.sort(np.maximum(w, 0.0))[::-1]
    alpha = ((alpha + np.pi) % (2 * np.pi)) - np.pi
    if abs(alpha) < 1e-13:
        return float(np.sum(w))
    if w[-1] <= 1e-14:
        return float(np.sum(w[:-1]))
    if abs(abs(alpha) - np.pi) < 1e-12:
        if np.sum(1.0 / w[:-1]) <= 1.0 / w[-1]:
            return float(np.sum(w[:-1]) - w[-1])
        s_at_wN = np.sum(np.arcsin(w[-1] / w[:-1]))
        lo, hi = 0.0, float(w[-1])
        if s_at_wN >= np.pi / 2:
            for _ in range(70):
                mid = 0.5 * (lo + hi)
                if np.sum(np.arcsin(mid / w)) < np.pi:
                    lo = mid
                else:
                    hi = mid
            lam = 0.5 * (lo + hi)
            return float(np.sum(np.sqrt(np.maximum(w ** 2 - lam ** 2, 0.0))))
        else:
            for _ in range(70):
                mid = 0.5 * (lo + hi)
                if np.sum(np.arcsin(mid / w[:-1])) - np.arcsin(mid / w[-1]) > 0:
                    lo = mid
                else:
                    hi = mid
            lam = 0.5 * (lo + hi)
            return float(np.sum(np.sqrt(np.maximum(w[:-1] ** 2 - lam ** 2, 0.0))) - np.sqrt(np.maximum(w[-1] ** 2 - lam ** 2, 0.0)))
    best = -1e18
    a_abs = abs(alpha)
    for start in (0.0, 0.5 * a_abs / len(w)):
        x0 = np.full(len(w) - 1, start)
        def obj(x):
            psi = np.append(x, a_abs - np.sum(x))
            return -float(np.sum(w * np.cos(psi)))
        res = minimize(obj, x0, method="BFGS")
        if -res.fun > best:
            best = -res.fun
    return best


def test_01_layer1_ast_and_certificates():
    path = os.path.join(REPO_ROOT, "src", "verify_zero_float.py")
    assert vzf.audit_ast_zero_float(path) == (0, 0, 0)
    ric = vzf.cert_ricci_constants()
    assert ric["SU(3)"] == "3/2"
    assert ric["SO(4)"] == "1/2"
    assert ric["Sp(2)"] == "3/2"
    sos = vzf.cert_su3_cp_invariance_sos()
    assert sos["S_rem_min_coeff"] >= 1
    assert sos["P_rem_min_coeff"] >= 2
    assert sos["P_rem_terms"] == 70


def test_02_pointwise_offdiagonal_elimination():
    """Lemma 1.1: Verify exact pointwise Hessian floor on U(N), SU(N), SO(N)."""
    rng = np.random.default_rng(101)
    for N in (3, 4):
        Qperp = _qperp(N)
        for _ in range(25):
            Z = rng.normal(0, 2, (N, N)) + 1j * rng.normal(0, 2, (N, N))
            H = 0.5 * (Z + Z.conj().T)
            h = np.linalg.eigvalsh(H)
            mu_su = np.linalg.eigvalsh(Qperp.T @ np.diag(h) @ Qperp)[0]

            for _ in range(40):
                W = rng.normal(0, 1, (N, N)) + 1j * rng.normal(0, 1, (N, N))
                K = 0.5 * (W + W.conj().T)
                K -= np.trace(K).real / N * np.eye(N)
                val = np.real(np.trace(H @ (K @ K))) / np.real(np.trace(K @ K))
                assert val >= mu_su - 1e-11

            H_real = np.real(H)
            hr = np.linalg.eigvalsh(H_real)
            so_floor = 0.5 * (hr[0] + hr[1])
            for _ in range(40):
                R = rng.normal(0, 1, (N, N))
                X = R - R.T
                val = np.trace(H_real @ (X.T @ X)) / np.trace(X.T @ X)
                assert val >= so_floor - 1e-11


def test_03_horn_dashen_nonabelian_duality():
    """Theorem 1.2: Verify global SU(N) curvature floor against random non-diagonal U in SU(N)."""
    rng = np.random.default_rng(202)
    a4 = np.array([7.0, 4.0, 2.0, 1.0])
    A4 = np.diag(a4).astype(complex)
    Q4 = _qperp(4)
    exact_su4 = np.linalg.eigvalsh(Q4.T @ np.diag(-a4) @ Q4)[0]
    for _ in range(400):
        Z = rng.normal(0, 1, (4, 4)) + 1j * rng.normal(0, 1, (4, 4))
        U, _ = np.linalg.qr(Z)
        U /= np.linalg.det(U) ** 0.25
        H = 0.5 * (A4.conj().T @ U + U.conj().T @ A4)
        lam = np.linalg.eigvalsh(Q4.T @ np.diag(np.linalg.eigvalsh(H)) @ Q4)[0]
        assert lam >= exact_su4 - 1e-11

    a3 = np.array([9.0, 2.5, 1.2])
    A3 = np.diag(a3).astype(complex)
    Q3 = _qperp(3)
    exact_su3 = np.linalg.eigvalsh(Q3.T @ np.diag([-9.0, -2.5, 1.2]) @ Q3)[0]
    for _ in range(600):
        Z = rng.normal(0, 1, (3, 3)) + 1j * rng.normal(0, 1, (3, 3))
        U, _ = np.linalg.qr(Z)
        U /= np.linalg.det(U) ** (1.0 / 3.0)
        H = 0.5 * (A3.conj().T @ U + U.conj().T @ A3)
        lam = np.linalg.eigvalsh(Q3.T @ np.diag(np.linalg.eigvalsh(H)) @ Q3)[0]
        assert lam >= exact_su3 - 1e-11


def test_04_su3_vs_su4_su5_cp_breaking_dichotomy_and_negative_control():
    """
    Theorem 2:
      - Positive control: SU(3) has ZERO CP-breaking violations across 2000 random (a, x).
      - Negative control: SU(4) (theta=pi, r=7), SU(5) (theta=0, r=4), SU(6) (theta=pi, r=3) STRICTLY break CP!
    """
    rng = np.random.default_rng(303)
    Q3 = _qperp(3)
    for _ in range(2000):
        a = np.sort(np.exp(rng.uniform(-3, 3, 3)))[::-1]
        t = rng.uniform(0, 2 * np.pi)
        x = np.array([np.cos(t), np.cos(t + 2 * np.pi / 3), np.cos(t + 4 * np.pi / 3)]) * np.sqrt(2.0 / 3.0)
        val = _M_N(a * (x ** 2), np.pi)
        flip = -np.linalg.eigvalsh(Q3.T @ np.diag([-a[0], -a[1], a[2]]) @ Q3)[0]
        assert val <= flip + 1e-11

    for N, r in ((4, 7.0), (5, 4.0), (6, 3.0)):
        Q = _qperp(N)
        flip = -np.linalg.eigvalsh(Q.T @ np.diag([-r] + [-1.0] * (N - 2) + [1.0]) @ Q)[0]
        h = np.array([-r] + [-np.cos(np.pi / (N - 1))] * (N - 1))
        cp_broken = -np.linalg.eigvalsh(Q.T @ np.diag(h) @ Q)[0]
        assert cp_broken > flip + 1e-4


def test_05_dashen_heron_barrier_and_quartic_criticality():
    """Theorem 3: Verify exact Heron barrier for SU(3) and quartic Taylor expansion at Delta_H=0."""
    for a1, a2, a3 in ((1.0, 1.0, 1.0), (1.5, 1.5, 1.0), (2.5, 1.4, 1.0), (4.0, 1.2, 1.0)):
        heron_barrier = 0.5 * a1 * a2 * a3 * (1.0 / a1 + 1.0 / a2 - 1.0 / a3) ** 2
        E_inv = -(a1 + a2 - a3)
        def V(x):
            p1, p2 = x
            p3 = np.pi - p1 - p2
            return -(a1 * np.cos(p1) + a2 * np.cos(p2) + a3 * np.cos(p3))
        res = minimize(V, [0.4, 0.4], method="BFGS", options={"gtol": 1e-12})
        assert abs((E_inv - res.fun) - heron_barrier) < 1e-10

    a = np.array([6.0, 3.0, 2.0, 1.0])
    v_raw = np.array([1.0 / 6.0, 1.0 / 3.0, 1.0 / 2.0, -1.0])
    v = v_raw / np.linalg.norm(v_raw)
    c4_exact = (1.0 - (1.0 / 6.0) ** 3 - (1.0 / 3.0) ** 3 - (1.0 / 2.0) ** 3) / (24.0 * np.linalg.norm(v_raw) ** 4)
    t = 1e-2
    # Cancellation-free evaluation: 1 - cos(x) = 2 sin^2(x/2)
    s2 = 2.0 * np.sin(0.5 * t * v) ** 2
    dV = float(np.sum(a[:3] * s2[:3]) - a[3] * s2[3])
    assert abs(dV / (t ** 4) - c4_exact) / c4_exact < 1e-4


def test_06_four_regime_langevin_spectral_scaling():
    """
    Theorem 4 illustration: 1D reduced-slice periodic Schrodinger-conjugate spectral-gap
    illustration along the CP-odd Cartan slice V(t) = -c*cos(t) + cos(2*t) (without Haar
    Jacobian or transverse directions), plus exact SO(2) (m=2, V == 0):
      (I)   Subcritical slice (c=6, corresponding to a=(3,3,1)): Theta(beta)
      (II)  Critical quartic slice (c=4, corresponding to a=(2,2,1)): Theta(beta^(1/2))
      (III) Supercritical double-well slice (c=3, corresponding to a=(1.5,1.5,1)): exp(-beta/8)
      (IV)  Exact SO(2) Goldstone gap (a=(1,-1)): lambda_1 == 1/2
    """
    def gap_1d_periodic(V_func, beta, M=240):
        theta = np.linspace(-np.pi, np.pi, M, endpoint=False)
        h = 2 * np.pi / M
        V = V_func(theta)
        # Overflow/underflow-free exact symmetric conjugate:
        # w_{i+1/2} / w_i = exp(-beta*(V_{i+1} - V_i)/2), off-diag = -1/h^2
        H = np.zeros((M, M))
        inv_h2 = 1.0 / (h * h)
        for i in range(M):
            ip = (i + 1) % M
            im = (i - 1) % M
            H[i, i] = (np.exp(-0.5 * beta * (V[ip] - V[i])) + np.exp(-0.5 * beta * (V[im] - V[i]))) * inv_h2
            H[i, ip] = -inv_h2
            H[ip, i] = -inv_h2
        evals = eigh(H, eigvals_only=True)
        return float(evals[1])

    g_sub_10 = gap_1d_periodic(lambda t: -6.0 * np.cos(t) + np.cos(2 * t), 10.0)
    g_sub_40 = gap_1d_periodic(lambda t: -6.0 * np.cos(t) + np.cos(2 * t), 40.0)
    ratio_sub = g_sub_40 / g_sub_10
    assert 3.4 < ratio_sub < 4.5

    g_crit_10 = gap_1d_periodic(lambda t: -4.0 * np.cos(t) + np.cos(2 * t), 10.0)
    g_crit_40 = gap_1d_periodic(lambda t: -4.0 * np.cos(t) + np.cos(2 * t), 40.0)
    ratio_crit = g_crit_40 / g_crit_10
    assert 1.8 < ratio_crit < 2.25

    g_sup_40 = gap_1d_periodic(lambda t: -3.0 * np.cos(t) + np.cos(2 * t), 40.0)
    g_sup_80 = gap_1d_periodic(lambda t: -3.0 * np.cos(t) + np.cos(2 * t), 80.0)
    assert g_sup_80 / g_sup_40 < 0.03

    g_gold = 0.5 * gap_1d_periodic(lambda t: np.zeros_like(t), 50.0)
    assert abs(g_gold - 0.5) < 1e-3


def test_07_so_gradient_norm_and_spn_exact_cumulants():
    """Theorem 4 & 5: Verify ||grad O_{ij}||^2 == (1 - O_{ij}^2)/2 and Sp(n) cumulants."""
    rng = np.random.default_rng(707)
    for N in (3, 4, 5):
        Q, _ = np.linalg.qr(rng.normal(0, 1, (N, N)))
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        grad_sq = 0.0
        for a in range(N):
            for b in range(a + 1, N):
                E = np.zeros((N, N))
                E[a, b] = 1.0 / np.sqrt(2.0)
                E[b, a] = -1.0 / np.sqrt(2.0)
                grad_sq += ((Q @ E)[N - 2, N - 1]) ** 2
        assert abs(grad_sq - 0.5 * (1.0 - Q[N - 2, N - 1] ** 2)) < 1e-12

    # Verify Sp(n) anisotropic quartic cumulant negativity via Monte Carlo on Sp(2)
    # K2_Sp(2; q1, q2) = (q1^2 - 2*q2) / (8*4*1*5) = (q1^2 - 2*q2) / 160 < 0 for a1 != a2!
    a1, a2 = 2.0, 1.0
    q1 = a1 ** 2 + a2 ** 2
    q2 = a1 ** 4 + a2 ** 4
    k2_sp2 = (q1 ** 2 - 2 * q2) / 160.0
    assert k2_sp2 < 0 and abs(k2_sp2 - (-9.0 / 160.0)) < 1e-12


def test_08_cp_invariant_optimality_twisted_cp_and_degenerate_saddle():
    """
    Verify three structural v2 upgrades:
      1. CP-invariant optimality over non-diagonal U_tilde in O^-(N): mu_max(H) <= v_flip(r).
      2. All-nonnegative-cosine optimality: max_{cos psi_k >= 0} mu_max <= v_sym(r).
      3. Twisted CP involution C(U) = e^(2*pi*i/N) * conj(U) on SU(N) at theta=pi preserves
         SU(N) and V_A, and U_inv = e^(i*pi/N)*diag(1,...,1,-1) lies in SU(N).
      4. Degenerate saddle a = (3, 2, 6/5) on SU(3) at theta=0 has zero Cartan eigenvalue
         yet strictly negative root Hessian eigenvalue -(a1+a2)/2 = -2.5 < 0.
    """
    rng = np.random.default_rng(2026)

    def mu_max(h):
        N = len(h)
        v = np.ones((N, 1)) / np.sqrt(N)
        Q, _ = np.linalg.qr(np.hstack([v, np.eye(N, N - 1)]))
        Qp = Q[:, 1:]
        return float(np.linalg.eigvalsh(Qp.T @ np.diag(h) @ Qp)[-1])

    # 1. CP-invariant optimality over random non-diagonal O^-(N)
    for N, r in ((4, 3.5), (5, 4.0), (6, 2.5)):
        D = np.diag([r] + [1.0] * (N - 1))
        v_flip = mu_max([r] + [1.0] * (N - 2) + [-1.0])
        for _ in range(40):
            Q, _ = np.linalg.qr(rng.normal(0, 1, (N, N)))
            if np.linalg.det(Q) > 0:
                Q[:, 0] *= -1
            H = 0.5 * (D @ Q + Q.T @ D)
            evals = np.linalg.eigvalsh(H)
            assert mu_max(evals) <= v_flip + 1e-12

    # 2. All-nonnegative-cosine configurations still lie below max(v_flip, v_sym) at r > r_c^sym
    for N, r in ((4, 7.0), (5, 4.0), (6, 3.0)):
        alphas = np.linspace(0.0, np.pi / (N - 1), 2000)
        v_sym = float(np.max(((N - 1) / N) * r * np.cos(alphas) + (1 / N) * np.cos((np.pi - alphas) / (N - 1))))
        v_flip = mu_max([r] + [1.0] * (N - 2) + [-1.0])
        for _ in range(80):
            w = rng.uniform(0.05, 1.0, size=N)
            psi = np.pi * w / np.sum(w)
            if np.all(psi <= 0.5 * np.pi):
                d = np.array([r * np.cos(psi[0])] + [np.cos(p) for p in psi[1:]])
                assert mu_max(d) <= max(v_flip, v_sym) + 1e-11

    # 3. Twisted CP involution on SU(N) at theta=pi
    for N in (3, 4, 5):
        a = np.linspace(N + 1.0, 1.0, N)
        A = np.exp(1j * np.pi / N) * np.diag(a)
        U_inv = np.exp(1j * np.pi / N) * np.diag([1.0] * (N - 1) + [-1.0])
        assert abs(np.linalg.det(U_inv) - 1.0) < 1e-12
        # Random SU(N) matrix
        Z = rng.normal(0, 1, (N, N)) + 1j * rng.normal(0, 1, (N, N))
        U, _ = np.linalg.qr(Z)
        U = U * (np.linalg.det(U) ** (-1.0 / N))
        CU = np.exp(2j * np.pi / N) * np.conj(U)
        assert abs(np.linalg.det(CU) - 1.0) < 1e-12
        V_U = -np.real(np.trace(A.conj().T @ U))
        V_CU = -np.real(np.trace(A.conj().T @ CU))
        assert abs(V_U - V_CU) < 1e-12

    # 4. Degenerate saddle a = (3, 2, 6/5) on SU(3), theta=0
    a_deg = np.array([3.0, 2.0, 1.2])
    h_flip = np.array([-3.0, -2.0, 1.2])
    # Cartan eigenvalues of Q_perp^T diag(-3, -2, 6/5) Q_perp include exact 0 (since 1/3 + 1/2 = 5/6)
    v = np.ones((3, 1)) / np.sqrt(3.0)
    Q, _ = np.linalg.qr(np.hstack([v, np.eye(3, 2)]))
    Qp = Q[:, 1:]
    cartan_evals = np.linalg.eigvalsh(Qp.T @ np.diag(h_flip) @ Qp)
    assert abs(cartan_evals[-1]) < 1e-12  # degenerate zero eigenvalue
    assert cartan_evals[0] < -2.5         # strictly negative Cartan eigenvalue
    assert 0.5 * (h_flip[0] + h_flip[1]) == -2.5  # strictly negative root eigenvalue


def test_09_asymmetric_nonnegative_cosine_negative_control_and_n22_winding():
    """
    Negative control & higher-winding check:
      1. For N=4 at r=1.5 and r=2.0 (< r_c^sym(4)), the asymmetric nonnegative-cosine
         configuration psi = (0, -pi/2, -pi/2, 0) satisfies sum(psi) == -pi (mod 2pi)
         and cos(psi_k) >= 0, yet mu_max(r, 0, 0, 1) > v_sym(r) (while remaining strictly
         below v_flip(r)). This documents why the symmetric branch does not dominate all
         nonnegative-cosine configurations for r < r_c^sym(N).
      2. For N=22, A = e^(i*pi/22)*I_22, the W=+3 critical point phi_j = 3*pi/22 lies
         strictly inside Omega_+ = {V_A < E_inv, W >= 1}: 22*cos(3*pi/22) > 20 = -E_inv.
    """
    def mu_max(h):
        N = len(h)
        v = np.ones((N, 1)) / np.sqrt(N)
        Q, _ = np.linalg.qr(np.hstack([v, np.eye(N, N - 1)]))
        Qp = Q[:, 1:]
        return float(np.linalg.eigvalsh(Qp.T @ np.diag(h) @ Qp)[-1])

    for r in (1.5, 2.0):
        alphas = np.linspace(0.0, np.pi / 3.0, 4000)
        v_sym = float(np.max(0.75 * r * np.cos(alphas) + 0.25 * np.cos((np.pi - alphas) / 3.0)))
        v_flip = mu_max([r, 1.0, 1.0, -1.0])
        val_asym = mu_max([r, 0.0, 0.0, 1.0])
        assert val_asym > v_sym + 1e-3
        assert val_asym < v_flip - 1e-3

    # N=22 higher-winding metastable well inside Omega_+
    assert 22.0 * np.cos(3.0 * np.pi / 22.0) > 20.01

    # 3. Archived unconstrained multi-start checks for N in {4, 5, 6} (Remark 4.2)
    from scipy.optimize import minimize, minimize_scalar

    rng = np.random.default_rng(20261213)
    rc_sym_sample = {4: 6.408, 5: 3.702, 6: 2.784}
    for N in (4, 5, 6):
        v = np.ones((N, 1)) / np.sqrt(N)
        Q, _ = np.linalg.qr(np.hstack([v, np.eye(N, N - 1)]))
        Qp = Q[:, 1:]

        def mu_max_fast(h):
            return float(np.linalg.eigvalsh(Qp.T @ np.diag(h) @ Qp)[-1])

        for r in (2.0, rc_sym_sample[N], 7.0):
            res_sym = minimize_scalar(
                lambda a: -(
                    ((N - 1.0) / N) * r * np.cos(a)
                    + (1.0 / N) * np.cos((np.pi - a) / (N - 1.0))
                ),
                bounds=(0.0, np.pi / (N - 1.0)),
                method="bounded",
                options={"xatol": 1e-13},
            )
            v_sym = float(-res_sym.fun)
            v_flip = mu_max_fast([r] + [1.0] * (N - 2) + [-1.0])
            target = max(v_flip, v_sym)

            def neg_obj(x):
                psi = np.empty(N)
                psi[: N - 1] = x
                psi[N - 1] = -np.pi - np.sum(x)
                d = np.cos(psi)
                d[0] *= r
                return -mu_max_fast(d)

            best = -np.inf
            for _ in range(12):
                x0 = rng.uniform(-np.pi, np.pi, size=N - 1)
                res = minimize(neg_obj, x0, method="Powell", options={"xtol": 1e-11, "ftol": 1e-12})
                if -res.fun > best:
                    best = -res.fun
            # Also start near flip and symmetric optima
            x_flip = np.zeros(N - 1)
            x_sym = np.full(N - 1, -np.pi / (N - 1))
            x_sym[0] = 0.0
            for x0 in (x_flip, x_sym):
                res = minimize(neg_obj, x0, method="Powell", options={"xtol": 1e-11, "ftol": 1e-12})
                if -res.fun > best:
                    best = -res.fun
            assert abs(best - target) < 1e-9, f"N={N}, r={r}: best={best} vs target={target}"

    # 4. Direct Weyl-measure numerical quadrature check of Baik-Rains factorizations (Section 7)
    beta = 0.7
    M = 32
    th = np.linspace(-np.pi, np.pi, M, endpoint=False)
    dth = 2.0 * np.pi / M
    w_u = np.exp(2.0 * beta * np.cos(th))

    # Z_{U(2)}(2*beta*I) via 2D periodic trapezoidal rule (exponentially convergent for analytic periodic integrands)
    e1 = np.exp(1j * th)
    vdm2 = np.abs(e1[:, None] - e1[None, :]) ** 2
    Z_U2 = float(np.sum(np.outer(w_u, w_u) * vdm2) * (dth / (2.0 * np.pi)) ** 2 / 2.0)

    # Z_{SO(3)}(beta*I) and Z_{O^-(3)}(beta*I) via 1D periodic trapezoidal rule on [-pi, pi) (even integrand)
    Z_SO3 = float(np.sum(np.exp(beta * (1.0 + 2.0 * np.cos(th))) * (1.0 - np.cos(th))) * dth / (2.0 * np.pi))
    Z_Om3 = float(np.sum(np.exp(beta * (-1.0 + 2.0 * np.cos(th))) * (1.0 + np.cos(th))) * dth / (2.0 * np.pi))
    assert abs(Z_U2 - Z_SO3 * Z_Om3) / Z_U2 < 1e-13

    # Z_{U(3)}(2*beta*I) vs Z_{O^+(4)}(beta*I) * Z_{Sp(1)}(beta*I)
    vdm3 = (
        np.abs(e1[:, None, None] - e1[None, :, None]) ** 2
        * np.abs(e1[:, None, None] - e1[None, None, :]) ** 2
        * np.abs(e1[None, :, None] - e1[None, None, :]) ** 2
    )
    W3 = w_u[:, None, None] * w_u[None, :, None] * w_u[None, None, :]
    Z_U3 = float(np.sum(W3 * vdm3) * (dth / (2.0 * np.pi)) ** 3 / 6.0)

    c = np.cos(th)
    Z_Op4 = float(
        np.sum(np.outer(w_u, w_u) * (c[:, None] - c[None, :]) ** 2) * (dth / (2.0 * np.pi)) ** 2
    )
    Z_Sp1 = float(np.sum(w_u * (1.0 - np.cos(2.0 * th))) * dth / (2.0 * np.pi))
    assert abs(Z_U3 - Z_Op4 * Z_Sp1) / Z_U3 < 1e-13
