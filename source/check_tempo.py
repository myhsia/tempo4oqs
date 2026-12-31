# %%
"""Regressions for tempo4oqs.

Unit gates (CI, no reference data)::

    python check_tempo.py --unit

Reference-data gate (local; needs a corrmat archive)::

    python check_tempo.py --archive A-base_line \
        -ref-data ../mkct4oqs/source/output/data
"""
import argparse
import os
import sys

import numpy as np

sys.pycache_prefix = os.path.abspath("./output/pycache")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "library"))

from scipy.linalg import expm
from scipy.interpolate import CubicSpline
from scipy.integrate import solve_ivp
from numpy.polynomial.legendre import leggauss

from corrmat import basis_list
from tempo_core.model import SpinBoson, basis_operators
from tempo_core.influence import (alpha_values, omega_grid, eta_coefficients,
                                  _strip_fourier, bath_correlation_kernel)
from tempo_core.tempo import evolve
from tempo_core.kernel import (kernel_initial, fit_kernel_from_corrmat,
                               solve_gqme_kernel, time_local_generator)
from tempo_core.influence_mps import corrmat_stream
from tempo_core.quadratic import QuadraticSpinBoson, single_mode_exact
from tempo_core.anharmonic import (single_mode_quartic,
                                   single_mode_quartic_eta)
from tempo_core.exact_quartic import (exact_quartic_coefficients,
                                      quantum_transitions)
from tempo_core.linear_quad import evolve_linear_quad
from tempo_core.quadratic import QuadraticSpinBoson, single_mode_exact
from tempo_core.influence import quartic_coefficients, classical_coefficients


def report(name, ok, detail):
    print(f"check: {name} {'ok' if ok else 'FAIL'} ({detail})", flush = True)
    return bool(ok)


def test_model_and_bath():
    m = SpinBoson(epsilon = 2.0, Delta = 1.0, beta = 0.5, lambd = 0.5, wC = 4.0)
    om, wt = omega_grid(0.5, 4.0, 0.5, n_nodes = 1024)
    a0 = alpha_values([0.0], 0.5, 4.0, 0.5, om, wt)[0]
    # exact analytic alpha(0) = (1/pi) int J coth; compare with mpmath quad
    import mpmath as mp
    def integrand(w):
        j = mp.pi * mp.mpf(0.5) / 4.0 * w * mp.exp(-w / 4.0)
        return j / mp.pi / mp.tanh(mp.mpf(0.5) * w / 2.0)
    ref = float(mp.quad(integrand, [0, mp.inf]))
    ok = report("alpha(0)", abs(a0 - ref) / abs(ref) < 1e-8,
                f"ours={a0.real:.12f} mpmath={ref:.12f} rel="
                f"{abs(a0-ref)/abs(ref):.2e}")
    # K(0) equals -alpha(0) [V,[V,.]]
    K0 = kernel_initial(m, a0)
    ok &= report("K(0) diagonal", abs(K0[1, 1] + a0) < 1e-10 and
                 abs(K0[2, 2] + a0) < 1e-10,
                 f"K11={K0[1,1]:.6f} K22={K0[2,2]:.6f}")
    # Omega matches explicit commutator
    Om = m.system_liouvillian()
    B = basis_operators(2)
    dev = 0.0
    for j, phi in enumerate(B):
        for i, psi in enumerate(B):
            want = np.trace(psi.conj().T @ (1j * (m.H_S @ phi - phi @ m.H_S)))
            dev = max(dev, abs(Om[j, i] - want))
    ok &= report("Omega", dev < 1e-14, f"dev={dev:.2e}")
    return ok


def test_free_evolution():
    m = SpinBoson(epsilon = 2.0, Delta = 1.0, beta = 0.5, lambd = 0.0, wC = 4.0)
    dt = 0.1
    n = 8
    rho0 = np.array([[1, 0], [0, 0]], dtype = complex)
    res = evolve(m, rho0, dt, n, eta = np.zeros(n + 1), memory = n, eps = 1e-12)
    U = expm(-1j * m.H_S * dt)
    r = rho0.copy()
    err = 0.0
    for k in range(n + 1):
        err = max(err, float(np.max(np.abs(res.rho[k] - r))))
        r = U @ r @ U.conj().T
    return report("free evolution", err < 1e-10, f"max_err={err:.2e}")


def test_single_mode():
    eps, Delta, beta, w0, c = 1.0, 0.7, 0.8, 2.0, 0.8
    m = SpinBoson(epsilon = eps, Delta = Delta, beta = beta, lambd = 0.0, wC = 4.0)
    coth = 1.0 / np.tanh(beta * w0 / 2.0)

    def alpha_s(t):
        return 0.5 * c * c * (coth * np.cos(w0 * t) - 1j * np.sin(w0 * t))

    def eta_single(dt, mem, n_tau = 64):
        x, w = leggauss(n_tau)
        x = 0.5 * (x + 1)
        w = 0.5 * w
        def seg(a, b, inc):
            tau = a + (b - a) * x
            wt = (tau - a) if inc else (b - tau)
            return np.sum(w * (b - a) * wt * alpha_s(tau))
        eta = np.zeros(mem + 1, dtype = complex)
        eta[0] = seg(0.0, dt, False)
        for k in range(1, mem + 1):
            eta[k] = seg((k - 1) * dt, k * dt, True) + \
                seg(k * dt, (k + 1) * dt, False)
        return eta

    nmax = 24
    a = np.diag(np.sqrt(np.arange(1, nmax)), 1)
    ad = a.T
    q = (a + ad) / np.sqrt(2)
    I2 = np.eye(2)
    Ib = np.eye(nmax)
    H = (np.kron(m.H_S, Ib) +
         np.kron(I2, w0 * np.diag(np.arange(nmax))) +
         np.kron(m.V, c * q))
    pb = np.diag(np.exp(-beta * w0 * np.arange(nmax)))
    pb /= np.trace(pb)
    rho0 = np.array([[1, 0], [0, 0]], dtype = complex)
    rho_tot = np.kron(rho0, pb)

    def red(r):
        return np.einsum("aibi->ab", r.reshape(2, nmax, 2, nmax))

    tf = 0.8
    errs = {}
    for dt in (0.1, 0.05):
        n = int(round(tf / dt))
        res = evolve(m, rho0, dt, n, eta = eta_single(dt, n), memory = n,
                     eps = 1e-12, chi_max = None)
        Ud = expm(-1j * H * dt)
        r = rho_tot.copy()
        e = 0.0
        for k in range(1, n + 1):
            r = Ud @ r @ Ud.conj().T
            e = max(e, float(np.max(np.abs(res.rho[k] - red(r)))))
        errs[dt] = e
    ok = (errs[0.05] < 5e-3 and errs[0.05] < 0.75 * errs[0.1])
    return report("single-mode exact", ok,
                  f"dt0.1={errs[0.1]:.3e} dt0.05={errs[0.05]:.3e} "
                  f"ratio={errs[0.1]/errs[0.05]:.2f}")


def test_kernel_synthetic():
    m = SpinBoson(epsilon = 2.0, Delta = 1.0, beta = 0.5, lambd = 0.5, wC = 4.0)
    om, wt = omega_grid(0.5, 4.0, 0.5, n_nodes = 1024)
    a0 = alpha_values([0.0], 0.5, 4.0, 0.5, om, wt)[0]
    K0 = kernel_initial(m, a0)
    Om = m.system_liouvillian()
    D = 4
    gamma = 1.5
    # K(t) = K0 exp(-gamma t): augment C with X = int_0^t e^{-gamma(t-s)} C(s) ds
    def rhs(_t, y):
        C = y[:D * D].reshape(D, D)
        X = y[D * D:].reshape(D, D)
        return np.concatenate([(Om @ C + K0 @ X).ravel(),
                               (C - gamma * X).ravel()])
    y0 = np.zeros(2 * D * D, dtype = complex)
    y0[:D * D] = np.eye(D).ravel()
    sol = solve_ivp(rhs, (0.0, 1.0), y0, method = "DOP853",
                    rtol = 1e-12, atol = 1e-12, dense_output = True)
    t = np.arange(41, dtype = float) * 0.025
    C = sol.sol(t)[:D * D].T.reshape(-1, D, D)
    _, K, knots, coefs, residual = fit_kernel_from_corrmat(
        t, C, Om, K0, knot_spacing = 0.2, t_eval = t)
    Kex = K0[None, :, :] * np.exp(-gamma * t)[:, None, None]
    err = float(np.linalg.norm(K - Kex) / np.linalg.norm(Kex))
    ok = report("kernel synthesis", err < 1e-3 and residual < 1e-2,
                f"K_rel={err:.2e} residual={residual:.2e}")
    tg, Cg = solve_gqme_kernel(knots, coefs, Om, 1.0, h = 0.02)
    Cex = sol.sol(tg)[:D * D].T.reshape(-1, D, D)
    perr = float(np.linalg.norm(Cg - Cex) / np.linalg.norm(Cex))
    ok &= report("kernel propagation", perr < 5e-3, f"C_rel={perr:.2e}")
    return ok


def test_influence_mps():
    m = SpinBoson(epsilon = 1.0, Delta = 0.5, beta = 0.6, lambd = 0.4, wC = 4.0)
    dt, n = 0.1, 3
    eta = eta_coefficients(dt, n, m.lambd, m.wC, m.beta, n_omega = 256,
                           n_tau = 16)
    rho0s = [phi.conj().T for phi in basis_operators(2)]
    t_if, C_if, eng = corrmat_stream(m, dt, n, rho0s, eta = eta, eps = 1e-6,
                                     chi_max = 16)
    C_path = np.zeros_like(C_if)
    for k, rho0 in enumerate(rho0s):
        res = evolve(m, rho0, dt, n, eta = eta, memory = n, eps = 1e-6,
                     chi_max = 16)
        for j, psi in enumerate(basis_list):
            C_path[:, j, k] = np.einsum("mn,tnm->t", psi, res.rho)
    dev = float(np.max(np.abs(C_if - C_path)))
    ok = report("influence MPS", dev < 1e-4,
                f"IF_vs_path max={dev:.2e} "
                f"max_bond={max(eng.bonds) if eng.bonds else 1}")
    rng = np.random.default_rng(2)
    L0 = rng.normal(size = (4, 4)) + 1j * rng.normal(size = (4, 4))
    L0 *= 0.5 / np.linalg.norm(L0)
    tg = np.arange(21) * 0.05
    Cg = np.array([expm(L0 * x) for x in tg])
    L, _, _, _ = time_local_generator(tg, Cg)
    lerr = float(np.linalg.norm(L - L0) / np.linalg.norm(L0))
    ok &= report("TCL synthetic", lerr < 1e-5, f"L_rel={lerr:.2e}")
    return ok


def test_quartic_closure():
    lam, wC, beta, dt, n = 0.5, 4.0, 0.5, 0.05, 10
    q = quartic_coefficients(dt, n, lam, wC, beta, 0.0, n_omega = 512)
    h = eta_coefficients(dt, n, lam, wC, beta, n_omega = 512)
    dq = float(np.max(np.abs(q - h)))
    qc = quartic_coefficients(dt, n, lam, wC, beta, 0.0, classical = True,
                              n_omega = 512)
    hc = classical_coefficients(dt, n, lam, wC, beta, n_omega = 512)
    dcl = max(float(np.max(np.abs(qc[0] - hc[0]))),
              float(np.max(np.abs(qc[1] - hc[1]))))
    ok = report("quartic closure a=0", dq < 1e-13 and dcl < 1e-13,
                f"quant={dq:.2e} class={dcl:.2e}")
    # exact single-mode quantum quartic against the Gaussian-decoupled TEMPO
    eps, Delta, beta, omega0, c = 2.0, 1.0, 0.5, 2.0, 0.7
    a = 0.4 * np.sqrt(7.0 / 6.0)
    m = SpinBoson(epsilon = eps, Delta = Delta, beta = beta, lambd = 0.0,
                  wC = 4.0)
    B = basis_operators(2)
    rho0s = [phi.conj().T for phi in B]
    dt, N = 0.05, 20
    ts = np.arange(N + 1) * dt
    ex = single_mode_quartic(m, omega0, c, a, ts, rho0s, nmax = 24)
    eta = single_mode_quartic_eta(dt, N, omega0, beta, c, a)
    errs = []
    n1 = int(round(1.0 / dt))
    for k, rho0 in enumerate(rho0s):
        res = evolve(m, rho0, dt, N, eta = eta, memory = N, eps = 1e-10,
                     chi_max = 64)
        errs.append(float(np.max(np.abs(res.rho[n1] - ex[n1, k]))))
    err = max(errs)
    return report("quartic single-mode", err < 2e-2,
                  f"max={err:.2e} at t=1")


def test_exact_quartic():
    lam, wC, beta, dt, n = 0.5, 4.0, 0.5, 0.05, 3
    qex = exact_quartic_coefficients(dt, n, lam, wC, beta, 0.0,
                                     classical = False, n_omega = 512,
                                     nlev = 200)
    qhm = eta_coefficients(dt, n, lam, wC, beta, n_omega = 512)
    dq = float(np.max(np.abs(qex - qhm)))
    cex = exact_quartic_coefficients(dt, n, lam, wC, beta, 0.0,
                                     classical = True, n_omega = 512)
    chm = classical_coefficients(dt, n, lam, wC, beta, n_omega = 512)
    dc = max(float(np.max(np.abs(cex[0] - chm[0]))),
             float(np.max(np.abs(cex[1] - chm[1]))))
    ok = report("exact quartic a=0", dq < 5e-5 and dc < 5e-5,
                f"quant={dq:.2e} class={dc:.2e}")
    # single-mode exact quantum quartic against the Fock-space reference
    eps, Delta, beta, omega0, c = 2.0, 1.0, 0.5, 2.0, 0.7
    a = 0.4 * np.sqrt(7.0 / 6.0)
    m = SpinBoson(epsilon = eps, Delta = Delta, beta = beta, lambd = 0.0,
                  wC = 4.0)
    B = basis_operators(2)
    rho0s = [phi.conj().T for phi in B]
    dt, N = 0.05, 20
    ts = np.arange(N + 1) * dt
    ex = single_mode_quartic(m, omega0, c, a, ts, rho0s, nmax = 24)
    k, am = quantum_transitions(omega0, beta, a, nlev = 80,
                                base = 0.5 * c * c)
    eta = np.zeros(N + 1, dtype = complex)
    for n in range(N + 1):
        C, S = _strip_fourier(dt, n, k)
        eta[n] = np.sum(am * (C + 1j * S))
    errs = []
    for kk, rho0 in enumerate(rho0s):
        res = evolve(m, rho0, dt, N, eta = eta, memory = N, eps = 1e-10,
                     chi_max = 64)
        errs.append(float(np.max(np.abs(res.rho[N] - ex[N, kk]))))
    err = max(errs)
    return ok & report("exact quartic single-mode", err < 1e-2,
                       f"max={err:.2e} at t=1")


def test_linear_quad():
    """QSBM linear-quadratic single-mode exact gate via HS-TEMPO."""
    model = QuadraticSpinBoson(epsilon = 2.0, Delta = 1.0, beta = 0.5,
                               lambd = 0.5, wC = 4.0, theta_B = 1.33,
                               wB = 1.0)
    omega0 = 2.0; dt = 0.05; n = 10
    rho0 = np.array([[1, 0], [0, 0]], dtype = complex)
    coth = 1 / np.tanh(model.beta * omega0 / 2)
    eta = np.zeros(n + 1, dtype = complex)
    for k in range(n + 1):
        C, S = _strip_fourier(dt, k, np.array([omega0]))
        eta[k] = 0.5 * (coth * C[0] - 1j * S[0])
    mp = dict(H_S = model.H_S, V = model.V, a0 = model.a0, a1 = model.a1,
              a2 = model.a2, lambd = 0.5, wC = 4.0, beta = 0.5)
    res = evolve_linear_quad(mp, rho0, dt, n, eta = eta, memory = n,
                             eps = 1e-10, chi_max = 64, n_aux = 3)
    ex = single_mode_exact(model, omega0, np.arange(n + 1) * dt, [rho0],
                           nmax = 30)[:, 0]
    err = float(np.max(np.abs(res.rho - ex)))
    return report("linear-quadratic single-mode", err < 2e-2,
                  f"max={err:.2e} at t=0.5")


def test_linear_quad_cases():
    """Smoke gates for the G-linear_quad classical and quartic bath cases."""
    from tempo_core.influence import classical_coefficients, quartic_coefficients
    from tempo_core.exact_quartic import exact_quartic_coefficients
    model = QuadraticSpinBoson(epsilon = 2.0, Delta = 1.0, beta = 0.5,
                               lambd = 0.5, wC = 4.0, theta_B = 1.33,
                               wB = 1.0)
    rho0 = np.array([[1, 0], [0, 0]], dtype = complex)
    dt = 0.05; n = 2; mem = 2
    mp = dict(H_S = model.H_S, V = model.V, a0 = model.a0,
              a1 = model.a1, a2 = model.a2, lambd = model.lambd,
              wC = model.wC, beta = model.beta)
    ok = True
    for case, eta in [
            ("chm", classical_coefficients(dt, mem, model.lambd, model.wC,
                                           model.beta)),
            ("qah", exact_quartic_coefficients(dt, mem, model.lambd,
                                               model.wC, model.beta, 0.4 *
                                               np.sqrt(7.0 / 6.0),
                                               n_omega = 64, nlev = 40)),
            ("cah", exact_quartic_coefficients(dt, mem, model.lambd,
                                               model.wC, model.beta, 0.4 *
                                               np.sqrt(7.0 / 6.0),
                                               classical = True, n_omega = 64,
                                               classical_n_e = 12,
                                               classical_M = 32))]:
        res = evolve_linear_quad(mp, rho0, dt, n, eta = eta, memory = mem,
                                 eps = 1e-8, chi_max = 32, n_aux = 3)
        finite = bool(np.all(np.isfinite(res.rho)))
        ok &= report(f"linear-quadratic {case} smoke", finite,
                     f"trace_end={abs(res.trace[-1]-1):.2e}")
    return ok


def test_quadratic_reference():
    m = QuadraticSpinBoson(epsilon = 2.0, Delta = 1.0, beta = 0.5,
                           lambd = 0.5, wC = 4.0)
    # a2 is nonzero for the reference model; check the zero-coupling limit
    # of the exact single-mode helper against the free system propagator.
    m0 = QuadraticSpinBoson(epsilon = 2.0, Delta = 1.0, beta = 0.5,
                            lambd = 0.0, wC = 4.0)
    m0.a0 = m0.a1 = m0.a2 = 0.0
    rho0 = np.array([[1, 0], [0, 0]], dtype = complex)
    ts = np.array([0.0, 0.2, 0.4])
    out = single_mode_exact(m0, 2.0, ts, [rho0], nmax = 12)
    U = expm(-1j * m0.H_S * 0.2)
    ref = [rho0, U @ rho0 @ U.conj().T,
           U @ U @ rho0 @ (U @ U).conj().T]
    err = max(float(np.max(np.abs(out[i, 0] - ref[i]))) for i in range(3))
    return report("quadratic single-mode ref", err < 1e-10,
                  f"free_limit_err={err:.2e}")


def test_eta_tail():
    # The analytic strip Fourier transform plus the adaptive omega node count
    # must reproduce a 65536-node reference at a large time separation (the
    # old fixed 512 nodes aliased the oscillatory tail into ~1e-4).
    lam, wC, beta, dt, n = 0.5, 4.0, 0.5, 0.05, 300
    eta = eta_coefficients(dt, n, lam, wC, beta)
    om, w = omega_grid(lam, wC, beta, wmax_factor = 50.0, n_nodes = 65536)
    f = bath_correlation_kernel(lam, wC, beta, om, w)
    jw = lam / wC * om * np.exp(-om / wC) * w
    C, S = _strip_fourier(dt, n, om)
    ref = np.sum(f * C) - 1j * np.sum(jw * S)
    err = float(abs(eta[n] - ref))
    return report("eta tail", err < 1e-8,
                  f"abs_err={err:.2e} eta={eta[n]:.4e}")


def test_classical_bath():
    """Classical harmonic bath against an exact single-mode QCLE reference."""
    eps, Delta, beta, w0, c = 2.0, 1.0, 0.5, 2.0, 0.7
    m = SpinBoson(epsilon = eps, Delta = Delta, beta = beta, lambd = 0.0,
                  wC = 4.0, classical = True)
    dt, nsteps, K = 0.05, 20, 10
    # exact QCLE in the polynomial q^m p^n basis (Heisenberg iL, mkct4oqs convention)
    monomials = [(mm, nn) for mm in range(K + 1)
                 for nn in range(K + 1 - mm)]
    idx = {mn: i for i, mn in enumerate(monomials)}
    M = len(monomials)
    dim = M * 4

    def apply_L(vec):
        V = vec.reshape(M, 2, 2)
        out = np.zeros_like(V)
        Hs, Vop = m.H_S, m.V
        out += 1j * (Hs[None, :, :] @ V - V @ Hs[None, :, :])
        for i, (mm, nn) in enumerate(monomials):
            A = V[i]
            if (mm - 1, nn + 1) in idx:
                out[idx[(mm - 1, nn + 1)]] += w0 * mm * A
            if (mm + 1, nn - 1) in idx:
                out[idx[(mm + 1, nn - 1)]] += -w0 * nn * A
            if (mm + 1, nn) in idx:
                out[idx[(mm + 1, nn)]] += 1j * c * (Vop @ A - A @ Vop)
            if nn > 0:
                out[idx[(mm, nn - 1)]] += -c * nn * (Vop @ A)
        return out.ravel()
    Lmat = np.zeros((dim, dim), dtype = complex)
    for col in range(dim):
        e = np.zeros(dim, dtype = complex)
        e[col] = 1.0
        Lmat[:, col] = apply_L(e)
    var = 1.0 / (beta * w0)
    def gauss_moment(a, b):
        if a % 2 or b % 2:
            return 0.0
        fa = 1.0
        for kk in range(1, a, 2):
            fa *= kk
        fb = 1.0
        for kk in range(1, b, 2):
            fb *= kk
        return fa * var ** (a // 2) * fb * var ** (b // 2)
    moments = {mn: gauss_moment(*mn) for mn in monomials}
    rho0s = [phi.conj().T for phi in basis_operators(2)]
    B = basis_operators(2)
    Vvec = np.zeros((M, 2, 2, 4), dtype = complex)
    for a, phi in enumerate(B):
        Vvec[idx[(0, 0)], :, :, a] = phi
    U = expm(Lmat * dt)
    Cex = np.zeros((nsteps + 1, 4, 4), dtype = complex)
    for tt in range(nsteps + 1):
        W = Vvec.reshape(M, 2, 2, 4)
        for i in range(4):
            Wi = W[:, :, :, i]
            for j in range(4):
                val = 0j
                for im, mn in enumerate(monomials):
                    mf = moments[mn]
                    if mf:
                        val += mf * np.trace(Wi[im] @ B[j].conj().T)
                Cex[tt, i, j] = val
        if tt < nsteps:
            Vvec = (U @ Vvec.reshape(dim, 4)).reshape(M, 2, 2, 4)
    # discrete classical coefficients for the single mode
    xq, wq = leggauss(32)
    xq = 0.5 * (xq + 1.0)
    wq = 0.5 * wq
    Ccl = lambda t: c * c / (beta * w0) * np.cos(w0 * t)
    Rcl = lambda t: c * c * np.sin(w0 * t)
    eta = np.zeros(nsteps + 1)
    resp = np.zeros(nsteps + 1)
    tau = dt * xq
    eta[0] = np.sum(wq * dt * dt * (1 - xq) * Ccl(tau))
    resp[0] = np.sum(wq * dt * dt * (1 - xq) * Rcl(tau))
    for n in range(1, nsteps + 1):
        a = (n - 1) * dt
        mid = n * dt
        tau1, tau2 = a + dt * xq, mid + dt * xq
        wt1, wt2 = dt * dt * xq, dt * dt * (1 - xq)
        eta[n] = np.sum(wq * wt1 * Ccl(tau1) + wq * wt2 * Ccl(tau2))
        resp[n] = np.sum(wq * wt1 * Rcl(tau1) + wq * wt2 * Rcl(tau2))
    Ctem = np.zeros((nsteps + 1, 4, 4), dtype = complex)
    for k, rho0 in enumerate(rho0s):
        res = evolve(m, rho0, dt, nsteps, eta = (eta, resp),
                     memory = nsteps, eps = 1e-10, chi_max = 64)
        for j, psi in enumerate(B):
            Ctem[:, j, k] = np.einsum("mn,tnm->t", psi, res.rho)
    err = float(np.max(np.abs(Ctem[-1] - Cex[-1])))
    rel = float(np.linalg.norm(Ctem[-1] - Cex[-1]) /
                np.linalg.norm(Cex[-1]))
    return report("classical single-mode", err < 0.015,
                  f"max={err:.2e} rel={rel:.2e}")


def test_mps_compression():
    from tempo_core.mps import compress
    rng = np.random.default_rng(0)
    # random MPS length 5, physical dim 4, bond dims growing then capped
    dims = [1, 6, 8, 6, 4, 1]
    A = [rng.normal(size = (dims[i], 4, dims[i + 1])) +
         1j * rng.normal(size = (dims[i], 4, dims[i + 1]))
         for i in range(5)]

    def dense(tensors):
        T = tensors[0]
        for X in tensors[1:]:
            T = np.tensordot(T, X, axes = (-1, 0))
        return T.reshape(4 ** len(tensors))
    exact = dense(A)
    Ac, _ = compress(A, eps = 1e-14, chi_max = None, sweeps = 2)
    got = dense(Ac)
    norm = np.linalg.norm(exact)
    err = np.linalg.norm(got - exact) / norm
    return report("MPS compression", err < 1e-11, f"rel_err={err:.2e}")


def unit_tests():
    ok = True
    ok &= test_model_and_bath()
    ok &= test_free_evolution()
    ok &= test_mps_compression()
    ok &= test_eta_tail()
    ok &= test_influence_mps()
    ok &= test_classical_bath()
    ok &= test_quartic_closure()
    ok &= test_exact_quartic()
    ok &= test_linear_quad()
    ok &= test_linear_quad_cases()
    ok &= test_quadratic_reference()
    ok &= test_kernel_synthetic()
    ok &= test_single_mode()
    print("check: unit " + ("passed" if ok else "FAILED"))
    return 0 if ok else 1


def _load_group_case(path, case = "qhm"):
    with np.load(path) as f:
        return f["t_" + case].copy(), f[case].copy()


def _interp_C(t_src, C_src, t_dst):
    out = np.zeros((len(t_dst),) + C_src.shape[1:], dtype = complex)
    for idx in np.ndindex(C_src.shape[1:]):
        y = C_src[(slice(None),) + idx]
        out[(slice(None),) + idx] = (CubicSpline(t_src, y.real)(t_dst) +
                                     1j * CubicSpline(t_src, y.imag)(t_dst))
    return out


def archive_test(prefix, ref_data, dt_out = 0.05, outdir = None):
    data_dir = outdir if outdir is not None else "./output/data/" + prefix
    t_t, C_t = _load_group_case(os.path.join(data_dir, "corrmat_tempo.npz"))
    t_r, C_r = _load_group_case(os.path.join(ref_data, prefix,
                                             "corrmat_heom.npz"))
    tf = min(t_t[-1], t_r[-1])
    mask = t_t <= tf + 1e-12
    tt = t_t[mask]
    Ct = C_t[mask]
    Cr = _interp_C(t_r, C_r, tt)
    dC = np.linalg.norm(Ct - Cr) / np.linalg.norm(Cr)
    maxC = float(np.max(np.abs(Ct - Cr)))
    print(f"check: {prefix} C(t) vs HEOM rel_F={dC*100:.3f}% "
          f"max_abs={maxC:.3e} window=[0,{tf:g}]", flush = True)
    # kernel comparison on a common uniform grid
    from memkernel import resample
    t_k, Ck = resample(tt, Ct, dt_out, tf = tf)
    tr_k, Crk = resample(t_r, C_r, dt_out, tf = tf)
    m = SpinBoson(epsilon = 2.0, Delta = 1.0, beta = 0.5, lambd = 0.5, wC = 4.0)
    om, wt = omega_grid(0.5, 4.0, 0.5, n_nodes = 1024)
    a0 = alpha_values([0.0], 0.5, 4.0, 0.5, om, wt)[0]
    Om = m.system_liouvillian()
    K0 = kernel_initial(m, a0)
    _, Kt, _, _, rest = fit_kernel_from_corrmat(
        t_k, Ck, Om, K0, knot_spacing = 0.2, t_eval = t_k)
    _, Kr, _, _, resr = fit_kernel_from_corrmat(
        tr_k, Crk, Om, K0, knot_spacing = 0.2, t_eval = tr_k)
    dK = np.linalg.norm(Kt - Kr) / np.linalg.norm(Kr)
    print(f"check: {prefix} K(t) vs HEOM-derived K rel_F={dK*100:.3f}% "
          f"(fit residuals {rest:.2e}/{resr:.2e}) "
          f"|K(0)|={np.linalg.norm(Kt[0]):.4g} "
          f"|K(tf)|={np.linalg.norm(Kt[-1]):.4g}", flush = True)
    return 0


def main(argv = None):
    ap = argparse.ArgumentParser(description = "tempo4oqs regressions.")
    ap.add_argument("--unit", action = "store_true")
    ap.add_argument("--archive", type = str, default = None)
    ap.add_argument("--ref-data", type = str,
                    default = "../../mkct4oqs/source/output/data")
    ap.add_argument("--dt-out", type = float, default = 0.05)
    ap.add_argument("--outdir", type = str, default = None)
    args = ap.parse_args(argv)
    rc = 0
    if args.unit:
        rc |= unit_tests()
    if args.archive:
        rc |= archive_test(args.archive, args.ref_data, dt_out = args.dt_out,
                           outdir = args.outdir)
    if not args.unit and not args.archive:
        ap.print_help()
        rc = 2
    return rc


if __name__ == "__main__":
    sys.exit(main())
# %%
