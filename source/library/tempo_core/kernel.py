"""GQME frequency matrix, initial kernel and memory-kernel extraction.

Convention (same as ``mkct4oqs``):

    dC/dt = Omega C(t) + int_0^t K(tau) C(t - tau) dtau,       C(0) = I,

with C_{j k}(t) = Tr[phi_j rho_k(t)] and
Omega_{ij} = Tr[phi_j^dagger i[H_S, phi_i]].

For the spin-boson model with factorized thermal bath,

    K(0) = -alpha(0) [V, [V, .]] projected onto the Liouville basis,

which equals Omega_2 - Omega_1^2 (checked against the stored mkct4oqs
A-base_line qhm moments to 4e-13).

Kernel extraction uses the *integrated* GQME

    C(t) - I - Omega int_0^t C(s) ds
        = int_0^t ds int_0^s dtau K(tau) C(s - tau)

so no derivative of C is taken.  K(t) is represented by clamped cubic
B-splines on [0, tf] with the t=0 coefficient fixed to K(0); the linear
least-squares problem is solved for the remaining coefficients.  The
integrated equation is far better conditioned for sampled data than direct
Volterra deconvolution, and the synthetic-kernel gate recovers a known
exponential kernel to ~1e-4 relative Frobenius error.
"""
import numpy as np
from scipy.interpolate import CubicSpline, BSpline
from numpy.polynomial.legendre import leggauss


def kernel_initial(model, alpha0):
    """Exact K(0) = -alpha(0) [V, [V, .]] in the Liouville basis."""
    D = model.D
    V = model.V
    basis = model.basis
    Phi = np.zeros((D, D), dtype = np.complex128)
    for i, phi in enumerate(basis):
        c1 = V @ phi - phi @ V
        comm2 = V @ c1 - c1 @ V
        for j, psi in enumerate(basis):
            Phi[j, i] = np.trace(psi.conj().T @ comm2)
    return -alpha0 * Phi


def make_knots(tf, knot_spacing):
    n = max(1, int(round(tf / knot_spacing)))
    interior = np.linspace(0.0, tf, n + 1)[1:-1]
    return np.concatenate([[0.0] * 4, interior, [tf] * 4])


def fit_kernel_from_corrmat(t, C, Omega, K0, knot_spacing = 0.2,
                            n_quad = 4, t_fit = None, t_eval = None):
    """Fit K(t) to sampled C(t) using the integrated GQME.

    Returns ``(t_eval, K_eval, knots, coefs, residual)``.  If ``t_eval`` is
    None the original time grid (clipped to ``t_fit``) is evaluated.  Outside
    ``[0, tf_fit]`` the fitted kernel is evaluated as zero rather than
    extrapolating a spline.
    """
    t = np.asarray(t, dtype = float)
    C = np.asarray(C, dtype = np.complex128)
    nt = len(t)
    if C.shape[0] != nt:
        raise ValueError(f"t has {nt} points but C has {C.shape[0]}")
    dt = t[1] - t[0]
    if not np.allclose(np.diff(t), dt, rtol = 0,
                       atol = 1e-10 * max(1.0, abs(dt))):
        raise ValueError("kernel fit requires a uniform time grid")
    if t_fit is None:
        t_fit = float(t[-1])
    tf = min(float(t_fit), float(t[-1]))
    nmax = int(np.searchsorted(t, tf + 1e-12))   # samples t[0..nmax-1] <= tf
    nmax = max(nmax, 2)
    t = t[:nmax]
    C = C[:nmax]
    nt = len(t)
    tf = float(t[-1])
    D = Omega.shape[0]

    knots = make_knots(tf, knot_spacing)
    nb = len(knots) - 4
    if nb <= 1:
        raise ValueError("knot spacing too coarse for the fit window")

    xq, wq = leggauss(n_quad)
    xq = 0.5 * (xq + 1.0)
    wq = 0.5 * wq

    spl = CubicSpline(t, C, axis = 0)
    anti = spl.antiderivative()

    A_rows = []
    rhs_by_a = [[] for _ in range(D)]
    for n in range(1, nt):
        tn = t[n]
        Cint = anti(tn)
        lhs = C[n] - np.eye(D, dtype = np.complex128) - Omega @ Cint
        # Quadrature over tau in [0, tn], split at every sample interval.
        taus = []
        ws = []
        for j in range(n):
            a, b = t[j], t[j + 1]
            taus.append(a + (b - a) * xq)
            ws.append((b - a) * wq)
        taus = np.concatenate(taus)
        ws = np.concatenate(ws)
        Bv = BSpline.design_matrix(taus, knots, 3).toarray()
        F = anti(tn - taus)                   # int_0^{tn-tau} C(s) ds
        I = np.einsum("q,qp,qkb->pkb", ws, Bv, F)
        conv0 = K0 @ I[0]
        block = np.zeros((D, D * (nb - 1)), dtype = np.complex128)
        for k in range(D):
            for p in range(1, nb):
                block[:, k * (nb - 1) + (p - 1)] = I[p, k, :]
        A_rows.append(block)
        for a in range(D):
            rhs_by_a[a].append(lhs[a] - conv0[a])

    A_mat = np.vstack(A_rows)
    coefs = np.zeros((D, D, nb), dtype = np.complex128)
    coefs[:, :, 0] = K0
    res_norm = 0.0
    rhs_norm = 0.0
    for a in range(D):
        rhs = np.concatenate(rhs_by_a[a])
        solc, _, _, _ = np.linalg.lstsq(A_mat, rhs, rcond = None)
        coefs[a, :, 1:] = solc.reshape(D, nb - 1)
        res_norm += float(np.linalg.norm(A_mat @ solc - rhs))
        rhs_norm += float(np.linalg.norm(rhs))
    residual = res_norm / max(rhs_norm, 1e-300)

    if t_eval is None:
        t_eval = t.copy()
    else:
        t_eval = np.asarray(t_eval, dtype = float)
    K_eval = np.zeros((len(t_eval), D, D), dtype = np.complex128)
    inside = (t_eval >= 0.0) & (t_eval <= tf + 1e-12)
    if np.any(inside):
        te = t_eval[inside]
        for a in range(D):
            for b in range(D):
                K_eval[inside, a, b] = BSpline(knots, coefs[a, b], 3)(te)
    return t_eval, K_eval, knots, coefs, residual


def evaluate_kernel(knots, coefs, t_eval, tf = None):
    """Evaluate a fitted kernel on ``t_eval``, zero outside its fit window."""
    t_eval = np.asarray(t_eval, dtype = float)
    tf = knots[-1] if tf is None else float(tf)
    D, D2, nb = coefs.shape
    K = np.zeros((len(t_eval), D, D), dtype = np.complex128)
    inside = (t_eval >= 0.0) & (t_eval <= tf + 1e-12)
    if np.any(inside):
        for a in range(D):
            for b in range(D):
                K[inside, a, b] = BSpline(knots, coefs[a, b], 3)(t_eval[inside])
    return K


def kernel_from_corrmat(t, C, Omega, K0, knot_spacing = 0.2, **kwargs):
    """Backward-compatible wrapper returning K on the input time grid."""
    t_eval = np.asarray(t, dtype = float)
    _, K, _, _, residual = fit_kernel_from_corrmat(
        t, C, Omega, K0, knot_spacing = knot_spacing, t_eval = t_eval, **kwargs)
    return K
