"""Bath correlation function and QUAPI influence-functional coefficients.

Discretisation (Chen 2023, Sec. 3; Strathearn et al. 2018):

Each time point t_j = j dt carries the system path variable s_j = (s_j+,
s_j-) and is associated with the strip I_j centered at t_j of width dt.
The discretized influence functional is

    I(s_0, ..., s_N) = exp(-sum_{j >= k} phi_{j k}),
    phi_{j k} = (v(s_j+) - v(s_j-)) [eta_{j-k} v(s_k+)
                                    - eta_{j-k}^* v(s_k-)],

where v(s) are the eigenvalues of the coupling operator V and

    eta_n = int_{I_n} dt' int_{I_0} dt'' alpha(t' - t''),      n >= 1,
    eta_0 = int_0^{dt} dtau (dt - tau) alpha(tau)             (j = k).

The self coefficient eta_0 is the one-sided (time-ordered) triangle integral,
as in the review; the cross coefficients eta_n are the overlap of two strips
of width dt separated by n dt.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss


def _coth(x):
    return 1.0 / np.tanh(x)


def omega_grid(lambd, wC, beta, wmax_factor = 50.0, n_nodes = 512):
    """Gauss-Legendre nodes and weights for the positive frequency integral.

    The integrand decays like exp(-w/wC) and is smooth above w=0.  The node
    count is a convergence knob; the solver logs the value used and the
    regression tests compare against high-precision mpmath values.
    """
    wmax = wmax_factor * wC
    x, w = leggauss(n_nodes)
    omega = 0.5 * wmax * (x + 1.0)
    weights = 0.5 * wmax * w
    return omega, weights


def bath_correlation_kernel(lambd, wC, beta, omega, weights):
    """Quadrature integrand ``J(w)/pi * coth(beta w/2) * weight``."""
    j_over_pi = lambd / wC * omega * np.exp(-omega / wC)
    return j_over_pi * _coth(0.5 * beta * omega) * weights


def alpha_values(t, lambd, wC, beta, omega = None, weights = None):
    """Evaluate alpha(t) on an array of real ``t`` values.

    The imaginary part is analytic for the Ohmic Drude spectral density;
    the real part is evaluated by the supplied frequency quadrature.
    """
    t = np.asarray(t, dtype = float)
    if omega is None or weights is None:
        omega, weights = omega_grid(lambd, wC, beta)
    f = bath_correlation_kernel(lambd, wC, beta, omega, weights)
    # real part: (1/pi) int J coth cos(w t) dw
    # f already includes J/pi * coth and quadrature weights.
    real = np.cos(np.outer(t, omega)) @ f
    # imaginary part: -(1/pi) int J sin(w t) dw, analytic:
    # (1/pi) J = lambd/wC * w exp(-w/wC)
    a = 1.0 / wC
    denom = (a * a + t * t) ** 2
    imag = -(lambd / wC) * (2.0 * a * t / denom)
    return real + 1j * imag


def _strip_fourier(dt, n, omega, n_tau = 24):
    """Fourier integrals C_n(omega), S_n(omega) over the strip overlap.

    Returns ``I_n(omega) = int w_n(tau) exp(i omega tau) dtau`` so that
    ``eta_n = (1/pi) int J [coth C_n - i S_n] dw`` is computed as
    ``Re sum f_omega * I_n`` with f_omega = J/pi * coth and adding the
    imaginary part from the analytic Im alpha through the same integral?
    The caller integrates cos and sin separately.
    """
    # Gauss-Legendre on each linear-weight segment.
    x, w = leggauss(n_tau)
    x = 0.5 * (x + 1.0)
    w = 0.5 * w

    def seg(a, b, increasing):
        tau = a + (b - a) * x
        if increasing:
            wt = tau - a
        else:
            wt = b - tau
        # integral over tau of wt * exp(i w tau)
        phase = np.outer(omega, tau)          # (Nw, n_tau)
        coeff = w * (b - a) * wt             # (n_tau,)
        C = np.cos(phase) @ coeff
        S = np.sin(phase) @ coeff
        return C, S

    if n == 0:
        # eta_0 = int_0^dt (dt - tau) alpha(tau) dtau
        return seg(0.0, dt, increasing = False)
    # two triangles: [(n-1)dt, n dt] increasing, [n dt, (n+1)dt] decreasing
    a0, mid, b0 = (n - 1) * dt, n * dt, (n + 1) * dt
    C1, S1 = seg(a0, mid, increasing = True)
    C2, S2 = seg(mid, b0, increasing = False)
    return C1 + C2, S1 + S2


def eta_coefficients(dt, memory, lambd, wC, beta,
                     wmax_factor = 50.0, n_omega = 512, n_tau = 24):
    """Compute the QUAPI coefficients ``eta[0..memory]`` (complex).

    ``memory`` is the largest time separation retained; for n > memory the
    influence factor is the identity, so no coefficient is computed.
    """
    memory = int(max(0, memory))
    omega, w = omega_grid(lambd, wC, beta,
                          wmax_factor = wmax_factor, n_nodes = n_omega)
    f = bath_correlation_kernel(lambd, wC, beta, omega, w)
    j_over_pi = lambd / wC * omega * np.exp(-omega / wC)
    # The imaginary part uses J/pi only (no coth), weights included.
    jw = j_over_pi * w
    eta = np.zeros(memory + 1, dtype = np.complex128)
    for n in range(memory + 1):
        C, S = _strip_fourier(dt, n, omega, n_tau = n_tau)
        eta[n] = np.sum(f * C) - 1j * np.sum(jw * S)
    return eta


def influence_factors(model, eta):
    """Build the tables ``I[n][s_old, s_new]`` for n = 0..memory.

    ``I_n(s_old, s_new) = exp(-(v_new+ - v_new-)
                               (eta_n v_old+ - eta_n^* v_old-))``.
    Also returns the site factor ``I0[s, s]`` used by the last/new site.
    """
    vp, vm = model.coupling_eigenvalues()
    dv = vp - vm
    D = model.D
    tables = []
    for eta_n in eta:
        old_part = eta_n * vp - np.conj(eta_n) * vm
        # phi[new, old] = dv[new] * old_part[old]
        phi = dv[:, None] * old_part[None, :]
        tables.append(np.exp(-phi))
    # tables[n][new, old]; return as (old, new) transposed for convenience
    tables = [t.T for t in tables]
    return tables
