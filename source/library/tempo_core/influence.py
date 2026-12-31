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
    """Quadrature nodes and weights for the positive frequency integral.

    Large node counts use composite Gauss-Legendre panels (64 nodes each),
    because a single high-order ``leggauss`` call solves a dense eigenvalue
    problem and becomes prohibitively slow above a few thousand nodes.
    """
    wmax = float(wmax_factor) * float(wC)
    if n_nodes <= 512:
        x, w = leggauss(int(n_nodes))
        return 0.5 * wmax * (x + 1.0), 0.5 * wmax * w
    n_panel = int(np.ceil(int(n_nodes) / 64.0))
    x0, w0 = leggauss(64)
    edges = np.linspace(0.0, wmax, n_panel + 1)
    omegas = []
    weights = []
    for j in range(n_panel):
        a, b = edges[j], edges[j + 1]
        h = 0.5 * (b - a)
        omegas.append(a + h * (x0 + 1.0))
        weights.append(h * w0)
    return np.concatenate(omegas), np.concatenate(weights)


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

    The triangular strip weight is integrated analytically; ``n_tau`` is kept
    for API compatibility but unused.
    """
    om = np.asarray(omega, dtype = np.float64)
    x = om * dt
    ix = 1j * x
    ex = np.exp(ix)
    F0 = np.empty_like(ix, dtype = np.complex128)
    F1 = np.empty_like(ix, dtype = np.complex128)
    small = np.abs(x) < 1e-2
    if np.any(small):
        xs = x[small]
        p = np.ones_like(xs, dtype = np.complex128)
        f0 = np.zeros_like(xs, dtype = np.complex128)
        f1 = np.zeros_like(xs, dtype = np.complex128)
        fac0 = (1.0, 2.0, 6.0, 24.0, 120.0)
        fac1 = (2.0, 6.0, 24.0, 120.0, 720.0)
        for k in range(5):
            f0 += p / fac0[k]
            f1 += p / fac1[k]
            p = p * (1j * xs)
        F0[small] = f0
        F1[small] = f1
    large = ~small
    if np.any(large):
        xl = x[large]
        ixl = ix[large]
        exl = ex[large]
        em1 = np.expm1(ixl)
        F0[large] = em1 / ixl
        F1[large] = (em1 - ixl * exl) / (xl * xl)
    if n == 0:
        J = dt * dt * (F0 - F1)
    else:
        a = (n - 1) * dt
        phase = np.exp(1j * a * om)
        J = dt * dt * phase * (F1 + ex * (F0 - F1))
    return J.real, J.imag


def default_omega_nodes(dt, memory, wC, wmax_factor = 50.0):
    """Quadrature node count resolving the largest oscillation phase.

    The analytic strip Fourier transform oscillates as exp(i omega T) with
    T ~ (memory+1) dt over [0, wmax_factor*wC]; six nodes per radian of the
    largest phase at the centre of a Gauss-Legendre rule is a conservative
    resolution (measured against 65536-node references).
    """
    tmax = (int(memory) + 1) * float(dt)
    n = int(np.ceil(6.0 * float(wmax_factor) * float(wC) * tmax / np.pi))
    n = max(512, n)
    return ((n + 63) // 64) * 64


def eta_coefficients(dt, memory, lambd, wC, beta,
                     wmax_factor = 50.0, n_omega = None, n_tau = 24):
    """Compute the QUAPI coefficients ``eta[0..memory]`` (complex).

    ``memory`` is the largest time separation retained; for n > memory the
    influence factor is the identity, so no coefficient is computed.
    ``n_omega=None`` selects the phase-resolving node count
    ``default_omega_nodes``; an explicit value is still accepted for tests.
    """
    memory = int(max(0, memory))
    if n_omega is None:
        n_omega = default_omega_nodes(dt, memory, wC, wmax_factor)
    omega, w = omega_grid(lambd, wC, beta,
                          wmax_factor = wmax_factor, n_nodes = n_omega)
    f = bath_correlation_kernel(lambd, wC, beta, omega, w)
    j_over_pi = lambd / wC * omega * np.exp(-omega / wC)
    jw = j_over_pi * w
    eta = np.zeros(memory + 1, dtype = np.complex128)
    for n in range(memory + 1):
        C, S = _strip_fourier(dt, n, omega)
        eta[n] = np.sum(f * C) - 1j * np.sum(jw * S)
    return eta


def classical_coefficients(dt, memory, lambd, wC, beta,
                           wmax_factor = 50.0, n_omega = None):
    """Discrete influence data for the classical harmonic bath.

    Returns ``(eta, response)`` where ``eta[n]`` is the strip integral of the
    real classical coordinate correlation
    ``C_cl(t) = (2 lambda / (beta wC)) int_0^inf exp(-w/wC) cos(w t) dw`` and
    ``response[n]`` is the strip integral of
    ``R(t) = (2 lambda / wC) int_0^inf w exp(-w/wC) sin(w t) dw = -beta C_cl'(t)``.
    The latter is the classical backaction response (V on the left in the QCLE).
    """
    memory = int(max(0, memory))
    if n_omega is None:
        n_omega = default_omega_nodes(dt, memory, wC, wmax_factor)
    omega, w = omega_grid(lambd, wC, beta,
                          wmax_factor = wmax_factor, n_nodes = n_omega)
    gC = w * (2.0 * lambd / (beta * wC)) * np.exp(-omega / wC)
    gR = w * (2.0 * lambd / wC) * omega * np.exp(-omega / wC)
    eta = np.zeros(memory + 1, dtype = np.float64)
    response = np.zeros(memory + 1, dtype = np.float64)
    for n in range(memory + 1):
        C, S = _strip_fourier(dt, n, omega)
        eta[n] = np.sum(gC * C)
        response[n] = np.sum(gR * S)
    return eta, response


def _hartree_quartic(omega, beta, anharmon, classical):
    """First-order Hartree (Gaussian) closure of the quartic bath.

    Returns the effective frequency ``Omega`` and prefactors for the two-point
    correlation of ``H_eff = omega/2 (p^2 + kappa q^2)`` with
    ``kappa = 1 + 3 a^2 <q^2>_bare`` (the same closure as the companion
    mkct4oqs Gaussian-decoupling branch).  For ``anharmon = 0`` it reduces to
    the identity.
    """
    om = np.asarray(omega, dtype = np.float64)
    a2 = float(anharmon) ** 2
    if a2 == 0.0:
        kappa = np.ones_like(om)
        return om, kappa
    if classical:
        v0 = 1.0 / (beta * om)
    else:
        v0 = 0.5 / np.tanh(0.5 * beta * om)
    kappa = 1.0 + 3.0 * a2 * v0
    return om * np.sqrt(kappa), kappa


def quartic_coefficients(dt, memory, lambd, wC, beta, anharmon,
                         classical = False, wmax_factor = 50.0,
                         n_omega = None):
    """Discrete bath coefficients of the Hartree-renormalised quartic bath.

    Quantum returns the complex ``eta_n``; classical returns the pair
    ``(eta_c, response)``.  With ``anharmon = 0`` both reduce to
    :func:`eta_coefficients` and :func:`classical_coefficients`.
    """
    memory = int(max(0, memory))
    if n_omega is None:
        n_omega = 2 * default_omega_nodes(dt, memory, wC, wmax_factor)
    omega, w = omega_grid(lambd, wC, beta, wmax_factor = wmax_factor,
                          n_nodes = n_omega)
    Omega, kappa = _hartree_quartic(omega, beta, anharmon, classical)
    sqrtkappa = np.sqrt(kappa)
    base = w * (lambd / wC) * omega * np.exp(-omega / wC)
    if classical:
        gC = base * 2.0 / (beta * omega * kappa)
        gR = base * 2.0 / sqrtkappa
        eta = np.zeros(memory + 1, dtype = np.float64)
        response = np.zeros(memory + 1, dtype = np.float64)
        for n in range(memory + 1):
            C, S = _strip_fourier(dt, n, Omega)
            eta[n] = np.sum(gC * C)
            response[n] = np.sum(gR * S)
        return eta, response
    coth = 1.0 / np.tanh(0.5 * beta * Omega)
    f = base * coth / sqrtkappa
    jw = base / sqrtkappa
    eta = np.zeros(memory + 1, dtype = np.complex128)
    for n in range(memory + 1):
        C, S = _strip_fourier(dt, n, Omega)
        eta[n] = np.sum(f * C) - 1j * np.sum(jw * S)
    return eta


def quartic_alpha0(lambd, wC, beta, anharmon, classical = False,
                   wmax_factor = 50.0, n_omega = 4096):
    """Instantaneous bath variance for the Hartree-renormalised quartic bath."""
    omega, w = omega_grid(lambd, wC, beta, wmax_factor = wmax_factor,
                          n_nodes = n_omega)
    Omega, kappa = _hartree_quartic(omega, beta, anharmon, classical)
    sqrtkappa = np.sqrt(kappa)
    base = w * (lambd / wC) * omega * np.exp(-omega / wC)
    if classical:
        return float(np.sum(base * 2.0 / (beta * omega * kappa)))
    coth = 1.0 / np.tanh(0.5 * beta * Omega)
    return float(np.sum(base * coth / sqrtkappa))


def bath_alpha0(model, lambd, wC, beta, wmax_factor = 50.0):
    """Instantaneous bath variance alpha(0) for any supported bath case."""
    if getattr(model, "exact_quartic", False) and \
            getattr(model, "anharmon", 0.0) != 0.0:
        from .exact_quartic import exact_quartic_alpha0
        return exact_quartic_alpha0(
            lambd, wC, beta, model.anharmon,
            classical = getattr(model, "classical", False))
    if getattr(model, "anharmon", 0.0) != 0.0:
        return quartic_alpha0(lambd, wC, beta, model.anharmon,
                              classical = getattr(model, "classical", False),
                              wmax_factor = wmax_factor)
    if getattr(model, "classical", False):
        return 2.0 * lambd / beta
    omega, weights = omega_grid(lambd, wC, beta, n_nodes = 4096)
    return float(alpha_values([0.0], lambd, wC, beta, omega,
                              weights)[0].real)


def bath_coefficients(model, dt, memory, lambd, wC, beta,
                      wmax_factor = 50.0, n_omega = None):
    """Dispatch the discrete bath coefficients (harmonic/closure/exact quartic)."""
    if getattr(model, "exact_quartic", False) and \
            getattr(model, "anharmon", 0.0) != 0.0:
        from .exact_quartic import exact_quartic_coefficients
        return exact_quartic_coefficients(
            dt, memory, lambd, wC, beta, model.anharmon,
            classical = getattr(model, "classical", False),
            wmax_factor = wmax_factor, n_omega = n_omega)
    if getattr(model, "anharmon", 0.0) != 0.0:
        return quartic_coefficients(
            dt, memory, lambd, wC, beta, model.anharmon,
            classical = getattr(model, "classical", False),
            wmax_factor = wmax_factor, n_omega = n_omega)
    if getattr(model, "classical", False):
        return classical_coefficients(dt, memory, lambd, wC, beta,
                                      wmax_factor = wmax_factor,
                                      n_omega = n_omega)
    return eta_coefficients(dt, memory, lambd, wC, beta,
                            wmax_factor = wmax_factor, n_omega = n_omega)


def influence_factors(model, eta):
    """Build the influence factor tables for n = 0..memory.

    Quantum linear bath: ``eta`` is the complex array ``eta_n`` and
    ``I_n = exp(-dv_new (eta_n vp_old - eta_n^* vm_old))``.

    Classical linear bath: ``eta`` is the ``(eta_C, response)`` pair; the
    pairwise factor is
    ``exp(-dv_new dv_old eta_C[n] + i dv_new vm_old response[n])`` and the
    self factor carries the analogous diagonal response term.  The response
    uses the column-path value ``v_-`` (the side that drives the classical
    bath in the mkct4oqs V-on-the-left convention).
    """
    vp, vm = model.coupling_eigenvalues()
    dv = vp - vm
    D = model.D
    tables = []
    if getattr(model, "classical", False):
        eta_c, response = eta
        for n in range(len(eta_c)):
            if n == 0:
                diag = np.exp(-dv * dv * eta_c[0] +
                              1j * response[0] * dv * vm)
                tables.append(np.diag(diag))
            else:
                phi = (eta_c[n] * np.outer(dv, dv) -
                       1j * response[n] * np.outer(dv, vm))
                tables.append(np.exp(-phi).T)
        return tables
    for eta_n in eta:
        old_part = eta_n * vp - np.conj(eta_n) * vm
        phi = dv[:, None] * old_part[None, :]
        tables.append(np.exp(-phi))
    tables = [t.T for t in tables]
    return tables
