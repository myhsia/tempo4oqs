"""Exact quartic-bath influence coefficients for TEMPO.

The continuum pairing rule of the companion exact quartic bath makes the
bath average Gaussian in the continuum: a single bath mode enters at most
twice in any surviving cluster, so the influence functional is fixed by the
exact single-oscillator two-point correlation function of the quartic
oscillator, integrated over the Ohmic spectral density,

    alpha_exact(t) = (1/pi) int_0^inf dw J(w) * 2 C_w(t),

where C_w(t) = <q(t) q(0)> of the single quartic oscillator

    H_B(w) = w/2 (p^2 + q^2) + w a^2 q^4 / 4.

The exact single-mode correlation is represented by its spectral
decomposition (quantum) or by the classical energy-angle Fourier series
(classical), i.e. by a list of transition frequencies and weights.  Strip
integrals are evaluated analytically at those frequencies, so no time grid or
frequency interpolation is introduced.
"""
import numpy as np
from numpy.polynomial.laguerre import laggauss


def _quantum_operator(a, nlev):
    """Dimensionless quartic-oscillator eigenbasis of ``h = H_B / omega``.

    ``H_B(omega) = omega * h`` with ``h`` independent of omega, so the
    eigenstates and the matrix ``q`` are computed once.
    """
    n = int(nlev)
    aop = np.diag(np.sqrt(np.arange(1, n)), 1)
    ad = aop.T
    q = (aop + ad) / np.sqrt(2.0)
    p = (aop - ad) / (1j * np.sqrt(2.0))
    H = 0.5 * (p @ p + q @ q) + 0.25 * a * a * (q @ q) @ (q @ q)
    H = 0.5 * (H + H.conj().T)
    E, V = np.linalg.eigh(H)
    qm = V.conj().T @ q @ V
    return E, qm


def _quantum_transitions_eigen(omega, beta, levels, qm, base):
    En = omega * levels
    w = np.exp(-beta * (En - En[0]))
    pm = w / w.sum()
    amps = (float(base) * 2.0 * pm[:, None] * np.abs(qm) ** 2).ravel()
    kap = (En[:, None] - En[None, :]).ravel()
    mask = amps > 1e-16 * max(float(amps.max()), 1e-300)
    return kap[mask], amps[mask]


def quantum_transitions(omega, beta, a, nlev = 80, base = 1.0, eigen = None):
    """Exact single-mode quantum quartic transitions.

    Returns ``(kappa, amp)`` with ``alpha(t) = sum amp * exp(i kappa t)``
    including ``base = (J/pi) * omega-weight`` and the factor-2 influence
    normalization.  ``eigen`` may carry a precomputed ``(levels, qm)``.
    """
    if eigen is None:
        levels, qm = _quantum_operator(a, nlev)
    else:
        levels, qm = eigen
    return _quantum_transitions_eigen(omega, beta, levels, qm, base)


def _classical_spectrum(omega, beta, a, n_e = 32, n_dense = 512, M = 128,
                        base = 1.0):
    """Classical single-mode quartic spectrum at one mode frequency.

    Returns ``(kappa, amp_c)`` for the two-point correlation contributions
    with ``C_total(t) = sum amp_c cos(kappa t)``; the response weights are
    obtained as ``beta * kappa * amp_c``.
    """
    x = beta * omega
    s, w = laggauss(n_e)
    th_dense = np.linspace(0.0, 0.5 * np.pi, int(n_dense))
    q_sin = np.sin(th_dense)
    q_cos = np.cos(th_dense)
    kappa_all = []
    amp_all = []
    Z = 0.0
    records = []
    for si, wi in zip(s, w):
        e = si / x
        if e <= 0:
            continue
        qmax = np.sqrt((-1.0 + np.sqrt(1.0 + 4.0 * a * a * e)) / (a * a)) \
            if a > 0 else np.sqrt(2.0 * e)
        qd = qmax * q_sin
        Vd = 0.5 * qd * qd + 0.25 * a * a * qd ** 4
        pd = np.sqrt(np.maximum(2.0 * (e - Vd), 1e-300))
        fd = np.where(q_cos > 0, qmax * q_cos / pd, 0.0)
        fd[0] = qmax / np.sqrt(2.0 * e)
        fd[-1] = 0.0
        tau_d = np.zeros_like(th_dense)
        tau_d[1:] = np.cumsum(0.5 * (fd[1:] + fd[:-1]) * np.diff(th_dense))
        quarter = tau_d[-1]
        if not np.isfinite(quarter) or quarter <= 0:
            continue
        Tq = 4.0 * quarter
        tg = np.arange(M) / M * Tq
        qv = np.empty(M)
        for j, t in enumerate(tg):
            if t <= quarter:
                qv[j] = np.interp(t, tau_d, qd)
            elif t <= 2.0 * quarter:
                qv[j] = np.interp(2.0 * quarter - t, tau_d, qd)
            elif t <= 3.0 * quarter:
                qv[j] = -np.interp(t - 2.0 * quarter, tau_d, qd)
            else:
                qv[j] = -np.interp(4.0 * quarter - t, tau_d, qd)
        F = np.fft.fft(qv) / M
        ks = np.round(np.fft.fftfreq(M) * M)
        freq = 2.0 * np.pi / Tq * ks
        wz = (wi / x) * Tq
        Z += wz
        records.append((wz, freq, np.abs(F) ** 2))
    if Z <= 0:
        raise RuntimeError("classical spectrum normalization vanished")
    for wz, freq, amp in records:
        kappa_all.append(freq * omega)
        amp_all.append((base * 2.0 * wz / Z) * amp)
    return np.concatenate(kappa_all), np.concatenate(amp_all)


def classical_transitions(omega, beta, a, n_e = 24, n_dense = 256, M = 64,
                          base = 1.0):
    kappa, amp_c = _classical_spectrum(omega, beta, a, n_e = n_e,
                                       n_dense = n_dense, M = M, base = base)
    return kappa, amp_c


class _Transitions:
    """Cache transitions for reuse between coefficient calls at fixed bath."""

    def __init__(self, lambd, wC, beta, a, quantum, nlev, n_omega,
                 classical_n_e = 24, classical_M = 64):
        self.lambd = float(lambd)
        self.wC = float(wC)
        self.beta = float(beta)
        self.a = float(a)
        self.quantum = bool(quantum)
        self.kappa = None
        self.amp = None
        self.amp_r = None
        self._nlev = int(nlev)
        self._n_omega = None if n_omega is None else int(n_omega)
        self._n_e = int(classical_n_e)
        self._M = int(classical_M)
        self.omega, self.weights = None, None

    def build(self):
        if self.kappa is not None:
            return self
        from .influence import omega_grid, default_omega_nodes
        if self._n_omega is None:
            n_omega = 512
        else:
            n_omega = self._n_omega
        if n_omega > 2048:
            # the exact transition kernel does not need the harmonic
            # phase-resolving grid; keep a bounded default if a caller passes
            # the generic adaptive value
            n_omega = 512
        omega, w = omega_grid(self.lambd, self.wC, self.beta,
                              wmax_factor = 50.0, n_nodes = n_omega)
        self.omega, self.weights = omega, w
        K = []
        A = []
        qeig = _quantum_operator(self.a, self._nlev) if self.quantum else None
        for oi, om in enumerate(omega):
            base = w[oi] * (self.lambd / self.wC) * om * np.exp(-om / self.wC)
            if self.quantum:
                k, am = quantum_transitions(om, self.beta, self.a,
                                            nlev = self._nlev, base = base,
                                            eigen = qeig)
            else:
                k, am = classical_transitions(om, self.beta, self.a,
                                              n_e = self._n_e,
                                              M = self._M, base = base)
            K.append(k)
            A.append(am)
        self.kappa = np.concatenate(K)
        self.amp = np.concatenate(A)
        if not self.quantum:
            self.amp_r = self.beta * self.kappa * self.amp
        return self


def exact_quartic_coefficients(dt, memory, lambd, wC, beta, anharmon,
                               classical = False, wmax_factor = 50.0,
                               n_omega = None, nlev = 100, cache = None,
                               classical_n_e = 24, classical_M = 64):
    """Exact quartic bath coefficients (quantum complex eta or classical pair).

    ``cache`` may hold a :class:`_Transitions` prepared for one dt-independent
    bath so repeated runs (different dt) reuse the expensive single-mode
    spectral build.
    """
    memory = int(max(0, memory))
    if cache is None:
        cache = _Transitions(lambd, wC, beta, anharmon,
                             quantum = not classical, nlev = nlev,
                             n_omega = n_omega,
                             classical_n_e = classical_n_e,
                             classical_M = classical_M).build()
    kappa, amp = cache.kappa, cache.amp
    from .influence import _strip_fourier
    if classical:
        eta = np.zeros(memory + 1, dtype = np.float64)
        response = np.zeros(memory + 1, dtype = np.float64)
        amp_r = cache.amp_r
        for n in range(memory + 1):
            C, S = _strip_fourier(dt, n, kappa)
            eta[n] = np.sum(amp * C)
            response[n] = np.sum(amp_r * S)
        return eta, response
    eta = np.zeros(memory + 1, dtype = np.complex128)
    for n in range(memory + 1):
        C, S = _strip_fourier(dt, n, kappa)
        eta[n] = np.sum(amp * (C + 1j * S))
    return eta


def exact_quartic_alpha0(lambd, wC, beta, anharmon, classical = False,
                         n_omega = None, nlev = 100, classical_n_e = 24,
                         classical_M = 64):
    cache = _Transitions(lambd, wC, beta, anharmon,
                         quantum = not classical, nlev = nlev,
                         n_omega = n_omega, classical_n_e = classical_n_e,
                         classical_M = classical_M).build()
    if classical:
        return float(np.sum(cache.amp))
    return float(np.real(np.sum(cache.amp)))
