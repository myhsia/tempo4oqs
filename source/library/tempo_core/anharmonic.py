"""Exact single-mode quartic-bath reference for the spin-boson model.

The Hamiltonian is

    H = H_S + omega0/2 (p^2 + q^2) + omega0 a^2 q^4 / 4
        + (sigma_z/2) c q,

with ``H_S = (epsilon/2) sigma_z + Delta sigma_x``; ``q,p`` are a truncated
Fock-space harmonic mode.  This is the exact single-oscillator target for the
Hartree (Gaussian-decoupled) quartic influence functional used by the TEMPO
``qah*`` case.  The classical reference is not implemented here; the
``cah*`` branch is checked by its ``a = 0`` reduction to the existing
classical single-mode gate.
"""
import numpy as np


def single_mode_quartic(model, omega0, c, a, t_list, rho0_list, nmax = 28,
                        beta = None):
    """Exact reduced system dynamics with one quartic oscillator.

    Returns ``(nt, B, 2, 2)`` reduced density matrices for the supplied system
    initial states.  ``model`` supplies ``H_S`` and ``V`` (the coupling is
    ``c * V * q``); the thermal oscillator state is
    ``rho_B propto exp(-beta H_B)`` with ``H_B`` the quartic oscillator part.
    """
    t_list = np.asarray(t_list, dtype = float)
    rho0_list = np.asarray(rho0_list, dtype = np.complex128)
    if beta is None:
        beta = model.beta
    n = int(nmax)
    aop = np.diag(np.sqrt(np.arange(1, n)), 1)
    ad = aop.T
    q = (aop + ad) / np.sqrt(2.0)
    I2 = np.eye(2, dtype = np.complex128)
    Ib = np.eye(n, dtype = np.complex128)
    # p in the Fock basis: p = (a - a^dag)/(i sqrt(2))
    p = (aop - ad) / (1j * np.sqrt(2.0))
    H_B = omega0 * 0.5 * (p @ p + q @ q) + omega0 * a * a * 0.25 * (q @ q) @ (q @ q)
    # H_B is real symmetric; Hermitise numerically
    H_B = 0.5 * (H_B + H_B.conj().T)
    H = (np.kron(model.H_S, Ib) + np.kron(I2, H_B) +
         np.kron(model.V, c * q))
    w, vec = np.linalg.eigh(0.5 * (H + H.conj().T))
    wb, vb = np.linalg.eigh(H_B)
    rho_b = (vb * np.exp(-beta * wb)) @ vb.conj().T
    rho_b /= np.trace(rho_b)
    B = len(rho0_list)
    out = np.zeros((len(t_list), B, 2, 2), dtype = np.complex128)
    for b, rho0 in enumerate(rho0_list):
        rho_tot = np.kron(rho0, rho_b)
        for it, tt in enumerate(t_list):
            U = (vec * np.exp(-1j * w * tt)) @ vec.conj().T
            r = U @ rho_tot @ U.conj().T
            r4 = r.reshape(2, n, 2, n)
            out[it, b] = np.einsum("aibi->ab", r4)
    return out


def single_mode_quartic_eta(dt, memory, omega0, beta, c, a, quantum = True):
    """Strip coefficients for a single quartic mode under Hartree closure."""
    from .influence import _strip_fourier
    if quantum:
        v0 = 0.5 / np.tanh(0.5 * beta * omega0)
    else:
        v0 = 1.0 / (beta * omega0)
    kappa = 1.0 + 3.0 * a * a * v0
    Omega = omega0 * np.sqrt(kappa)
    eta = np.zeros(memory + 1, dtype = np.complex128 if quantum else np.float64)
    response = np.zeros(memory + 1) if not quantum else None
    for n in range(memory + 1):
        C, S = _strip_fourier(dt, n, np.array([Omega]))
        if quantum:
            eta[n] = (0.5 * c * c / np.sqrt(kappa) *
                      ((1.0 / np.tanh(0.5 * beta * Omega)) * C[0] -
                       1j * S[0]))
        else:
            eta[n] = (0.5 * c * c * 2.0 / (beta * omega0 * kappa)) * C[0]
            response[n] = (0.5 * c * c * 2.0 / np.sqrt(kappa)) * S[0]
    return eta if quantum else (eta, response)
