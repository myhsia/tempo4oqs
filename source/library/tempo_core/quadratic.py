"""Quadratic-coupling spin-boson model and exact single-mode reference.

Model used by the mkct4oqs ``G-linear_quad`` scenario:

    H_S = epsilon |1><1| + Delta sigma_x        (QSBM)
    V   = |1><1|                                (diagonal)
    H_SB = V (a0 + a1 q + a2 q^2)
    a0 = lambd theta_B^2
    a1 = -sqrt(2 lambd wB) theta_B^2
    a2 = (wB/2)(theta_B^2 - 1)

This module currently provides the model conventions plus an exact
finite-mode reference (one truncated harmonic mode, quantum thermal state).
The scalable TEMPO influence functional for a2 != 0 is not yet implemented:
the quadratic source makes the Gaussian-bath influence functional a
time-ordered functional determinant rather than the pairwise bilinear factor
used for linear coupling (see AGENTS.md).
"""
from dataclasses import dataclass
import numpy as np

from qutils import Pauli, basis


@dataclass
class QuadraticSpinBoson:
    epsilon: float
    Delta: float
    beta: float
    lambd: float
    wC: float
    theta_B: float = 1.33
    wB: float = 1.0

    def __post_init__(self):
        kb01 = basis(2, (0, 1), kind = "ketbra")
        kb10 = basis(2, (1, 0), kind = "ketbra")
        kb11 = basis(2, 1, kind = "ketbra")
        self.H_S = kb11 * self.epsilon + self.Delta * (kb01 + kb10)
        self.V = kb11
        self.d = 2
        self.a0 = self.lambd * self.theta_B ** 2
        self.a1 = -np.sqrt(2.0 * self.lambd * self.wB) * self.theta_B ** 2
        self.a2 = 0.5 * self.wB * (self.theta_B ** 2 - 1.0)
        # diagonal coupling eigenvalues v(s) for s in 0..1
        self.v = np.diag(self.V).real.copy()

    def polynomial(self, q):
        return self.a0 + self.a1 * q + self.a2 * (q @ q)


def single_mode_exact(model, omega0, t_list, rho0_list, nmax = 24,
                      classical_bath = False):
    """Exact reduced system dynamics coupled to one harmonic mode.

    H = H_S + omega0 (b^dag b) + V (a0 + a1 q + a2 q^2), q=(b+b^dag)/sqrt(2),
    with the initial bath either thermal quantum rho_B propto exp(-beta omega0
    n) or classical canonical diagonal weights normalized over 0..nmax-1.
    Returns ``(nt, B, 2, 2)`` reduced density matrices for the supplied system
    initial matrices.
    """
    t_list = np.asarray(t_list, dtype = float)
    rho0_list = np.asarray(rho0_list, dtype = np.complex128)
    n = int(nmax)
    a = np.diag(np.sqrt(np.arange(1, n)), 1)
    ad = a.T
    q = (a + ad) / np.sqrt(2.0)
    I2 = np.eye(2, dtype = np.complex128)
    Ib = np.eye(n, dtype = np.complex128)
    Hb = omega0 * np.diag(np.arange(n, dtype = float))
    Uq = (model.a0 * Ib + model.a1 * q + model.a2 * (q @ q))
    H = (np.kron(model.H_S, Ib) + np.kron(I2, Hb) +
         np.kron(model.V, Uq))
    # eigen-decomposition for unitary evolution
    w, Vec = np.linalg.eigh(H)
    rho_b = np.eye(n, dtype = np.complex128)
    if classical_bath:
        weights = np.exp(-model.beta * omega0 * np.arange(n))
    else:
        weights = np.exp(-model.beta * omega0 * np.arange(n))
    weights = weights / np.sum(weights)
    rho_b = np.diag(weights)
    B = len(rho0_list)
    out = np.zeros((len(t_list), B, 2, 2), dtype = np.complex128)
    for b, rho0 in enumerate(rho0_list):
        rho_tot = np.kron(rho0, rho_b)
        for it, tt in enumerate(t_list):
            U = (Vec * np.exp(-1j * w * tt)) @ Vec.conj().T
            r = U @ rho_tot @ U.conj().T
            r4 = r.reshape(2, n, 2, n)
            out[it, b] = np.einsum("aibi->ab", r4)
    return out
