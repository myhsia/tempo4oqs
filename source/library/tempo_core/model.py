"""Spin-boson model conventions shared with mkct4oqs.

Hamiltonian
    H = H_S + H_B + V U(q)
    H_S = (epsilon/2) sigma_z + Delta sigma_x      (LSBM, linear coupling)
          epsilon |1><1| + Delta sigma_x           (QSBM, quadratic coupling)
    V   = sigma_z/2                                (LSBM)
          |1><1|                                   (QSBM)
    J(w) = pi * lambd / wC * w * exp(-w / wC)

The bath influence functional is built from the bath correlation function

    alpha(t) = (1/pi) int_0^inf dw J(w) [coth(beta w / 2) cos(w t)
                                          - i sin(w t)]

because q_j = (b_j + b_j^dagger) / sqrt(2) in the convention of qutils.py,
so that alpha(0) = <q^2> = (1/pi) int dw J(w) coth(beta w / 2) equals the
``eta_0`` bath variance of the moment formulation.
"""
from dataclasses import dataclass
import numpy as np

from qutils import spin_boson


# Basis order used by corrmat.py: |0><0|, |0><1|, |1><0|, |1><1|.
# Flattened Liouville index s = s_plus * 2 + s_minus.
BASIS_LABELS = ("00", "01", "10", "11")


def basis_operators(d: int = 2) -> np.ndarray:
    """The canonical Liouville basis ``phi_s = |s_plus><s_minus|``."""
    out = np.zeros((d * d, d, d), dtype = np.complex128)
    for sp in range(d):
        for sm in range(d):
            out[sp * d + sm, sp, sm] = 1.0
    return out


@dataclass
class SpinBoson:
    epsilon: float
    Delta: float
    beta: float
    lambd: float
    wC: float
    quadratic: bool = False
    classical: bool = False
    anharmon: float = 0.0
    exact_quartic: bool = False

    def __post_init__(self):
        model = "QSBM" if self.quadratic else "LSBM"
        self.H_S, self.V = spin_boson(model, epsilon = self.epsilon,
                                      Delta = self.Delta)
        self.d = self.H_S.shape[0]
        self.D = self.d * self.d
        self.basis = basis_operators(self.d)
        # Eigenvalues of V along the path basis.  For both shipped spin-boson
        # models V is diagonal in the computational basis; validate that so a
        # non-diagonal coupling can never silently use the wrong formula.
        if not np.allclose(self.V, np.diag(np.diag(self.V))):
            raise NotImplementedError(
                "TEMPO influence functional requires diagonal V in the path "
                "basis; rotate the basis before calling SpinBoson.")
        self.v = np.diag(self.V).real.copy()
        self.v_plus = np.empty(self.D)
        self.v_minus = np.empty(self.D)
        for s in range(self.D):
            self.v_plus[s] = self.v[s // self.d]
            self.v_minus[s] = self.v[s % self.d]
        if self.quadratic:
            raise NotImplementedError(
                "quadratic bath coupling is not part of the first TEMPO "
                "implementation (linear spin-boson is validated first)")

    def coupling_eigenvalues(self) -> tuple:
        """Return ``(v_plus, v_minus)`` for every Liouville index s."""
        return self.v_plus, self.v_minus

    def system_propagator(self, dt: float) -> np.ndarray:
        """Quasi-adiabatic system propagator ``K_tilde[s_new, s_old]``.

        ``K_tilde[(s+',s-'), (s+,s-)] =
        <s+'|e^{-i H_S dt}|s+> <s-|e^{i H_S dt}|s-'>
        = U[s+', s+] * conj(U[s-', s-])``.
        """
        from scipy.linalg import expm
        U = expm(-1j * self.H_S * dt)
        d = self.d
        K = np.empty((self.D, self.D), dtype = np.complex128)
        for s_new in range(self.D):
            sp, sm = s_new // d, s_new % d
            for s_old in range(self.D):
                op, om = s_old // d, s_old % d
                K[s_new, s_old] = U[sp, op] * np.conj(U[sm, om])
        return K

    def system_liouvillian(self) -> np.ndarray:
        """The 4x4 frequency matrix Omega_ij = Tr[phi_i i[H_S,phi_j]].

        Matches ``mkct4oqs``'s stored ``Omega_1 / scale`` exactly.
        """
        d = self.d
        L = np.zeros((self.D, self.D), dtype = np.complex128)
        for j, phi in enumerate(self.basis):
            comm = self.H_S @ phi - phi @ self.H_S
            for i, psi in enumerate(self.basis):
                L[i, j] = np.trace(psi.conj().T @ (1j * comm))
        return L
