"""Influence-functional MPS (process-tensor) representation of the bath.

The bath influence functional is independent of the system Hamiltonian and of
the initial system state.  Building its own MPS once and contracting it with
any system propagator/initial state is the PT-TEMPO separation; it avoids
recomputing the bath evolution for every initial basis column.

For a fixed horizon with path variables s_0..s_n,

    I^{s_0...s_n} = prod_{j=0}^n I_0(s_j) prod_{0 <= k < j <= n} I_{j-k}(s_k, s_j)

is built by the same TEMPO MPO update with the system propagator replaced by
the identity matrix (no coupling between s_j and the next path variable beyond
the influence factors).  The full history is kept; finite-memory windows are
left to the path-MPS TEMPO driver because summing old path variables there
also requires the system propagator.

``contract`` evaluates

    rho_n(s_n) = sum_{s_0..s_{n-1}} I^{s_0...s_n} rho_0(s_0)
                 prod_{k=1}^{n} K_tilde(s_k, s_{k-1})

for a list of initial density matrices in one left-to-right sweep.
"""
import time
import numpy as np

from .mps import compress, max_bond
from .tempo import _update_mpo


class InfluenceMPS:
    """Influence-functional MPS for horizons 0..n_steps (full history)."""

    def __init__(self, model, dt, n_steps, eta = None, eps = 1e-8,
                 chi_max = None, compress_sweeps = 2):
        from .influence import bath_coefficients, influence_factors
        self.model = model
        self.dt = dt
        self.n_steps = int(n_steps)
        self.eps = eps
        self.chi_max = chi_max
        self.sweeps = compress_sweeps
        if eta is None:
            eta = bath_coefficients(model, dt, self.n_steps, model.lambd,
                                    model.wC, model.beta)
        if isinstance(eta, tuple):
            self.eta = (np.asarray(eta[0]), np.asarray(eta[1]))
        else:
            self.eta = np.asarray(eta)
        self.tables = influence_factors(model, self.eta)
        D = model.D
        # initial site I_0(s_0); physical index only
        I0 = np.exp(-(model.v_plus - model.v_minus) *
                    (self.eta[0] * model.v_plus -
                     np.conj(self.eta[0]) * model.v_minus))
        self.tensors = [I0.reshape(1, D, 1)]
        self.K_tilde = model.system_propagator(dt)
        self.step_index = 0
        self.walls = []
        self.bonds = []
        self.discards = []

    def step(self):
        """Advance the influence MPS to horizon ``step_index + 1``."""
        if self.step_index >= self.n_steps:
            raise RuntimeError("InfluenceMPS already at final horizon")
        t0 = time.perf_counter()
        D = self.model.D
        ones = np.ones((D, D), dtype = np.complex128)
        out = _update_mpo(self.tensors, ones, self.tables, self.n_steps)
        out, disc = compress(out, eps = self.eps, chi_max = self.chi_max,
                             sweeps = self.sweeps)
        self.tensors = out
        self.step_index += 1
        self.walls.append(time.perf_counter() - t0)
        self.bonds.append(max_bond(out))
        self.discards.append(disc)
        return self.tensors

    def contract(self, rho0_list):
        """Contract with ``K_tilde`` for initial states at current horizon.

        Returns ``(B, d, d)`` reduced density matrices.  At horizon 0 the
        exact initial states are returned (the I_0 phase belongs to the
        discretised propagation, as in the path-MPS engine).
        """
        rho0_array = np.asarray(rho0_list, dtype = np.complex128)
        if rho0_array.ndim != 3:
            raise ValueError("rho0_list must have shape (B, d, d)")
        B = rho0_array.shape[0]
        d = self.model.d
        D = self.model.D
        if self.step_index == 0:
            return rho0_array.copy()
        # T[b, alpha, s] after site 0: rho0[b, s] * I_0[0, s, alpha]
        T = np.einsum("bs,lsr->brs", rho0_array.reshape(B, D),
                      self.tensors[0])
        for k in range(1, self.step_index + 1):
            A = self.tensors[k]                  # (chi_l, D, chi_r)
            # u[b, alpha, r] = sum_s T[b, alpha, s] K[r, s]
            u = np.einsum("bas,rs->bar", T, self.K_tilde)
            if k < self.step_index:
                # T[b, beta, r] = sum_alpha u[b, alpha, r] A[alpha, r, beta]
                T = np.einsum("bar,arc->bcr", u, A)
            else:
                rho_flat = np.einsum("bar,ar->br", u, A[:, :, 0])
        return rho_flat.reshape(B, d, d)

    def save(self, path):
        """Save all current MPS site tensors and metadata to an npz file."""
        payload = {"dt": np.array(self.dt),
                   "step": np.array(self.step_index),
                   "n_steps": np.array(self.n_steps),
                   "D": np.array(self.model.D)}
        for j, A in enumerate(self.tensors):
            payload[f"site_{j}"] = A
        np.savez_compressed(path, **payload)


def _contract_final(tensors, K_tilde, rho0_list):
    """Contract an arbitrary influence MPS (list) to its final state."""
    rho0_array = np.asarray(rho0_list, dtype = np.complex128)
    B = rho0_array.shape[0]
    D = rho0_array.shape[-1] ** 2
    d = rho0_array.shape[-1]
    n = len(tensors) - 1
    T = np.einsum("bs,lsr->brs", rho0_array.reshape(B, D),
                  tensors[0])
    for k in range(1, n + 1):
        A = tensors[k]
        u = np.einsum("bas,rs->bar", T, K_tilde)
        if k < n:
            T = np.einsum("bar,arc->bcr", u, A)
        else:
            rho_flat = np.einsum("bar,ar->br", u, A[:, :, 0])
    return rho_flat.reshape(B, d, d)


def corrmat_stream(model, dt, n_steps, rho0_list, eta = None, eps = 1e-8,
                   chi_max = None, compress_sweeps = 2, progress = False):
    """Basis correlation matrix C(t) using one influence-MPS build.

    Returns ``(t, C, InfluenceMPS)``; the four initial basis columns are
    contracted at each horizon from the same influence-functional MPS.
    """
    rho0_array = np.asarray(rho0_list, dtype = np.complex128)
    eng = InfluenceMPS(model, dt, n_steps, eta = eta, eps = eps,
                       chi_max = chi_max, compress_sweeps = compress_sweeps)
    nt = n_steps + 1
    B = len(rho0_array)
    D = model.D
    basis = model.basis
    C = np.zeros((nt, D, D), dtype = np.complex128)
    rho0 = eng.contract(rho0_array)
    for k in range(D):
        for j, psi in enumerate(basis):
            C[0, j, k] = np.einsum("mn,nm->", psi, rho0[k])
    for step in range(1, nt):
        eng.step()
        rhos = eng.contract(rho0_array)
        for k in range(D):
            for j, psi in enumerate(basis):
                C[step, j, k] = np.einsum("mn,nm->", psi, rhos[k])
        if progress and (step % max(1, n_steps // 10) == 0 or
                         step == n_steps):
            print(f"[if-mps] step {step}/{n_steps} "
                  f"max_bond={eng.bonds[-1]} "
                  f"discard={eng.discards[-1]:.2e}", flush = True)
    return np.arange(nt, dtype = float) * dt, C, eng
