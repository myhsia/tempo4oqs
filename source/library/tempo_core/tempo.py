"""The TEMPO recursion as an MPS/MPO evolution over the Keldysh path.

The state after n steps is an MPS representing F(s_0, ..., s_n) with
physical dimension D = d^2 (the Liouville index of the spin).  One step
applies the TEMPO MPO

    F^{s_0 ... s_{n+1}} = sum_{r_0 ... r_n} B^{s_0 ... s_{n+1}}_{r_0 ... r_n}
                          F^{r_0 ... r_n},
    B = K_tilde(s_n, s_{n+1}) prod_{j=0}^{n+1} I_{n+1-j}(s_j, s_{n+1}),

where the identity on the old physical indices is implicit.  With a finite
memory cutoff ``memory``, factors with n > memory are 1 and the oldest site
is summed out after each update, keeping at most ``memory + 1`` sites.
"""
from dataclasses import dataclass
import time
import numpy as np

from .mps import compress, reduced_at_last, drop_first, max_bond
from .influence import influence_factors


@dataclass
class TempoResult:
    t: np.ndarray
    rho: np.ndarray                          # (nt, d, d)
    trace: np.ndarray
    step_wall: np.ndarray                    # seconds per step
    max_bond: np.ndarray
    discarded: np.ndarray


def _update_mpo(tensors, K_tilde, I_tables, memory):
    """One TEMPO MPO application: old length L -> new length L+1."""
    L = len(tensors)
    D = K_tilde.shape[0]
    out = []
    for j, A in enumerate(tensors):
        n = L - j                            # distance to the new time point
        # I_tables[n][old, new] if within memory, else dimensionless identity
        if n <= memory:
            w = I_tables[n]                  # (D_old, D_new)
        else:
            w = np.ones((D, D), dtype = np.complex128)  # factor 1
        if j == L - 1:
            # K_tilde[s_new, s_old] included at the last old site
            w = w * K_tilde.T                # (D_old, D_new)
        cl, d, cr = A.shape
        if j == 0:
            # left boundary has no alpha; the new right bond is (cr, alpha)
            tmp = np.einsum("sr,sa->sra", A[0], w)   # (d, cr, D)
            B = tmp.reshape(1, d, cr * D)
        else:
            tmp = np.einsum("lsr,sa->lsra", A, w)    # (cl, d, cr, D)
            B = np.zeros((cl, D, d, cr, D), dtype = np.complex128)
            for a in range(D):
                B[:, a, :, :, a] = tmp[:, :, :, a]
            B = B.reshape(cl * D, d, cr * D)
        out.append(B)
    # new final site: delta(s_new, alpha) * I_0(s_new, s_new)
    I0_diag = np.diag(I_tables[0]) if memory >= 0 else np.ones(D)
    last = np.zeros((D, D, 1), dtype = np.complex128)
    for s in range(D):
        last[s, s, 0] = I0_diag[s]
    out.append(last)
    return out


def evolve(model, rho0, dt, n_steps, eta = None, memory = None,
           eps = 1e-8, chi_max = None, compress_sweeps = 2, progress = False):
    """Propagate an initial density matrix ``rho0`` for ``n_steps`` of size dt.

    ``memory`` is the largest cross-time distance (in steps) retained; None
    keeps the full history (no memory cutoff).  Returns a ``TempoResult``.
    """
    rho0 = np.asarray(rho0, dtype = np.complex128)
    d = model.d
    if rho0.shape != (d, d):
        raise ValueError(f"rho0 must be ({d},{d}), got {rho0.shape}")
    if memory is None:
        memory_eff = int(n_steps)
        window = None
    else:
        memory_eff = int(memory)
        window = memory_eff + 1
    if eta is None:
        from .influence import bath_coefficients
        eta = bath_coefficients(model, dt, memory_eff, model.lambd,
                                model.wC, model.beta)
    if isinstance(eta, tuple):
        if len(eta[0]) < memory_eff + 1 or len(eta[1]) < memory_eff + 1:
            raise ValueError(
                f"bath coefficient arrays are shorter than memory="
                f"{memory_eff}+1")
        eta_use = (eta[0][:memory_eff + 1], eta[1][:memory_eff + 1])
    else:
        eta = np.asarray(eta)
        if eta.shape[0] < memory_eff + 1:
            raise ValueError(
                f"eta has {eta.shape[0]} entries but memory={memory_eff} "
                f"needs {memory_eff+1}")
        eta_use = eta[:memory_eff + 1]
    I_tables = influence_factors(model, eta_use)
    K_tilde = model.system_propagator(dt)

    # initial state F^{s_0} = rho_S(s_0) I_0(s_0, s_0)
    A0 = rho0.reshape(model.D).copy()
    I0_diag = np.diag(I_tables[0])
    A = [(A0 * I0_diag).reshape(1, model.D, 1)]

    nt = int(n_steps) + 1
    t = np.arange(nt) * dt
    rho_out = np.zeros((nt, d, d), dtype = np.complex128)
    rho_out[0] = rho0
    trace = np.zeros(nt, dtype = np.complex128)
    trace[0] = np.trace(rho0)
    walls = np.zeros(int(n_steps), dtype = float)
    bonds = np.zeros(int(n_steps), dtype = int)
    discards = np.zeros(int(n_steps), dtype = float)

    for step in range(1, nt):
        t0 = time.perf_counter()
        A = _update_mpo(A, K_tilde, I_tables, memory_eff)
        A, disc = compress(A, eps = eps, chi_max = chi_max,
                           sweeps = compress_sweeps)
        if window is not None and len(A) > window:
            A = drop_first(A)
        walls[step - 1] = time.perf_counter() - t0
        bonds[step - 1] = max_bond(A)
        discards[step - 1] = disc
        rho_flat = reduced_at_last(A)
        rho = rho_flat.reshape(d, d)
        rho_out[step] = rho
        trace[step] = np.trace(rho)
        if progress and (step % max(1, int(n_steps) // 10) == 0 or
                         step == int(n_steps)):
            print(f"tempo step {step}/{int(n_steps)} "
                  f"max_bond={max_bond(A)} "
                  f"t={time.perf_counter()-t0:.3f}s", flush = True)
    return TempoResult(t = t, rho = rho_out, trace = trace,
                       step_wall = walls, max_bond = bonds, discarded = discards)


def basis_corrmat(model, rho0_list, dt, n_steps, **kwargs):
    """Compute the basis correlation matrix C(t) in the mkct4oqs convention.

    ``rho0_list[k] = phi_k^dagger`` columns; column k is propagated and all
    basis operators phi_j are measured: ``C[t, j, k] = Tr[phi_j rho_k(t)]``.
    """
    basis = model.basis
    nt = int(n_steps) + 1
    D = model.D
    C = np.zeros((nt, D, D), dtype = np.complex128)
    results = []
    for k, rho0 in enumerate(rho0_list):
        res = evolve(model, rho0, dt, n_steps, **kwargs)
        results.append(res)
        for j, phi in enumerate(basis):
            C[:, j, k] = np.einsum("mn,tnm->t", phi, res.rho)
    return C, results
