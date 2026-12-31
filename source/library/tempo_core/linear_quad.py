"""Linear-quadratic (QSBM) TEMPO via a Hubbard-Stratonovich auxiliary field.

The coupling is ``H_int = V (a0 + a1 q + a2 q^2)`` where ``q`` is the
collective harmonic-bath coordinate and ``V = |1><1|``.  The quadratic term
``a2 V q^2`` is decoupled locally on each time strip with a complex Gaussian
auxiliary field; the remaining bath coupling is linear and uses the existing
Gaussian influence-functional strip factors with site-dependent (complex)
source values.  The combined physical index after the decoupling has dimension
``1 + n + n + n^2 = (n+1)^2`` for ``n`` auxiliary Gauss-Hermite nodes.

The construction follows the continuous-time Keldysh Gaussian path integral.
The strip normalisations use the same quasi-adiabatic convention as the
linear TEMPO engine; the auxiliary source is divided by ``dt`` because the
linear influence factor is written in terms of site coupling amplitudes while
the Hubbard-Stratonovich identity supplies a local (undivided) field.
"""
import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.linalg import expm

from .model import basis_operators
from .mps import compress, reduced_at_last, max_bond
from .tempo import _update_mpo


def _system_propagator(H_S, dt):
    d = H_S.shape[0]
    U = expm(-1j * H_S * dt)
    D = d * d
    K = np.zeros((D, D), dtype = np.complex128)
    for sn in range(D):
        sp, sm = sn // d, sn % d
        for so in range(D):
            op, om = so // d, so % d
            K[sn, so] = U[sp, op] * np.conj(U[sm, om])
    return K


def build_hs_states(a0, a1, a2, dt, n_aux = 2, V_diag = (0.0, 1.0)):
    """Return ``(Jp, Jm, lw, sysidx)`` for the combined system+aux index.

    The physical index is ``(s_plus, s_minus, aux_plus, aux_minus)`` with
    auxiliary indices present only when the corresponding branch has ``V=1``.
    ``V_diag`` gives the eigenvalues of ``V`` on ``|0>,|1>`` (default
    ``|1><1|``).
    """
    c = dt * a2
    a2_nonzero = abs(c) > 0.0
    if a2_nonzero:
        y, w = hermgauss(int(n_aux))
        wn = w / np.sqrt(np.pi)
        phi_p = np.exp(1j * np.pi / 4) * 2.0 * np.sqrt(c) * y
        phi_m = np.exp(-1j * np.pi / 4) * 2.0 * np.sqrt(c) * y
    else:
        wn = np.array([1.0])
        phi_p = np.zeros(1)
        phi_m = np.zeros(1)
        n_aux = 1
    jp, jm, lw, sysidx = [], [], [], []
    ap_list, am_list = [], []
    for sp in range(2):
        vp = V_diag[sp]
        for sm in range(2):
            vm = V_diag[sm]
            s = 2 * sp + sm
            if vp == 0.0 and vm == 0.0:
                opts = [(0.0, 0.0, 1.0)]
            elif vp == 0.0 and vm != 0.0:
                opts = [(0.0, a1 * vm + phi_m[j] / dt,
                         wn[j] * np.exp(1j * dt * a0 * vm))
                        for j in range(len(phi_m))]
            elif vp != 0.0 and vm == 0.0:
                opts = [(a1 * vp - phi_p[i] / dt, 0.0,
                         wn[i] * np.exp(-1j * dt * a0 * vp))
                        for i in range(len(phi_p))]
            else:
                opts = [(a1 * vp - phi_p[i] / dt,
                         a1 * vm + phi_m[j] / dt,
                         wn[i] * wn[j])
                        for i in range(len(phi_p))
                        for j in range(len(phi_m))]
            for jji, jjd, wgt in opts:
                jp.append(jji); jm.append(jjd); lw.append(wgt)
                sysidx.append(s)
                ap_list.append(a1 * vp); am_list.append(a1 * vm)
    # fix variable naming above
    return (np.asarray(jp, dtype = np.complex128),
            np.asarray(jm, dtype = np.complex128),
            np.asarray(lw, dtype = np.complex128),
            np.asarray(sysidx, dtype = int),
            np.asarray(ap_list, dtype = np.complex128),
            np.asarray(am_list, dtype = np.complex128))


def hs_tables(jp, jm, eta, dt, ap = None, am = None, classical = False,
              response = None):
    """Build the TEMPO influence tables for complex site sources.

    The physical linear-coupling part ``ap``/``am`` uses the full complex
    self coefficient ``eta[0]``; the quadratic-coupling auxiliary part uses
    only ``Re(eta[0])`` on the same strip.  The imaginary part of ``eta[0]``
    is the intra-strip commutator of the linear bath coupling; applying it to
    the complex HS sources violates the single-strip HS identity and makes
    the trace drift linearly in time (measured ``trace`` 0.63 at ``t=36``
    for the earlier naux=2 full-complex self term).  With the split self
    term the static single-strip HS identity holds to ``3e-5`` at
    ``dt=0.05``, and the trace stays at one.
    """
    if ap is None or am is None:
        ap = np.zeros_like(jp)
        am = np.zeros_like(jm)
    tables = []
    if classical:
        eta_c = np.asarray(eta)
        response = np.asarray(response)
        dv = jp - jm
        for n in range(len(eta_c)):
            if n == 0:
                diag = np.exp(-dv * dv * eta_c[0] +
                              1j * response[0] * dv * jm)
                tables.append(np.diag(diag))
            else:
                phi = (eta_c[n] * np.outer(dv, dv) -
                       1j * response[n] * np.outer(dv, jm))
                tables.append(np.exp(-phi).T)
        return tables
    for n in range(len(eta)):
        if n == 0:
            ep = eta[0]
            er = np.real(ep) + 0j
            old = (er * jp - np.conj(er) * jm +
                   (ep - er) * ap - np.conj(ep - er) * am)
        else:
            old = eta[n] * jp - np.conj(eta[n]) * jm
        tables.append(np.exp(-((jp - jm)[:, None] * old[None, :])).T)
    return tables


def evolve_linear_quad(model_params, rho0, dt, n_steps, eta = None,
                       memory = None, eps = 1e-8, chi_max = 32,
                       compress_sweeps = 2, n_aux = 2, progress = False):
    """TEMPO propagation of a QSBM with linear-quadratic coupling.

    ``model_params`` is a dict carrying ``H_S``, ``V``, ``a0``, ``a1``,
    ``a2``; for ``eta=None`` the harmonic continuum ``eta_coefficients`` are
    requested from ``lambd``, ``wC``, ``beta`` in the dict.
    """
    H_S = np.asarray(model_params["H_S"], dtype = np.complex128)
    V = np.asarray(model_params["V"], dtype = np.complex128)
    vv = np.diag(V).real
    a0, a1, a2 = (float(model_params[k]) for k in ("a0", "a1", "a2"))
    d = H_S.shape[0]
    Dsys = d * d
    rho0 = np.asarray(rho0, dtype = np.complex128)
    if memory is None:
        memory_eff = int(n_steps)
        window = None
    else:
        memory_eff = int(memory)
        window = memory_eff + 1
    if eta is None:
        from .influence import eta_coefficients
        eta = eta_coefficients(dt, memory_eff, model_params["lambd"],
                               model_params["wC"], model_params["beta"])
    classical = isinstance(eta, tuple)
    if classical:
        eta_c = np.asarray(eta[0])[:memory_eff + 1]
        response = np.asarray(eta[1])[:memory_eff + 1]
        eta = eta_c
    else:
        eta = np.asarray(eta)[:memory_eff + 1]
        response = None
    (jp, jm, lw, sysidx, ap, am) = build_hs_states(
        a0, a1, a2, dt, n_aux, V_diag = tuple(vv))
    D = len(jp)
    Ksys = _system_propagator(H_S, dt)
    Kc = Ksys[sysidx[:, None], sysidx[None, :]]
    tables = hs_tables(jp, jm, eta, dt, ap, am, classical = classical,
                       response = response)
    I0diag = np.diag(tables[0]).copy()
    rho_vec = rho0.reshape(Dsys)
    A0 = np.zeros(D, dtype = np.complex128)
    for a, s in enumerate(sysidx):
        A0[a] = rho_vec[s] * lw[a] * I0diag[a]
    tensors = [A0.reshape(1, D, 1)]
    nt = int(n_steps) + 1
    rho_out = np.zeros((nt, d, d), dtype = np.complex128)
    rho_out[0] = rho0
    walls = np.zeros(int(n_steps))
    bonds = np.zeros(int(n_steps), dtype = int)
    discards = np.zeros(int(n_steps))
    for step in range(1, nt):
        import time as _time
        t0 = _time.perf_counter()
        tensors = _update_mpo(tensors, Kc, tables, memory_eff)
        last = tensors[-1].copy()
        for s in range(D):
            last[s, s, 0] *= lw[s]
        tensors[-1] = last
        tensors, disc = compress(tensors, eps = eps, chi_max = chi_max,
                                 sweeps = compress_sweeps)
        if window is not None and len(tensors) > window:
            from .mps import drop_first
            tensors = drop_first(tensors)
        vec = reduced_at_last(tensors)
        rf = np.zeros(Dsys, dtype = np.complex128)
        for a, s in enumerate(sysidx):
            rf[s] += vec[a]
        rho_out[step] = rf.reshape(d, d)
        walls[step - 1] = _time.perf_counter() - t0
        bonds[step - 1] = max_bond(tensors)
        discards[step - 1] = disc
        if progress and (step % max(1, int(n_steps) // 10) == 0 or
                         step == int(n_steps)):
            print(f"[linequad] step {step}/{n_steps} "
                  f"max_bond={bonds[step-1]} disc={disc:.2e}", flush = True)
    class Res:
        pass
    res = Res()
    res.t = np.arange(nt) * dt
    res.rho = rho_out
    res.trace = np.einsum("tii->t", rho_out)
    res.step_wall = walls
    res.max_bond = bonds
    res.discarded = discards
    return res
