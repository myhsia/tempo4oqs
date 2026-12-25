# %%
"""TEMPO driver: basis correlation matrix ``C(t)`` for the spin-boson model.

Run from ``./source`` (the conda environment ``tempo`` active)::

    python tempo.py -prefix A-base_line
    python tempo.py -prefix A-base_line -dt 0.025 -tf 2 -outdir output/smoke
    python tempo.py -version

The output is ``output/data/<prefix>/corrmat_tempo.npz`` in the grouped
``mkct4oqs`` schema: one ``(t, C)`` pair under the case key ``qhm`` with
``C`` shape ``(nt, 4, 4)`` and ``C(0) = I``.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.pycache_prefix = os.path.abspath("./output/pycache")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "library"))
from fsutils import (load_config, parse_xlims, resolve_configs,
                     save_group, ensure_dir)
from paths import config_dir, version_string
from corrmat import BASIS, basis_list
from tempo_core.model import SpinBoson
from tempo_core.influence import eta_coefficients, omega_grid, alpha_values
from tempo_core.tempo import evolve


RUNLIST = ["A-base_line"]
CASE = "qhm"


def _get(params, key, default):
    value = params.get(key, default)
    return default if value is None else value


def build_model(params):
    return SpinBoson(
        epsilon = float(params["epsilon"]),
        Delta = float(params["Delta"]),
        beta = float(params["beta"]),
        lambd = float(params["lambd"]),
        wC = float(params["wC"]),
        quadratic = bool(params.get("quadratic", False)),
    )


def _column_job(task):
    """Worker for one initial basis column (picklable for joblib/loky)."""
    (k, model, rho0, dt, n_steps, eta, memory_eff, eps, chi_max,
     compress_sweeps, progress) = task
    tcol = time.perf_counter()
    res = evolve(model, rho0, dt, n_steps, eta = eta, memory = memory_eff,
                 eps = eps, chi_max = chi_max,
                 compress_sweeps = compress_sweeps, progress = progress)
    return (k, res.rho, time.perf_counter() - tcol,
            int(res.max_bond.max()), float(res.discarded.max()),
            float(np.max(np.abs(res.trace - np.trace(rho0)))))


def run_prefix(name, params, outdir = None, dt = None, tf = None, eps = None,
               chi_max = None, memory = None, n_omega = None, n_tau = None,
               wmax_factor = None, compress_sweeps = None, progress = False,
               nproc = None):
    model = build_model(params)
    if dt is None:
        dt = float(_get(params, "Tempo_dt", 0.05))
    if tf is None:
        tf = float(parse_xlims(params["xlims_calc"], reorder = True)[0][1])
    if eps is None:
        eps = float(_get(params, "Tempo_eps", 1e-8))
    if chi_max is None:
        chi_max = params.get("Tempo_chi_max", 32)
    if memory is None:
        # config may carry None (full history) or an integer cutoff
        memory = params.get("Tempo_memory", None)
        if memory is not None:
            memory = int(memory)
    if n_omega is None:
        n_omega = int(_get(params, "Tempo_nomega", 512))
    if n_tau is None:
        n_tau = int(_get(params, "Tempo_ntau", 24))
    if wmax_factor is None:
        wmax_factor = float(_get(params, "Tempo_wmax_factor", 50.0))
    if compress_sweeps is None:
        compress_sweeps = int(_get(params, "Tempo_sweeps", 2))
    if nproc is None:
        nproc = int(_get(params, "Tempo_nproc", 1))
    nproc = max(1, int(nproc))

    n_steps = int(round(tf / dt))
    if n_steps <= 0:
        raise ValueError(f"tf/dt gives no steps: tf={tf}, dt={dt}")
    if abs(n_steps * dt - tf) > 1e-9 * max(1.0, abs(tf)):
        raise ValueError(
            f"tf={tf} is not an integer multiple of dt={dt}; use matching values")

    memory_eff = n_steps if memory is None else min(int(memory), n_steps)
    t0 = time.perf_counter()
    eta = eta_coefficients(dt, memory_eff, model.lambd, model.wC, model.beta,
                           wmax_factor = wmax_factor, n_omega = n_omega,
                           n_tau = n_tau)
    print(f"[tempo] {name}: spin-boson {CASE} dt={dt} n_steps={n_steps} "
          f"tf={tf} memory={memory} eps={eps} chi_max={chi_max} "
          f"n_omega={n_omega} n_tau={n_tau}", flush = True)
    print(f"[tempo] {name}: eta {time.perf_counter()-t0:.2f}s "
          f"eta[0]={eta[0]:.8g} |eta[-1]|={abs(eta[-1]):.3e}", flush = True)

    # Compute all four initial basis columns (rho_k(0) = phi_k^dagger) in the
    # same convention as mkct4oqs reference.py: C[t, j, k] = Tr[phi_j rho_k(t)].
    nt = n_steps + 1
    C = np.zeros((nt, model.D, model.D), dtype = np.complex128)
    rho0_list = [phi.conj().T for phi in basis_list]
    tasks = [(k, model, rho0_list[k], dt, n_steps, eta, memory_eff,
              eps, chi_max, compress_sweeps, progress)
             for k in range(len(rho0_list))]
    if nproc > 1:
        from joblib import Parallel, delayed
        print(f"[tempo] {name}: running {len(tasks)} columns with "
              f"nproc={nproc}", flush = True)
        results = Parallel(n_jobs = nproc, backend = "loky")(
            delayed(_column_job)(task) for task in tasks)
    else:
        results = [_column_job(task) for task in tasks]
    results = sorted(results, key = lambda item: item[0])
    for k, rho, wall, mbond, disc, terr in results:
        for j, psi in enumerate(basis_list):
            C[:, j, k] = np.einsum("mn,tnm->t", psi, rho)
        print(f"[tempo] {name}: column {k} wall={wall:.2f}s "
              f"max_bond={mbond} discard={disc:.2e} "
              f"trace_err={terr:.2e} "
              f"(tr0={np.trace(rho0_list[k]).real:g})", flush = True)

    t_axis = np.arange(nt, dtype = float) * dt
    directory = outdir if outdir is not None else (
        "./output/data/" + name)
    save_group({CASE: (t_axis, C)}, directory, "corrmat_tempo.npz",
               identifier = r"$\mathcal{C}(t)$",
               branch = BASIS, component = BASIS, compress = True)
    print(f"[tempo] {name}: wrote {os.path.join(directory, 'corrmat_tempo.npz')}"
          f" total_wall={time.perf_counter()-t0:.2f}s", flush = True)
    return t_axis, C


def main(argv = None):
    ap = argparse.ArgumentParser(description = "TEMPO spin-boson driver.")
    ap.add_argument("-prefix", nargs = "+", default = None,
                    help = "config name(s), .yaml path(s) or glob(s) "
                         "(default: A-base_line)")
    ap.add_argument("-config-dir", type = str, default = None)
    ap.add_argument("-outdir", type = str, default = None,
                    help = "output directory (default: ./output/data/<prefix>)")
    ap.add_argument("-dt", type = float, default = None)
    ap.add_argument("-tf", type = float, default = None)
    ap.add_argument("-eps", type = float, default = None)
    ap.add_argument("-chi-max", type = int, default = None)
    ap.add_argument("-memory", type = int, default = None,
                    help = "max influence distance in steps (default: config "
                         "Tempo_memory or full history)")
    ap.add_argument("-nomega", type = int, default = None)
    ap.add_argument("-ntau", type = int, default = None)
    ap.add_argument("-sweeps", type = int, default = None)
    ap.add_argument("-nproc", type = int, default = None,
                    help = "parallel basis columns via joblib (default: config "
                         "Tempo_nproc or 1)")
    ap.add_argument("-progress", action = "store_true")
    ap.add_argument("-version", "--version", dest = "version",
                    action = "store_true")
    args = ap.parse_args(argv)
    if args.version:
        print(version_string("tempo"))
        return 0
    specs = args.prefix or RUNLIST
    resolved = resolve_configs(specs, args.config_dir)
    for name, path in resolved:
        # load the resolved config by its spec (path); base resolution stays
        # next to the file.
        params = load_config(path, args.config_dir)
        run_prefix(name, params, outdir = args.outdir, dt = args.dt, tf = args.tf,
                   eps = args.eps, chi_max = args.chi_max, memory = args.memory,
                   n_omega = args.nomega, n_tau = args.ntau,
                   compress_sweeps = args.sweeps, progress = args.progress,
                   nproc = args.nproc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
# %%
