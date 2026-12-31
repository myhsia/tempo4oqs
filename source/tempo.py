# %%
"""TEMPO driver: basis correlation matrix ``C(t)`` for the spin-boson model.

Run from ``./source`` (the conda environment ``tempo`` active)::

    python tempo.py -prefix A-base_line
    python tempo.py -prefix A-base_line -dt 0.025 -tf 2 -outdir output/smoke
    python tempo.py -version

The output is ``output/data/<prefix>/corrmat_tempo.npz`` in the grouped
``mkct4oqs`` schema: one ``(t, C)`` pair under the case key ``qhm`` with
``C`` shape ``(nt, 4, 4)`` and ``C(0) = I``.

``-nproc N`` runs the four initial basis columns as independent child
processes of the same executable (the source script in a checkout, the frozen
binary in a bundle).  A self-spawn is used instead of joblib/loky because a
PyInstaller binary cannot answer loky's ``-m joblib...`` worker invocation.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.pycache_prefix = os.path.abspath("./output/pycache")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "library"))
from fsutils import (load_config, parse_xlims, resolve_configs,
                     save_group, load_group, ensure_dir)
from paths import is_frozen, version_string
from corrmat import BASIS, basis_list
from tempo_core.model import SpinBoson
from tempo_core.influence import bath_coefficients, default_omega_nodes
from tempo_core.tempo import evolve


RUNLIST = ["A-base_line"]
CASE = "qhm"


def _get(params, key, default):
    value = params.get(key, default)
    return default if value is None else value


def build_model(params, case = "qhm"):
    if case not in ("qhm", "chm", "qah", "cah", "qah*", "cah*"):
        raise NotImplementedError(
            f"TEMPO bath case {case!r} is not implemented; available: "
            "qhm, chm, qah, cah, qah*, cah*")
    classical = case in ("chm", "cah", "cah*")
    exact_quartic = case in ("qah", "cah")
    anharmon = 0.0
    if case in ("qah", "cah", "qah*", "cah*"):
        anharmon = (float(params.get("anharmon", 0.4)) *
                    np.sqrt(7.0 / 6.0))
    return SpinBoson(
        epsilon = float(params["epsilon"]),
        Delta = float(params["Delta"]),
        beta = float(params["beta"]),
        lambd = float(params["lambd"]),
        wC = float(params["wC"]),
        quadratic = bool(params.get("quadratic", False)),
        classical = classical,
        anharmon = anharmon,
        exact_quartic = exact_quartic,
    )


def _resolve_settings(params, dt = None, tf = None, eps = None,
                      chi_max = None, memory = None, n_omega = None,
                      n_tau = None, wmax_factor = None,
                      compress_sweeps = None, nproc = None, case = "qhm"):
    model = build_model(params, case)
    if dt is None:
        dt = float(_get(params, "Tempo_dt", 0.05))
    if tf is None:
        tf = float(parse_xlims(params["xlims_calc"], reorder = True)[0][1])
    if eps is None:
        eps = float(_get(params, "Tempo_eps", 1e-8))
    if chi_max is None:
        chi_max = params.get("Tempo_chi_max", 32)
    if memory is None:
        memory = params.get("Tempo_memory", None)
        if memory is not None:
            memory = int(memory)
    if n_omega is None:
        value = params.get("Tempo_nomega", None)
        n_omega = None if value is None else int(value)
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
    if n_omega is None:
        if case in ("qah", "cah"):
            n_omega = int(_get(params, "Tempo_exact_nomega", 512))
        else:
            n_omega = default_omega_nodes(dt, memory_eff, model.wC,
                                          wmax_factor)
    return dict(model = model, dt = dt, tf = tf, n_steps = n_steps,
                case = case,
                eps = eps, chi_max = chi_max, memory = memory,
                memory_eff = memory_eff, n_omega = n_omega, n_tau = n_tau,
                wmax_factor = wmax_factor, compress_sweeps = compress_sweeps,
                nproc = nproc)


def _column_job(task):
    """Worker for one initial basis column."""
    (k, model, rho0, dt, n_steps, eta, memory_eff, eps, chi_max,
     compress_sweeps, progress) = task
    tcol = time.perf_counter()
    res = evolve(model, rho0, dt, n_steps, eta = eta, memory = memory_eff,
                 eps = eps, chi_max = chi_max,
                 compress_sweeps = compress_sweeps, progress = progress)
    return (k, res.rho, time.perf_counter() - tcol,
            int(res.max_bond.max()), float(res.discarded.max()),
            float(np.max(np.abs(res.trace - np.trace(rho0)))))


def _child_command():
    if is_frozen():
        return [sys.executable]
    return [sys.executable, os.path.abspath(__file__)]


def _run_columns_parent(name, params, settings, eta, progress = False):
    """Run the four columns in child processes of this executable."""
    cfgs = tempfile.mkdtemp(prefix = "tempo-cols-")
    try:
        eff = dict(params)
        s = settings
        eff.update({
            "Tempo_dt": s["dt"],
            "Tempo_eps": s["eps"],
            "Tempo_chi_max": s["chi_max"],
            "Tempo_memory": s["memory"],
            "Tempo_nomega": s["n_omega"],
            "Tempo_ntau": s["n_tau"],
            "Tempo_wmax_factor": s["wmax_factor"],
            "Tempo_sweeps": s["compress_sweeps"],
            "xlims_calc": [[0.0, s["tf"]], 4],
        })
        cfg_path = os.path.join(cfgs, "effective.yaml")
        with open(cfg_path, "w") as f:
            json.dump(eff, f, indent = 2)
        base = _child_command()
        procs = []
        for k in range(len(basis_list)):
            col_path = os.path.join(cfgs, f"col{k}.npz")
            cmd = base + ["-prefix", cfg_path, "-case", s["case"],
                          "-column", str(k), "-column-out", col_path]
            procs.append((k, col_path,
                          subprocess.Popen(cmd, stdout = subprocess.PIPE,
                                           stderr = subprocess.STDOUT,
                                           text = True)))
        results = []
        for k, col_path, proc in procs:
            out, _ = proc.communicate()
            if proc.returncode != 0:
                raise RuntimeError(
                    f"tempo column {k} failed (exit {proc.returncode}):\n{out}")
            with np.load(col_path) as f:
                rho = f["rho"].copy()
                wall = float(f["wall"])
                mbond = int(f["max_bond"])
                disc = float(f["discard"])
                terr = float(f["trace_err"])
            results.append((k, rho, wall, mbond, disc, terr))
        return results
    finally:
        shutil.rmtree(cfgs, ignore_errors = True)


def run_prefix(name, params, outdir = None, dt = None, tf = None, eps = None,
               chi_max = None, memory = None, n_omega = None, n_tau = None,
               wmax_factor = None, compress_sweeps = None, progress = False,
               nproc = None, case = "qhm"):
    s = _resolve_settings(params, dt = dt, tf = tf, eps = eps,
                          chi_max = chi_max, memory = memory,
                          n_omega = n_omega, n_tau = n_tau,
                          wmax_factor = wmax_factor,
                          compress_sweeps = compress_sweeps, nproc = nproc,
                          case = case)
    model = s["model"]
    dt, tf, n_steps = s["dt"], s["tf"], s["n_steps"]
    eps, chi_max = s["eps"], s["chi_max"]
    memory, memory_eff = s["memory"], s["memory_eff"]
    n_omega, n_tau = s["n_omega"], s["n_tau"]
    wmax_factor, sweeps = s["wmax_factor"], s["compress_sweeps"]
    nproc = s["nproc"]

    t0 = time.perf_counter()
    eta = bath_coefficients(model, dt, memory_eff, model.lambd, model.wC,
                            model.beta, wmax_factor = wmax_factor,
                            n_omega = n_omega)
    print(f"[tempo] {name}: spin-boson {case} dt={dt} n_steps={n_steps} "
          f"tf={tf} memory={memory} eps={eps} chi_max={chi_max} "
          f"n_omega={n_omega} n_tau={n_tau} nproc={nproc}", flush = True)
    if isinstance(eta, tuple):
        print(f"[tempo] {name}: coefficients {time.perf_counter()-t0:.2f}s "
              f"eta[0]={eta[0][0]:.8g} R[0]={eta[1][0]:.8g}", flush = True)
    else:
        print(f"[tempo] {name}: eta {time.perf_counter()-t0:.2f}s "
              f"eta[0]={eta[0]:.8g} |eta[-1]|={abs(eta[-1]):.3e}",
              flush = True)

    nt = n_steps + 1
    C = np.zeros((nt, model.D, model.D), dtype = np.complex128)
    rho0_list = [phi.conj().T for phi in basis_list]
    if nproc > 1:
        print(f"[tempo] {name}: running {len(rho0_list)} columns with "
              f"nproc={nproc}", flush = True)
        results = _run_columns_parent(name, params, s, eta,
                                      progress = progress)
    else:
        tasks = [(k, model, rho0_list[k], dt, n_steps, eta, memory_eff,
                  eps, chi_max, sweeps, progress)
                 for k in range(len(rho0_list))]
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
    path = os.path.join(directory, "corrmat_tempo.npz")
    series = {}
    if os.path.exists(path):
        try:
            series, _ = load_group(path)
        except Exception:
            series = {}
    series[case] = (t_axis, C)
    save_group(series, directory, "corrmat_tempo.npz",
               identifier = r"$\mathcal{C}(t)$",
               branch = BASIS, component = BASIS, compress = True)
    print(f"[tempo] {name}: wrote {os.path.join(directory, 'corrmat_tempo.npz')}"
          f" total_wall={time.perf_counter()-t0:.2f}s", flush = True)
    return t_axis, C


def _run_single_column(params, settings, column, out_path):
    model = settings["model"]
    dt, n_steps = settings["dt"], settings["n_steps"]
    eta = bath_coefficients(model, dt, settings["memory_eff"], model.lambd,
                            model.wC, model.beta,
                            wmax_factor = settings["wmax_factor"],
                            n_omega = settings["n_omega"])
    rho0 = basis_list[int(column)].conj().T
    task = (int(column), model, rho0, dt, n_steps, eta,
            settings["memory_eff"], settings["eps"], settings["chi_max"],
            settings["compress_sweeps"], False)
    k, rho, wall, mbond, disc, terr = _column_job(task)
    ensure_dir(os.path.dirname(os.path.abspath(out_path)))
    np.savez_compressed(out_path, rho = rho, wall = np.array(wall),
                        max_bond = np.array(mbond), discard = np.array(disc),
                        trace_err = np.array(terr))
    return k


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
                    help = "parallel basis columns via child processes "
                         "(default: config Tempo_nproc or 1)")
    ap.add_argument("-case", nargs = "+", default = None,
                    help = "bath case(s): qhm (quantum harmonic) or chm "
                         "(classical harmonic)")
    ap.add_argument("-progress", action = "store_true")
    ap.add_argument("-version", "--version", dest = "version",
                    action = "store_true")
    # internal self-spawn worker options
    ap.add_argument("-column", type = int, default = None,
                    help = argparse.SUPPRESS)
    ap.add_argument("-column-out", type = str, default = None,
                    help = argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.version:
        print(version_string("tempo"))
        return 0
    specs = args.prefix or RUNLIST
    resolved = resolve_configs(specs, args.config_dir)
    if args.column is not None:
        name, path = resolved[0]
        params = load_config(path, args.config_dir)
        cases = args.case or params.get("Tempo_cases", ["qhm"])
        settings = _resolve_settings(params, dt = args.dt, tf = args.tf,
                                     eps = args.eps, chi_max = args.chi_max,
                                     memory = args.memory,
                                     n_omega = args.nomega, n_tau = args.ntau,
                                     compress_sweeps = args.sweeps,
                                     nproc = 1, case = cases[0])
        _run_single_column(params, settings, args.column, args.column_out)
        return 0
    for name, path in resolved:
        params = load_config(path, args.config_dir)
        cases = args.case or params.get("Tempo_cases", ["qhm"])
        for case in cases:
            run_prefix(name, params, outdir = args.outdir, dt = args.dt,
                       tf = args.tf, eps = args.eps, chi_max = args.chi_max,
                       memory = args.memory, n_omega = args.nomega,
                       n_tau = args.ntau, compress_sweeps = args.sweeps,
                       progress = args.progress, nproc = args.nproc,
                       case = case)
    return 0


if __name__ == "__main__":
    sys.exit(main())
# %%
