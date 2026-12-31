# %%
"""PT-TEMPO driver: build the influence-functional MPS once and contract it.

Run from ``./source``::

    python pt_tempo.py -prefix T-smoke -outdir output/smoke_pt
    python pt_tempo.py -prefix A-base_line -tf 2 \
        -outdir output/data/A-base_line_pt -save-process

The output is ``corrmat_tempo.npz`` in the same grouped schema as ``tempo.py``.
The bath influence MPS is independent of the system Hamiltonian and initial
state, so all four basis columns are contracted from a single bath evolution.
``-save-process`` additionally stores all influence-MPS site tensors in
``influence_mps_tempo.npz``.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.pycache_prefix = os.path.abspath("./output/pycache")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "library"))

from fsutils import (load_config, parse_xlims, resolve_configs, save_group,
                     load_group, ensure_dir)
from paths import version_string
from corrmat import BASIS, basis_list
from tempo import RUNLIST, build_model, _get
from tempo_core.influence import bath_coefficients, default_omega_nodes
from tempo_core.influence_mps import corrmat_stream


def run_prefix(name, params, outdir = None, dt = None, tf = None, eps = None,
               chi_max = None, n_omega = None, n_tau = None,
               wmax_factor = None, compress_sweeps = None,
               save_process = False, progress = False, case = "qhm"):
    model = build_model(params, case)
    if dt is None:
        dt = float(_get(params, "Tempo_dt", 0.05))
    if tf is None:
        tf = float(parse_xlims(params["xlims_calc"], reorder = True)[0][1])
    if eps is None:
        eps = float(_get(params, "Tempo_eps", 1e-8))
    if chi_max is None:
        chi_max = params.get("Tempo_chi_max", 32)
    if n_omega is None:
        value = params.get("Tempo_nomega", None)
        n_omega = None if value is None else int(value)
    if n_tau is None:
        n_tau = int(_get(params, "Tempo_ntau", 24))
    if wmax_factor is None:
        wmax_factor = float(_get(params, "Tempo_wmax_factor", 50.0))
    if compress_sweeps is None:
        compress_sweeps = int(_get(params, "Tempo_sweeps", 2))
    n_steps = int(round(tf / dt))
    if n_steps <= 0 or abs(n_steps * dt - tf) > 1e-9 * max(1.0, abs(tf)):
        raise ValueError(f"tf={tf} is not a positive multiple of dt={dt}")
    if n_omega is None:
        if case in ("qah", "cah"):
            n_omega = int(_get(params, "Tempo_exact_nomega", 512))
        else:
            n_omega = default_omega_nodes(dt, n_steps, model.wC,
                                          wmax_factor)
    t0 = time.perf_counter()
    eta = bath_coefficients(model, dt, n_steps, model.lambd, model.wC,
                            model.beta, wmax_factor = wmax_factor,
                            n_omega = n_omega)
    print(f"[pt-tempo] {name} {case}: dt={dt} n_steps={n_steps} tf={tf} "
          f"eps={eps} chi_max={chi_max} n_omega={n_omega} n_tau={n_tau}",
          flush = True)
    rho0_list = [phi.conj().T for phi in basis_list]
    t_axis, C, eng = corrmat_stream(
        model, dt, n_steps, rho0_list, eta = eta, eps = eps,
        chi_max = chi_max, compress_sweeps = compress_sweeps,
        progress = progress)
    directory = outdir if outdir is not None else "./output/data/" + name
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
    if save_process:
        ensure_dir(directory)
        path = os.path.join(directory, "influence_mps_tempo.npz")
        eng.save(path)
        print(f"[pt-tempo] {name}: wrote {path}", flush = True)
    print(f"[pt-tempo] {name}: influence MPS max_bond="
          f"{max(eng.bonds) if eng.bonds else 1} "
          f"discard_max={max(eng.discards) if eng.discards else 0.0:.2e} "
          f"total_wall={time.perf_counter()-t0:.2f}s", flush = True)
    return t_axis, C


def main(argv = None):
    ap = argparse.ArgumentParser(description = "PT-TEMPO influence-MPS driver.")
    ap.add_argument("-prefix", nargs = "+", default = None)
    ap.add_argument("-config-dir", type = str, default = None)
    ap.add_argument("-outdir", type = str, default = None)
    ap.add_argument("-dt", type = float, default = None)
    ap.add_argument("-tf", type = float, default = None)
    ap.add_argument("-eps", type = float, default = None)
    ap.add_argument("-chi-max", type = int, default = None)
    ap.add_argument("-nomega", type = int, default = None)
    ap.add_argument("-ntau", type = int, default = None)
    ap.add_argument("-sweeps", type = int, default = None)
    ap.add_argument("-case", nargs = "+", default = None)
    ap.add_argument("-save-process", action = "store_true")
    ap.add_argument("-progress", action = "store_true")
    ap.add_argument("-version", "--version", dest = "version",
                    action = "store_true")
    args = ap.parse_args(argv)
    if args.version:
        print(version_string("pt_tempo"))
        return 0
    specs = args.prefix or RUNLIST
    for name, path in resolve_configs(specs, args.config_dir):
        params = load_config(path, args.config_dir)
        cases = args.case or params.get("Tempo_cases", ["qhm"])
        for case in cases:
            run_prefix(name, params, outdir = args.outdir, dt = args.dt,
                       tf = args.tf, eps = args.eps, chi_max = args.chi_max,
                       n_omega = args.nomega, n_tau = args.ntau,
                       compress_sweeps = args.sweeps,
                       save_process = args.save_process,
                       progress = args.progress, case = case)
    return 0


if __name__ == "__main__":
    sys.exit(main())
# %%
