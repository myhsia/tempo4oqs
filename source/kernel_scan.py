# %%
"""Scan the integrated-GQME kernel fit (fit window x B-spline knot spacing).

Run from ``./source``::

    python kernel_scan.py -prefix A-base_line \
        -tempo output/data/A-base_line_refined4/corrmat_tempo.npz \
        -fit-tfs 2 4 -knots 0.1 0.15 0.2 0.25 0.33 0.5 \
        -outdir output/data/A_base_line_refined4

Fits both the TEMPO C(t) and the stored HEOM C(t) resampled onto the same
grid and reports the Frobenius difference between the fitted kernels, plus the
integrated-equation residual of each.  Writes ``kernel_scan.json`` and
``kernel_scan.md``.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.pycache_prefix = os.path.abspath("./output/pycache")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "library"))

from fsutils import load_config, ensure_dir
from tempo_core.model import SpinBoson
from tempo_core.influence import alpha_values, omega_grid
from tempo_core.kernel import (kernel_initial, fit_kernel_from_corrmat,
                               solve_gqme_kernel)
from memkernel import resample, load_archive, build_model


def main(argv = None):
    ap = argparse.ArgumentParser(description = "Scan kernel-fit settings.")
    ap.add_argument("-prefix", type = str, default = "A-base_line")
    ap.add_argument("-tempo", type = str, required = True)
    ap.add_argument("-ref-data", type = str,
                    default = "../../mkct4oqs/source/output/data")
    ap.add_argument("-fit-tfs", nargs = "+", type = float,
                    default = [2.0, 4.0])
    ap.add_argument("-knots", nargs = "+", type = float,
                    default = [0.1, 0.15, 0.2, 0.25, 0.33, 0.5])
    ap.add_argument("-prop-tf", type = float, default = None,
                    help = "also propagate the fitted kernel to this time and "
                         "score C vs HEOM")
    ap.add_argument("-prop-step", type = float, default = 0.02)
    ap.add_argument("-outdir", type = str, required = True)
    args = ap.parse_args(argv)
    params = load_config(args.prefix)
    model = build_model(params)
    Om = model.system_liouvillian()
    om, wt = omega_grid(model.lambd, model.wC, model.beta, n_nodes = 1024)
    a0 = alpha_values([0.0], model.lambd, model.wC, model.beta, om, wt)[0]
    K0 = kernel_initial(model, a0)
    t_t, C_t = load_archive(args.tempo)
    t_r, C_r = load_archive(os.path.join(args.ref_data, args.prefix,
                                         "corrmat_heom.npz"))
    dt = float(t_t[1] - t_t[0])
    tf_max = min(float(t_t[-1]), float(t_r[-1]))
    t_rg, C_rg = resample(t_r, C_r, dt, tf = tf_max)
    rows = []
    for fit_tf in args.fit_tfs:
        if fit_tf > tf_max + 1e-9:
            continue
        mask = t_t <= fit_tf + 1e-9
        for h in args.knots:
            try:
                _, Kt, kt, ct, rest = fit_kernel_from_corrmat(
                    t_t, C_t, Om, K0, knot_spacing = h, t_eval = t_t,
                    t_fit = fit_tf)
                _, Kh, _, _, resh = fit_kernel_from_corrmat(
                    t_rg, C_rg, Om, K0, knot_spacing = h, t_eval = t_t,
                    t_fit = fit_tf)
            except Exception as exc:
                rows.append(dict(fit_tf = fit_tf, h = h, error = str(exc)))
                continue
            rel = float(np.linalg.norm(Kt[mask] - Kh[mask]) /
                        np.linalg.norm(Kh[mask]))
            row = dict(fit_tf = fit_tf, h = h, rel_K = rel,
                       residual_tempo = float(rest),
                       residual_heom = float(resh))
            if args.prop_tf is not None:
                tp, Cp = solve_gqme_kernel(kt, ct, Om, args.prop_tf,
                                           h = args.prop_step)
                Ch = np.zeros_like(Cp)
                for i in range(4):
                    for j in range(4):
                        Ch[:, i, j] = (np.interp(tp, t_r, C_r[:, i, j].real) +
                                       1j * np.interp(tp, t_r, C_r[:, i, j].imag))
                row["C_prop_rel"] = float(np.linalg.norm(Cp - Ch) /
                                          np.linalg.norm(Ch))
            rows.append(row)
            extra = (f" C_prop={row['C_prop_rel']*100:.3f}%"
                     if "C_prop_rel" in row else "")
            print(f"[scan] {args.prefix} fit_tf={fit_tf} h={h} "
                  f"K_rel={rel*100:.3f}% res={rest:.2e}/{resh:.2e}{extra}",
                  flush = True)
    ensure_dir(args.outdir)
    with open(os.path.join(args.outdir, "kernel_scan.json"), "w") as f:
        json.dump(rows, f, indent = 2, sort_keys = True)
    with open(os.path.join(args.outdir, "kernel_scan.md"), "w") as f:
        f.write(f"# Kernel fit scan: {args.prefix}\n\n")
        f.write("| fit_tf | knot h | K rel vs HEOM (%) | C_prop rel (%) | res tempo | res HEOM |\n")
        f.write("|---:|---:|---:|---:|---:|---:|\n")
        for r in rows:
            if "error" in r:
                f.write(f"| {r['fit_tf']} | {r['h']} | error: {r['error']} | | | |\n")
            else:
                cp = (f"{r['C_prop_rel']*100:.3f}"
                      if "C_prop_rel" in r else "")
                f.write(f"| {r['fit_tf']:g} | {r['h']:g} | "
                        f"{r['rel_K']*100:.3f} | {cp} | "
                        f"{r['residual_tempo']:.2e} | "
                        f"{r['residual_heom']:.2e} |\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
# %%
