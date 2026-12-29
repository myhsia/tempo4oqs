# %%
"""Compare TEMPO, HEOM and (optional) MKCT memory kernels on one grid.

Run from ``./source``::

    python compare_kernels.py -prefix A-base_line \
        -tempo output/data/A-base_line_refined/corrmat_tempo.npz \
        -ref-data ../../mkct4oqs/source/output/data \
        -mkct-kernel /tmp/kernel_mkct.npz \
        -dt-out 0.05 -fit-tf 2.0 -knot-spacing 0.2 \
        -outdir output/data/A-base_line_refined

Writes fitted ``kernel_tempo.npz`` / ``kernel_heom.npz`` and a short JSON + text
report with the global Frobenius errors.  If ``-mkct-kernel`` is present it is
compared directly; ``source/tools/mkct_kernel.py`` can generate that local file
from an mkct4oqs checkout.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.pycache_prefix = os.path.abspath("./output/pycache")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "library"))

from scipy.interpolate import CubicSpline

from fsutils import load_config, ensure_dir
from tempo_core.model import SpinBoson
from tempo_core.influence import alpha_values, omega_grid
from tempo_core.kernel import kernel_initial, fit_kernel_from_corrmat
from memkernel import resample, load_archive, build_model


def _interp_C(t_src, C_src, t_dst):
    out = np.zeros((len(t_dst),) + C_src.shape[1:], dtype = np.complex128)
    for idx in np.ndindex(C_src.shape[1:]):
        y = C_src[(slice(None),) + idx]
        out[(slice(None),) + idx] = (CubicSpline(t_src, y.real)(t_dst) +
                                     1j * CubicSpline(t_src, y.imag)(t_dst))
    return out


def _fit(t, C, model, K0, Omega, knot_spacing = 0.25, fit_tf = None):
    return fit_kernel_from_corrmat(t, C, Omega, K0,
                                   knot_spacing = knot_spacing,
                                   t_eval = t, t_fit = fit_tf)


def _save_kernel(path, t, K, Omega, K0, knots, coefs, residual):
    np.savez_compressed(path, t = t, K = K, Omega = Omega, K0 = K0,
                        knots = knots, coefs = coefs,
                        residual = np.array(residual),
                        branch = np.asarray(["00", "01", "10", "11"]),
                        component = np.asarray(["00", "01", "10", "11"]))


def main(argv = None):
    ap = argparse.ArgumentParser(description = "Compare TEMPO/HEOM/MKCT kernels.")
    ap.add_argument("-prefix", type = str, default = "A-base_line")
    ap.add_argument("-tempo", type = str, required = True,
                    help = "TEMPO corrmat archive")
    ap.add_argument("-ref-data", type = str,
                    default = "../../mkct4oqs/source/output/data")
    ap.add_argument("-mkct-kernel", type = str, default = None,
                    help = "optional kernel_mkct.npz (t, K)")
    ap.add_argument("-dt-out", type = float, default = 0.05)
    ap.add_argument("-fit-tf", type = float, default = 2.0)
    ap.add_argument("-knot-spacing", type = float, default = 0.25)
    ap.add_argument("-outdir", type = str, default = None)
    args = ap.parse_args(argv)

    params = load_config(args.prefix)
    model = build_model(params)
    outdir = args.outdir or ("./output/data/" + args.prefix)
    ensure_dir(outdir)

    t_t, C_t = load_archive(args.tempo)
    ref_path = os.path.join(args.ref_data, args.prefix, "corrmat_heom.npz")
    t_r, C_r = load_archive(ref_path)
    tf_full = min(float(t_t[-1]), float(t_r[-1]))
    tf = min(tf_full, float(args.fit_tf))
    # C error is scored over the full common window; the kernel fit uses fit_tf
    mask_full = t_t <= tf_full + 1e-12
    t_cw = t_t[mask_full]
    C_cw = C_t[mask_full]
    C_ref_full = _interp_C(t_r, C_r, t_cw)
    dC = np.linalg.norm(C_cw - C_ref_full) / np.linalg.norm(C_ref_full)
    maxC = float(np.max(np.abs(C_cw - C_ref_full)))
    # common coarse grid at dt_out for the kernel fit
    t_k, Ck = resample(t_t, C_t, args.dt_out, tf = tf)
    _, Crk = resample(t_r, C_r, args.dt_out, tf = tf)

    om, wt = omega_grid(model.lambd, model.wC, model.beta, n_nodes = 1024)
    a0 = alpha_values([0.0], model.lambd, model.wC, model.beta, om, wt)[0]
    Omega = model.system_liouvillian()
    K0 = kernel_initial(model, a0)

    print(f"[compare] {args.prefix} C vs HEOM: rel_F={dC*100:.3f}% "
          f"max_abs={maxC:.3e} window=[0,{tf_full:g}]", flush = True)

    _, Kt, kt, ct, rest = _fit(t_k, Ck, model, K0, Omega,
                               args.knot_spacing, tf)
    _, Kh, kh, ch, resh = _fit(t_k, Crk, model, K0, Omega,
                               args.knot_spacing, tf)
    _save_kernel(os.path.join(outdir, "kernel_tempo.npz"), t_k, Kt,
                 Omega, K0, kt, ct, rest)
    _save_kernel(os.path.join(outdir, "kernel_heom.npz"), t_k, Kh,
                 Omega, K0, kh, ch, resh)
    dK = np.linalg.norm(Kt - Kh) / np.linalg.norm(Kh)
    print(f"[compare] K_tempo vs K_HEOM: rel_F={dK*100:.3f}% "
          f"(residuals {rest:.2e}/{resh:.2e})", flush = True)

    report = {
        "prefix": args.prefix,
        "window": [0.0, tf_full],
        "fit_window": [0.0, tf],
        "dt_out": args.dt_out,
        "knot_spacing": args.knot_spacing,
        "C_tempo_vs_heom_rel_F": float(dC),
        "C_tempo_vs_heom_max_abs": maxC,
        "K_tempo_vs_heom_rel_F": float(dK),
        "K_tempo_fit_residual": float(rest),
        "K_heom_fit_residual": float(resh),
    }

    if args.mkct_kernel and os.path.exists(args.mkct_kernel):
        with np.load(args.mkct_kernel) as f:
            t_m, K_m = f["t"].copy(), f["K"].copy()
        mask = t_m <= tf + 1e-12
        tm, Km = t_m[mask], K_m[mask]
        # interpolate the MKCT kernel onto the fit grid
        Kmi = np.zeros_like(Km)
        for i in range(4):
            for j in range(4):
                Kmi[:, i, j] = (CubicSpline(tm, Km[:, i, j].real)(t_k) +
                                1j * CubicSpline(tm, Km[:, i, j].imag)(t_k))
        dkm = np.linalg.norm(Kt - Kmi) / np.linalg.norm(Kmi)
        dhm = np.linalg.norm(Kh - Kmi) / np.linalg.norm(Kmi)
        report["K_tempo_vs_mkct_rel_F"] = float(dkm)
        report["K_heom_vs_mkct_rel_F"] = float(dhm)
        print(f"[compare] K_tempo vs K_MKCT: rel_F={dkm*100:.3f}% "
              f"K_HEOM vs K_MKCT: rel_F={dhm*100:.3f}%", flush = True)

    with open(os.path.join(outdir, "kernel_compare.json"), "w") as f:
        json.dump(report, f, indent = 2, sort_keys = True)
    with open(os.path.join(outdir, "kernel_compare.txt"), "w") as f:
        for k, v in sorted(report.items()):
            f.write(f"{k}: {v}\n")
    print(f"[compare] wrote {os.path.join(outdir, 'kernel_compare.json')}",
          flush = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
# %%
