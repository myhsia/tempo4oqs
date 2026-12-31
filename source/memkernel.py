# %%
"""Memory-kernel driver: fit K(t) from a sampled basis correlation matrix.

Run from ``./source``::

    python memkernel.py -prefix A-base_line -method tempo
    python memkernel.py -prefix A-base_line -method heom \
        -input ../../mkct4oqs/source/output/data/A-base_line/corrmat_heom.npz \
        -dt-out 0.05 -knot-spacing 0.2
    python memkernel.py -prefix A-base_line -method bary \
        -input ../../mkct4oqs/source/output/data/A-base_line/corrmat_bary.npz \
        -dt-out 0.05

It writes ``output/data/<prefix>/kernel_<method>.npz`` with the time axis
``t``, the fitted kernel ``K`` (nt, 4, 4), the frequency matrix ``Omega``
(4, 4), ``K0``, the B-spline ``knots``/``coefs`` and the integrated-equation
relative residual.
"""
import argparse
import os
import sys

import numpy as np

sys.pycache_prefix = os.path.abspath("./output/pycache")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "library"))

from scipy.interpolate import CubicSpline

from fsutils import load_config, ensure_dir, parse_xlims
from tempo_core.model import SpinBoson
from tempo_core.influence import alpha_values, omega_grid, bath_alpha0
from tempo_core.kernel import (kernel_initial, fit_kernel_from_corrmat)


def resample(t, C, dt_out, tf = None):
    t = np.asarray(t, float)
    C = np.asarray(C, complex)
    if tf is None:
        tf = float(t[-1])
    n = int(round(tf / dt_out))
    t_new = np.arange(n + 1, dtype = float) * dt_out
    out = np.zeros((n + 1,) + C.shape[1:], dtype = np.complex128)
    for idx in np.ndindex(C.shape[1:]):
        y = C[(slice(None),) + idx]
        out[(slice(None),) + idx] = CubicSpline(t, y.real)(t_new) + \
            1j * CubicSpline(t, y.imag)(t_new)
    return t_new, out


def load_archive(path, case = "qhm"):
    with np.load(path) as f:
        return f["t_" + case].copy(), f[case].copy()


def build_model(params, case = "qhm"):
    if case not in ("qhm", "chm", "qah", "cah", "qah*", "cah*"):
        raise NotImplementedError(f"kernel case {case!r} not implemented")
    if bool(params.get("quadratic", False)):
        from tempo_core.quadratic import QuadraticSpinBoson
        return QuadraticSpinBoson(
            epsilon = float(params["epsilon"]),
            Delta = float(params["Delta"]),
            beta = float(params["beta"]),
            lambd = float(params["lambd"]),
            wC = float(params["wC"]),
            theta_B = float(params.get("theta_B", 1.33)),
            wB = float(params.get("wB", 1.0)))
    classical = case in ("chm", "cah", "cah*")
    exact_quartic = case in ("qah", "cah")
    anharmon = 0.0
    if case in ("qah", "cah", "qah*", "cah*"):
        anharmon = (float(params.get("anharmon", 0.4)) *
                    np.sqrt(7.0 / 6.0))
    return SpinBoson(epsilon = float(params["epsilon"]),
                     Delta = float(params["Delta"]),
                     beta = float(params["beta"]),
                     lambd = float(params["lambd"]),
                     wC = float(params["wC"]),
                     quadratic = bool(params.get("quadratic", False)),
                     classical = classical,
                     anharmon = anharmon,
                     exact_quartic = exact_quartic)


def kernel_operators(params, model, case = "qhm"):
    """Return ``(Omega, K0)`` for the GQME kernel fit of ``case``.

    For the linear-quadratic QSBM the frequency matrix includes the bath
    mean-field ``a0 + a2 <q^2>`` shift (matching the mkct4oqs linear-quadratic
    moment ``Omega_1 / scale``); its initial kernel is fitted freely (``K0 =
    None``) because the nonlinear interaction mixes mean-field and fluctuation
    terms at ``t = 0``.
    """
    if bool(params.get("quadratic", False)) and case != "qhm":
        from tempo_core.exact_quartic import exact_quartic_alpha0
        if case == "chm":
            alpha0 = 2.0 * model.lambd / model.beta
        else:
            a = (float(params.get("anharmon", 0.4)) * np.sqrt(7.0 / 6.0))
            alpha0 = exact_quartic_alpha0(model.lambd, model.wC, model.beta,
                                          a, classical = (case == "cah"))
    else:
        alpha0 = bath_alpha0(model, model.lambd, model.wC, model.beta)
    if bool(params.get("quadratic", False)):
        from tempo_core.model import basis_operators
        H_eff = model.H_S + model.V * (model.a0 + model.a2 * alpha0)
        basis = basis_operators(model.H_S.shape[0])
        D = len(basis)
        Omega = np.zeros((D, D), dtype = np.complex128)
        for j, phi in enumerate(basis):
            comm = H_eff @ phi - phi @ H_eff
            for i, psi in enumerate(basis):
                Omega[i, j] = np.trace(psi.conj().T @ (1j * comm))
        return Omega, None
    return model.system_liouvillian(), kernel_initial(model, alpha0)


def extract(prefix, method = "tempo", input_path = None, dt_out = None, tf = None,
            outdir = None, knot_spacing = 0.25, fit_tf = None,
            case = "qhm"):
    params = load_config(prefix)
    model = build_model(params, case)
    if input_path is None:
        input_path = "./output/data/" + prefix + "/corrmat_" + method + ".npz"
    t, C = load_archive(input_path, case = case)
    if dt_out is not None:
        if tf is None:
            tf = (float(parse_xlims(params["xlims_calc"], reorder = True)[0][1])
                  if method in ("heom", "bary", "pade") else float(t[-1]))
        t, C = resample(t, C, float(dt_out), tf = tf)
    elif tf is not None and t[-1] > tf + 1e-12:
        mask = t <= tf + 1e-12
        t, C = t[mask], C[mask]
    if fit_tf is None and method in ("heom", "bary", "pade"):
        fit_tf = float(parse_xlims(params["xlims_calc"], reorder = True)[0][1])
    alpha0 = bath_alpha0(model, model.lambd, model.wC, model.beta)
    Omega, K0 = kernel_operators(params, model, case)
    t_eval, K, knots, coefs, residual = fit_kernel_from_corrmat(
        t, C, Omega, K0, knot_spacing = knot_spacing, t_eval = t,
        t_fit = fit_tf)
    if K0 is None:
        K0 = coefs[:, :, 0].copy()
    directory = outdir if outdir is not None else \
        "./output/data/" + prefix
    ensure_dir(directory)
    tag = case.replace("*", "star")
    prefix_tag = "" if case == "qhm" else tag + "_"
    path = os.path.join(directory, "kernel_" + prefix_tag + method + ".npz")
    np.savez_compressed(path, t = t_eval, K = K, Omega = Omega, K0 = K0,
                        knots = knots, coefs = coefs,
                        residual = np.array(residual),
                        dt = np.array(float(t[1] - t[0])),
                        branch = np.asarray(["00", "01", "10", "11"]),
                        component = np.asarray(["00", "01", "10", "11"]))
    print(f"[kernel] {prefix} {method} {case}: nt={len(t_eval)} "
          f"dt={t[1]-t[0]:g} fit_tf={knots[-1]:g} knots={len(knots)} "
          f"residual={residual:.3e} |K(0)|={np.linalg.norm(K[0]):.4g} "
          f"|K(fit_tf)|={np.linalg.norm(K[K.shape[0]-1]):.4g} -> {path}",
          flush = True)
    return t_eval, K, Omega, residual


def main(argv = None):
    ap = argparse.ArgumentParser(description = "Fit the GQME memory kernel.")
    ap.add_argument("-prefix", type = str, default = "A-base_line")
    ap.add_argument("-config-dir", type = str, default = None)
    ap.add_argument("-case", type = str, default = "qhm",
                    choices = ("qhm", "chm", "qah", "cah", "qah*", "cah*"))
    ap.add_argument("-method", type = str, default = "tempo",
                    choices = ("tempo", "heom", "bary", "pade"))
    ap.add_argument("-input", type = str, default = None,
                    help = "explicit corrmat archive path")
    ap.add_argument("-dt-out", type = float, default = None,
                    help = "resample the archive to this uniform step first")
    ap.add_argument("-tf", type = float, default = None)
    ap.add_argument("-fit-tf", type = float, default = None,
                    help = "fit the kernel only up to this time")
    ap.add_argument("-knot-spacing", type = float, default = 0.25)
    ap.add_argument("-outdir", type = str, default = None)
    args = ap.parse_args(argv)
    extract(args.prefix, method = args.method, input_path = args.input,
            dt_out = args.dt_out, tf = args.tf, outdir = args.outdir,
            knot_spacing = args.knot_spacing, fit_tf = args.fit_tf,
            case = args.case)
    return 0


if __name__ == "__main__":
    sys.exit(main())
# %%
