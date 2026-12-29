# %%
"""Local helper: extract the mkct4oqs barycentric memory kernel as a file.

This is NOT imported by the frozen tempo driver or by CI.  It runs in a local
checkout where the sibling ``mkct4oqs`` repository and its production archives
exist::

    python source/tools/mkct_kernel.py \
        -prefix A-base_line \
        -mkct-root ../../mkct4oqs \
        -out /tmp/kernel_mkct.npz \
        -tf 2.0 -dt 0.05

It uses the same decompositon as ``mkct4oqs/source/mkct.py -method bary``:
the stored ``moments.block_sp.mat.npz`` -> shared barycentric fraction ->
``MKCT_solver`` (time-domain march), then saves ``t`` and ``K`` (so
``compare_kernels.py -mkct-kernel`` can read it).
"""
import argparse
import os
import sys

import numpy as np
import yaml

sys.pycache_prefix = os.path.abspath("./output/pycache")


def main(argv = None):
    ap = argparse.ArgumentParser(description = "Extract mkct4oqs barycentric K.")
    ap.add_argument("-prefix", type = str, default = "A-base_line")
    ap.add_argument("-mkct-root", type = str, required = True)
    ap.add_argument("-out", type = str, required = True)
    ap.add_argument("-tf", type = float, default = 2.0)
    ap.add_argument("-dt", type = float, default = 0.05)
    args = ap.parse_args(argv)
    root = os.path.abspath(args.mkct_root)
    sys.path.insert(0, os.path.join(root, "source", "library"))
    from fsutils import load_moments, moments_filename, load_config
    from mkct_pade.mkct_solver import MKCT_solver
    from mkct_rational.baryfit import fraction_from_moments
    from mkct_rational.engine import KernelConvolution
    params = load_config(os.path.join(root, "source", "config",
                                      args.prefix + ".yaml"))
    data = os.path.join(root, "source", "output", "data", args.prefix)
    moments = load_moments(os.path.join(
        data, moments_filename("block_sp", "matrix")))["qhm"]
    nmax = params.get("Bary_nmax")
    if nmax is not None:
        moments = moments[:int(nmax)]
    scale = params["scale"]
    degree = params.get("Bary_degree", 14)
    frac = fraction_from_moments(moments, rescale = scale,
                                 tau_ref = args.tf / scale, degree = degree)
    solver = MKCT_solver.init(moments, rescale = scale,
                              engine = KernelConvolution(frac))
    t, C = solver.solve_pade(tf = 20 * args.tf, tfout = args.tf,
                             dt = args.dt, kernel_order = 1,
                             pade_order = solver.max_pade_order(1),
                             conv_domain = "time", rtol = 1e-8)
    K = np.asarray(solver.K1t)
    np.savez_compressed(args.out, t = np.asarray(solver.t), K = K,
                        Omega = np.asarray(moments[0] / scale))
    print(f"[mkct-kernel] {args.prefix}: K shape {K.shape} "
          f"-> {args.out}", flush = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
# %%
