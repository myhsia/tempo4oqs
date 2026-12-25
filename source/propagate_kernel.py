# %%
"""Propagate the GQME from a fitted memory kernel to long times.

Run from ``./source``::

    python propagate_kernel.py \
        -kernel output/data/A-base_line_refined4/kernel_tempo.npz \
        -prefix A-base_line -tf 32 -step 0.02 \
        -outdir output/data/A-base_line_refined4 \
        -ref-data ../../mkct4oqs/source/output/data

Reads a ``kernel_*.npz`` fitted by ``memkernel.py``/``compare_kernels.py``,
marches the GQME with the trapezoidal solver in
``tempo_core.kernel.solve_gqme_kernel`` and writes ``corrmat_from_kernel.npz``
in the grouped schema.  With ``-ref-data`` it also prints the Frobenius error of
the propagated C(t) against the stored HEOM archive.
"""
import argparse
import os
import sys

import numpy as np

sys.pycache_prefix = os.path.abspath("./output/pycache")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "library"))

from fsutils import load_config, save_group, ensure_dir
from corrmat import BASIS
from tempo_core.model import SpinBoson
from tempo_core.kernel import solve_gqme_kernel
from tempo_core.model import basis_operators


def main(argv = None):
    ap = argparse.ArgumentParser(description = "March the GQME from fitted K.")
    ap.add_argument("-kernel", type = str, required = True)
    ap.add_argument("-prefix", type = str, default = "A-base_line")
    ap.add_argument("-tf", type = float, default = 32.0)
    ap.add_argument("-step", type = float, default = 0.02,
                    help = "fine integration step h")
    ap.add_argument("-outdir", type = str, required = True)
    ap.add_argument("-ref-data", type = str, default = None)
    args = ap.parse_args(argv)
    params = load_config(args.prefix)
    model = SpinBoson(epsilon = float(params["epsilon"]),
                      Delta = float(params["Delta"]),
                      beta = float(params["beta"]),
                      lambd = float(params["lambd"]),
                      wC = float(params["wC"]),
                      quadratic = bool(params.get("quadratic", False)))
    with np.load(args.kernel) as f:
        knots = f["knots"].copy()
        coefs = f["coefs"].copy()
        Om = f["Omega"].copy()
    t, C = solve_gqme_kernel(knots, coefs, Om, args.tf, h = args.step)
    # C is the channel matrix (C_{j k} with diagonal initial I); the stored
    # corrmat convention is identical (C(0)=I, axes = basis operators).
    ensure_dir(args.outdir)
    path = os.path.join(args.outdir, "corrmat_from_kernel.npz")
    save_group({"qhm": (t, C)}, args.outdir, "corrmat_from_kernel.npz",
               identifier = r"$\mathcal{C}(t)$", branch = BASIS,
               component = BASIS, compress = True)
    print(f"[propagate] {args.prefix}: tf={args.tf} step={args.step} "
          f"nt={len(t)} -> {path}", flush = True)
    if args.ref_data:
        ref = os.path.join(args.ref_data, args.prefix, "corrmat_heom.npz")
        with np.load(ref) as f:
            tr, Cr = f["t_qhm"].copy(), f["qhm"].copy()
        Ch = np.zeros_like(C)
        for i in range(4):
            for j in range(4):
                Ch[:, i, j] = (np.interp(t, tr, Cr[:, i, j].real) +
                               1j * np.interp(t, tr, Cr[:, i, j].imag))
        rel = np.linalg.norm(C - Ch) / np.linalg.norm(Ch)
        mx = float(np.max(np.abs(C - Ch)))
        print(f"[propagate] C_from_kernel vs HEOM rel_F={rel*100:.3f}% "
              f"max_abs={mx:.3e}", flush = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
# %%
