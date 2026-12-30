# %%
"""Time-local generator L_TCL(t) = dC/dt C^{-1} from a corrmat archive.

Run from ``./source``::

    python tcl_generator.py -prefix A-base_line \
        -input output/data/A-base_line_refined4/corrmat_tempo.npz \
        -outdir output/data/A-base_line_refined4

Writes ``tcl_<method>.npz`` with ``t``, ``L`` (nt, 4, 4), the spline
derivative ``dC``, singular values and condition numbers of C(t), and the
relative reconstruction residual ``|dC - L C| / |dC|``.  A guarded SVD inverse
records singular points rather than hiding them.
"""
import argparse
import os
import sys

import numpy as np

sys.pycache_prefix = os.path.abspath("./output/pycache")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "library"))

from scipy.interpolate import CubicSpline

from fsutils import ensure_dir
from tempo_core.kernel import time_local_generator
from memkernel import load_archive


def main(argv = None):
    ap = argparse.ArgumentParser(description = "Extract L_TCL(t) from C(t).")
    ap.add_argument("-prefix", type = str, default = "A-base_line")
    ap.add_argument("-method", type = str, default = "tempo")
    ap.add_argument("-case", type = str, default = "qhm")
    ap.add_argument("-input", type = str, required = True)
    ap.add_argument("-outdir", type = str, required = True)
    ap.add_argument("-rcond", type = float, default = 1e-10)
    args = ap.parse_args(argv)
    t, C = load_archive(args.input, case = args.case)
    spl = CubicSpline(t, C.astype(np.complex128), axis = 0)
    dC = spl(t, 1)
    L, smin, cond, singular = time_local_generator(t, C, rcond = args.rcond)
    ensure_dir(args.outdir)
    tag = args.case.replace("*", "star")
    prefix_tag = "" if args.case == "qhm" else tag + "_"
    path = os.path.join(args.outdir, "tcl_" + prefix_tag + args.method + ".npz")
    np.savez_compressed(path, t = t, L = L, dC = dC,
                        sv_min = smin, condition = cond,
                        singular = singular)
    rec = float(np.linalg.norm(dC - L @ C) / max(np.linalg.norm(dC), 1e-300))
    print(f"[tcl] {args.prefix} {args.case}: nt={len(t)} singular_points={singular} "
          f"min_sv={np.min(smin):.3e} max_cond={np.max(cond):.3e} "
          f"reconstruction_rel={rec:.3e} -> {path}", flush = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
# %%
