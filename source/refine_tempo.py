# %%
"""Richardson-extrapolate TEMPO correlation archives in time step.

The centred-strip TEMPO discretisation converges first order in dt, so for
archives at matching dt and dt/2 on the same final time:

    C_refined(t) = 2 C_{dt/2}(t) - C_dt(t)

further halving can be combined with the standard Richardson weights.  The
output is a normal grouped corrmat archive that memkernel.py and
check_tempo.py consume directly.

Usage (from ``./source``)::

    python refine_tempo.py \
        -coarse output/data/A-base_line_025/corrmat_tempo.npz \
        -fine   output/data/A-base_line_dt0125_tf2/corrmat_tempo.npz \
        -outdir output/data/A-base_line_refined
"""
import argparse
import os
import sys

import numpy as np

sys.pycache_prefix = os.path.abspath("./output/pycache")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "library"))

from fsutils import save_group, load_group, ensure_dir
from corrmat import BASIS


def load(path, case = "qhm"):
    with np.load(path) as f:
        return f["t_" + case].copy(), f[case].copy()


def richardson(paths, case = "qhm", tf = None):
    """Combine coarse-to-fine archives with equal dt ratios of two.

    Two archives use the first-order weights (2, -1); three use the nested
    weights (8, -6, 1)/3, which removes the leading dt and dt^2 terms for a
    first-order scheme with a smooth remainder.  ``tf`` trims every archive
    to a common (finite) final time first.
    """
    arrays = []
    for p in paths:
        t, C = load(p, case = case)
        if tf is not None:
            mask = t <= float(tf) + 1e-9
            if not np.any(mask):
                raise ValueError(f"{p}: no samples at or before tf={tf}")
            t, C = t[mask], C[mask]
        arrays.append((t, C))
    n = len(arrays)
    if n == 2:
        weights = np.array([-1.0, 2.0])
    elif n == 3:
        weights = np.array([1.0, -6.0, 8.0]) / 3.0
    else:
        raise ValueError("give two or three archives (coarse to fine)")
    t_out, _ = arrays[0]
    nt = len(t_out)
    if not np.allclose(arrays[-1][0][::2 ** (n - 1)], t_out):
        raise ValueError("archives do not share a common coarse time grid")
    if not np.allclose(arrays[-1][0][-1], t_out[-1]):
        raise ValueError("archives do not end at the same final time")
    C = np.zeros((nt,) + arrays[0][1].shape[1:], dtype = np.complex128)
    for idx, (t, Ci) in enumerate(arrays):
        stride = 2 ** idx
        C += weights[idx] * Ci[::stride]
    return t_out, C


def main(argv = None):
    ap = argparse.ArgumentParser(description = "Richardson-refine TEMPO archives.")
    ap.add_argument("-coarse", nargs = "+", required = True,
                    help = "archives from coarse to fine, e.g. dt=0.05, 0.025")
    ap.add_argument("-outdir", type = str, required = True)
    ap.add_argument("-case", type = str, default = "qhm")
    ap.add_argument("-tf", type = float, default = None,
                    help = "trim all archives to this common final time first")
    args = ap.parse_args(argv)
    t, C = richardson(args.coarse, case = args.case, tf = args.tf)
    ensure_dir(args.outdir)
    path = os.path.join(args.outdir, "corrmat_tempo.npz")
    series = {}
    if os.path.exists(path):
        try:
            series, _ = load_group(path)
        except Exception:
            series = {}
    series[args.case] = (t, C)
    save_group(series, args.outdir, "corrmat_tempo.npz",
               identifier = r"$\mathcal{C}(t)$", branch = BASIS,
               component = BASIS, compress = True)
    print(f"[refine] {len(args.coarse)} archives -> {path} "
          f"nt={len(t)} dt={t[1]-t[0]:g} tf={t[-1]:g}", flush = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
# %%
