# %%
"""Compare the starred quartic TEMPO cases with the MKCT reference.

Run from ``./source``::

    python compare_quartic.py -prefix A-base_line \
        -ref-data ../../mkct4oqs/source/output/data \
        -outdir output/data/A-base_line

Reads ``qah*``/``cah*`` from ``output/data/<prefix>/corrmat_tempo.npz`` and
the exact/starred MKCT series from
``<ref-data>/<prefix>/corrmat_bary.npz``; reports the global relative
Frobenius errors and writes ``quartic_compare.json``.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.pycache_prefix = os.path.abspath("./output/pycache")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "library"))

from fsutils import load_group, ensure_dir
from scipy.interpolate import CubicSpline


def _interp(t, C, t_new):
    out = np.zeros((len(t_new),) + C.shape[1:], dtype = np.complex128)
    for idx in np.ndindex(C.shape[1:]):
        y = C[(slice(None),) + idx]
        out[(slice(None),) + idx] = (CubicSpline(t, y.real)(t_new) +
                                     1j * CubicSpline(t, y.imag)(t_new))
    return out


def main(argv = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-prefix", type = str, default = "A_base_line")
    ap.add_argument("-ref-data", type = str,
                    default = "../../mkct4oqs/source/output/data")
    ap.add_argument("-outdir", type = str, default = None)
    args = ap.parse_args(argv)
    outdir = args.outdir or ("./output/data/" + args.prefix)
    ensure_dir(outdir)
    tempo = load_group(os.path.join(outdir, "corrmat_tempo.npz"))[0]
    ref = load_group(os.path.join(args.ref_data, args.prefix,
                                  "corrmat_bary.npz"))[0]
    report = {"prefix": args.prefix}
    for star in ("qah*", "cah*"):
        if star not in tempo:
            print(f"[quartic] {args.prefix}: {star} absent; skipped")
            continue
        t, C = tempo[star]
        for tag, key in (("exact", star[:-1]), ("starred", star)):
            if key not in ref:
                continue
            tr, Cr = ref[key]
            Cref = _interp(tr, Cr, t)
            rel = float(np.linalg.norm(C - Cref) / np.linalg.norm(Cref))
            mx = float(np.max(np.abs(C - Cref)))
            report[f"C_{star}_vs_{key}_rel_F"] = rel
            report[f"C_{star}_vs_{key}_max_abs"] = mx
            print(f"[quartic] {args.prefix} {star} vs MKCT {key}: "
                  f"rel_F={rel*100:.3f}% max_abs={mx:.3e}", flush = True)
    with open(os.path.join(outdir, "quartic_compare.json"), "w") as f:
        json.dump(report, f, indent = 2, sort_keys = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
# %%
