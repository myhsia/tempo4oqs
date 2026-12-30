# %%
"""Combine per-column ``-column K -column-out colK.npz`` files into C(t).

Used when the four initial basis columns were run as separate processes/jobs
(e.g. on many cluster nodes or with persistent per-column outputs)::

    python combine_columns.py -prefix A_base_line -indir DIR -outdir OUT

Each ``colK.npz`` holds the reduced density matrix ``rho`` shape ``(nt, 2, 2)``
for initial state ``phi_K^dagger``; the canonical grouped archive
``corrmat_tempo.npz`` is rebuilt with the same convention as ``tempo.py``.
"""
import argparse
import os
import sys

import numpy as np

sys.pycache_prefix = os.path.abspath("./output/pycache")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "library"))

from fsutils import load_config, save_group, load_group, ensure_dir
from corrmat import BASIS, basis_list


def main(argv = None):
    ap = argparse.ArgumentParser(description = "Combine TEMPO column files.")
    ap.add_argument("-prefix", type = str, default = "A-base_line")
    ap.add_argument("-indir", type = str, required = True)
    ap.add_argument("-outdir", type = str, required = True)
    ap.add_argument("-dt", type = float, default = None)
    ap.add_argument("-tf", type = float, default = None)
    ap.add_argument("-case", type = str, default = "qhm")
    args = ap.parse_args(argv)
    params = load_config(args.prefix)
    dt = args.dt if args.dt is not None else float(params.get("Tempo_dt", 0.05))
    ncol = len(basis_list)
    rhos = []
    for k in range(ncol):
        path = os.path.join(args.indir, f"col{k}.npz")
        with np.load(path) as f:
            rho = f["rho"].copy()
        rhos.append(rho)
    nt = rhos[0].shape[0]
    C = np.zeros((nt, ncol, ncol), dtype = np.complex128)
    for k, rho in enumerate(rhos):
        for j, psi in enumerate(basis_list):
            C[:, j, k] = np.einsum("mn,tnm->t", psi, rho)
    t_axis = np.arange(nt, dtype = float) * dt
    ensure_dir(args.outdir)
    path = os.path.join(args.outdir, "corrmat_tempo.npz")
    series = {}
    if os.path.exists(path):
        try:
            series, _ = load_group(path)
        except Exception:
            series = {}
    series[args.case] = (t_axis, C)
    save_group(series, args.outdir, "corrmat_tempo.npz",
               identifier = r"$\mathcal{C}(t)$", branch = BASIS,
               component = BASIS, compress = True)
    print(f"[combine] {args.prefix} {args.case}: nt={nt} dt={dt:g} "
          f"-> {path}", flush = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
# %%
