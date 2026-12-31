TEMPO for Spin-Boson Dynamics
=============================

Private companion compute repository to `mkct4oqs`: it implements the
time-evolving matrix product operator (TEMPO) path integral for the spin-boson
model in the same Hamiltonian/spectral-density/basis conventions and extracts
the generalized quantum master equation memory kernel `K(t)` by fitting the
integrated GQME.

Overview
--------

- `source/tempo.py` evolves the Keldysh path MPS for the four initial basis
  operators and writes `output/data/<prefix>/corrmat_tempo.npz`
  (`C(0)=I`, schema matching `corrmat_heom.npz`/`corrmat_bary.npz`).
- `source/memkernel.py` fits `K(t)` from any such archive (or from a resampled
  `mkct4oqs` archive) and writes `kernel_<method>.npz`; `refine_tempo.py`
  combines dt hierarchies, `propagate_kernel.py` marches the GQME from the
  fitted kernel, and `combine_columns.py` joins persistent per-column runs.
- `source/check_tempo.py --unit` runs the fast analytic/synthetic gates;
  `--archive NAME` compares against the local `mkct4oqs` HEOM archive.
- `source/library/tempo_core/` holds the model, influence functional, MPS and
  kernel fit code.  The shared `qutils/fsutils/paths/corrmat` modules are
  synced copies from `mkct4oqs`.

See [`AGENTS.md`](./AGENTS.md) for the complete layout, conventions and
validation recipes, and [`REJECTED.md`](./REJECTED.md) for the kernel-extraction
attempts that failed and why.

Quick start
-----------

```bash
conda activate tempo            # or mkct locally
cd source
python check_tempo.py --unit
python tempo.py -prefix T-smoke -outdir output/smoke
python tempo.py -prefix A-base_line -tf 2 -outdir output/data/A-base_line
python memkernel.py -prefix A-base_line -method tempo
```

Frozen binaries are built by GitHub Actions on green CI and published as
`bin-<sha7>` releases; `bash tools/fetch-binaries.sh tempo` installs and
verifies the host bundle, and `bash tools/push-binaries.sh tempo` puts the
Linux bundle on the HPC cluster.  Production data releases (`data-YYYYMMDD`,
scenarios A-F with `qhm`/`chm` and the Hartree-decoupled quartic
`qah`/`cah` exact cases (Gaussian continuum pairing with the exact single-mode
quartic two-point kernel) and the diagnostic Hartree-closure `qah*`/`cah*`
cases (distinct from the MKCT starred closure; not exact); the exact `qah`/
`cah` keys are TEMPO results and comparisons with MKCT are kept in
`quartic_compare.json`
(`source/tools/merge_exact_reference.py`), and quadratic `G-linear_quad`
remains pending) are packed with
`bash tools/release-data.sh --pack` and retrieved with
`bash tools/fetch-data.sh`.  `AUDIT.md` records the 2026-12-31 correctness
audit of the CHM and quartic comparisons and the distinct TEMPO closure frame.
