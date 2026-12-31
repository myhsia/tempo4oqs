---
name: tempo
description: TEMPO path-integral dynamics and GQME memory-kernel extraction for the spin-boson model — use when working on tempo4oqs, comparing its C(t)/K(t) with mkct4oqs, or extending the influence functional.
license: MIT
compatibility: opencode
metadata:
  audience: maintainers
  workflow: github
---

# TEMPO for the spin-boson model

## Repository rules

Repo etiquette, Python style, the git/PR workflow, tooling and upkeep are
machine-global: see the `repo-rules` skill.  This skill carries the project's
physics, algorithm and numerical conventions.

## Background

Model (same as `mkct4oqs`, from `qutils.spin_boson`):

```text
H = H_S + H_B + V U(q)
H_S = (epsilon/2) sigma_z + Delta sigma_x     (LSBM, linear coupling)
V   = sigma_z/2                                (diagonal in |0>,|1>)
J(w)= pi * lambd / wC * w * exp(-w / wC)
q_j = (b_j + b_j^dagger)/sqrt(2),  <q_j^2> = (1/2) coth(beta w/2)
```

The reduced basis correlation matrix is `C_{j k}(t) = Tr[phi_j rho_k(t)]`
with `rho_k(0) = phi_k^dagger` in the basis `|0><0|, |0><1|, |1><0|, |1><1|`
(`C(0)=I`).  It obeys the GQME

```text
dC/dt = Omega C(t) + int_0^t K(tau) C(t-tau) dtau,
Omega_{ij} = Tr[phi_j^dagger i[H_S, phi_i]],
K(0) = -alpha(0) [V,[V,.]] projected onto the basis,
alpha(t) = (1/pi) int_0^inf dw J(w) [coth(beta w/2) cos(wt) - i sin(wt)].
```

`Omega` equals `mkct4oqs`'s stored `Omega_1 / scale` exactly; `K(0)` equals
`Omega_2 - Omega_1^2` (verified to 4e-13 on `A-base_line` qhm).

## Current work

Implemented in `source/library/tempo_core/`:

- `model.py`: `SpinBoson`, diagonal V eigenvalues for Liouville paths, exact
  system propagator `U[s_new+,s_old+] conj(U[s_new-,s_old-])`, `Omega`.
- `influence.py`: `alpha(t)` (analytic imaginary part, Gauss-Legendre omega
  quadrature for the real part), QUAPI strip integrals
  `eta_n = int_{I_n} dt' int_{I_0} dt'' alpha(t'-t'')` for `n>=1` and
  one-sided `eta_0 = int_0^dt (dt-tau) alpha(tau)`, and the factor tables
  `I_n(s_old,s_new)=exp(-(v_new+-v_new-)(eta_n v_old+ - eta_n^* v_old-))`.
- `mps.py`: complex rank-3 MPS with SVD compression (relative threshold and
  bond cap), reduced-density contraction, oldest-site summation.
- `tempo.py`: the Strathearn TEMPO MPO update over a path MPS.  With a memory
  cutoff, factors beyond `memory` are identity and the oldest site is summed
  out, keeping a sliding window of `memory+1` sites; without one the full
  history is kept.
- `kernel.py`: `K(0)` and the integrated-GQME B-spline least-squares fit for
  `K(t)`; the fit enforces `K(0)`, evaluates `K` only inside the fit window and
  returns the residual.

`source/tempo.py` computes all four initial basis columns (optionally in
parallel via `-nproc`, self-spawned child processes) and writes
`output/data/<prefix>/corrmat_tempo.npz` in the grouped mkct4oqs schema.
`config/B-no_bias.yaml` through `F-highT.yaml` inherit `A-base_line` and carry
the linear robustness parameters; `G-linear_quad.yaml` is present but the
quadratic coupling is not implemented (`NotImplementedError`).
`source/refine_tempo.py` combines coarse-to-fine archives by Richardson
extrapolation (2 archives: `2 C_{dt/2}-C_dt`; 3 archives:
`(8 C_{dt/4}-6 C_{dt/2}+C_dt)/3`).
`source/memkernel.py` fits `kernel_<method>.npz` from that archive or from a
resampled mkct4oqs `corrmat_heom/bary/pade` archive.
`source/pt_tempo.py` / `tempo_core/influence_mps.py` build the
influence-functional MPS once (no system propagator, full history only) and
contract all four basis columns; it matches the path-MPS engine to `1.5e-6` in
the unit gate and runs `A_base_line` `[0,2]` in 1.31 s vs 7.3 s.
`source/tcl_generator.py` extracts `L_TCL(t)=dC/dt C^{-1}` (synthetic gate
`3.1e-7`; refined `A_base_line` `[0,4]` condition max 6.64, no singular
points, reconstruction `1.2e-15`).  `source/kernel_scan.py` scans fit window x
knot spacing and optionally propagates; measured on refined `A_base_line`:
`h=0.1` overfits (14% K), `fit_tf=4,h=0.25` 2.04% K / 0.488% propagated C,
`fit_tf=8,h=0.25` 2.09% K / 0.264% propagated C; defaults are `h=0.25`.
Quartic starred production: `qah*` vs exact `qah` errors A-F `27.05 / 14.77
/ 35.16 / 22.58 / 27.67 / 40.44%`; `cah*` vs exact `cah` `42.14 / 19.04 /
49.39 / 37.32 / 62.34 / 42.73%`; vs MKCT starred `qah*` `29.84 / 16.75 /
42.75 / 25.80 / 20.73 / 45.17%` and `cah*` `47.00 / 22.01 / 53.79 / 40.81 /
66.70 / 48.45%`.  These are Gaussian-closure differences, not TEMPO time-step
errors.  Final A-F production R1 `qhm` `C` vs HEOM: `A 0.263%`, `B 0.287%`,
`C 0.344%`, `D 0.156%`, `E 0.495%`, `F 0.166%`; classical `chm` `C` vs
stored mkct4oqs barycentric archive: `A 1.18%`, `B 1.05%`, `C 3.34%`,
`D 1.49%`, `E 0.98%`, `F 1.13%`; `K_tempo` vs `K_HEOM` (`fit_tf=8`,
`h=0.25`): `2.087 / 1.867 / 0.643 / 2.889 / 2.024 / 1.830%`.
Classical harmonic bath (`chm`) is implemented via
`influence.classical_coefficients`: `C_cl` fluctuation factor plus the
classical response term `i dv_new v_-old R_n` (measured exact single-mode QCLE
gate `6.9e-3` max at dt=0.05; stored mkct4oqs `chm` bary within 1–2% on
[0,1]).  Select it with `tempo.py -case chm`; `qah`/`cah` are still absent.
Exact quartic TEMPO (`qah`, `cah`) is implemented in `exact_quartic.py`:
the continuum pairing rule gives a Gaussian bath with the exact single-mode
quartic two-point kernel, represented by exact quantum eigenbasis transitions
or the classical energy-angle Fourier spectrum.  Gates: `a=0` harmonic match
`2.05e-5` quantum / `1.10e-5` classical, and exact single-mode quantum quartic
`3.55e-3` at `t=1`.  Config default cases are now
`[qhm, chm, qah, cah, qah*, cah*]`.
Quartic Gaussian-decoupled TEMPO (`qah*`, `cah*`) uses its own first-order
Hartree closure (`kappa=1+3a^2<q^2>_bare`, `Omega=omega sqrt(kappa)`,
effective harmonic mode with its own thermal two-point function), implemented
in `influence.quartic_coefficients`; this is a different frame from the
companion mkct4oqs starred closure and the keys are kept for compatibility,
not equivalence;
`a=0` gates to harmonic at `8.7e-19`, and the exact single-mode quantum
quartic reference in `anharmonic.py` matches to `1.14e-2` at `t=1`.  Exact
`qah`/`cah` remain the companion mkct4oqs reference series for the AH vs AH*
overlay; TEMPO does not generate them.  `-case 'qah*'` / `'cah*'` (quote the
asterisk in the shell) writes the starred keys into `corrmat_tempo.npz`.
`source/compare_quartic.py` reports `qah*`/`cah*` against the MKCT exact and
starred archives (short-window A-base_line measured 1.94%/3.95% for qah*/qah
and qah*/qah*; 1.88%/4.05% for cah*/cah and cah*/cah*).
`AUDIT.md` records the clean-output correctness audit (CHM convergence,
MKCT bary/pade reconstruction spread, QAH/CAH reconstruction limitation, and
the distinct TEMPO closure frame).
`source/tools/merge_exact_reference.py -all -mkct-root ../../mkct4oqs`
adds the exact MKCT `qah`/`cah` reference keys to each `corrmat_tempo.npz`
and records the `exact_reference` provenance, so the archive mirrors the MKCT
`corrmat_bary.npz` key layout for the QAH/QAH* and CAH/CAH* pages.
Linear-quadratic QSBM (`G-linear_quad`) uses `linear_quad.py`: a
Hubbard-Stratonovich auxiliary field with `n_aux=3` Gauss-Hermite nodes
(combined physical dimension 16); the physical `a1` part of the self-strip
factor uses the full complex `eta_0`, while the quadratic auxiliary part
uses `Re(eta_0)` (the unsplit complex self term broke the single-strip HS
identity and caused 30% trace drift at long time).  `G-linear_quad.yaml`
sets `Tempo_hs_naux: 3`; `tempo.py` automatically dispatches to the QSBM
engine when `params["quadratic"]` is true.  Single-mode exact gate:
`8.88e-3` at `t=0.5`; short-window Richardson `t=0.25` errors `4.3e-4`
(population) and `8e-3` (coherence); trace at `t=0.5` is `1.00003`.  Clean
A-F style cluster scripts are `tools/cluster/run_glinearquad_dt05.sh` /
`run_glinearquad_dt025.sh` (outputs `~/oqs-data/tempo_g4/`, `-chi-max 32`).
Production `[0,36]` C vs extended DEOM: raw `dt=0.05` `13.02%`, `dt=0.025`
`7.74%`, R1 `5.03%` global relative Frobenius; population columns `2.67% /
4.87%`, coherence `15.1%`; kernel vs HEOM fit `15.7%` (`fit_tf=8`,
`knot_spacing=0.25`).  The residual is the remaining quasi-adiabatic
strip/HS contour error, not trace drift.  All four G cases (`qhm`, `chm`,
`qah`, `cah`) dispatch through `_quadratic_bath_data`; `chm` uses
`classical_coefficients` tuple `(eta, response)`, `qah`/`cah` use
`exact_quartic_coefficients`; short-window `t<=0.5` errors vs MKCT
`corrmat_bary/pade` are `chm 5.36%`, `qah 2.39%`, `cah 4.19%`; unit smoke
gates pass.  Full `[0,36]` R1 production exists for all four cases; vs MKCT
bary: `qhm 5.05%`, `chm 64.46%`, `qah 25.25%`, `cah 46.55%`; the MKCT
`chm/qah/cah` bary-vs-pade spread is `29.9/31.4/12.7%`, so the reference and
the classical/quartic TEMPO HS accuracy both remain unsettled.
`source/library/tempo_core/quadratic.py` supplies the QSBM quadratic model
conventions and an exact single-mode reference (free limit gate `2.2e-16`);
its scalable TEMPO influence functional for `a2 != 0` is still open.
`source/propagate_kernel.py` marches the GQME from a fitted kernel with the
trapezoidal solver in `tempo_core.kernel.solve_gqme_kernel`; the refined `[0,4]`
TEMPO kernel propagated to `[0,32]` (`step=0.02`) matches HEOM C to 0.488%
global (max abs 3.27e-3).  `source/compare_kernels.py` fits both TEMPO and HEOM (and optionally a
`kernel_mkct.npz` produced by the local-only `source/tools/mkct_kernel.py`)
and writes `kernel_compare.{json,txt}`.  Measured on `[0,2]` with the refined
archive (`knot_spacing=0.2`): `C_tempo vs HEOM 0.100%`, `K_tempo vs K_HEOM
3.96%`, `K_tempo vs K_MKCT 5.21%`, `K_HEOM vs K_MKCT 3.55%`.  On `[0,4]` with
the two-way refined archive (`knot_spacing=0.25`, `fit_tf=4`): `C 0.252%`,
`K_tempo vs K_HEOM 2.04%`, `K_tempo vs K_MKCT 6.01%`, `K_HEOM vs K_MKCT
6.23%`.  Full production `dt=0.05`, `[0,32]` C vs HEOM is 0.642% (window
errors 1.45/1.33/1.10/0.84% at `t<=2/4/8/16`), 44.0 min on one Yungu `douwj`
core with 0.88 GB peak RSS.  `tools/cluster/run_*.sh` are the frozen-binary
production scripts submitted with `hpc-job`; `run_long025_cols.sh` stages the
bundle to node-local `/tmp` (NFS mmap SIGBUS protection) and writes persistent
`colK.npz` files combined by `source/combine_columns.py`.  The full `[0,32]`
runs gave C vs HEOM 0.642% (`dt=0.05`) and 0.398% (`dt=0.025`, 44 min on 4
cores, 6.68 GB); R1 full `[0,32]` is 0.316% global (window errors 0.105 /
0.252 / 0.338 / 0.302 / 0.289% at `t<=2 / 4 / 8 / 16 / 24`), and its
`[0,4]` kernel is identical to the refined `[0,4]` one (2.04% vs HEOM fit).

B–F validation (`[0,8]`, `dt=0.025`, frozen binary, 4 cores each) gave C vs
HEOM global `0.602 / 0.457 / 0.626 / 0.464 / 0.876%` for B–F; Richardson
`0.05/0.025` gives `0.337 / 0.267 / 0.200 / 0.293 / 0.181%`; refined kernels
on `[0,4]` (`knot_spacing=0.25`) differ from HEOM fits by `1.82 / 0.637 /
2.83 / 1.95 / 1.82%`.

## Conventions and measured pitfalls

- `Tempo_memory: null` = full history.  A finite integer cuts off the
  influence functional; the Ohmic tail decreases like `1/n^2` (measured for
  `A-base_line`: `|eta_n| = 7.7e-5` at `n=40`, `3.4e-5` at `n=60` for
  `dt=0.05`), so cutoff convergence is slow and must be measured (`mem=10`
  moved `C` by 2.1e-2 and `mem=20` by 3.6e-3 on `[0,2]` against full history).
- The strip Fourier integrals are analytic; `Tempo_nomega: null` picks the
  adaptive node count from `6*wmax_factor*wC*Tmax/pi` (composite GL panels).
  A fixed 512-node grid aliases the long-distance `eta_n` tail into ~1e-4
  spurious values (true tail ~1e-7); the `eta tail` unit gate catches it.
- The simple centred-strip discretisation is **first order in `dt`** for
  `C(t)`: on `A-base_line` `[0,2]`, relative Frobenius error vs HEOM is
  1.45% at `dt=0.05` and 0.72% at `dt=0.025`; `2 C_{dt/2} - C_dt` cancels
  The simple centred-strip discretisation is **first order in `dt`** for
  `C(t)`: on `A-base_line` `[0,2]`, relative Frobenius error vs HEOM is
  1.45% / 0.720% / 0.346% at `dt=0.05/0.025/0.0125`; `2 C_{dt/2} - C_dt`
  gives 0.105% and the nested `(8 C_{dt/4}-6 C_{dt/2}+C_dt)/3` gives 0.100%.
  `dt` convergence is a required measurement; use `refine_tempo.py`.
- First-step population error is O(dt^3) but coherence initial states have
  O(dt^2) local / O(dt) global error; do not infer global order from one
  initial state.
- `svd_truncate` retries with `scipy.linalg.svd(lapack_driver="gesvd")` on
  `numpy.linalg.LinAlgError` (E-lowT column 2 at `dt=0.025`, `tf=8` hit
  `SVD did not converge` with `gesdd`).
- SVD truncation is not the limiting error: `eps=1e-6, chi_max=16`,
  `1e-8/32`, `1e-10/64`, `1e-12/none` all agreed to the printed `dt=0.05`
  error (7.18e-3 in the single-column probe); `chi` stays ~20-32.
- Do **not** extract `K` by differentiating coarse TEMPO `C` or by direct
  middle-point/left-rectangle TTM inversion; both amplify the time-discretisation
  error (see `REJECTED.md`).  Use `fit_kernel_from_corrmat` (integrated
  equation, no derivative).  On `[0,2]` with `knot_spacing=0.2`, the fitted
  kernel from HEOM C agrees with the mkct4oqs barycentric kernel to ~3.55%
  Frobenius; the refined TEMPO C (`0.05/0.025/0.0125`) fitted kernel agrees
  with the HEOM-derived fit to ~3.96% (residuals 2.9e-4 / 2.4e-4); raw
  `dt=0.05` TEMPO C is ~70% off.
- `memkernel.py -fit-tf`: the kernel decays to ~0 by `t~2`; fitting a long
  production archive on a long window with a fine uniform knot grid is
  ill-conditioned, so fit the window where the kernel lives (or use coarser
  knots).
- `quadratic: true` (`G-linear_quad`) is not implemented in `SpinBoson` (it
  raises `NotImplementedError`): the Gaussian influence functional for the
  full quadratic-coupling path sum is a later extension.

## Workflows and validation

```bash
# from source/ with tempo or mkct env active
python check_tempo.py --unit
python tempo.py -prefix T-smoke -outdir output/smoke
python tempo.py -prefix A-base_line -tf 2 -outdir output/data/A-base_line
python check_tempo.py --archive A-base_line --outdir output/data/A-base_line
python refine_tempo.py \
  -coarse output/data/A-base_line/corrmat_tempo.npz \
           output/data/A-base_line_025/corrmat_tempo.npz \
           output/data/A-base_line_dt0125_tf2/corrmat_tempo.npz \
  -outdir output/data/A-base_line_refined
python memkernel.py -prefix A-base_line -method tempo \
  -input output/data/A-base_line_refined/corrmat_tempo.npz \
  -outdir output/data/A-base_line_refined -knot-spacing 0.2
python memkernel.py -prefix A-base_line -method heom \
  -input ../../mkct4oqs/source/output/data/A-base_line/corrmat_heom.npz \
  -dt-out 0.05 -tf 2
```

Unit gates and their measured values are in `AGENTS.md`; all are run by CI.
Reference gates need local mkct4oqs archives (paths default to
`../../mkct4oqs/source/output/data` from `source/`).
