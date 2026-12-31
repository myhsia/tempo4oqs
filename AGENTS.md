# tempo4oqs

Time-evolving matrix product operator (TEMPO) for the spin-boson open quantum
system, computing the exact non-Markovian reduced basis correlation matrix
`C(t)` and extracting the generalized quantum master equation (GQME) memory
kernel `K(t)`.  The conventions, physical parameters and archive schema match
the companion `mkct4oqs` checkout so the two methods can be compared directly.

## Shared rules

Repo etiquette, Python style, the git/PR workflow, LaTeX style, tooling and
upkeep are machine-global: see the `repo-rules` skill
(`~/.config/opencode/skills/repo-rules/SKILL.md`).  This repository keeps the
TEMPO-specific science and engineering in `.opencode/skills/SKILL.md`.

## Environment

- Conda env `tempo` from `source/environment.yaml` (Python 3.15 + unpinned
  `source/requirements.txt`: numpy, scipy, pyyaml, mpmath).
- Run every driver from `source/` with the env active.  Locally the developer
  environment `mkct` has the same packages and is used for smoke runs; CI
  builds the `tempo` env from `environment.yaml`.
- Entry points: `python tempo.py`, `python memkernel.py`,
  `python check_tempo.py --unit`.

## Project layout

```text
source/
  tempo.py                    # TEMPO driver -> corrmat_tempo.npz
  refine_tempo.py             # Richardson combination of dt, dt/2 (dt/4) archives
  memkernel.py                # integrated-GQME B-spline kernel fit -> kernel_<method>.npz
  compare_kernels.py          # C/K comparison vs HEOM and optional MKCT kernel
  compare_quartic.py          # qah*/cah* vs MKCT exact/starred reference
  pt_tempo.py                 # PT-TEMPO: one influence MPS, contract all columns
  tcl_generator.py            # extract L_TCL(t)=dC/dt C^{-1} from a corrmat archive
  kernel_scan.py              # fit-window x knot-spacing kernel scan (JSON/MD)
  propagate_kernel.py         # march the GQME from a fitted kernel to long times
  combine_columns.py          # combine per-column -column outputs into corrmat_tempo.npz
  check_tempo.py              # unit gates and reference-archive comparison
  config/A-base_line.yaml     # production spin-boson scenario (mkct4oqs convention)
  config/B-no_bias.yaml ... F-highT.yaml  # linear robustness scenarios (base: A-base_line)
  config/G-linear_quad.yaml   # quadratic-coupling scenario (raises NotImplementedError)
  config/T-smoke.yaml         # tiny frozen-binary smoke scenario
  library/qutils.py           # mkct4oqs shared primitives (synced copy)
  library/fsutils.py          # config/archive IO (synced copy)
  library/paths.py            # resource/config/version resolver (synced copy)
  library/corrmat.py          # basis operators, observables (synced copy)
  library/tempo_core/
    model.py                  # spin-boson conventions, Omega, system propagator
    influence.py              # alpha(t), QUAPI eta_n, influence factor tables
    mps.py                    # complex MPS, SVD compression, contraction
    tempo.py                  # TEMPO path-MPS recursion (finite memory optional)
    influence_mps.py          # influence-functional MPS (PT-TEMPO contraction)
    quadratic.py              # QSBM quadratic model + exact single-mode reference
    kernel.py                 # K(0), integrated-GQME spline least-squares fit, TCL
  tools/session_check.sh|py   # repository session check (declared below)
  tools/mkct_kernel.py        # local-only helper: mkct4oqs barycentric kernel -> npz
  tools/merge_exact_reference.py  # add exact MKCT qah/cah keys to corrmat_tempo.npz
tools/                        # build/fetch/push binaries, verify_binary.py,
                              # release-data.sh, fetch-data.sh
  cluster/                  # production job scripts (run_long/fine/mid4/mid8,
                            # long025_cols, bf_tf8, ef_tf8, production_dt05/025)
.github/                      # CI, frozen binaries, tempo-env composite action
```

`source/output/` is gitignored; data archives are local or brought back from
the cluster, never committed.  `REJECTED.md` records rejected constructions.

## Conventions and pitfalls

- Model (identical to `mkct4oqs`): `H_S = (epsilon/2) sigma_z + Delta sigma_x`,
  `V = sigma_z/2`, `J(w) = pi*lambd/wC * w * exp(-w/wC)`, Ohmic 4x4 Liouville
  basis `|0><0|, |0><1|, |1><0|, |1><1|`, `C(0)=I`,
  `dC/dt = Omega C + int_0^t K(tau) C(t-tau) dtau`.
- `Omega` is the system Liouvillian `Tr[phi_j^dagger i[H_S,phi_i]]`; it equals
  the stored `mkct4oqs` `Omega_1 / scale` exactly.
- The bath correlation function uses the `qutils` convention
  `alpha(t) = (1/pi) int dw J(w) [coth(beta w/2) cos(wt) - i sin(wt)]`,
  with `alpha(0) = eta_0 = 2.934802200545` for `A-base_line` and
  `K(0) = -alpha(0) [V,[V,.]]` projected onto the basis (checked to 4e-13
  against the stored moments).
- The TEMPO influence coefficients are the strip-overlap integrals
  `eta_n = int_{I_n} int_{I_0} alpha(t'-t'')` (`n>=1`), with the one-sided
  `eta_0 = int_0^dt (dt-tau) alpha(tau) dtau`.  This simple quasi-adiabatic
  discretisation converges first order in `dt` for the full C(t) (measured on
  `A-base_line`: Frobenius error 1.45% at `dt=0.05`, 0.72% at `dt=0.025` over
  `[0,2]`); temporal convergence must be measured, not assumed.  Richardson
  extrapolation `refine_tempo.py` cancels the leading error: two archives give
  `2 C_{dt/2} - C_dt` (0.105% over `[0,2]` for `0.05/0.025`), three archives
  give `(8 C_{dt/4} - 6 C_{dt/2} + C_dt)/3` (0.100% over `[0,2]` for
  `0.05/0.025/0.0125`).
- `Tempo_memory: null` means full history; an integer cuts off the influence
  function beyond that many steps and sums out the oldest site (QUAPI-style
  sliding window).  Test cutoff convergence — the Ohmic algebraic tail decays
  slowly (`|eta_n| ~ 1e-4` at 3.5 time units).
- The strip Fourier integrals are analytic and `Tempo_nomega: null` selects
  the phase-resolving node count `default_omega_nodes` (composite 64-node
  Gauss-Legendre panels).  A fixed 512-node grid aliased the oscillatory
  `eta_n` tail for long windows into spurious ~1e-4 values instead of the true
  ~1e-7 (the `eta tail` unit gate is now 1.6e-10 abs at n=300); always keep
  enough omega nodes for `Tmax = memory*dt` (default grows as
  `6*wmax_factor*wC*Tmax/pi`, e.g. 36 736 nodes for C at dt=0.05, tf=48).
- `Tempo_eps` is the relative SVD threshold and `Tempo_chi_max` the bond
  dimension cap; `eps=1e-8, chi_max=32` matched the converged `eps=1e-12`
  single-mode result to the printed precision (unit gate).  `svd_truncate`
  falls back to `scipy.linalg.svd(..., lapack_driver="gesvd")` when LAPACK
  `gesdd` raises `SVD did not converge` (hit by E-lowT at `dt=0.025`, `tf=8`).
- Kernel extraction does **not** differentiate `C`: `fit_kernel_from_corrmat`
  solves the integrated GQME
  `C(t)-I-Omega int_0^t C = int_0^t ds int_0^s dtau K(tau) C(s-tau)`
  with clamped cubic B-splines for `K` (first coefficient fixed to `K(0)`).
  Direct finite-difference/transfer-tensor deconvolution of coarse TEMPO data
  was rejected; see `REJECTED.md`.
- `memkernel.py -method heom|bary|pade -input PATH -dt-out 0.05` resamples a
  stored mkct4oqs archive onto the TEMPO grid and runs the identical fit; no
  mkct4oqs import is needed at runtime.  The fit is sensitive to the knot
  spacing: on refined `A_base_line` (`fit_tf=4`) `h=0.1` overfits the TEMPO
  time-step error (K rel vs HEOM fit 14.0%, propagated C 1.17%), while
  `h=0.25` gives 2.04% K and 0.488% propagated C; `fit_tf=8, h=0.25` gives
  2.09% K and 0.264% propagated C.  Defaults are now `knot_spacing=0.25`;
  `kernel_scan.py -prop-tf T` records both the kernel and propagated-C scores.
- `pt_tempo.py` builds the influence-functional MPS once (full history only;
  finite-memory windows stay with the path-MPS engine because summing old path
  variables needs the system propagator) and contracts all four basis columns.
  It reproduces the path-MPS gate to `1.5e-6` on the small unit setup and to
  `3.0e-5` max abs on `A_base_line` `[0,2]` in 1.31 s vs 7.3 s for the four
  path-MPS columns.  `-save-process` writes `influence_mps_tempo.npz`.
- `tcl_generator.py` extracts `L_TCL(t)=dC/dt C^{-1}` with a guarded SVD
  pseudoinverse, recording `sv_min`/`condition`/`singular`; the synthetic
  constant-generator gate is `3.1e-7` relative.  On refined `A_base_line`
  `[0,4]` it has no singular points (max condition 6.64) and reconstruction
  `1.2e-15`; its spline boundary derivative gives `L_TCL(0)` 2.52% from
  `Omega` (a boundary-derivative artefact, not an algebra error).
- Classical harmonic bath (`chm`) is implemented (`SpinBoson(classical=True)`,
  `tempo.py -case chm`).  `influence.classical_coefficients` returns
  `(eta_C, response)` from the real classical correlation
  `C_cl(t)=(2 lambda/(beta wC)) int exp(-w/wC) cos(wt) dw` and its response
  `R(t) = -beta C_cl'(t)`; the pairwise factor is
  `exp(-dv_new dv_old eta_C[n] + i dv_new v_-old response[n])` (the response
  uses the `v_-` path value, consistent with the `V`-on-the-left mkct4oqs
  convention).  Validated against an exact single-mode quantum-classical
  Liouville reference (unit gate `max=6.9e-3`, `rel=7.6e-3` at dt=0.05, the
  expected first-order discretisation error) and against the stored mkct4oqs
  `chm` barycentric archive (1–2% on `[0,1]`).  `qah`/`cah` remain
  unimplemented; `tempo.py -case` selects the case and `Tempo_cases` defaults
  to `[qhm, chm]` for the A-F configs.
- Exact quartic TEMPO (`qah`, `cah`) is implemented in
  `exact_quartic.py`: the continuum pairing rule makes the bath Gaussian with
  the exact single-mode quartic two-point kernel, `alpha(t) = (1/pi) int J *
  2 C_w(t)`.  Quantum transitions come from the exact quartic eigenbasis
  (`nlev=100`, `n_omega=512`), classical transitions from the exact
  energy-angle Fourier spectrum (`classical_n_e=24`, `M=64`).  Gates: `a=0`
  equivalence to harmonic coefficients `2.05e-5` quantum / `1.10e-5`
  classical; exact single-mode quantum quartic gate `3.55e-3` at `t=1`;
  `qah`/`cah` keys are the TEMPO exact results and the archive keeps the
  MKCT bary/pade comparison in `quartic_compare.json`; the clean A-F exact
  production runs are `tools/cluster/run_clean_qah_dt*.sh` and
  `run_clean_cah_dt*.sh`.
- Quartic Hartree-decoupled TEMPO (`qah*`, `cah*`) is implemented in
  `influence.quartic_coefficients`: a first-order Hartree closure of our own,
  `kappa = 1 + 3 a^2 <q^2>_bare`, effective frequency
  `Omega = omega sqrt(kappa)` with the effective-mode thermal two-point
  function, with `anharmon = a' = 0.4` and `a = sqrt(7/6) a'` in the A-F
  configs.  This is a **different frame** from the companion mkct4oqs starred
  closure (whose family-weighted linearised Liouvillian is not this effective
  harmonic mode); the archive keys `qah*`/`cah*` are kept unchanged for both
  frames, but the two starred closures are not equivalent and neither is an
  exact quartic method.  The exact quartic reference is `qah`/`cah` from
  mkct4oqs.  The unit gates give exact
  `a=0` equivalence to `eta_coefficients`/`classical_coefficients` (`8.7e-19`)
  and an exact single-mode quantum quartic reference comparison (max `1.14e-2`
  at `t=1`, from `anharmonic.py`).  `qah`/`cah` (exact non-Gaussian) are the
  companion mkct4oqs reference series used for the AH vs AH* plots, not
  produced by TEMPO.  The data release includes the `qah*`/`cah*` kernel and
  TCL archives with `star` in the filename.
- `anharmonic.py` supplies the exact single-mode quantum quartic reference
  (`single_mode_quartic`, `single_mode_quartic_eta`).
- Linear-quadratic QSBM (`G-linear_quad`) is implemented in
  `linear_quad.py` via a Hubbard-Stratonovich auxiliary field per active branch
  on each strip; the combined physical index has dimension `(n_aux+1)^2`
  (`Tempo_hs_naux: 3` in G config, `D=16`), and the quadratic source uses the
  same analytic strip coefficients as the linear TEMPO engine.  The self-strip
  influence factor is split: the physical `a1` source uses the full complex
  `eta_0`, while the auxiliary quadratic source uses `Re(eta_0)`; the original
  unsplit complex self term made the single-strip HS identity fail by ~1% per
  strip and drove the population trace to 0.63 by `t=36` (30% error).  With
  `n_aux=3` the split term keeps the static single-strip trace at
  `0.99997` (`dt=0.05`) and the dynamic trace at `1.00003` (`t=0.5`,
  `chi_max=64`).  The `-case qhm` path automatically selects the QSBM engine
  when `params["quadratic"]` is true; `G-linear_quad.yaml` carries its own
  `Tempo_dt/eps/chi_max/hs_naux` settings.  Unit gate: single-mode QSBM
  exact Fock reference error `8.88e-3` at `t=0.5` (`dt=0.05, n_aux=3`);
  short-window Richardson (`dt=0.05/0.025`, all four columns, `t=0.25`)
  gives `4.3e-4` on the population column and `8e-3` on the coherence
  columns.  Clean production runs use `tools/cluster/run_glinearquad_dt05.sh`
  and `run_glinearquad_dt025.sh` (outputs under `~/oqs-data/tempo_g4/`,
  `-chi-max 32`).  Production on `[0,36]` at `dt=0.05` / `0.025` / R1 gives
  C vs the extended-DEOM reference `13.02%` / `7.74%` / `5.03%` global
  relative Frobenius (`max_abs` `0.188 / 0.104 / 0.056`); the population
  columns are `2.67% / 4.87%`, the coherence columns `15.1%`, and the five
  observables `pop 2.50%`, `corr 13.9%`; the fitted kernel (`fit_tf=8`,
  `knot_spacing=0.25`) differs from the HEOM-derived fit by `15.7%`
  (residuals `1.24e-3 / 2.59e-4`).  The residual is the remaining
  quasi-adiabatic strip/HS contour error, not the rejected trace drift.
- All four `G-linear_quad` cases are now implemented in `tempo.py` and
  `linear_quad.py`: `qhm` (complex harmonic `eta`), `chm` (classical
  `(eta_C, response)`), `qah` (exact quartic quantum coefficients), and `cah`
  (exact quartic classical coefficients); the config `Tempo_cases` lists
  `[qhm, chm, qah, cah]`.  Short-window validation (`dt=0.05`, `t<=0.5`,
  `n_aux=3`, `chi_max=32`, vs `mkct4oqs` `corrmat_bary.npz`/`pade`): `chm`
  `5.36%`, `qah` `2.39%`, `cah` `4.19%` global relative Frobenius.  Unit
  smoke gates (`chm` trace `1.22e-4`, `qah` `2.61e-7`, `cah` `1.22e-4` at
  `dt=0.05, n=2`) pass.  Full `[0,36]` production was generated for all four
  G cases (`dt=0.05/0.025`, R1): `qhm` vs extended DEOM `5.05%`; vs MKCT
  bary: `chm 64.46%`, `qah 25.25%`, `cah 46.55%` (vs pade: `41.14 / 40.88 /
  42.64%`).  The MKCT G `chm`/`qah`/`cah` bary-vs-pade archives themselves
  differ by `29.9 / 31.4 / 12.7%`, so these references are reconstruction
  limited, and the TEMPO classical/quartic HS results remain much less
  converged than `qhm` (classical/quartic trace drift and HS contour error);
  they are not yet at the linear-coupling accuracy level.  `qah`/`cah` TEMPO
  use exact quartic coefficients while MKCT G stores its quartic cases as the
  Gaussian-decoupled pair (another closure difference).
- `quadratic.py` implements the `G-linear_quad` QSBM conventions
  (`theta_B`, `wB`, `a0/a1/a2`, `V=|1><1|`) and an exact single-mode
  reference whose zero-coupling limit is gated at `2.2e-16`.  The scalable
  TEMPO influence functional for `a2 != 0` remains open: the quadratic source
  gives a Gaussian-bath functional determinant rather than pairwise factors.

## Correctness audit

`AUDIT.md` records the clean-output audit (2026-12-31): TEMPO QHM agrees with
HEOM to 0.156-0.502%; TEMPO CHM converges with dt to about 1.2% from MKCT
bary while MKCT bary vs pade CHM is 1.3-6.5% and MKCT bary vs HEOM QHM is
0.4-1.1%, so the CHM residual is attributed to MKCT bary reconstruction.
MKCT `check_y` 38/38, `check_anharm` 14/14 and `check_bary` 14/14 pass; its
`qah`/`cah` moment engine is validated, but bary vs pade QAH/CAH correlation
archives differ by 6-34%/1-16% and bary degree/Pade order scans are unstable
at 24 moments, so the MKCT quartic correlation archives are reconstruction
limited, not converged.  TEMPO `qah*`/`cah*` remain a distinct diagnostic
closure (keys retained, not equivalent to the MKCT starred closure).

## Workflows

```bash
# from source/ with the tempo (or mkct) environment active
python check_tempo.py --unit                       # ~10 s analytic/synthetic gates
python tempo.py -prefix T-smoke -outdir output/smoke   # ~0.3 s smoke run
python pt_tempo.py -prefix T-smoke -outdir output/smoke_pt -save-process
python tcl_generator.py -prefix A_base_line \
  -input output/data/A_base_line_refined_full/corrmat_tempo.npz \
  -outdir output/data/A_base_line_refined_full
python kernel_scan.py -prefix A_base_line \
  -tempo output/data/A_base_line_refined_full/corrmat_tempo.npz \
  -fit-tfs 2 4 8 -knots 0.15 0.2 0.25 0.33 0.5 -prop-tf 32 \
  -outdir output/data/A_base_line_refined_full
python tempo.py -prefix A-base_line -tf 2 -outdir output/data/A-base_line
python check_tempo.py --archive A-base_line        # vs mkct4oqs corrmat_heom
python refine_tempo.py \
  -coarse output/data/A-base_line/corrmat_tempo.npz \
           output/data/A-base_line_025/corrmat_tempo.npz \
           output/data/A-base_line_dt0125_tf2/corrmat_tempo.npz \
  -outdir output/data/A-base_line_refined
python memkernel.py -prefix A-base_line -method tempo -knot-spacing 0.2
python memkernel.py -prefix A-base_line -method tempo \
  -input output/data/A-base_line_refined/corrmat_tempo.npz \
  -outdir output/data/A-base_line_refined -knot-spacing 0.2
# local-only: extract the mkct4oqs barycentric kernel and compare
python propagate_kernel.py \
  -kernel output/data/A-base_line_refined4/kernel_tempo.npz \
  -prefix A-base_line -tf 32 -step 0.02 \
  -outdir output/data/A-base_line_refined4 \
  -ref-data ../../mkct4oqs/source/output/data
python tools/mkct_kernel.py -prefix A-base_line -mkct-root ../../mkct4oqs \
  -out /tmp/kernel_mkct.npz -tf 2 -dt 0.05
python compare_kernels.py -prefix A-base_line \
  -tempo output/data/A-base_line_refined/corrmat_tempo.npz \
  -mkct-kernel /tmp/kernel_mkct.npz \
  -outdir output/data/A-base_line_refined
python memkernel.py -prefix A-base_line -method heom \
  -input ../../mkct4oqs/source/output/data/A-base_line/corrmat_heom.npz \
  -dt-out 0.05 -tf 2
```

The production `A-base_line` window is `[0,32]` at `Tempo_dt=0.05` in the YAML;
the driver accepts `-dt`, `-tf`, `-eps`, `-chi-max`, `-memory`, `-nomega`,
`-ntau`, `-sweeps`, `-nproc`, `-outdir`, `-config-dir`, `-version`.  `-nproc`
runs the four initial basis columns as self-spawned child processes of the
same executable (a PyInstaller binary cannot answer loky's worker invocation;
the `T-smoke` test with `-nproc 4` matches `-nproc 1` to max diff `0.0`, and
the frozen verifier exercises `-nproc 2`).
`tools/push-binaries.sh tempo` uploads the published linux-x64 bundle and
configs to Yungu; production runs use `hpc-job` on the free `douwj` partition,
from node-local scratch (`tools/cluster/run_*.sh`: `run_long.sh`,
`run_fine.sh`, `run_mid4.sh`, `run_mid8.sh`, `run_long025_cols.sh`,
`run_bf_tf8.sh`, `run_bf_tf8_dt05.sh`, `run_ef_tf8.sh`,
`run_production_dt05.sh`, `run_production_dt025.sh`, `run_production_A.sh`,
`run_clean_*`, `run_audit_chm_dt0125.sh`).

Production data workflow (A-F; `G-linear_quad` excluded until the quadratic
TEMPO influence functional exists): cluster columns are combined with
`combine_columns.py`, refined `dt=0.05/0.025` with `refine_tempo.py`, and the
canonical `source/output/data/<scenario>/` holds `corrmat_tempo.npz`,
`kernel_tempo.npz`, `kernel_compare.{json,txt}`, `kernel_scan.{json,md}` and
`tcl_tempo.npz`.  `tools/release-data.sh --plan|--pack|--release` packs the six
scenario zips + `SHA256SUMS` into a public `data-YYYYMMDD` release;
`tools/fetch-data.sh` downloads/verifies the newest `data-*` release into
`source/output/data/`.  Publishing a data release happens only on explicit
request.  The column script
stages the frozen bundle to node-local `/tmp` before running (NFS mmap hit
SIGBUS after 39 min on a direct run) and keeps persistent `colK.npz` files;
`combine_columns.py` rebuilds `corrmat_tempo.npz` from them.  `-nproc` uses
self-spawned child processes of the frozen executable; joblib/loky cannot
launch a PyInstaller binary as its worker.

## Validation

Unit gates run in CI on every source/config change:
`alpha(0)` vs mpmath quadrature (`1.4e-13`), `Omega` (0 dev), free evolution
(`9e-15`), MPS compression (`4.5e-15`), synthetic exponential-kernel fit
(`K_rel 8.9e-6`), exact single-oscillator dynamics (first-order dt
convergence, `6.6e-3 -> 3.2e-3` for `dt=0.1 -> 0.05`), influence-MPS vs
path-MPS (`1.5e-6`), synthetic TCL (`3.1e-7`), quadratic single-mode free limit
(`2.2e-16`) and synthetic kernel propagation (`5.1e-4`).
Reference gates need the local mkct4oqs archives and are run locally or on the
cluster: on `A-base_line` `[0,2]` the C error vs HEOM is 1.45% / 0.720% /
0.346% at `dt=0.05/0.025/0.0125`, Richardson-refined C is 0.100%, and the
refined fitted kernel differs from the HEOM-derived fitted kernel by 3.96%
Frobenius and directly from the mkct4oqs barycentric kernel by 5.21%
(residuals 2.9e-4 / 2.4e-4; the HEOM-derived fit itself differs from the
barycentric kernel by 3.55%).

Production on the Yungu `douwj` frozen binary (one core, 44.0 min wall,
0.88 GB peak RSS for the full four-column `dt=0.05` run):
- `dt=0.05`, `[0,32]`, full history, `eps=1e-8`, `chi_max=32`: C vs HEOM
  global relative Frobenius 0.642% (max abs 2.13e-2); window errors 1.453%
  `t<=2`, 1.332% `t<=4`, 1.099% `t<=8`, 0.841% `t<=16`.
- Richardson `0.05/0.025` archive on `[0,4]`: C vs HEOM 0.252%; fitted kernel
  (`fit_tf=4`, `knot_spacing=0.25`) differs from the HEOM-derived fit by 2.04%
  and from the mkct4oqs barycentric kernel by 6.01% (HEOM fit vs barycentric
  6.23%).  Three-way refinement on `[0,2]` gave 0.100% C.
- The `dt=0.025` `[0,8]` run (6.6 min) measured C vs HEOM 0.591% global
  (0.719% `t<=2`, 0.678% `t<=4`); R1 `[0,8]` C error 0.338%.
- Full `dt=0.025` `[0,32]` (4-column staged runner, 4 cores, 44.0 min wall,
  6.68 GB peak RSS): C vs HEOM global 0.398% (max abs 1.05e-2) with the old
  fixed-512 omega grid; with the adaptive omega grid and analytic strip Fourier
  the final A-F production table below supersedes it.
- Final A-F production data (adaptive omega, R1 `dt=0.05/0.025`, full config
  windows, frozen binary, canonical `source/output/data/<scenario>/`):
  `qhm` C vs HEOM global relative Frobenius = `A 0.263%`, `B 0.287%`,
  `C 0.344%`, `D 0.156%`, `E 0.495%`, `F 0.166%`; classical `chm` C
  vs the stored mkct4oqs barycentric archive = `A 1.18%`, `B 1.05%`,
  `C 3.34%`, `D 1.49%`, `E 0.98%`, `F 1.13%` (first-order classical
  influence scheme; see the single-mode QCLE gate); fitted kernel
  (`fit_tf=8`, `knot_spacing=0.25`) vs HEOM fit = `A 2.087%`, `B 1.867%`,
  `C 0.643%`, `D 2.889%`, `E 2.024%`, `F 1.830%`; vs mkct4oqs barycentric
  kernel = `6.028 / 5.442 / 13.836 / 3.462 / 7.165 / 3.429%`.  Cluster wall
  times: `dt=0.05` B-F 25.9 min on 20 cores (12.4 GB); `dt=0.025` B-F
  96.6 min on 20 cores (18.4 GB); A both grids 41.5 min on 8 cores.
- Marching the GQME from the TEMPO kernel fitted on refined `[0,4]`
  (`propagate_kernel.py -tf 32 -step 0.02`) reproduces HEOM C(t) to 0.488%
  global relative Frobenius (max abs 3.27e-3; 0.116% `t<=2`, 0.251% `t<=4`,
  0.379% `t<=8`, 0.458% `t<=16`).  This is the kernel-to-long-time closure
  test; the synthetic kernel propagation gate is `<5e-3`.
- Linear robustness scenarios B–F, `[0,8]` at `dt=0.025` (frozen binary,
  RF=4 cores each): C vs HEOM global relative Frobenius `B 0.602%`,
  `C 0.457%`, `D 0.626%`, `E 0.464%`, `F 0.876%`; Richardson `0.05/0.025`
  archives give `B 0.337%`, `C 0.267%`, `D 0.200%`, `E 0.293%`,
  `F 0.181%`.  Kernels fitted on `[0,4]` (`knot_spacing=0.25`) differ from
  the HEOM-derived kernels by `B 1.82%`, `C 0.637%`, `D 2.83%`,
  `E 1.95%`, `F 1.82%` (`[0,2]`, `knot_spacing=0.2`: 3.67 / 0.99 / 4.32 /
  3.23 / 3.34%); raw `dt=0.025` kernels are 28–34% off, so refinement is
  required for kernel extraction.
Quartic Hartree-decoupled TEMPO production (`qah*`/`cah*`, R1
`dt=0.05/0.025`, full windows) against the exact MKCT reference:
`qah*` vs `qah` = A 27.05%, B 14.77%, C 35.16%, D 22.58%, E 27.67%,
F 40.44%; `cah*` vs `cah` = A 42.14%, B 19.04%, C 49.39%, D 37.32%,
E 62.34%, F 42.73%.  Against the MKCT Gaussian-decoupling series:
`qah*` vs `qah*` = 29.84 / 16.75 / 42.75 / 25.80 / 20.73 / 45.17%;
`cah*` vs `cah*` = 47.00 / 22.01 / 53.79 / 40.81 / 66.70 / 48.45%.
The differences are the non-Gaussian content omitted by the Gaussian closure;
the quartic single-mode unit gate matches exact quartic dynamics at `1.14e-2`
at `t=1`.  All numerical claims carry the command and the measured value.

Session check: `source/tools/session_check.sh`

## CI and frozen binaries

`.github/workflows/ci.yaml`: `syntax`, cached conda env `build_env`,
`config`, and `unit` (`python check_tempo.py --unit`).
`.github/workflows/binaries.yaml` runs when CI is green on `main`: builds
linux-x64/linux-arm64 in `manylinux_2_28`, macos-arm64 on `macos-15`, verifies
the frozen `tempo` executable with `tools/verify_binary.py`, audits the glibc
2.28 floor, runs the tarball in bare `rockylinux:9`, and publishes release
`bin-<sha7>`.  `bash tools/fetch-binaries.sh tempo` checks out and verifies the
host bundle; `bash tools/push-binaries.sh tempo` installs it on the cluster.

## Git style

See the global `repo-rules` skill (`type(scope): summary`; commit only when
asked; never commit output or secrets).  Commit scopes: `tempo`, `kernel`,
`mps`, `config`, `ci`, `tools`, `docs`.
