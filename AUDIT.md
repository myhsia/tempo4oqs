# Correctness audit (2026-12-31)

This note records the independent check of the CHM/QAH/CAH comparisons after
the clean regeneration and the validation of the companion `mkct4oqs` archives.
All numbers are global relative Frobenius errors over the full production
window, measured on the clean TEMPO R1 (`dt=0.05/0.025`) archives and the
public `mkct4oqs` `data-20261223` archives.

## TEMPO side (clean regeneration)

| case | reference | A | B | C | D | E | F |
|------|-----------|---|---|---|---|---|---|
| qhm | HEOM | 0.263% | 0.287% | 0.344% | 0.156% | 0.502% | 0.166% |
| chm | MKCT bary | 1.181% | 1.049% | 3.340% | 1.494% | 0.977% | 1.132% |
| chm | MKCT pade | 1.998% | 6.679% | 1.576% | 2.355% | 3.361% | 0.794% |
| qah* | MKCT qah (exact top engine) | 27.07% | 14.77% | 35.16% | 22.58% | 27.68% | 40.43% |
| cah* | MKCT cah (exact top engine) | 42.14% | 19.04% | 49.39% | 37.32% | 62.34% | 42.73% |

Unit gates pass: exact harmonic alpha(0)/K(0)/Omega, MPS compression,
influence-MPS vs path-MPS, TCL synthetic, classical single-mode QCLE
`6.9e-3` at `dt=0.05`, quartic closure `a=0` equivalence `8.7e-19`,
exact single-mode quartic `1.14e-2` at `t=1`, kernel synthesis/propagation.

### CHM convergence

TEMPO CHM on A-base_line against the MKCT bary and pade archives:

| run | vs bary | vs pade |
|-----|---------|---------|
| dt=0.05 | 1.520% | 2.159% |
| dt=0.025 | 1.311% | 2.048% |
| dt=0.0125 | 1.269% | 1.997% |
| R1 (0.05/0.025) | 1.181% | 1.998% |

The TEMPO sequence converges (slowly, first-order-centred-strip) to a curve
about 1.2% from MKCT bary and about 2.0% from MKCT pade.  The residual is
therefore not removed by the TEMPO time step; it is at the scale of the MKCT
bary reconstruction error itself (see below).  TEMPO's independent
single-mode classical gate passes at `6.9e-3`, so this is attributed to the
MKCT bary reconstruction, not a TEMPO classical-kernel bug.

## MKCT side

Validation suites:

- `check_y.py --algebra --merge --canonical --matching --discrete --classical
  --scale --table --kernels --moment --count`: **38/38 pass**, including the
  exact two-mode quartic quantum/classical gates and single-oscillator
  moments.
- `check_anharm.py --wick --lb`: **14/14 pass**.
- `check_bary.py --bary --jfraction`: **14/14 pass**.
- `check_y.py --archive` for A, C, D, E, F: all pass.  B-no_bias reports one
  `qhm` scalar gate at `5.0e-1`, which is only a zero-moment roundoff
  (`-4.2e-22` against `-8.5e-22` on order 4; orders 1–9 otherwise match to
  `1e-13` or better), not a physical discrepancy.

However the reconstructed correlation archives themselves disagree between
the two independent MKCT reconstructions (bary vs pade):

| scenario | qhm | qah | chm | cah |
|---|---:|---:|---:|---:|
| A-base_line | 2.02% | 29.15% | 1.61% | 16.39% |
| B-no_bias | 2.34% | 9.78% | 6.51% | 3.23% |
| C-fast_bath | 0.97% | 16.95% | 2.23% | 1.35% |
| D-slow_bath | 0.64% | 26.84% | 1.75% | 3.45% |
| E-lowT | 0.70% | 34.19% | 3.54% | 9.16% |
| F-highT | 0.55% | 6.05% | 1.29% | 0.92% |

For the quantum harmonic case, where HEOM is an independent exact reference,
MKCT bary vs HEOM is `0.401–1.091%` and pade vs HEOM is `0.380–2.280%`
(TEMPO R1 vs HEOM is `0.156–0.502%`, so TEMPO is closer to HEOM than either
MKCT reconstruction in these windows).  For quartic `qah`/`cah`, where no
independent exact spin-boson correlation matrix is available, the two MKCT
reconstructions differ by up to 34% / 16%; a degree scan of MKCT bary on
A-base_line `qah` varies by 29–50% between nearby degrees and a Pade-order
scan varies by 5.6–25.6%.  A high-precision comparison of the elementwise Pade
denominator solves shows only `1e-11` double-vs-mpmath difference, so the
instability is not a simple double-precision linear-solve bug; it reflects the
moment truncation/rational reconstruction becoming unreliable for the slowly
decaying exact quartic moments at the archived 24 moments.

## Attribution

- **TEMPO QHM**: validated; better than 0.5% against HEOM on all clean R1
  windows.
- **TEMPO CHM**: converged against its own dt ladder and single-mode exact
  gate; the remaining 1–3% difference from MKCT bary is dominated by the
  MKCT bary reconstruction error (bary-vs-pade CHM is 1.3–6.5%, and MKCT
  bary-vs-HEOM QHM is 0.4–1.1% with the same reconstruction machinery).
- **TEMPO QAH*/CAH***: the distinct Hartree closure stays deliberately
  diagnostic; its `qah*`/`cah*` keys are retained, but it is not the MKCT
  starred closure and not exact quartic dynamics.  The single-mode closure is
  accurate to `1.1e-2` at `t=1`; the remaining differences are the
  non-Gaussian content omitted by the closure and the different closure
  frame, not an implementation bug.
- **MKCT exact QAH/CAH**: the exact moment engine passes its independent
  gates, but its archived bary/pade correlation matrices for quartic baths are
  not converged with 24 moments; they should not be treated as an exact
  dynamical reference until the moment-to-kernel reconstruction is improved
  (more moments and/or a more stable resummation) and independently
  converged.

## Update 2026-12-31: exact quartic TEMPO implemented

After this audit, exact quartic TEMPO (`qah`, `cah`) was implemented in
`source/library/tempo_core/exact_quartic.py` using the continuum pairing rule:
the continuum quartic bath influence functional is Gaussian with the exact
single-oscillator quartic two-point function, evaluated from the exact quantum
eigenbasis or the exact classical energy-angle Fourier spectrum.  Gates:
`a=0` harmonic match `2.05e-5` quantum / `1.10e-5` classical, and exact
single-mode quantum quartic `3.55e-3` at `t=1`.  The canonical
`corrmat_tempo.npz` now contains TEMPO exact `qah`/`cah`; MKCT bary/pade remain
external comparison references.  The exact TEMPO R1 versus MKCT bary/pade
differences (A-F) are recorded in each `quartic_compare.json`.

## Post-exact-implementation bug hunt (2026-12-31)

Checks against the first fear that the large exact-TEMPO vs MKCT-bary
difference hides a formula error:

- Exact quartic transitions at `a=0` reproduce the harmonic coefficients to
  `2.05e-5` (quantum) and `1.10e-5` (classical).
- Exact single-oscillator quantum quartic against the Fock-space reference
  agrees to `3.55e-3` at `t=1`; Fock-level convergence is obtained by
  `nlev=100`.
- The second moment of the exact TEMPO bath (`alpha(0)` from the exact
  transition kernel) gives `K(0)` from the stored MKCT exact `qah` moment
  `2.2730812`; exact TEMPO gives `2.27356` (`nlev=100`, `2.27364` at
  `nlev=200`), an error of `0.02%`; classical exact TEMPO gives `1.46378`
  against the MKCT `cah` moment `1.46662` (`0.19%`), with the same asymptotic
  limit in energy/Fourier quadrature.
- Therefore the exact TEMPO bath kernel agrees with the validated MKCT exact
  moment hierarchy at short time to `0.02--0.2%`; the remaining 7--25%
  full-window differences from `mkct4oqs` `corrmat_bary.npz` are dominated by
  MKCT bary/pade reconstruction uncertainty (their mutual difference is
  6--34% for `qah`, 1--16% for `cah`, with bary degree scan variation
  29--50%).  No formula error was found on either side at the moment level;
  the MKCT exact correlation reconstructor remains the weak link.
