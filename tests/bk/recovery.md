# Implicit cooling solver and BK performance controls

The [inductive example](inductive.py) solves for the distribution on two
momentum grids, the electric field and a single nonnegative drag frequency.
The following settings enable bounded recovery for this problem. Run from
the fork root with the usual DREAM build and MKL PARDISO available.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export DREAM_BK_OPT=3 DREAM_BK_PROFILE=1
python3 -B tests/bk/test_recovery.py -v
```

For a new input, put `tests/bk` on the Python path and save the settings to
a fresh output directory. Set the feedback gain and both solver tolerances
explicitly. The seven-step example is for regression testing.

```python
from inductive import inductive

ds = inductive()
ds.solver.kinetic_krylov = 0
ds.solver.anderson_depth = 5
ds.solver.kinetic_recovery = True
ds.solver.kinetic_chord = 3
ds.solver.setMaxIterations(48)
ds.solver.kinetic_residual_tol = 1e-8
# inductive() sets the update tolerance to 1e-8 and supplies the absolute
# tolerances including 1e-12 V/m on E and 1e-6 /s on cooling_nu.
ds.save('settings.h5')
```

## Acceptance and recovery

The opt-in path uses nonlinear MKL without another linear backup, constant
`nt` with every state saved, FULL BK or FULL test-particle collisions, two
grids and implicit cooling on one cylindrical surface. It has been exercised
with prescribed, fully ionized deuterium and a prescribed temperature,
TCDF electric advection and a self-consistent field. The cooling controls
exclude kinetic atomic losses. No change to the adaptive neutral-quench
policy is needed.

1. Choose one acceleration method. Anderson uses a history of 1–12
   corrections. Newton–Krylov uses 1–24 directions. Zero disables a method.
   The alternate is Krylov with eight directions or Anderson with depth five.
2. The first residual follows a rebuild that initializes prescribed data
   and consumes the upwind startup of the flux limiter. This gives the base
   and trial the same physical interpolation. In Anderson mode the optional
   chord interval (1–12, default 1) limits the uses of a numerical
   factorization. The solver refreshes on iterations one and two and then
   periodically. Potentials and fluxes follow the current distribution.
   The chord approximation only changes the correction.
3. After the ordinary Newton update test, rebuild the equations at the
   candidate state. Test the actual projected cooling equation and, separately
   on each kinetic grid and radius, require
   `dt max |R| <= atol + kinetic_residual_tol max(|f|, |f_previous|)`.
   DREAM's generic residual warnings remain separate. Verify regional
   particle balances, positivity, induction and core temperature independently.
4. An iteration limit, failed factorization, failed chord solve or nonfinite
   kinetic residual triggers rollback. Restore the accepted unknowns,
   discard the failed correction history and factors, and try the alternate
   solver at the same endpoint. If both attempts fail, bisect the interval
   and apply the same procedure to each child. Three bisections along any
   path is the limit. Exhaustion exits with an error and a partial trajectory.
   The tolerances stay fixed. Configuration and output errors propagate.
5. The left child's state is saved before the right child starts. Use
   `grid/t` and every accepted `other/fluid/gammaFhot` right endpoint to
   integrate transfer. Rejected trials have no weight. Preserve the original
   prescribed temperature nodes when replaying subdivisions.

The [tests](test_recovery.py) force fallback, a split and exhaustion with
small iteration budgets. They compare restarted results with direct solves
and check that the failed endpoint is absent. The exact iteration counts
are regressions for this build and may depend on the linear algebra library.

## Performance settings

Record the following environment values along with the HDF5 input.
`DREAM_BK_OPT` is read once per process. Its cumulative levels are

| Value | Change |
|---|---|
| Unset or 0 | Standard kernel |
| 1 | Reuse work arrays and stencils, precompute grid factors and tabulate logarithms for the current state |
| 2 | Reuse projection endpoints and identical single-orbit full fitted coefficients and sparse rows |
| 3 | Interleave eight inverse rows while retaining summation order within each row |

Level 2 requires byte-identical populations on both grids and ion rates,
matching temperature and logarithm, and the same bound diffusion setting.
The code reevaluates face fluxes, transfers and the residual on cache hits.
Use level 0 when qualifying a new application against the original operator.

Set `DREAM_BK_PROFILE=1` for standard-error timing records. `BK_PROFILE`
gives seconds and calls for potentials, face construction, energy projection,
ion rates, ion terms and assembly within the inclusive rebuild. Matrix
insertion is separate. `SOLVER_PROFILE` counts nonlinear attempts including
failures, iterations, directional products, factorizations, sparsity changes,
chord solves and residual evaluations. The last solver record is the
evolution. The initializer can print a separate record. `kinetic_checks`
counts calls to the final nonlinear acceptance check. `max_kinetic_ratio`
is the largest accepted scaled kinetic residual. `OUTPUT_PROFILE` measures
the final save. Time the entire process separately for wall time and peak
memory. Inspect `KINETIC_REJECT` and `KINETIC_SPLIT` in the log to reconstruct
the cost of a difficult step.
