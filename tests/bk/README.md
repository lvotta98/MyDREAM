# Braams–Karney collisions in DREAM

This branch adds a relativistic electron self-collision operator. The
[local kernel](../../src/Equations/Kinetic/BraamsKarney.cpp) projects the
distribution onto Legendre modes, solves for five potentials and constructs
momentum and pitch fluxes. The [DREAM term](../../src/Equations/Kinetic/BraamsKarneyTerm.cpp)
assembles those fluxes on each radius across the hot and runaway grids.
Momentum is in units of electron rest mass times the speed of light.
The distribution integrates to the electron density in m⁻³.

## Controlled cooling experiments

The default `ds.collisions.cooling_profile` is `COOLING_RADIAL`. The two
optional values in `DREAM.Settings.CollisionHandler` apply on one cylindrical
surface with the two FULL grids, zero `p_core`, prescribed temperature and
either feedback or a prescribed rate schedule. Use nonlinear iteration.

* `COOLING_SMOOTH` replaces the compact polynomial by
  $\exp[-2x^2/(1-x^2)]$ for $x=p/p_Q<1$ and zero beyond the cutoff.
* `COOLING_BALANCED` leaves the radial term intact and compensates its
  discrete parallel impulse by adjacent angular transfers at the donating
  momentum. The cutoff must be a face. The common direction is the sign of
  the lost momentum. Weight each allowed move by positive donor content
  times $1-\xi_{face}^2$ and normalize with the actual change of $p\xi$.
  At fixed momentum the correction preserves density and energy. A nonzero
  demand without a donor rejects the step. Check negativity independently.
  This control can fail even with a small moment defect.

Build `dreami` and `bk_checks`, then run
`python3 -B tests/bk/test_cooling_controls.py -v` with the environment in
[recovery.md](recovery.md). The [assembly probe](cooling_controls.cpp)
checks signs, support, moments and derivatives. These options are for
testing dependence on the cooling prescription.

## Choosing the operator

Stock collisions remain the default. The closed-cylinder benchmarks use
the following settings on a pitch-resolved kinetic population containing
the bulk and tail. The [relaxation test](../physics/bk_relaxation/bk_relaxation.py)
provides a complete example.

```python
import DREAM.Settings.CollisionHandler as Collisions

ds.collisions.kinetic_ee = Collisions.KINETIC_EE_BK
ds.collisions.bk_fitted_flux = True
ds.collisions.bk_log = 15.
ds.collisions.bk_modes = 12
ds.eqsys.j_ohm.setCorrectedConductivity(False)
```

- Full BK uses the evolving kinetic population in both collision arguments.
  Set `bk_ions = False` for electron-only relaxation.
- `KINETIC_EE_BK_LINEARIZED` includes the response of the coefficients to
  first order about a reference Maxwellian. With fitted fluxes on a cylinder,
  `bk_prescribed_reference = 1` follows prescribed cold density and temperature.
  The value 2 freezes the coefficients at the same instantaneous Maxwellian.
  These pilot controls require matching pitch faces across a split grid.
- `KINETIC_EE_BK_HOT_SELF` adds resolved self-collisions to the disjoint
  suprathermal model. Check the reciprocal energy exchange with its cold bath.
  Replacing the complete electron term in a disjoint model can violate that balance.

The fitted scheme conserves number at shared faces. Its scalar energy
projection solves for every nonzero closed-domain electron energy defect.
An activation threshold here would suppress the derivative of the tilt
for small perturbations, while the linearized operator retains it.
The physical residual and energy sum use a common rate times the
distribution difference plus an upwind drift, evaluated in long double.
The frozen sparse matrix still uses double coefficients. Near cancellation
its row sum can lose precision. Check the physical residual directly.

The native `dream/braamskarney` test includes weak tails at 100 and 10 eV.
It checks the one-sided derivative at two amplitudes and the closed
energy moment relative to the one-way energy flow. Repeat the assembled
test below on platforms where long double has different precision.
The linearized operator can still generate negative densities in empty
cells. Check momentum drift, negative cells and regional residuals under
refinement. In toroidal runs check pitch symmetry, trapped orbit coverage
and poloidal quadrature separately. A sparse quadrature can miss trapped
cells entirely. A current above a varying threshold alone cannot establish
a change in runaway production.

## Running the checks

Use a normal [DREAM build](../../README.md) with its generated atomic files,
the softlib submodule and tests enabled. Run from the repository root.
The Python checks need DREAM's dependencies including NumPy, h5py and
SciPy. The loss probes also use pandas. The short quench evolutions use
PETSc with MKL PARDISO. The optional target builds the linked probes.
The default build directory for the scripts is `build`.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/py" DREAMPATH="$PWD"
cmake -S . -B build -DDREAM_BUILD_TESTS=ON
cmake --build build --target dreamtests bk_checks -j4
build/tests/cxx/dreamtests dream/braamskarney
python3 tests/physics/runtests.py bk_relaxation
python3 tests/bk/test_reference.py
python3 tests/bk/compare_kernel.py
build/tests/bk/bk_invariants
python3 tests/bk/test_prescribed.py
python3 tests/bk/losses/test_control.py
python3 tests/bk/losses/check_source.py
python3 tests/bk/losses/recoil.py
```

The reference and kernel tests compare independent potential integrals
and Beliaev–Budker tensor coefficients against the implementation. The
prescribed test differentiates full BK with a centered perturbation and
compares with both pilot models. The loss tests exercise settings, rollback,
bath exchange, thermal coefficients and monoenergetic shells. They also
report finite-difference Jacobian discrepancies. Small ion-heat derivatives
remain sensitive to cancellation. The recoil script requires a C++17
compiler and prints errors against an independent velocity integral.

The two compressed **BKLOSS1** inputs in [losses/data](losses/data) are
the corrected H/D/Ne tables from the 17 December 2026 study. The helper
checks SHA-256 and expands them under `build/tests/bk/data`. The primary
table uses matched FAC excitation grids, with plane-wave values for
negative samples. The inverse projection provides a sensitivity control.
Agreement with thermal coefficients alone cannot establish fast-electron
stopping. Earlier mismatched excitation tables are excluded.

Additional drivers write diagnostics to a directory of your choice.

```bash
python3 tests/bk/conductivity.py build/bk-current --theta 0.1 --np 108
python3 tests/bk/interface.py build/bk-transfer --split 20
```

See the [drift and beam regression](../physics/bk_relaxation/README.md)
for the reference measurements and numerical limitations.

## Prescribed cooling on a kinetic cylinder

[The inductive example](inductive.py) starts at 10 keV and 1 MA/m² on a
single cylindrical surface. It uses a 100 µs exponential temperature decay,
an 80 × 8 grid split at p = 1.2 and four BK harmonics. Seven 2 µs steps
exercise the coupled field and drag. This short interval tests the equations
before the cold hold. Run the following from the repository root with the
build and environment above.

```bash
python3 -B tests/bk/test_cooling.py
```

All cooling controls are optional. The hot grid uses an inward upwind flux
with velocity −ν p [1 − (p/p_Q)²]² below `cooling_cutoff` and zero above.
The example sets p_Q = 0.8. Choose one drive for a given run.

* A scalar `cooling_rate` in s⁻¹ acts until `cooling_duration` in seconds.
* `ds.collisions.setCoolingSchedule(times, rates)` takes N+1 increasing
  local time edges in seconds and N nonnegative rates in s⁻¹. Each actual
  timestep averages the overlap with all intervals. The rate vanishes
  outside the schedule.
* `ds.collisions.setCoolingFeedback(1e7)` solves for `eqsys/cooling_nu`
  with a gain in s⁻¹. This needs one cylindrical cell, prescribed
  `T_cold`, nonlinear evolution and a cutoff above 0.2. In cells below
  p = 0.2, let E be kinetic energy in eV and take μ and V as its mean
  and variance in a Maxwell–Jüttner target at the prescribed T on those
  cells. The frequency is the positive part of the gain times
  ∑ (E − μ) f_hot ΔV divided by the previous total density and V/T.
  The term can cool during a temperature hold. A Maxwellian bath at
  the target temperature has zero centered moment.

Use either scheduled or feedback cooling without kinetic atomic losses.
`ds.collisions.bk_thermal_log = True` selects the thermal logarithm for
FULL BK with ion scattering, prescribed temperature and
`LNLAMBDA_THERMAL`. Omit a fixed kinetic log and atomic losses in this
mode. The default BK logarithm stays fixed. The same thermal option
works for the two prescribed references on one cylinder with both FULL
grids, prescribed density and temperature, matching pitch faces, zero
`p_core` and fitted fluxes. The reference cache tracks density,
temperature and the active logarithm. See [recovery](recovery.md).

Run `python3 -B tests/bk/test_phase3.py` after building `bk_checks`.
The separate [probe](phase3.cpp) takes a settings file, `rates` or
`derivative`, and an output CSV path. Use the Q300 single D cylinder
with a 1.2 split and matching pitch grids. The rates probe assumes
2 × 10¹⁹ m⁻³, fixed log 15 or the common thermal log, and also varies
the ion density at fixed reference density to exercise the log cache.
The derivative test uses only electron collisions. For each weak tail,
compare the finite difference with the linear response at two adjacent
amplitudes above the equilibrium residual floor. At very small amplitudes
subtraction error can dominate. Check the quadratic remainder separately
for centered smooth perturbations.

[The checks](test_cooling.py) compare fractional and multi-interval
overlap, thermal and fixed logarithms at constant temperature, and a
prescribed replay of the actual implicit frequencies. They reconstruct
the feedback moment, the charge inventory, signed transfer and induction
equation. [The linked probe](coupled.cpp) differentiates the installed
equations, including the inactive hot-tail source and cooling branches.
A core-only perturbation reaches the upper grid through evolving BK
coefficients. The probe compares forward and centered differences there
after startup interpolation has settled.

## Neutral-injection regression

[The benchmark](losses/benchmark.py) uses one zero-field cylinder, a
fixed logarithm of 15 and the corrected table. Initial electrons are
99% at 10 keV and 1% at 50 eV. Ionized D starts at 2 × 10¹⁹ m⁻³. Injected
D, H and Ne start neutral at 1 eV with densities 5 × 10²⁰, 5 × 10²⁰ and
2 × 10¹⁹ m⁻³. KINETIC (K) includes both electron components in the
distribution. SUPERTHERMAL (S) uses resolved hot self-collisions and a
separate thermal bath with matched recoil. Suffix 1 selects continuous
drag and 4 selects finite jumps.

```bash
python3 -B tests/bk/losses/test_bath.py
python3 -B tests/bk/losses/benchmark.py
# Optional full 1 ms benchmark, one run at a time
python3 -B tests/bk/losses/benchmark.py --long --models K1 K4 S1 S4 --out build/neutral
```

[The bath probe](losses/bath_source.cpp) checks charge and energy
exchange in both S models. [The recoil check](losses/source.cpp)
compares the upper-grid response to ion energy with an independently
differentiated face flux. Differencing total source rates can lose
accuracy in this weak direction.

The default 2 ns runs exercise the initial ionization burst. Both
durations use 192 cells and the tighter time controls. The benchmark
checks physical balances and compares bulk observables with local
`f8aca849` runs to 0.1% on the same grids. Optional `--out` retains
fresh model directories. Use a new destination for a repeat.

| Model | Mesh | First crossing of 20 eV at full duration |
|---|---|---|
| K1 | focused | 71.78 µs |
| K4 | focused | 71.83 µs |
| S1 | bands | 100.32 µs |
| S4 | bands | 100.25 µs |

For convergence, `benchmark(model, duration=1e-3, mesh=192, fine_time=True)`
also accepts the 160-cell controls and a 256-cell S check. Use
`fine_time=False` for the larger time limits. The original bulk
criterion is 3%. K passed at 160/192. The redistributed S comparison
at 192/256 reached 3.66% temperature and 3.70% electron energy spread.
Review accepted these spreads only for this benchmark's bulk evolution.
Late tail survival remains unqualified. The upper population here also
changes through local births and capture.

## Automatic cooling recovery

See [Solver settings, retries and profiling](recovery.md) for the opt-in
two-grid policy, the compact recovery regression and the BK kernel controls.
