# Braams–Karney collisions in DREAM

This branch adds a relativistic electron self-collision operator. The
[local kernel](../../src/Equations/Kinetic/BraamsKarney.cpp) projects the
distribution onto Legendre modes, solves for five potentials and constructs
momentum and pitch fluxes. The [DREAM term](../../src/Equations/Kinetic/BraamsKarneyTerm.cpp)
assembles those fluxes on each radius across the hot and runaway grids.
Momentum is in units of electron rest mass times the speed of light.
The distribution integrates to the electron density in m⁻³.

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

The fitted scheme conserves number at shared faces and improves energy
balance. Check momentum drift, negative cells and regional residuals under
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
