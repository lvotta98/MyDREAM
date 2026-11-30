"""Closed-cylinder, fitted full-BK relaxation of a drifting gas and unequal beams."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from scipy.optimize import root

REPO = Path(__file__).resolve().parents[3]
if __name__ == '__main__':
    sys.path.insert(0, str(REPO / 'py'))

from DREAM import DREAMSettings
import DREAM.Settings.CollisionHandler as Collisions
import DREAM.Settings.Equations.HotElectronDistribution as Hot
import DREAM.Settings.Equations.IonSpecies as Ions
import DREAM.Settings.Equations.RunawayElectrons as Runaways
import DREAM.Settings.Solver as Solver

REST_KEV = 510.99895
DENSITY = 2e19
END_TIME = 0.14
LOG_LAMBDA = 15.


def initial_state(case, p, xi, volume):
    if case == 'drift':
        theta, boost = 0.08, 0.28
    else:
        theta = 10 / REST_KEV
        boost = 3*np.sqrt(2*theta)
    base = (1 - np.hypot(1, boost)*np.hypot(1, p)) / theta
    odd = boost*xi[:, None]*p / theta
    f = np.exp(base + odd)
    if case == 'beams':
        f += 0.6*np.exp(base - odd)
    return f * (DENSITY / np.sum(volume*f))


def settings(pf, xf, f, steps, modes, case, duration):
    ds = DREAMSettings()
    ds.collisions.kinetic_ee = Collisions.KINETIC_EE_BK
    ds.collisions.bk_fitted_flux = True
    ds.collisions.bk_ions = False
    ds.collisions.bk_log = LOG_LAMBDA
    ds.collisions.bk_modes = modes
    ds.eqsys.E_field.setPrescribedData(0.)
    # Numerical thermal scale used by the fitted quadrature. No collision bath.
    ds.eqsys.T_cold.setPrescribedData((0.08 if case == 'drift' else 0.12)*REST_KEV*1000)
    ds.eqsys.n_i.addIon(name='D', Z=1, iontype=Ions.IONS_PRESCRIBED_FULLY_IONIZED, n=DENSITY)
    ds.eqsys.f_hot.setParticleSource(Hot.PARTICLE_SOURCE_ZERO)
    ds.eqsys.n_re.setAvalanche(Runaways.AVALANCHE_MODE_NEGLECT)
    ds.eqsys.j_ohm.setCorrectedConductivity(False)
    ds.eqsys.f_hot.setInitialValue(f[None], r=[0.], p=(pf[1:]+pf[:-1])/2, xi=(xf[1:]+xf[:-1])/2)
    ds.radialgrid.setB0(1.)
    ds.radialgrid.setMinorRadius(0.1)
    ds.radialgrid.setWallRadius(0.1)
    ds.radialgrid.setNr(1)
    ds.hottailgrid.setCustomGrid(p_f=pf, xi_f=xf)
    ds.runawaygrid.setEnabled(False)
    ds.solver.setType(Solver.NONLINEAR)
    ds.solver.tolerance.set(reltol=1e-9)
    for name in ('j_re', 'j_hot', 'j_tot', 'j_ohm', 'I_p', 'psi_p', 'psi_edge', 'psi_wall'):
        ds.solver.tolerance.set(name, abstol=1e-5)
    ds.timestep.setTmax(duration)
    ds.timestep.setNt(steps)
    return ds


def thermal_parameters(slopes):
    # log f = const - gamma_bulk*(gamma-1)/theta + u_bulk*p_parallel/theta
    alpha, eta = -slopes[0], slopes[1]
    if not alpha > abs(eta):
        raise ValueError('Unphysical thermal slopes')
    return float(REST_KEV / np.sqrt(alpha**2 - eta**2)), float(eta / alpha)


def analyze(path, duration=END_TIME):
    with h5py.File(path) as h:
        grid = h['grid/hottail']
        p, xi = grid['p1'][:], grid['p2'][:]
        volume = grid['Vprime'][0] / h['grid/VpVol'][0] * grid['dp1'][:] * grid['dp2'][:][:, None]
        f = h['eqsys/f_hot'][:, 0].reshape(-1, volume.size)
        time = h['grid/t'][:]
    np.testing.assert_allclose(time[-1], duration, rtol=1e-12, atol=0)
    if not np.isfinite(f).all():
        raise ValueError('Nonfinite saved distribution')
    volume = volume.ravel()
    mass = f*volume
    n = mass.sum(axis=1)
    probability = mass/n[:, None]
    eps = np.tile(p*p/(np.hypot(1, p)+1), len(xi))
    parallel = (xi[:, None]*p).ravel()
    features = np.column_stack((eps, parallel))
    means = probability @ features

    def thermal_mass(slopes):
        exponent = features @ slopes
        measure = volume*np.exp(exponent-exponent.max())
        return measure/measure.sum()

    # Predict the sampled equilibrium from the two initial intensive moments.
    predicted = root(lambda s: thermal_mass(s) @ features - means[0], [-10., 2.], tol=1e-11)
    if not predicted.success:
        raise ValueError(predicted.message)
    target = thermal_mass(predicted.x)
    target_T, target_beta = thermal_parameters(predicted.x)
    # Independent shape measurement, a particle-weighted log-linear fit.
    positive = f[-1] > 0
    w = np.sqrt(probability[-1, positive])
    design = np.column_stack((np.ones(positive.sum()), features[positive]))
    coef = np.linalg.lstsq(design*w[:, None], w*np.log(f[-1, positive]), rcond=None)[0]
    final_T, final_beta = thermal_parameters(coef[1:])
    tv = 0.5*np.abs(probability-target).sum(axis=1)
    energy, momentum = (mass @ features).T
    nu = 3.759274274473965e-19*LOG_LAMBDA*n[0]/(4*np.pi)
    tau = (2*target_T/REST_KEV)**1.5/nu
    return dict(initial_T_prediction_keV=target_T, initial_beta_prediction=target_beta,
                final_shape_T_keV=final_T, final_shape_beta=final_beta, thermal_times=time[-1]/tau,
                initial_TV=float(tv[0]), final_TV=float(tv[-1]), max_TV=float(tv.max()),
                max_number_drift=float(np.max(abs(n/n[0]-1))),
                max_energy_drift=float(np.max(abs(energy/energy[0]-1))),
                max_signed_momentum_drift=float(np.max(abs(momentum/momentum[0]-1))),
                final_signed_momentum_change=float(momentum[-1]/momentum[0]-1),
                max_negative_fraction=float(np.max(-np.minimum(probability, 0).sum(axis=1))))


def simulate(case, np_cells, nx, dest, steps=60, modes=12, pmax=4., duration=END_TIME):
    dest = Path(dest).resolve()
    dest.mkdir(exist_ok=True, parents=True)
    pf = pmax*np.linspace(0, 1, np_cells+1)**1.25
    xf = -np.cos(np.linspace(0, np.pi, nx+1))
    p, xi = (pf[1:]+pf[:-1])/2, (xf[1:]+xf[:-1])/2
    vol = 2*np.pi*p*p*np.diff(pf)*np.diff(xf)[:, None]
    f = initial_state(case, p, xi, vol)
    ds = settings(pf, xf, f, steps, modes, case, duration)
    output = dest/'output.h5'
    ds.output.setFilename(str(output))
    ds.save(str(dest/'settings.h5'))
    exe = REPO/'build/iface/dreami'
    with (dest/'dream.log').open('w') as log:
        subprocess.run([exe, dest/'settings.h5'], cwd=dest, stdout=log, stderr=subprocess.STDOUT,
                       env=dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'), check=True)
    result = dict(case=case, np=np_cells, nxi=nx, steps=steps, modes=modes, pmax=pmax, duration=duration, **analyze(output, duration))
    (dest/'measurement.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result


def run(args):
    """Physics-suite entry point. Use a fresh directory for each test invocation."""
    if not hasattr(Collisions, 'KINETIC_EE_BK'):
        raise RuntimeError(f'The physics runner loaded {Collisions.__file__}. '
                           f'Set PYTHONPATH to {REPO / "py"} for this checkout.')
    with TemporaryDirectory(prefix='dream-bk-relaxation-') as tmp:
        for case in ('drift', 'beams'):
            values = {}
            for np_cells, nx in ((24, 16), (48, 16), (24, 32), (48, 32)):
                folder = Path(tmp) / f'{case}-{np_cells}x{nx}'
                m = simulate(case, np_cells, nx, folder)
                values[np_cells, nx] = m
                print(f"{case} {np_cells}x{nx}: max |dP/P0|={m['max_signed_momentum_drift']:.3g}, "
                      f"final TV={m['final_TV']:.3g}")
                if max(m['max_number_drift'], m['max_energy_drift']) > 1e-7 or m['max_negative_fraction'] > 1e-12:
                    return False

            fine = values[48, 32]
            # At the test horizon, require sub-percent errors on the fine mesh
            # and an improvement on refining each coordinate separately.
            metrics = ['max_signed_momentum_drift']
            if case == 'drift':
                metrics.append('max_TV')
            for key in metrics:
                if fine[key] < 1e-8:
                    continue
                if not (fine[key] < 0.01 and
                        fine[key] < min(values[24, 32][key], values[48, 16][key]) and
                        fine[key] < 0.6*values[24, 16][key]):
                    print(f'{case} failed the absolute or refinement criterion for {key}.')
                    return False
            if abs(fine['final_shape_T_keV']/fine['initial_T_prediction_keV']-1) > 0.01:
                return False
            if abs(fine['final_shape_beta']/fine['initial_beta_prediction']-1) > 0.01:
                return False
            if case == 'drift' and (fine['initial_TV'] > 1e-10 or fine['max_TV'] > 0.01):
                return False
            if case == 'beams' and not (fine['initial_TV'] > 0.5 and fine['final_TV'] < 0.01*fine['initial_TV']):
                return False
    return True


if __name__ == '__main__':
    if len(sys.argv) == 1:
        sys.exit(0 if run({}) else 1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('drift', 'beams'))
    parser.add_argument('np', type=int)
    parser.add_argument('nxi', type=int)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--steps', type=int, default=60)
    parser.add_argument('--modes', type=int, default=12)
    parser.add_argument('--pmax', type=float, default=4.)
    parser.add_argument('--duration', type=float, default=END_TIME)
    args = parser.parse_args()
    print(simulate(args.case, args.np, args.nxi, args.directory, args.steps, args.modes, args.pmax, args.duration))
