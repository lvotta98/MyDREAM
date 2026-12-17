"""One-cell neutral injection regression, KINETIC and separate-bath SUPERTHERMAL."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import quench
from diagnostics import metrics

MODELS = ('K1', 'K4', 'S1', 'S4')


def benchmark(model, duration=2e-9, mesh=192, fine_time=True):
    """Accepted grid families with original mixed initial condition and fixed log."""
    if model not in MODELS:
        raise ValueError(model)
    bath = model.startswith('S')
    ratio = 2 if fine_time else 1
    return quench.Case(
        light=1e21, hydrogen=.5, neon=2e19, duration=duration,
        hot=1e4, cold=50., frac=.01, injected=1., field=0., log=15.,
        arm=4 if bath else 2, mode=int(model[1]), table='neon.dat',
        fitted_recoil=True, bath_recoil=bath,
        grading='bands' if bath else 'focused', mesh=mesh, pitch=4, modes=1,
        split=True, cutoff=2.4, limit=.025/ratio, dtfast=2.5e-6/ratio,
        dtmax=1e-5/ratio, dt0=(5e-13 if bath else 5e-10)/ratio,
        tol=1e-8, iontol=1e-9, residual=1e-6, iterations=65, checkpoint=150,
    )


# At f8aca849 with the corrected neon table, 192 cells and tight time limits.
# Columns are Te [eV], We [J/m^3], ne [m^-3], photons [J/m^3], <Z_Ne>
# and additionally the interpolated 20 eV crossing [s] for the 1 ms histories.
SHORT = {
    'K1': (9336.378125, 48720.05085, 2.171339093e19, .920743625, .062509558),
    'K4': (9336.430538, 48720.05170, 2.171326941e19, .920571839, .062507561),
    'S1': (9917.536120, 48720.65495, 2.044126075e19, 1.035542659, .00165653366),
    'S4': (9917.537268, 48720.65497, 2.044125838e19, 1.035539281, .00165653102),
}
LONG = {
    'K1': (.980725310, 113.893133, 4.832240127e20, 95657.20952, .405892609, 71.779997e-6),
    'K4': (.979681044, 113.744362, 4.831072184e20, 95657.91628, .405141223, 71.832547e-6),
    'S1': (.984675127, 117.366403, 4.959628866e20, 95621.05835, .420296953, 100.319157e-6),
    'S4': (.984666896, 117.360672, 4.959428120e20, 95621.11082, .420268815, 100.251739e-6),
}


def check(m, model, long_run):
    keys = ['Te', 'We', 'ne', 'photon', 'q_Ne']
    if long_run:
        if not m['quenched'] or m['rebound']:
            raise AssertionError('The 100 microsecond hold failed')
        keys.append('t20')
    values = np.array([m[k] for k in keys])
    ref = (LONG if long_run else SHORT)[model]
    np.testing.assert_allclose(values, ref, rtol=1e-3, atol=0)
    # Dimensionless errors normalized to the corresponding populations, W0
    # or the total absolute power turnover. Keep the bath and both grids.
    balance = ['charge_budget', 'inventory', 'charge_eq', 'neutrality', 'binding_err',
               'donor_error', 'rec_error', 'receiver_eq', 'recoil_balance',
               'bath_identity' if model.startswith('S') else 'pressure_identity']
    steps = ('step_n', 'step_t', 'step_w', 'step_q', 'step_bath_n', 'step_bath_t')
    errors = {
        'balance': max(m[k] for k in balance)/1e-6,
        'positivity': max(m['neg'], m['neg_ions'])/1e-8,
        'energy': m['closure']/1e-3,
        'atomic': m['thermal_total']/1e-3,
        'solver': max(m['tol_f_hot'], m['tol_f_re']),
        'controller': max(5*m['step_rad'], *(m.get(k, 0.) for k in steps))/m['limit'],
    }
    if (m['non_kinetic_flags'] or not all(0 <= v <= 1+1e-7 for v in errors.values())
            or m['min_ion_T'] <= 0 or m['T_model_min'] < .2001 or m['T_model_max'] > 1e4
            or m['nmin'] < 1e18 or m['nmax'] > 2e21):
        raise AssertionError((model, errors))
    print(model, dict(zip(keys, values.tolist())), 'largest relative change',
          float(np.max(abs(values/ref-1))), flush=True)


def run(root, models, long_run):
    for model in models:
        case = benchmark(model, duration=1e-3 if long_run else 2e-9)
        path = quench.prepare(model, case, root=root)
        if not quench.launch(path, timeout=10800 if long_run else 300)['complete']:
            raise RuntimeError(f'{model} failed')
        _, m = metrics(path)
        (path/'metrics.json').write_text(json.dumps(m, indent=2, allow_nan=False)+'\n')
        check(m, model, long_run)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--long', action='store_true', help='Run 1 ms instead of 2 ns')
    parser.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    parser.add_argument('--out', type=Path, help='Keep results in fresh per-model directories')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        run(args.out.resolve() if args.out else Path(work), args.models, args.long)
