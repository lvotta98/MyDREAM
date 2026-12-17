"""Reproduce the corrected kinetic-loss source and monoenergetic shell tests."""
from dataclasses import replace
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd
from quench import Case, D, DATA, settings
import pointwise

OUT = DATA / 'operator'
PROBE = D / 'build/tests/bk/bk_source'
CHANNELS = ['lp', 'iz', 'rc', 'prb']


def check_rates(table):
    """Check significant rates against the C++ Maxwellian coefficients."""
    count = 0
    for channel in CHANNELS:
        ref = table['native_' + channel]
        peaks = ref.groupby([table.species, table.q, table.n]).transform('max')
        select = ref > 1e-4 * peaks
        count += int(select.sum())
        np.testing.assert_allclose(table.loc[select, channel], ref[select], rtol=1e-10, atol=0)
    if count == 0:
        raise AssertionError('No significant rates in the test range')
    for key in ('number_error', 'work_error', 'recoil_error'):
        np.testing.assert_allclose(table[key], 0, atol=1e-8)
    print('Significant thermal coefficients checked', count)


def thermal_states():
    ts = np.unique(np.r_[np.geomspace(.2001, 1e4, 71), .4553217213, .85732395125,
                             1., 2., 3., 5., 10., 20., 50., 100., 1.e3])
    ns = [1e18, 2e19, 1.e20, 3.21e20, 1.e21, 1.97e21, 2.e21]
    return [(n, t) for n in ns for t in ts]


def check():
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        temp = Path(work)
        np.savetxt(temp/'grid', thermal_states())
        a = Case(mesh=128, grading='focused')
        cases = {'corrected': a, 'fine_ce': replace(a, mesh=192),
                 'transitions': replace(a, mode=4), 'alternative': replace(a, table='inverse.dat'),
                 'bare': replace(a, mode=2), 'opaque_ce': replace(a, opaque=True),
                 'matched': replace(a, arm=4, bath_recoil=True), 'thermal_ce': replace(a, thermal_log=True)}
        for name, case in cases.items():
            settings(case).save(str(temp/'settings.h5'))
            for tag in ['jac', 'rates', 'beam']:
                if tag == 'beam' and name not in ('corrected', 'transitions', 'alternative', 'bare'):
                    continue
                dest = OUT / f'{tag}-{name}.csv'
                arg = temp/'grid' if tag == 'rates' else tag
                subprocess.run([PROBE, 'settings.h5', arg, dest], cwd=temp, check=True)
                table = pd.read_csv(dest)
                if tag == 'jac':
                    # Report even very small derivative blocks separately from the rate checks.
                    print(name, 'maximum relative Jacobian difference at 1e-5',
                          table.query('eps == 1.e-5').relative_l1.max(), flush=True)
                elif tag == 'beam':
                    table.to_csv(dest.with_suffix('.csv.gz'), index=False)
                elif name in ('corrected', 'fine_ce', 'transitions', 'alternative'):
                    check_rates(table)
        def rates(name):
            return pd.read_csv(OUT/f'rates-{name}.csv', usecols=CHANNELS).values
        np.testing.assert_array_equal(rates('corrected'), rates('transitions'))
        worst = pointwise.run()
        np.testing.assert_allclose(worst[CHANNELS + ['nu']], 0, atol=1e-9)
        np.testing.assert_allclose(worst[['number', 'work']], 0, atol=1e-5)


if __name__ == '__main__':
    check()
