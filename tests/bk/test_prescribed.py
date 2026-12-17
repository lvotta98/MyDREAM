"""Compare the pilot's two-term tangent with the numerical derivative of full BK."""
import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from relaxation import DREAM, settings, Collisions
from interface import install_split


class PrescribedReference(unittest.TestCase):
    def test_derivative(self):
        n = 2e19
        pf = np.r_[0., np.concatenate([
            np.linspace(a, b, 2 * count + 1)[1:]
            for a, b, count in zip([0., .04, .2, .4, .8, 1.2],
                                   [.04, .2, .4, .8, 1.2, 2.4], [14, 14, 10, 14, 12, 18])
        ])]
        xf = np.linspace(-1., 1., 17)
        p = (pf[1:] + pf[:-1]) / 2
        xi = (xf[1:] + xf[:-1]) / 2

        def shape(p):
            return np.exp(-p*p / (1 + np.hypot(1, p)) * 510998.95 / 1e4)

        norm = n / np.sum(4 * np.pi * p*p * np.diff(pf) * shape(p))

        def initial(p, xi):
            return norm * shape(p) * np.ones_like(xi)

        ds = settings(pf, xf, initial(p, xi[:, None]), n,
                      SimpleNamespace(modes=8, duration=1e-6, steps=1))
        install_split(ds, pf, xf, np.flatnonzero(pf == 1.2)[0], xf, initial)
        ds.eqsys.T_cold.setPrescribedData(1e4)
        ds.eqsys.n_cold.setPrescribedData(n)
        ds.collisions.bk_fitted_flux = True
        ds.collisions.kinetic_ee = Collisions.KINETIC_EE_BK_LINEARIZED
        ds.collisions.bk_prescribed_reference = 1
        for mode in (1, 2):
            ds.collisions.bk_prescribed_reference = mode
            replay = Collisions.CollisionHandler()
            replay.fromdict(ds.collisions.todict())
            self.assertEqual(replay.bk_prescribed_reference, mode)
        with TemporaryDirectory() as work:
            folder = Path(work)
            ds.save(str(folder / 'settings.h5'))
            subprocess.run([DREAM / 'build/tests/bk/bk_operator_audit',
                            'settings.h5', 'reference', 'reference.csv'], cwd=folder, check=True)
            with (folder / 'reference.csv').open() as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 6)
        for row in rows:
            self.assertLess(float(row['equilibrium_residual_over_response']), 1e-10)
            self.assertGreater(float(row['frozen_derivative_error']), .01)
            if float(row['perturbation']) == .001:
                self.assertLess(float(row['full_derivative_error']), 1e-7)
        print('Maximum tangent error at h=0.001', max(float(r['full_derivative_error'])
              for r in rows if float(r['perturbation']) == .001))


if __name__ == '__main__':
    unittest.main(verbosity=2)
