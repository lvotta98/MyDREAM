"""Small regressions for opt-in implicit cooling recovery, requiring MKL."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import h5py
import numpy as np

from inductive import inductive, ROOT
from DREAM import DREAMSettings
from DREAM.DREAMException import DREAMException

CLOCK = np.array([0., 2e-6])


def example(limit=48, krylov=False):
    ds = inductive(clock=CLOCK)
    ds.solver.kinetic_krylov = 8 if krylov else 0
    ds.solver.anderson_depth = 0 if krylov else 5
    ds.solver.kinetic_chord = 3
    ds.solver.kinetic_recovery = True
    ds.solver.setMaxIterations(limit)
    return ds


def solve(ds, expected=0):
    with tempfile.TemporaryDirectory() as tmp:
        settings = Path(tmp)/'input.h5'
        ds.save(str(settings))
        loaded = DREAMSettings(str(settings), chain=False).solver
        assert loaded.kinetic_recovery and loaded.kinetic_chord == 3
        r = subprocess.run([ROOT/'build/iface/dreami', settings], cwd=tmp, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, env=dict(os.environ,
                           MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1'))
        if r.returncode != expected:
            raise AssertionError(r.stdout[-2000:])
        with h5py.File(Path(tmp)/'output.h5') as h:
            t = h['grid/t'][:]
            np.testing.assert_array_equal(t[1:], h['solver/solvertime'][:])
            state = {name: h['eqsys/'+name][:] for name in ('f_hot', 'f_re', 'E_field',
                     'j_tot', 'n_re', 'cooling_nu', 'T_cold')}
            if len(t) > 1:
                assert h['settings/solver/reltol'][0] == h['settings/solver/tolerance/reltol'][0] == 1e-8
                np.testing.assert_allclose(np.diff(state['n_re'][:,0]),
                                           np.diff(t)*h['other/fluid/gammaFhot'][:,0], atol=1e-3)
            return r.stdout, t, state


class Recovery(unittest.TestCase):
    def test_incompatible_settings(self):
        ds = inductive()
        self.assertNotIn('kinetic_recovery', ds.solver.todict())
        for name, value in (('kinetic_chord', 13), ('kinetic_krylov', 2),
                            ('kinetic_recovery', False), ('anderson_depth', 0)):
            s = example().solver
            setattr(s, name, value)
            with self.assertRaises(DREAMException):
                s.todict()

    def test_native_guards(self):
        # Bypass Python validation. Configuration errors must never become
        # recoverable nonlinear failures, including when input is edited by hand.
        bad = (('solver/kinetic_krylov', 2, 'one acceleration method'),
               ('solver/kinetic_chord', 13, 'one acceleration method'),
               ('solver/kinetic_recovery', 0, 'chord reuse requires'),
               ('timestep/nsavesteps', 1, 'every step saved'))
        for key, value, message in bad:
            with self.subTest(key=key), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/'input.h5'
                example().save(str(path))
                with h5py.File(path, 'r+') as h:
                    if key in h:
                        h[key][...] = value
                    else:
                        h[key] = [value]
                result = subprocess.run([ROOT/'build/iface/dreami', path], cwd=tmp,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                self.assertEqual(result.returncode, 1, result.stdout[-1000:])
                self.assertIn(message, result.stdout)
                self.assertNotIn('KINETIC_REJECT', result.stdout)

    def test_alternate(self):
        # A small iteration budget forces an Anderson rejection. Compare the
        # restored Krylov solution against Krylov starting directly at t=0.
        log, t, state = solve(example(6))
        self.assertEqual(log.count('KINETIC_REJECT'), 1)
        np.testing.assert_array_equal(t, CLOCK)
        _, _, direct = solve(example(krylov=True))
        for key in state:
            np.testing.assert_array_equal(state[key], direct[key], err_msg=key)

    def test_bisection(self):
        log, t, state = solve(example(5))
        self.assertEqual(log.count('KINETIC_SPLIT'), 1)
        np.testing.assert_array_equal(t, [0., 1e-6, 2e-6])
        # Preserve the original linear interpolation of prescribed T.
        ds = example(5)
        ds.timestep.setNt(2)
        _, _, direct = solve(ds)
        for key in state:
            np.testing.assert_array_equal(state[key], direct[key], err_msg=key)

    def test_bound(self):
        log, t, _ = solve(example(3), expected=1)
        self.assertIn('Kinetic recovery exhausted', log)
        self.assertEqual(log.count('KINETIC_SPLIT'), 3)
        self.assertEqual(log.count('KINETIC_REJECT'), 8)
        np.testing.assert_array_equal(t, [0.])


if __name__ == '__main__':
    unittest.main()
