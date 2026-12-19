"""Prescribed cylindrical reference compatibility and recovery tests on the small fixture."""
import unittest
import numpy as np
from test_cooling_controls import scheduled, solve
from test_recovery import solve as feedback_solve
from inductive import T0, log_lambda


def example(mode, feedback=False, end=2e-6, limit=48, nt=1, krylov=False):
    ds = scheduled('bk', limit, nt, krylov, end)
    c = ds.collisions
    c.kinetic_ee = 3
    c.bk_prescribed_reference = mode
    if feedback:
        c.cooling_times = c.cooling_rates = np.array([])
        c.setCoolingFeedback(1e7)
        ds.solver.tolerance.set('cooling_nu', abstol=1.e-6)
    return ds


def integrate(ds, fail=False):
    if ds.collisions.cooling_gain:
        return feedback_solve(ds, expected=int(fail))
    code, log, t, state = solve(ds)
    assert code == int(fail), log[-1500:]
    return log, t, state


class Reference(unittest.TestCase):
    def test_incompatible(self):
        for mode in (1, 2):
            for name, value in [('bk_prescribed_reference', 0), ('bk_ions', False),
                                ('kinetic_log', 15.), ('p_core', .1)]:
                with self.subTest(mode=mode, name=name):
                    c = example(mode).collisions
                    setattr(c, name, value)
                    with self.assertRaises(ValueError):
                        c.todict()
                    log = solve(example(mode), ('collisions/'+name, value))
                    self.assertIn('Thermal BK logarithm', log)
            ds = example(mode)
            ds.collisions.bk_thermal_log = False
            self.assertIn('Kinetic recovery requires', solve(ds, ('collisions/bk_prescribed_reference', 0)))

    def test_exhaustion(self):
        for mode in (1, 2):
            for fb in (False, True):
                log, t, _ = integrate(example(mode, fb, limit=1), fail=True)
                self.assertIn('Kinetic recovery exhausted', log)
                self.assertEqual(log.count('KINETIC_REJECT'), 8)
                self.assertEqual(log.count('KINETIC_SPLIT'), 3)
                self.assertNotIn('COOLING_ACCEPT', log)
                np.testing.assert_array_equal(t, [0.])

    def test_alternate_and_rollback(self):
        for mode, fb, limit, end in [(1, False, 4, 8e-6), (2, False, 4, 32e-6),
                                     (1, True, 5, 2e-6), (2, True, 5, 8e-6)]:
            for split in (False, True):
                with self.subTest(mode=mode, feedback=fb, split=split):
                    if not split:
                        limit0 = 5 if mode == 1 or fb else 4
                        end0 = 1.e-6
                    else:
                        limit0, end0 = limit, end
                    log, t, state = integrate(example(mode, fb, end0, limit0))
                    self.assertGreater(log.count('KINETIC_REJECT'), 0)
                    self.assertEqual(log.count('KINETIC_SPLIT'), int(split))
                    other, clock, direct = integrate(example(mode, fb, end0, limit0,
                                                              nt=1+int(split), krylov=not split))
                    self.assertNotIn('KINETIC_SPLIT', other)
                    np.testing.assert_array_equal(t, clock)
                    for key in state:
                        np.testing.assert_array_equal(state[key], direct[key])
                    print('Matched direct steps', mode, fb, t)

    def test_matched_log(self):
        for mode in (1, 2):
            ds = example(mode, nt=3)
            ds.eqsys.T_cold.setPrescribedData(T0)
            _, _, a = integrate(ds)
            ds.collisions.bk_thermal_log = False
            ds.collisions.bk_log = float(log_lambda(T0))
            _, _, b = integrate(ds)
            for key in a:
                self.assertLessEqual(np.max(abs(a[key]-b[key])), 1.e-9*np.max(abs(a[key])))


if __name__ == '__main__':
    unittest.main(verbosity=2)
