"""End-to-end tests for optional cooling settings and coupled derivatives."""
from pathlib import Path
import subprocess
import tempfile
import unittest

import h5py
import numpy as np
from inductive import A, CLOCK, GAIN, J0, N, REST, ROOT, TAU, TF, T0, inductive, log_lambda
from DREAM import DREAMSettings
from DREAM.Settings.CollisionHandler import CollisionHandler


def masses(h, grid, quantity):
    g = h['grid/'+grid]
    w = g['Vprime'][0]*np.outer(g['dp2'][:], g['dp1'][:])/h['grid/VpVol'][0]
    return (h['eqsys/'+quantity][:, 0]*w).sum(axis=1), w.sum(axis=0)


class Cooling(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def launch(self, name, ds, clock=CLOCK, probe=False):
        folder = self.root/name
        folder.mkdir()
        ds.save(str(folder/'settings.h5'))
        if probe:
            subprocess.run([ROOT/'build/tests/bk/bk_coupled', 'settings.h5'],
                           cwd=folder, check=True, timeout=60)
        result = subprocess.run([ROOT/'build/iface/dreami', 'settings.h5'], cwd=folder,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout[-1200:])
        with h5py.File(folder/'output.h5') as h:
            q = {k: v[:] for k, v in h['eqsys'].items()}
            other = h['other/fluid']
            t = h['grid/t'][:]
            np.testing.assert_allclose(t, clock, rtol=0, atol=1e-14)
            j = q['j_tot'][:, 0]
            self.assertLess(abs(j[0]-J0), 2e-4)
            self.assertLess(np.max(abs(q['E_field'][1:, 0]
                            + 1.25663706e-6*A*A/4*np.diff(j)/np.diff(t))), 1e-7)
            T = q['T_cold'][1:, 0]
            np.testing.assert_allclose(other['lnLambdaT'][:, 0], log_lambda(T), rtol=0, atol=1e-11)
            self.assertTrue(np.all(other['Ecfree'][:] > 0))
            if 'f_hot' in q:
                hot, w = masses(h, 'hottail', 'f_hot')
                donor = hot.sum(axis=1)
                receiver = masses(h, 'runaway', 'f_re')[0].sum(axis=1)
                rate = other['gammaFhot'][:, 0]
                if 'cooling_nu' in q:
                    p = h['grid/hottail/p1'][:]
                    core = p < .2
                    en = REST*p[core]**2/(1+np.hypot(1, p[core]))
                    wt = w[core]*np.exp(-en/T[:, None])
                    avg = (wt@en)/wt.sum(axis=1)
                    centered = en-avg[:, None]
                    slope = (wt*centered**2).sum(axis=1)/wt.sum(axis=1)/T
                    response = GAIN*(hot[1:, core]*centered).sum(axis=1)/(q['n_tot'][:-1, 0]*slope)
                    nu = q['cooling_nu'][1:, 0]
                    self.assertGreater(nu.max(), 0)
                    self.assertGreaterEqual(nu.min(), -1e-8)
                    np.testing.assert_allclose(nu, np.maximum(0, response), rtol=1e-8, atol=1e-6)
            else:
                donor = q['n_cold'][:, 0]
                receiver = q['n_re'][:, 0]
                rate = other['gammaHottail'][:, 0]
            transfer = np.cumsum(rate*np.diff(t))
            np.testing.assert_allclose((donor+receiver)/N, 1, atol=1e-10, rtol=0)
            np.testing.assert_allclose(receiver[1:]-receiver[0], transfer, rtol=0,
                                       atol=max(1., receiver[-1]*1e-6))
            np.testing.assert_allclose(donor[0]-donor[1:], transfer, rtol=0, atol=1e-10*N)
            return q

    def compare(self, one, two, limit=1e-9):
        for key in ('f_hot', 'f_re', 'j_tot', 'E_field'):
            scale = np.max(abs(one[key]))
            self.assertGreater(scale, 0)
            self.assertLess(np.max(abs(one[key]-two[key]))/scale, limit, key)

    def test_roundtrip(self):
        c = CollisionHandler()
        defaults = c.todict()
        for key in ('cooling_times', 'cooling_rates', 'cooling_gain', 'bk_thermal_log'):
            self.assertNotIn(key, defaults)
        c.setCoolingSchedule(CLOCK, np.ones(len(CLOCK)-1))
        c.fromdict(defaults)
        self.assertEqual(c.cooling_times.size+c.cooling_rates.size, 0)
        c.fromdict(inductive().collisions.todict())
        self.assertTrue(c.bk_thermal_log)
        self.assertEqual(c.cooling_gain, GAIN)
        c.fromdict(defaults)
        self.assertFalse(c.bk_thermal_log or c.cooling_gain)
        for t, rate in [([1, 1], [1]), ([0, 2], [1, 2]), ([0, 1], [-1]),
                        ([-1, 1], [1]), ([0, 1], [np.inf]), ([0, np.nan], [0])]:
            c.setCoolingSchedule(t, rate)
            with self.assertRaises(ValueError):
                c.verifySettings()
        c.setCoolingSchedule([0, 1], [1])
        c.setCoolingFeedback(1.)
        with self.assertRaises(ValueError):
            c.verifySettings()
        c = inductive().collisions
        c.bk_ions = False
        with self.assertRaises(ValueError):
            c.verifySettings()

    def test_intervals(self):
        def tp():
            return inductive('tp', feedback=False)
        ds = tp()
        duration = 2.375*CLOCK[1]
        nu = 8200.
        ds.collisions.cooling_rate = nu
        ds.collisions.cooling_duration = duration
        pulse = self.launch('scalar', ds)
        schedule = nu*np.clip((duration-CLOCK[:-1])/np.diff(CLOCK), 0, 1)
        ds = tp()
        ds.collisions.setCoolingSchedule(CLOCK, schedule)
        tabulated = self.launch('tabulated', ds)
        self.compare(pulse, tabulated)
        col = DREAMSettings(str(self.root/'tabulated/settings.h5'), chain=False).collisions
        np.testing.assert_array_equal(col.cooling_times, CLOCK)
        np.testing.assert_array_equal(col.cooling_rates, schedule)
        # One step spans two intervals and ends before the second interval ends.
        edges = CLOCK.copy()
        edges[1] *= .5
        rates = schedule.copy()
        rates[0], rates[1] = 1.5*nu, .5*nu
        ds.collisions.setCoolingSchedule(edges, rates)
        split = self.launch('split', ds)
        schedule[1] = .5*nu
        ds.collisions.setCoolingSchedule(CLOCK, schedule)
        self.compare(split, self.launch('averaged', ds))

    def test_thermal_log(self):
        ds = inductive(feedback=False, isothermal=True)
        thermal = self.launch('thermal', ds)
        ds.collisions.bk_thermal_log = False
        ds.collisions.bk_log = log_lambda(T0)
        self.compare(thermal, self.launch('fixed', ds))

    def test_feedback_replay(self):
        feedback = self.launch('feedback', inductive(), probe=True)
        ds = inductive(feedback=False)
        ds.collisions.setCoolingSchedule(CLOCK, feedback['cooling_nu'][1:, 0])
        replay = self.launch('replay', ds)
        self.assertNotIn('cooling_nu', replay)
        self.compare(feedback, replay, limit=1e-7)

    def test_analytic_source(self):
        end = TAU*np.log(T0/TF)+.001
        clock = np.linspace(0, end, int(np.ceil(end/6e-6))+1)
        q = self.launch('fluid', inductive('fluid', clock), clock, probe=True)
        dn = np.diff(q['n_re'][:, 0])
        self.assertGreater(np.max(dn), 0)
        self.assertGreaterEqual(np.min(dn), -1e-10*N)
        self.assertLess(abs(dn[-1]), 1e-11*N)


if __name__ == '__main__':
    unittest.main(verbosity=2)
