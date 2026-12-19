"""Checks for the two optional profiles and kinetic recovery with scheduled drag."""
from pathlib import Path
import os
import re
import subprocess
import tempfile
import unittest

import h5py
import numpy as np
from inductive import ROOT, inductive, CLOCK
from DREAM import DREAMSettings
from DREAM.Settings.CollisionHandler import CollisionHandler, COOLING_BALANCED, COOLING_SMOOTH

def scheduled(family='tp',limit=48,nt=1,krylov=False,end=CLOCK[1],rate=5000.):
    clock=np.array([0.,end])
    ds=inductive(family,clock=clock,feedback=False)
    ds.collisions.setCoolingSchedule(clock,[rate])
    ds.solver.kinetic_krylov=8 if krylov else 0
    ds.solver.anderson_depth=0 if krylov else 5
    ds.solver.kinetic_recovery=True
    ds.solver.kinetic_chord=3
    ds.solver.setMaxIterations(limit)
    ds.timestep.setNt(nt)
    return ds

def solve(ds,bad=None):
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'input.h5'
        ds.save(str(path))
        if bad:
            with h5py.File(path,'r+') as h:
                key,value=bad
                if key in h: h[key][...]=value
                else: h[key]=[value]
        p=subprocess.run([ROOT/'build/iface/dreami',path],cwd=d,stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,text=True,timeout=90,env=dict(os.environ,DREAM_BK_PROFILE='1',
            OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1'))
        if bad:
            assert p.returncode!=0 and 'KINETIC_REJECT' not in p.stdout
            return p.stdout
        with h5py.File(Path(d)/'output.h5') as h:
            t=h['grid/t'][:]
            np.testing.assert_array_equal(t[1:],h['solver/solvertime'][:])
            state={name:h['eqsys/'+name][:] for name in ('f_hot','f_re','j_tot','E_field','n_re','T_cold')}
            if len(t)>1:
                assert 'cooling_nu' not in h['eqsys']
                accepted=np.array(re.findall(r'COOLING_ACCEPT t=(\S+) rate=(\S+)',p.stdout),float)
                np.testing.assert_array_equal(accepted[:,0],t[1:])
                np.testing.assert_allclose(accepted[:,1],ds.collisions.cooling_rates[0],rtol=1.e-12)
                checks,ratio=re.findall(r'kinetic_checks=(\d+) max_kinetic_ratio=(\S+)',p.stdout)[-1]
                assert int(checks)>=len(t)-1 and float(ratio)<=1.
                np.testing.assert_allclose(np.diff(state['n_re'][:,0]),
                    np.diff(t)*h['other/fluid/gammaFhot'][:,0],atol=1e-3)
            return p.returncode,p.stdout,t,state

class Controls(unittest.TestCase):
    def test_sinks(self):
        for mode in (COOLING_SMOOTH,COOLING_BALANCED):
            with tempfile.TemporaryDirectory() as d:
                path=Path(d)/'input.h5'
                ds=inductive()
                ds.collisions.cooling_profile=mode
                ds.save(str(path))
                self.assertEqual(DREAMSettings(str(path),chain=False).collisions.cooling_profile,mode)
                for name in ('bk_coupled','bk_cooling_controls'):
                    r=subprocess.run([ROOT/'build/tests/bk'/name,path],cwd=d,stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT,text=True,timeout=90)
                    print(r.stdout[-1200:])
                    self.assertEqual(r.returncode,0)
    def test_disable_and_guards(self):
        c=CollisionHandler()
        self.assertNotIn('cooling_profile',c.todict())
        c.cooling_profile=COOLING_BALANCED
        with self.assertRaises(ValueError): c.todict()
        for bad in [('collisions/cooling_profile',3),('collisions/cooling_cutoff',.75)]:
            s=scheduled()
            s.collisions.cooling_profile=COOLING_BALANCED
            solve(s,bad)
        for family in ('bk','tp'):
            s=scheduled(family)
            a=solve(s)
            self.assertEqual(a[0],0,a[1][-1200:])
            s.collisions.cooling_profile=0
            b=solve(s)
            for k in a[3]: np.testing.assert_array_equal(a[3][k],b[3][k])
        s=scheduled()
        s.collisions.cooling_rates=np.array([])
        s.collisions.cooling_times=np.array([])
        self.assertIn('Kinetic recovery requires',solve(s,('solver/kinetic_chord',3)))
    def test_exhaustion(self):
        for family in ('bk','tp'):
            code,log,t,state=solve(scheduled(family,1))
            self.assertEqual(code,1)
            self.assertIn('Kinetic recovery exhausted',log)
            self.assertEqual(log.count('KINETIC_REJECT'),8)
            self.assertEqual(log.count('KINETIC_SPLIT'),3)
            self.assertNotIn('COOLING_ACCEPT',log)
            np.testing.assert_array_equal(t,[0.])
    def test_alternate(self):
        for family in ('bk','tp'):
            code,log,t,state=solve(scheduled(family,5))
            self.assertEqual(code,0)
            self.assertEqual(log.count('KINETIC_REJECT'),1)
            code2,_,t2,direct=solve(scheduled(family,5,krylov=True))
            self.assertEqual(code2,0)
            np.testing.assert_array_equal(t,t2)
            for key in state: np.testing.assert_array_equal(state[key],direct[key])

    def test_rollback(self):
        # Force exactly one bisection. The direct integration uses identical
        # samples of the target temperature and the same prescribed interval.
        for family,end,rate in [('bk',.5e-6,5000.),('tp',2e-6,2e5)]:
            code,log,t,state=solve(scheduled(family,4,end=end,rate=rate))
            self.assertEqual(code,0)
            self.assertEqual(log.count('KINETIC_SPLIT'),1)
            np.testing.assert_array_equal(t,[0.,end/2,end])
            code2,log2,t2,direct=solve(scheduled(family,4,2,end=end,rate=rate))
            self.assertEqual(code2,0)
            self.assertNotIn('KINETIC_SPLIT',log2)
            np.testing.assert_array_equal(t,t2)
            for key in state: np.testing.assert_array_equal(state[key],direct[key])
            print(family,'scheduled rollback matched two direct steps')

if __name__=='__main__':
    unittest.main(verbosity=2)
