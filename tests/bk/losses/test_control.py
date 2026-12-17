"""Small input, rollback and quench-classification regressions using the current executable."""
from pathlib import Path
import tempfile,sys,unittest,subprocess
from dataclasses import replace
from quench import *
from diagnostics import classify,metrics
from DREAM.Settings.TimeStepper import TimeStepper
from DREAM.Settings.CollisionHandler import CollisionHandler
from DREAM.DREAMException import DREAMException

class Controls(unittest.TestCase):
    def test_roundtrip(self):
        for a in [Case(),Case(thermal_log=True),Case(opaque=True),Case(arm=4),Case(fitted_recoil=False),
                  Case(arm=4,bath_recoil=True),Case(mode=4),Case(opaque=True,mode=4)]:
            s=settings(a)
            step=s.timestep.todict()
            replay=TimeStepper()
            replay.fromdict(step)
            self.assertEqual(step,replay.todict())
            self.assertEqual(replay.quench_limit,.05)
            replay.setIonization(tmax=.003,dt0=1.e-9)
            self.assertNotIn('quench_limit',replay.todict())
            coll=CollisionHandler()
            coll.fromdict(s.collisions.todict())
            coll.verifySettings()
            self.assertEqual((coll.loss_thermal_log,coll.loss_opaque,coll.loss_fitted_recoil),
                             (a.thermal_log,a.opaque,a.fitted_recoil))
            self.assertEqual((coll.loss_bath_recoil,coll.kinetic_losses),(a.bath_recoil,a.mode))
            coll.fromdict(CollisionHandler().todict())
            self.assertFalse(coll.loss_thermal_log or coll.loss_opaque or coll.loss_bath_recoil)
            self.assertNotIn('loss_table',coll.todict())
        with self.assertRaises(ValueError):settings(Case(arm=4,thermal_log=True)).collisions.verifySettings()
        with self.assertRaises(ValueError):settings(Case(opaque=True,mode=2)).collisions.verifySettings()
        with self.assertRaises(ValueError):settings(Case(bath_recoil=True)).collisions.verifySettings()
        with self.assertRaises(ValueError):settings(Case(arm=4,bath_recoil=True,fitted_recoil=False)).collisions.verifySettings()
        for change in [dict(limit=0),dict(dt0=0),dict(dtfast=-1.),dict(dtmax=1.e-7),
                       dict(max_retries=0),dict(limit=np.inf)]:
            with self.assertRaises(DREAMException):TimeStepper().setKineticQuench(1.e-3,**change)

    def test_windows(self):
        t=np.array([0,5,50,100,105,155,205,206])*1.e-6
        T=np.array([500,19,19,19,19,19,20,21])
        W=np.array([100,10,10,10,10,8,7,5])
        self.assertTrue(classify(t,T,W)['quenched'])
        self.assertAlmostEqual(classify(t,T,W)['t90'],5.e-6)
        self.assertTrue(classify(t,T,W)['rebound'])
        self.assertAlmostEqual(classify(t,T,W)['confirmed'],105.e-6)
        self.assertFalse(classify(t,np.maximum(T,20.),W)['quenched'])
        self.assertFalse(classify(t,T,np.maximum(W,10.01))['quenched'])
        T[3]=21.
        self.assertFalse(classify(t,T,W)['quenched'])
        T[6]=19.
        self.assertAlmostEqual(classify(t,T,W)['first_both'],105.e-6)
        T[1]=20.
        self.assertTrue(classify(t,T,W)['quenched'])
        self.assertTrue(classify(t,T,W)['rebound'])
        self.assertFalse(classify(t[:-2],T[:-2],W[:-2])['quenched'])

    def test_grids(self):
        for grading,counts in [('original',[48,96,144]),('focused',[96,128,160,192]),
                               ('bands',[160,192,256])]:
            for n in counts:
                x=faces(Case(mesh=n,grading=grading))
                self.assertEqual(len(x),n+1)
                self.assertTrue(np.all(np.diff(x)>0))
                self.assertTrue(all(face in x for face in [0.,.2,.6,1.,1.2,2.4]))

    def run_case(self,work,name,a,mutate=None):
        d=Path(work)/name
        d.mkdir()
        settings(a).save(str(d/'settings.h5'))
        (d/'case.json').write_text(json.dumps(asdict(a)))
        if mutate:
            with h5py.File(d/'settings.h5','r+') as h:mutate(h)
        res=subprocess.run([EXE,'settings.h5'],cwd=d,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            timeout=90,env=dict(os.environ,MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
        txt=res.stdout.decode(errors='replace')
        if mutate:
            self.assertNotEqual(res.returncode,0,txt[-750:])
            return txt
        self.assertEqual(res.returncode,0,txt[-750:])
        h,m=metrics(d)
        return h,m,txt

    def test_native(self):
        a=Case(light=1.e21,neon=8.e19,duration=2.e-9,dt0=1.e-9)
        with tempfile.TemporaryDirectory() as work:
            h,m,log=self.run_case(work,'oversize',a)
            self.assertIn('Quench limit exceeded',log)
            self.assertTrue(h['t'][1]<a.dt0)
            b,r,log2=self.run_case(work,'replay',replace(a,dt0=h['t'][1]))
            self.assertNotIn('Retrying',log2)
            for k in ('ni','W','ne','Te','Wi','int_photon'):
                err=np.max(abs(h[k]-b[k]))/max(np.max(abs(h[k])),1.e-30)
                self.assertLess(err,1.e-6,k)
            for k in ('step_q','step_n','step_t','step_w'):self.assertLessEqual(m[k],a.limit)
            self.assertLessEqual(m['step_rad'],.2*a.limit)
            self.assertLess(m['closure'],1.e-3)
            def opaque(h):h['eqsys/n_i/opacity_modes'][0]=2
            def sparse(h):h['timestep/minsavedt'][0]=1.e-8
            def invalid(h):h['timestep/quench_limit'][0]=1.01
            def budget(h):h['timestep/max_retries'][0]=1
            for key,fn,message in [('opacity',opaque,'consistent opacity'),('sparse',sparse,'every step saved'),
                                   ('invalid',invalid,'Kinetic quench control'),('budget',budget,'Quench limit exceeded')]:
                txt=self.run_case(work,key,a,fn)
                self.assertIn(message,txt,txt[-800:])
            # Deliberately below the lower table boundary. A clipped
            # temperature must not be accepted as a quench state.
            fail=Case(light=0.,neon=0.,hot=.17,frac=0.,duration=1.e-12,dt0=1.e-12)
            out=self.run_case(work,'domain',fail,budget)
            self.assertIn('outside atomic table domain',out,out[-600:])

    def test_matched_bath(self):
        a=Case(light=1.e21,neon=2.e19,arm=4,bath_recoil=True,duration=2.e-10,
               dt0=1.e-12,tol=1.e-8,iontol=1.e-9)
        with tempfile.TemporaryDirectory() as work:
            h,m,log=self.run_case(work,'common',a)
            self.assertLess(m['bath_heat'],0.)
            self.assertLess(m['recoil_balance'],1.e-9)
            self.assertLess(m['closure'],1.e-6)
            self.assertLess(m['step_bath_n'],a.limit)
            self.assertLess(m['step_bath_t'],a.limit)
            self.assertLess(m['tol_f_hot'],1.00001)
            def nofit(h):h['collisions/loss_fitted_recoil'][0]=0
            log=self.run_case(work,'nofit',a,nofit)
            self.assertIn('Matched bath recoil requires',log,log[-600:])
if __name__=='__main__':unittest.main(verbosity=2)
