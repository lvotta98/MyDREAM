"""Generate and run homogeneous DREAM kinetic-loss cases, all inputs SI except eV.
Each label names an immutable run directory. Use a new label for a repeat.
"""
import os,sys,subprocess,json,time,hashlib
from dataclasses import dataclass,asdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import h5py
from scipy.constants import physical_constants

HERE=Path(__file__).resolve().parent
D=HERE.parents[2]
DATA=D/'build/tests/bk/data'
RUN=D/'build/tests/bk/runs'

def table_path(name):
    """Expand only the corrected BKLOSS1 inputs into the build directory."""
    import lzma
    from tempfile import NamedTemporaryFile
    digests={
        'neon.dat':'6134495604e74158a89f224160470b35d5daffa8df06de20d2498a664830e458',
        'inverse.dat':'3d4159c507716e5abd74c48d625e37ffb457217f78ce2d007fcfcc46c3e75df4',
    }
    expected=digests[name]
    dest=DATA/name
    if not dest.is_file() or sha(dest)!=expected:
        raw=lzma.decompress((HERE/'data'/(name+'.xz')).read_bytes())
        if hashlib.sha256(raw).hexdigest()!=expected:
            raise ValueError(f'Unexpected kinetic loss table contents in {name}')
        DATA.mkdir(parents=True,exist_ok=True)
        with NamedTemporaryFile(dir=DATA,delete=False) as tmp:
            tmp.write(raw)
        Path(tmp.name).replace(dest)
    return dest

EXE=Path(os.environ.get('LOSS_DREAMI',D/'build/iface/dreami')).resolve()
sys.path.insert(0,str(D/'py'))
os.environ['DREAMPATH']=str(D)
from DREAM import DREAMSettings
import DREAM.Settings.Equations.HotElectronDistribution as Hot
import DREAM.Settings.Equations.IonSpecies as Ions
import DREAM.Settings.Equations.DistributionFunction as F
import DREAM.Settings.Equations.RunawayElectrons as RE
import DREAM.Settings.Solver as Solver
N=2e19
MC=physical_constants['electron mass energy equivalent in MeV'][0]*1e6

@dataclass(frozen=True)
class Case:
    light:float=1e20
    neon:float=1e18
    hydrogen:float=.5
    duration:float=.001
    field:float=0.
    frac:float=.01
    hot:float=1e4
    cold:float=50.
    injected:float=1.
    arm:int=2
    mode:int=1
    table:str='neon.dat'
    mesh:int=96
    grading:str="original"
    pitch:int=4
    modes:int=1
    cutoff:float=2.4
    split:bool=True
    centered:bool=True
    control:str='quench'
    limit:float=.05
    dt0:float=1e-9
    dtfast:float=5e-6
    dtmax:float=20e-6
    krylov:int=12
    iterations:int=75
    tol:float=1.e-6
    iontol:float=0.
    match_pressure:bool=False
    thermal_log:bool=False
    opaque:bool=False
    log:float=15.
    dense:bool=False
    fitted_recoil:bool=True
    bath_recoil:bool=False
    residual:float=1.e-6
    checkpoint:int=0

    def species(self):
        return [(name,z,q,n,temp) for name,z,q,n,temp in [
            ('Dorig',1,1,N,self.hot),('Dinj',1,0,self.light*(1-self.hydrogen),self.injected),
            ('H',1,0,self.light*self.hydrogen,self.injected),('Ne',10,0,self.neon,self.injected)] if n]

def faces(a):
    assert a.cutoff>1.2
    if a.grading in ('focused','tail','bands'):
        def graded(l,h,n,lam):
            f=l+(h-l)*np.expm1(lam*np.arange(1,n+1)/n)/np.expm1(lam)
            f[-1]=h
            return f
        if a.grading=='bands':
            # Separate-bath redistribution from the central neutral benchmark.
            u,v,w,b,d,r,g,k={160:(20,28,8,45,27,17,7,8),
                            192:(22,34,10,54,33,21,9,9),
                            256:(28,46,13,72,44,29,12,12)}[a.mesh]
            return np.r_[np.linspace(0,.01,u+1),np.geomspace(.01,.14,v+1)[1:],
                np.linspace(.14,.2,w+1)[1:],np.linspace(.2,.4,b+1)[1:],
                np.linspace(.4,.6,d+1)[1:],graded(.6,1,r,1.2),
                np.linspace(1,1.2,g+1)[1:],graded(1.2,a.cutoff,k,2.5)]
        # The passage of the suprathermal population through 0.2--0.6
        # controls the energy in the steepest part of the quench.
        u,v,w,b,r,g,k={96:(12,24,4,32,15,4,5),128:(16,32,6,42,20,6,6),
                      160:(20,40,8,52,25,7,8),192:(24,48,9,63,30,9,9)}[a.mesh if a.grading=='focused' else 128]
        right=2.5
        if a.grading=='tail':
            # Leave every face below the diagnostic cut unchanged. Vary
            # only the spacing in the region supplying particles at p=1.
            g,k={156:(24,16),176:(36,24),196:(48,32),216:(60,40)}[a.mesh]
            right=3.5
        return np.r_[np.linspace(0,.01,u+1),np.geomspace(.01,.14,v+1)[1:],
            np.linspace(.14,.2,w+1)[1:],np.linspace(.2,.6,b+1)[1:],
            graded(.6,1,r,1.2),np.linspace(1,1.2,g+1)[1:],graded(1.2,a.cutoff,k,right)]
    assert a.mesh%48==0 and a.grading=='original'
    n,m,k,r,b,g=np.array([8,20,8,5,3,4])*(a.mesh//48)
    return np.r_[np.linspace(0,.01,n+1),np.geomspace(.01,.2,m+1)[1:],
        np.linspace(.2,.6,k+1)[1:],np.linspace(.6,1,r+1)[1:],
        np.linspace(1,1.2,b+1)[1:],np.linspace(1.2,a.cutoff,g+1)[1:]]

def centres(x): return (x[:-1]+x[1:])*.5

def settings(a):
    assert 0<=a.hydrogen<=1 and min(a.neon,a.light)>=0 and 0<=a.frac<1
    assert a.arm in (2,4) and a.mode in (1,2,3,4) and N+a.light+10*a.neon<=2e21
    s=DREAMSettings()
    coll=s.collisions
    coll.kinetic_ee=a.arm
    coll.kinetic_log=coll.bk_log=a.log
    coll.bk_modes=a.modes
    coll.bk_fitted_flux=True
    coll.bk_ions=True
    coll.collfreq_type=3
    coll.screened_diffusion=1
    coll.setKineticLosses(a.mode,table_path(a.table))
    full=a.arm==2
    coll.collfreq_mode=2 if full else 1
    coll.loss_fitted_recoil=a.fitted_recoil
    coll.loss_bath_recoil=a.bath_recoil
    if a.thermal_log: coll.setLossThermalLog(True)
    if a.opaque: coll.setLossOpacity(True)
    eq=s.eqsys
    eq.E_field.setPrescribedData(a.field)
    eq.n_cold.setType(2)
    eq.T_cold.setType(3 if full else 2)
    if not full: eq.T_cold.setInitialProfile(a.cold)
    for name,z,q,n,temp in a.species():
        eq.n_i.addIon(name,z,iontype=Ions.IONS_DYNAMIC,Z0=q,n=n,T=temp,
            opacity_mode=Ions.ION_OPACITY_MODE_GROUND_STATE_OPAQUE if a.opaque and z==1 else Ions.ION_OPACITY_MODE_TRANSPARENT,
            isotope=(1 if name=='H' else 2) if z==1 else 0,hydrogen=name=='H')
    eq.n_i.setIonization(Ions.IONIZATION_MODE_KINETIC)
    eq.f_hot.setHotRegionThreshold(2.,Hot.HOT_REGION_P_MODE_MC)
    eq.f_hot.setParticleSource(Hot.PARTICLE_SOURCE_ZERO,Hot.PARTICLE_SOURCE_SHAPE_DELTA)
    eq.n_re.setEceff(1)
    eq.n_re.setAvalanche(RE.AVALANCHE_MODE_NEGLECT)
    eq.j_ohm.setCorrectedConductivity(False)
    pf,xf=faces(a),np.linspace(-1,1,a.pitch+1)
    p=centres(pf)
    E=MC*p*p/(np.hypot(1,p)+1)
    V=4*np.pi*p*p*np.diff(pf)
    def mj(T):
        f=np.exp(-E/T)
        return N*f/(f@V)
    hot=a.hot
    if a.match_pressure:
        # Keep a pure 10 keV control within the upper ADAS boundary in
        # the sampled pressure moment, including the cold end of the grid.
        from scipy.optimize import brentq
        pressure=MC*p*p/(3*np.hypot(1,p))
        hot=brentq(lambda T:(mj(T)*V)@pressure/N-a.hot*(1.-1.e-10),.98*a.hot,1.02*a.hot)
    f=(1-a.frac)*mj(hot)
    if full: f+=a.frac*mj(a.cold)
    cut=np.where(pf==1.2)[0][0] if a.split else len(p)
    s.runawaygrid.setEnabled(a.split)
    for grid,dist,lo,hi in [(s.hottailgrid,eq.f_hot,0,cut),(s.runawaygrid,eq.f_re,cut,len(p))]:
        if hi==lo: continue
        grid.setCustomGrid(p_f=pf[lo:hi+1],xi_f=xf)
        vals=np.broadcast_to(f[lo:hi],(1,len(xf)-1,hi-lo)).copy()
        dist.setInitialValue(vals,r=[0.],p=p[lo:hi],xi=centres(xf))
        dist.setAdvectionInterpolationMethod(ad_int=F.AD_INTERP_CENTRED if a.centered else F.AD_INTERP_UPWIND)
        dist.setBoundaryCondition(F.BC_F_0)
    s.radialgrid.setB0(5.3)
    s.radialgrid.setMinorRadius(.1)
    s.radialgrid.setWallRadius(.1)
    s.radialgrid.setNr(1)
    s.solver.setType(Solver.NONLINEAR)
    s.solver.setLinearSolver(Solver.LINEAR_SOLVER_MKL)
    s.solver.tolerance.set(reltol=a.tol)
    if a.iontol:s.solver.tolerance.set('n_i',reltol=a.iontol)
    s.solver.setMaxIterations(a.iterations)
    s.solver.kinetic_residual_tol=a.residual
    for name in ['j_re','j_hot','j_tot','j_ohm','I_p','psi_p','psi_edge','psi_wall']:
        s.solver.tolerance.set(name,abstol=.01 if not a.field and name in ('j_tot','j_ohm','I_p') else 1.e-5)
    for name in ['n_hot','n_re']:
        s.solver.tolerance.set(name,abstol=1e5)
    s.solver.anderson_depth=0
    s.solver.kinetic_krylov=a.krylov
    if a.control=='quench':
        s.timestep.setKineticQuench(tmax=a.duration,dt0=a.dt0,dtfast=a.dtfast,dtmax=a.dtmax,limit=a.limit)
    elif a.control=='legacy':
        s.timestep.setIonization(dt0=a.dt0,dtmax=a.dtfast,tmax=a.duration,alpha=a.limit,max_retries=12)
        s.timestep.setMinSaveTimestep(0.)
    elif a.control=='fixed':
        s.timestep.setTmax(a.duration)
        s.timestep.setNt(max(1,round(a.duration/a.dt0)))
    else: raise ValueError(a.control)
    s.other.include('fluid/kineticPower','fluid/impactRates','fluid/captureRates')
    if a.control!='legacy':
        s.other.include('fluid/linePower','fluid/continuumPower','fluid/recoilPower','fluid/thermalBudget')
    if a.split: s.other.include('fluid/gammaFhot')
    if a.bath_recoil:s.other.include('fluid/bathRecoilPower')
    if a.dense:
        s.other.include('hottail/nuSAtomic')
        if a.split: s.other.include('runaway/nuSAtomic')
    s.output.checkpoint_steps=a.checkpoint
    s.output.setFilename('output.h5')
    return s

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def prepare(name,a,root=None):
    if root is None: root=RUN
    path=root/name
    if path.parent!=root or name in ('.','..'):
        raise ValueError('Choose a single directory name')
    s=settings(a)
    path.mkdir(parents=True,exist_ok=False)
    s.save(str(path/'settings.h5'))
    (path/'case.json').write_text(json.dumps(asdict(a),indent=2)+'\n')
    (path/'inputs.json').write_text(json.dumps({key:sha(file) for key,file in
        [('dreami',EXE),('table',table_path(a.table)),('settings',path/'settings.h5'),('driver',Path(__file__))]},indent=2)+'\n')
    return path

def launch(path,timeout=1200):
    t=time.monotonic()
    with (path/'log').open('x') as log:
        proc=subprocess.run(['timeout','-k','5',str(timeout),EXE,'settings.h5'],cwd=path,stdout=log,stderr=subprocess.STDOUT,
          env=dict(os.environ,MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
    end=time.monotonic()-t
    status={'code':proc.returncode,'seconds':round(end,3),'complete':False}
    try:
        with h5py.File(path/'output.h5') as h:
            a=Case(**json.loads((path/'case.json').read_text()))
            tt=h['grid/t'][:].ravel()
            status.update(t_end=float(tt[-1]),steps=len(tt)-1)
            status['complete']=bool(proc.returncode==0 and np.isclose(tt[-1],a.duration,atol=1e-18,rtol=1e-10)
                and np.isfinite(h['eqsys/f_hot'][-1]).all())
    except (OSError,KeyError,ValueError) as err: status['error']=str(err)
    (path/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    print(path.name,status,flush=True)
    if not status['complete']: print((path/'log').read_text(errors='replace')[-700:],flush=True)
    return status

def batch(cases,workers=4,timeout=1200):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(launch,prepare(name,a),timeout) for name,a in cases.items()]
        return [job.result() for job in jobs]

if __name__=='__main__':
    # Choose the grid-validated table for a new direct command-line run.
    opts=json.loads(sys.argv[2]) if len(sys.argv)>2 else {}
    opts.setdefault('table','neon.dat')
    a=Case(**opts)
    status=launch(prepare(sys.argv[1],a))
    sys.exit(0 if status['complete'] else 1)
