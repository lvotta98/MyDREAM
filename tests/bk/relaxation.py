"""Initialize and run one closed cylindrical DREAM relaxation experiment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

DREAM = Path(__file__).resolve().parents[2]
os.environ['DREAMPATH'] = str(DREAM)
sys.path.insert(0, str(DREAM / 'py'))

from DREAM import DREAMSettings
import DREAM.Settings.CollisionHandler as Collisions
import DREAM.Settings.Equations.HotElectronDistribution as Hot
import DREAM.Settings.Equations.IonSpecies as Ions
import DREAM.Settings.Equations.RunawayElectrons as Runaways
import DREAM.Settings.Solver as Solver
from relaxation_budget import counterstreams, grid_budget, temperature_kev, audit, read_dream, REST_KEV


def settings(pf, xf, f, density, args):
    ds = DREAMSettings()
    ds.collisions.kinetic_ee = Collisions.KINETIC_EE_BK
    ds.collisions.bk_log = 15.
    ds.collisions.bk_ions = False
    ds.collisions.bk_modes = args.modes
    ds.eqsys.E_field.setPrescribedData(0.)
    ds.eqsys.T_cold.setPrescribedData(60000.)
    # DREAM requires a neutralizing ion inventory. Its scattering is switched off here.
    ds.eqsys.n_i.addIon(name='D', Z=1, iontype=Ions.IONS_PRESCRIBED_FULLY_IONIZED, n=density)
    ds.eqsys.n_re.setAvalanche(Runaways.AVALANCHE_MODE_NEGLECT)
    ds.eqsys.f_hot.setParticleSource(Hot.PARTICLE_SOURCE_ZERO)
    ds.eqsys.j_ohm.setCorrectedConductivity(False)
    ds.eqsys.f_hot.setInitialValue(f[None,:,:], r=[0.], p=(pf[1:]+pf[:-1])/2, xi=(xf[1:]+xf[:-1])/2)
    ds.radialgrid.setB0(1.)
    ds.radialgrid.setMinorRadius(0.1)
    ds.radialgrid.setWallRadius(0.1)
    ds.radialgrid.setNr(1)
    ds.hottailgrid.setCustomGrid(p_f=pf, xi_f=xf)
    ds.runawaygrid.setEnabled(False)
    ds.solver.setType(Solver.NONLINEAR)
    ds.solver.tolerance.set(reltol=1e-8)
    # Current roundoff in a reflection-symmetric electron distribution.
    for name in ('j_re', 'j_hot', 'j_tot', 'j_ohm', 'I_p', 'psi_p', 'psi_edge', 'psi_wall'):
        ds.solver.tolerance.set(name, abstol=1e-5)
    ds.timestep.setTmax(args.duration)
    ds.timestep.setNt(args.steps)
    return ds


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--case', choices=['beams','asymmetric','equilibrium','perturbed'], default='beams')
    parser.add_argument('--np', type=int, default=48)
    parser.add_argument('--nxi', type=int, default=32)
    parser.add_argument('--modes', type=int, default=10)
    parser.add_argument('--pmax', type=float, default=3.2)
    parser.add_argument('--duration', type=float, default=.10, help='Seconds')
    parser.add_argument('--steps', type=int, default=40)
    args=parser.parse_args()
    dest=args.directory.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    pf=args.pmax*np.linspace(0,1,args.np+1)**1.25
    xf=-np.cos(np.linspace(0,np.pi,args.nxi+1))
    p=(pf[1:]+pf[:-1])/2
    xi=(xf[1:]+xf[:-1])/2
    if args.case in ('beams','asymmetric'):
        minus=1e19 if args.case=='beams' else 0.6e19
        f=counterstreams(p,xi[:,None],n_minus=minus)
    else:
        f=np.broadcast_to(np.exp(-p*p/(1+np.hypot(1,p))*REST_KEV/60.),(xi.size,p.size)).copy()
        if args.case=='perturbed':
            f*=1+.08*(3*xi[:,None]**2-1)*p*p/(1+p*p)
    volume=2*np.pi*np.diff(xf)[:,None]*p*p*np.diff(pf)
    if args.case in ('equilibrium','perturbed'):
        f*=2e19/np.sum(f*volume)
    n,e,par,_=grid_budget(f,p,xi,volume)
    prediction=dict(density=float(n),momentum=float(par),stationary_equivalent_keV=temperature_kev(e/n))
    (dest/'prediction.json').write_text(json.dumps(prediction,indent=2)+'\n')
    ds=settings(pf,xf,f,n,args)
    ds.output.setFilename(str(dest/'output.h5'))
    ds.save(str(dest/'settings.h5'))
    with (dest/'dream.log').open('w') as log:
        subprocess.run([DREAM/'build/iface/dreami',dest/'settings.h5'],stdout=log,stderr=subprocess.STDOUT,check=True)
    report=audit(*read_dream(dest/'output.h5',0))
    (dest/'budget.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report)

if __name__=='__main__':
    main()
