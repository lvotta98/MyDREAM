"""Weak-field conductivity from the raw f_hot first velocity moment."""
import argparse
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import h5py
import numpy as np
from scipy.constants import c, e, epsilon_0, m_e, pi
from relaxation import DREAM, REST_KEV, settings, Ions

TABLE = {0.01: 7.27359, 0.1: 6.20946, 1.: 3.13472}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory',type=Path)
    ap.add_argument('--theta',type=float,required=True)
    ap.add_argument('--ion',choices=('D','Ne','Ar'),default='D')
    ap.add_argument('--np',type=int,default=72)
    ap.add_argument('--field',type=float,default=1e-4,help='E/Ec')
    ap.add_argument('--time-factor',type=float,default=1.)
    args=ap.parse_args()
    dest=args.directory.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    n=2.e19
    T=args.theta*m_e*c*c
    logL=15.
    rate=n*e**4*logL/(4*pi*epsilon_0**2*m_e**2*c**3)
    E=args.field*rate*m_e*c/e
    thermal=np.sqrt(2*args.theta)
    # Extend through a kinetic energy of at least 25 temperatures.
    pf=np.sqrt((1+25*args.theta)**2-1)*np.linspace(0,1,args.np+1)**1.35
    xf=np.linspace(-1,1,25)
    p=(pf[1:]+pf[:-1])/2
    xi=(xf[1:]+xf[:-1])/2
    V=2*pi*p*p*np.diff(pf)*np.diff(xf)[:,None]
    f=np.broadcast_to(np.exp(-p*p/(1+np.hypot(1,p))/args.theta),(len(xi),len(p))).copy()
    f*=n/np.sum(V*f)
    duration=args.time_factor*150*(thermal**3+args.theta**2)/rate
    ds=settings(pf,xf,f,n,SimpleNamespace(modes=3,duration=duration,steps=80))
    ds.eqsys.T_cold.setPrescribedData(args.theta*REST_KEV*1e3)
    ds.eqsys.E_field.setPrescribedData(E)
    ds.collisions.bk_ions=True
    ds.collisions.bk_fitted_flux=True
    zeff=1
    if args.ion!='D':
        Z={'Ne':10,'Ar':18}[args.ion]
        nz=n/(Z*(Z-1))
        ds.eqsys.n_i.ions.clear()
        for name,z,ni in [('D',1,n-Z*nz),(args.ion,Z,nz)]:
            ds.eqsys.n_i.addIon(name=name,Z=z,n=ni,iontype=Ions.IONS_PRESCRIBED_FULLY_IONIZED)
        zeff=2
    unit=4*pi*epsilon_0**2*T**1.5/(np.sqrt(m_e)*e**2*logL*zeff)
    pred={'Zeff':zeff,'n_e':n,'temperature_keV':args.theta*REST_KEV,'E_V_per_m':E,
          'conductivity_unit_S_per_m':unit,'table_I':TABLE.get(args.theta) if zeff==1 else None}
    (dest/'prediction.json').write_text(json.dumps(pred,indent=2))
    ds.output.setFilename(str(dest/'output.h5'))
    ds.save(str(dest/'settings.h5'))
    with (dest/'dream.log').open('w') as log:
        subprocess.run([DREAM/'build/iface/dreami',dest/'settings.h5'],stdout=log,stderr=subprocess.STDOUT,check=True)
    with h5py.File(dest/'output.h5') as h:
        dist=h['eqsys/f_hot'][:,0]
        current=np.sum(dist*V*(p/np.hypot(1,p))*xi[:,None],axis=(1,2))*e*c
        energy=np.sum(dist*V*p*p/(1+np.hypot(1,p)),axis=(1,2))
        sigma=current/(E*unit)
        res={'sigma_bar_final':sigma[-1],'sigma_bar_half_time':sigma[len(sigma)//2],
             'energy_relative_change':energy[-1]/energy[0]-1,'duration_s':duration}
    (dest/'measurement.json').write_text(json.dumps(res,indent=2))
    print(res)

if __name__=='__main__':
    main()
