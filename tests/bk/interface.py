"""Run the same electron relaxation on one or two kinetic grids."""
import argparse
from pathlib import Path
import json
import subprocess
from types import SimpleNamespace
import h5py
import numpy as np
from relaxation import DREAM, counterstreams, settings
import DREAM.Settings.RadialGrid as Geometry

def geometry(ds,kind):
    if kind=='cylinder':
        return
    ds.radialgrid.setType(Geometry.TYPE_ANALYTIC_TOROIDAL)
    ds.radialgrid.setMajorRadius(50. if kind=='limit' else 1.5)
    ds.radialgrid.setShaping(psi=0.,GOverR0=2.,
                            kappa=1.4 if kind=='shaped' else 1.,delta=.15 if kind=='shaped' else 0.)

def install_split(ds,pf,xf,split,re_xf,source):
    p=(pf[1:]+pf[:-1])/2
    x=(xf[1:]+xf[:-1])/2
    xr=(re_xf[1:]+re_xf[:-1])/2
    ds.hottailgrid.setCustomGrid(p_f=pf[:split+1],xi_f=xf)
    ds.eqsys.f_hot.setInitialValue(source(p[:split],x[:,None])[None,:,:],r=[0.],p=p[:split],xi=x)
    ds.runawaygrid.setEnabled(True)
    ds.runawaygrid.setCustomGrid(p_f=pf[split:],xi_f=re_xf)
    ds.eqsys.f_re.setInitialValue(source(p[split:],xr[:,None])[None,:,:],r=[0.],p=p[split:],xi=xr)
    ds.other.include('fluid/gammaFhot')

def moments(h,grid,name):
    g=h['grid/'+grid]
    p=g['p1'][:]
    vol=g['Vprime'][0]/h['grid/VpVol'][0]*g['dp1'][:]*g['dp2'][:][:,None]
    f=h['eqsys/'+name][:,0]
    return (f*vol).sum((1,2)),(f*vol*(p*p/(1+np.hypot(1,p)))).sum((1,2))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory',type=Path)
    ap.add_argument('--split',type=int,default=0)
    ap.add_argument('--nxi',type=int,default=20)
    ap.add_argument('--re-nxi',type=int)
    ap.add_argument('--np',type=int,default=32)
    ap.add_argument('--duration',type=float,default=.02)
    ap.add_argument('--steps',type=int,default=16)
    ap.add_argument('--geometry',choices=['cylinder','limit','circular','shaped'],default='cylinder')
    ap.add_argument('--orbit',type=int,default=12)
    args=ap.parse_args()
    dest=args.directory.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    pf=3.2*np.linspace(0,1,args.np+1)**1.25
    xf=-np.cos(np.linspace(0,np.pi,args.nxi+1))
    p=(pf[1:]+pf[:-1])/2
    x=(xf[1:]+xf[:-1])/2
    f=counterstreams(p,x[:,None])
    vol=2*np.pi*p*p*np.diff(pf)*np.diff(xf)[:,None]
    ds=settings(pf,xf,f,(vol*f).sum(),SimpleNamespace(modes=6,duration=args.duration,steps=args.steps))
    geometry(ds,args.geometry)
    ds.collisions.bk_orbits=args.orbit
    if args.split:
        re_xf=-np.cos(np.linspace(0,np.pi,(args.re_nxi or args.nxi)+1))
        install_split(ds,pf,xf,args.split,re_xf,counterstreams)
        ds.other.include('fluid/bkTransferHotPitch','fluid/bkTransferRunawayPitch')
    ds.output.setFilename(str(dest/'output.h5'))
    ds.save(str(dest/'settings.h5'))
    with (dest/'dream.log').open('w') as log:
        subprocess.run([DREAM/'build/iface/dreami',dest/'settings.h5'],stdout=log,stderr=subprocess.STDOUT,check=True)
    with h5py.File(dest/'output.h5') as h:
        n,w=moments(h,'hottail','f_hot')
        report={}
        if args.split:
            nr,wr=moments(h,'runaway','f_re')
            dt=np.diff(h['grid/t'][:])
            step_flux=h['other/fluid/gammaFhot'][:,0]
            received=np.cumsum(dt*step_flux)
            report['max_donor_error_over_total']=np.max(abs(received+n[1:]-n[0]))/(n[0]+nr[0])
            report['max_receiver_error_over_total']=np.max(abs(received-nr[1:]+nr[0]))/(n[0]+nr[0])
            report['max_counter_error_over_total']=np.max(abs(h['eqsys/n_re'][:,0]-nr))/(n[0]+nr[0])
            report['signed_flux_range']=list(map(float,[step_flux.min(),step_flux.max()]))
            n,w=n+nr,w+wr
        report.update(max_density_drift=np.max(abs(n/n[0]-1)),max_energy_drift=np.max(abs(w/w[0]-1)))
    (dest/'budget.json').write_text(json.dumps(report,indent=2))
    print(report)

if __name__=='__main__':
    main()
