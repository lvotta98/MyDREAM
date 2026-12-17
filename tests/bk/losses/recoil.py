"""Test the compiled recoil face against independent velocity integrals."""
from quench import Case,faces,centres,MC,HERE,D,DATA
from diagnostics import EV,ME,C,write_csv
from thermal import MASS,exchange
import ctypes,tempfile,subprocess
from pathlib import Path
import numpy as np
from scipy.special import gammainc,kve
from scipy.integrate import quad
from functools import lru_cache

G=4*np.pi*(2.8179403227e-15)**2*C*15.
arr=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='CONTIGUOUS')
f64=ctypes.c_double

@lru_cache(maxsize=None)
def exact(T,Ti,m):
    """Integral per n_e times sum(q^2 n_q), divided by (1 - Ti/T)."""
    def integrand(u):
        gamma=1+u*T/MC
        x=m/ME*T/Ti*u*(1+u*T/(2*MC))/gamma**2
        return gammainc(1.5,x)*gamma**2*np.exp(-u)
    a=Ti*ME/(m*T)
    cuts=[0]+[v for v in (a,10*a,50*a) if v<64]+[64]
    integral=sum(quad(integrand,l,r,epsabs=1.e-14,epsrel=5.e-13)[0] for l,r in zip(cuts[:-1],cuts[1:]))
    return EV*G*ME/m*T*integral/(T/MC*kve(2,MC/T))

def test(rate,case,kind,T,Ti):
    m=MASS[kind]
    p_f=faces(case);p=centres(p_f)
    e=MC*p*p/(np.hypot(1,p)+1)
    v=4*np.pi*p*p*np.diff(p_f)
    w=v*np.exp(-e/T);w/=sum(w)
    d=np.diff(e);mid=centres(p)
    old=MC*np.hypot(1,mid)/mid/d/(-np.expm1(-d/Ti))
    new=np.empty_like(d)
    rate(new,len(p),e,v,Ti,T,MC,m/ME)
    assert np.isfinite(new).all() and (new>0).all()
    diff=EV*d*(w[1:]-w[:-1]*v[1:]/v[:-1]*np.exp(-d/Ti))
    y=np.array([diff@old,diff@new])*G*ME/m
    ref=exact(T,Ti,m)
    classic=exchange(np.array([Ti,T]),np.array([m,ME]),np.ones(2),15.,15.)[0]
    A=1-Ti/T
    return dict(ion=kind,mesh=case.mesh,grading=case.grading,T=T,Ti=Ti,classical=classic,integral=A*ref,original=y[0],fitted=y[1],
        old_err=(y[0]/ref-A)/(A if A else 1.),new_err=(y[1]/ref-A)/(A if A else 1.),
        pressure_error=w@(p*p*MC/(3*np.hypot(1,p)))/T-1)

def run():
    with tempfile.TemporaryDirectory() as work:
        binary=Path(work)/'recoil.so'
        subprocess.run(['c++','-std=c++17','-O2','-fPIC','-shared','-I',D/'include',HERE/'recoil.cpp','-o',binary],check=True)
        lib=ctypes.CDLL(str(binary))
        lib.rate.restype=None
        lib.rate.argtypes=[arr,ctypes.c_int,arr,arr,f64,f64,f64,f64]
        sizes=(48,96,144,128,160,192)
        rows=[test(lib.rate,Case(mesh=mesh,grading='original' if mesh in (48,96,144) else 'focused'),kind,T,Ti)
            for mesh in sizes for kind in ('Dinj','H','Ne')
            for T in (.2001,.5,.8,1.,2.,3.,5.,10.,20.,50.,100.,200.,500.,1.e3,1.e4)
            for Ti in sorted(set([.5,1.,3.,10.,T,.25*T,1.1*T,2*T,1.e3,1.e4]))]
    DATA.mkdir(parents=True, exist_ok=True)
    write_csv(rows,DATA/'recoil.csv')
    for mesh in sizes:
        a=[r for r in rows if r['mesh']==mesh]
        print(mesh,len(a),'equilibrium %.3g'%max(abs(r['new_err']) for r in a if r['T']==r['Ti']))
        for key in ('old_err','new_err'):
            for cond in [lambda r:True,lambda r:r['T']>=.5 and r['Ti']/r['T']<200]:
                s=[r for r in a if cond(r) and r['T']!=r['Ti']]
                err=abs(np.array([r[key] for r in s]))
                r=s[np.argmax(err)]
                print(key,'%.5g %.5g %.5g'%tuple(np.percentile(err,[50,95,100])),r['ion'],r['T'],r['Ti'])
    return rows
if __name__=='__main__': run()
