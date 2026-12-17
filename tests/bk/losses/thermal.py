"""Independent, homogeneous Maxwellian rate and energy calculation.

Use the same compiled atomic data, but no DREAM time integrator, kinetic
operator, collision tables or reconstructed energy losses. All species
retain their initial total density. Boltzmann temperatures are in eV.
"""
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.integrate import solve_ivp
from scipy.special import kve, roots_genlaguerre
from functools import lru_cache
from diagnostics import EV,MC,ME,HERE,binding,classify,write_csv
from kernels import ADAS
from quench import Case,N,DATA
from dataclasses import replace
from pathlib import Path
import json

EPS=8.85418782e-12
MASS={'H':1.67262192369e-27,'Dinj':3.3435837724e-27,
      'Dorig':3.3435837724e-27,'Ne':20.180*1.660539067e-27}
TMIN=.2001
MAXN=2e21
OUT=DATA/'thermal'

def mean_juttner(T):
    z=MC/np.asarray(T)
    return 3*T+MC*(kve(1,z)/kve(2,z)-1)
temps=np.geomspace(.1,2.e4,8001)
inverse=PchipInterpolator(mean_juttner(temps),temps)

class Atomic:
    """Tensor-product natural cubic spline on tabulated log10(n,T) grids."""
    def __init__(self,sp):
        z=10 if sp=='Ne' else 1
        self.x=x=ADAS[sp+'_scd_n']
        self.y=y=ADAS[sp+'_scd_T']
        columns=[]
        for key in ['scd','acd','plt','prb']:
            prefix=sp+'_'+key+'_'
            assert np.array_equal(x,ADAS[prefix+'n']) and np.array_equal(y,ADAS[prefix+'T'])
            columns.append(ADAS[prefix+'coeff'].reshape(z,len(y),len(x)).transpose(1,2,0))
        data=np.stack(columns,axis=2)
        sx=CubicSpline(x,data,axis=1,bc_type='natural')
        self.c=CubicSpline(y,sx.c,axis=2,bc_type='natural').c
    def __call__(self,n,T):
        x,y=np.log10(n),np.log10(T)
        i,j=min(len(self.x)-2,max(0,self.x.searchsorted(x)-1)),min(len(self.y)-2,max(0,self.y.searchsorted(y)-1))
        u,v=x-self.x[i],y-self.y[j]
        c=self.c[:,j,:,i]
        a=((c[0]*v+c[1])*v+c[2])*v+c[3]
        return 10**(((a[0]*u+a[1])*u+a[2])*u+a[3])
RATES={sp:Atomic(sp) for sp in ('D','H','Ne')}

def exchange(T,m,z2,log_e,log_i):
    """Classical pair exchange in W/m^3. Last entry is electrons."""
    i,j=np.triu_indices(len(T),k=1)
    coeff=np.sqrt(2/np.pi)*(EV**2/EPS)**2/(4*np.pi*np.sqrt(EV))
    Q=coeff*np.where(j==len(T)-1,log_e,log_i)*np.sqrt(m[i]*m[j])*z2[i]*z2[j]*(T[j]-T[i])/(m[j]*T[i]+m[i]*T[j])**1.5
    return np.bincount(i,Q,minlength=len(T))-np.bincount(j,Q,minlength=len(T))

def thermal_recoil(T,Ti,m,log_e=15.,nodes=16):
    """Continuum Maxwell--Jüttner recoil work at unit n_e and sum(q² n_q).

    Integrate the Maxwellian speed fraction by parts. With u=E/T,
    a=(m_i/m_e)T/T_i, x=a*u*(1+theta*u/2)/(1+theta*u)^2,
    dx/du=a/gamma^3. The substitution z=(1+a)*u leaves the weight
    z^0.5 exp(-z) and smooth relativistic factors. Positive heats ions.
    """
    a=np.asarray(m)/ME*T/np.maximum(np.asarray(Ti),1.e-10)
    z,w=quadrature(nodes)
    u=z/(1+a[...,None])
    th=T/MC
    g=1+th*u
    ratio=(1+th*u/2)/(g*g)
    residual=(g*g+2*th*g+2*th**2)*np.sqrt(1+th*u/2)/g**4
    integral=(a/(1+a))**1.5*((np.exp(a[...,None]*u*(1-ratio))*residual)@w)
    G=4*np.pi*2.8179403227e-15**2*299792458.*log_e
    return EV*G*ME/np.asarray(m)*(T-Ti)*integral/(th*kve(2,1/th))

@lru_cache(maxsize=4)
def quadrature(nodes):
    z,w=roots_genlaguerre(nodes,.5)
    return z,w/w.sum()

def solve(a,rtol=3e-8,method='BDF',sample=None,initial_energy=None,matched_recoil=False):
    spec=a.species()
    nl=len(spec)
    n=np.array([v[3] for v in spec])
    masses=np.r_[[MASS[v[0]] for v in spec],ME]
    index=np.repeat(np.arange(nl),[v[1]+1 for v in spec])
    q=np.concatenate([np.arange(v[1]+1) for v in spec])
    ns=len(q)
    lower=np.flatnonzero(q[1:]>0)
    cost=EV*np.array([binding(spec[index[k]][1],q[k]) for k in lower])
    bindingE=np.zeros(ns)
    for k,I in zip(lower,cost):bindingE[k+1]=bindingE[k]+I
    W0=N*EV*((1-a.frac)*mean_juttner(a.hot)+a.frac*mean_juttner(a.cold))
    if initial_energy is not None:W0=initial_energy
    Wi0=1.5*EV*n*np.array([v[4] for v in spec])
    # State consists of charge fractions, heat densities and photon integrals.
    x0=np.zeros(ns); x0[1]=1; x0[np.flatnonzero(q==0)[1:]]=1
    y0=np.r_[x0,Wi0,W0,0.,0.]
    hasNe=spec[-1][0]=='Ne'
    nH=nl-int(hasNe)
    def rhs(t,y):
        pop=y[:ns]*n[index]
        ne=q@pop
        W=y[ns:ns+nl+1]
        Tc=float(inverse(W[-1]/ne/EV))
        T=max(TMIN,min(Tc,1.e4))
        Ti=W[:-1]/(1.5*EV*n)
        Tei=np.r_[Ti,T]
        # D and H data are checked for exact equality by the verifier.
        coeff=np.repeat(RATES['D'](ne,T),nH,axis=1)
        if hasNe:coeff=np.concatenate([coeff,RATES['Ne'](ne,T)],axis=1)
        scd,acd,plt,prb=coeff
        up=ne*pop[lower];down=ne*pop[lower+1]
        net=up*scd-down*acd
        dn=np.zeros(ns);dn[lower]-=net;dn[lower+1]+=net
        z2=np.r_[np.bincount(index,q*q*pop),ne]
        le=14.9-.5*np.log(ne/1e20)+np.log(T/1.e3) if a.thermal_log else a.log
        li=17.3-.5*np.log(ne/1e20)+1.5*np.log(T/1.e3)
        if matched_recoil:
            pair=exchange(Ti,masses[:-1],z2[:-1],li,li)
            ei=thermal_recoil(T,Ti,masses[:-1],le)*z2[:-1]*ne
            P=np.r_[pair+ei,-ei.sum()]
        else:
            P=exchange(Tei,masses,z2,le,li)
        line,prb_power=up@plt,down@prb
        P[-1]-=line+prb_power+cost@net
        return np.concatenate([dn/n[index],P,[line,prb_power]])
    def low(t,y):
        ne=q@(y[:ns]*n[index])
        return y[ns+nl]-ne*EV*mean_juttner(TMIN)
    def dilute(t,y):
        return q@(y[:ns]*n[index])-1.e18
    for event in (low,dilute):
        event.terminal=True
        event.direction=-1
    sol=solve_ivp(rhs,(0.,a.duration),y0,rtol=rtol,atol=np.r_[np.full(ns,rtol*1e-5),np.full(nl+3,rtol*.1)],
        method=method,dense_output=True,events=(low,dilute))
    if not sol.success:raise RuntimeError(sol.message)
    t=np.unique(np.r_[0.,np.geomspace(1.e-12,sol.t[-1],3000),np.arange(0.,sol.t[-1],2e-6),sol.t] if sample is None else sample)
    if max(t)>sol.t[-1]:raise ValueError('beyond integration range')
    s=sol.sol(t).T
    pop=s[:,:ns]*n[index]
    ne=pop@q
    W=s[:,ns+nl];Wi=s[:,ns:ns+nl]
    Te=2*W/(3*EV*ne)
    T=inverse(W/(EV*ne))
    U=pop@bindingE
    line,cont=s[:,-2:].T
    emitted=line+cont
    h=dict(t=t,ne=ne,W=W,Te=Te,T=T,ni=pop,Wi=Wi.sum(axis=1),U=U,int_photon=emitted,
           int_line=line,int_cont=cont)
    for i,(name,z,_,_,_) in enumerate(spec):
        h['fractions_'+name]=s[:,:ns][:,index==i]
        h['charge_'+name]=h['fractions_'+name]@np.arange(1+z)
        h['Ti_'+name]=Wi[:,i]/(1.5*EV*n[i])
    m=dict(light=a.light,neon=a.neon,matched_recoil=matched_recoil,t_end=t[-1],nfev=sol.nfev,Te=Te[-1],T=T[-1],T0=Te[0],
           ne=ne[-1],W0=W0,We=W[-1],Wfrac=W[-1]/W0,Wi=h['Wi'][-1],Wi0=Wi0.sum(),dU=U[-1]-U[0],
           photon=emitted[-1],line=line[-1],continuum=cont[-1],
           domain=bool(T.min()>=TMIN-1.e-6 and T.max()<=1.e4+1.e-6 and ne.max()<=MAXN and ne.min()>=1.e18*(1-1.e-8)),
           complete=bool(abs(sol.t[-1]-a.duration)<1.e-14),stop='analysed' if sol.status==0 else ('temperature' if len(sol.t_events[0]) else 'density'),
           closure=max(abs(W+Wi.sum(axis=1)+U+emitted-W0-sum(Wi0)-U[0]))/W0,
           min_fraction=s[:,:ns].min(),**classify(t,Te,W))
    if hasNe:m['q_Ne']=h['charge_Ne'][-1]
    return h,m

def standard_points():
    return {f'm{i}{j}':Case(light=l,neon=z,duration=.005)
        for i,l in enumerate((1e19,1e20,1e21)) for j,z in enumerate((1e17,1e18,1e19,2e19,4e19,8e19))}
if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[]
    for label,a in standard_points().items():
        h,m=solve(a)
        np.savez_compressed(OUT/(label+'.npz'),**h)
        ma=dict(label=label,**m)
        for k in ('Te','W','int_photon','ne','charge_Ne'):
            ma[k+'_1ms']=np.interp(.001,h['t'],h[k]) if h['t'][-1]>=.001 else None
        rows.append(ma)
        print(label,ma['Te_1ms'],m['Te'],m['closure'],m['confirmed'],flush=True)
        write_csv(rows,OUT/'maxwellian.csv')
