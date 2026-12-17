"""Reconstruct populations, fluxes and backward Euler energy balances from saved states."""
from pathlib import Path
import numpy as np
import h5py
import json,csv,sys
HERE=Path(__file__).resolve().parent
from quench import RUN, DATA
from kernels import binding
EV=1.60217662e-19
MC=510998.95
C=299792458.
ME=9.10938356e-31
HOLD=100.e-6
CUTS=(100,50,20,10)

def first(t,v,bound,inclusive=False):
    """First downward crossing by interpolation between saved states."""
    i=np.flatnonzero(v<=bound if inclusive else v<bound)
    if not i.size: return None
    k=i[0]
    return float(t[0] if not k else t[k-1]+(bound-v[k-1])*(t[k]-t[k-1])/(v[k]-v[k-1]))

def classify(t,T,w):
    """Require a contiguous run of accepted states spanning the full hold time."""
    valid=(T<20.) & (w<=.1*w[0])
    switch=np.diff(np.r_[0,valid.astype(int),0])
    enter=np.flatnonzero(switch==1)
    leave=np.flatnonzero(switch==-1)-1
    spans=t[leave]-t[enter]
    qual=np.flatnonzero(spans>=HOLD-1.e-15)
    out={f't{b}':first(t,T,b) for b in CUTS}
    out.update(t90=first(t,w,.1*w[0],True),quenched=bool(qual.size),first_both=None,confirmed=None,
               hold=float(spans.max(initial=0.)),rebound=False,post_max_eV=None)
    if qual.size:
        j=qual[0]
        k=enter[j]
        m=np.searchsorted(t,t[k]+HOLD-1.e-15)
        out.update(first_both=float(t[k]),confirmed=float(t[m]),
            rebound=bool(leave[j]<len(t)-1),post_max_eV=float(max(T[m:])))
    return out

def solver_stats(h,t,hist,m):
    """Reconstruct DREAM's two distinct residual checks from the same raw RHS.

    The saved solver record also includes converged trials rejected by the
    stepper. Take the last occurrence of each accepted time in sequence.
    DENSITY_SCALE and RUNAWAY_FRACTION are those of DiagonalPreconditioner.cpp.
    The campaign has no custom f_hot or f_re scaling.
    """
    q=h['solver']
    names=bytes(q['nontrivials'][:]).decode().strip(';').split(';')
    st=q['solvertime'][:].ravel()
    j=len(st)-1
    steps=[]
    for now in t[:0:-1]:
        while j>=0 and st[j]!=now:j-=1
        if j<0:raise ValueError('missing accepted time in solver statistics')
        steps.append(j)
        j-=1
    steps=steps[::-1]
    conv=q['convergence/residual'][:].astype(bool)
    ratios=q['convergence/residualmaxerror'][:]
    assert conv.shape==ratios.shape==(len(names),len(st))
    warnings=bytes(q['warnings'][:]).decode().strip(';')
    m.update(warnings=warnings.count(';')+1 if warnings else 0,
             converged_rejected=len(st)-len(steps),
             default_flags=int((~conv[:,steps]).any(axis=0).sum()),
             flagged_vars=' '.join(k for k,f in zip(names,conv[:,steps]) if not f.all()),
             non_kinetic_flags=int(sum((~f).sum() for k,f in zip(names,conv[:,steps]) if k not in ('f_re','f_hot'))))
    for key,scale,absolute in [('f_hot',1.e20,0.),('f_re',1.e10,1.e-10)]:
        if key not in names:continue
        peak=np.abs(h['eqsys/'+key][:]).reshape(len(t),-1).max(axis=1)
        ref=np.maximum(peak[1:],peak[:-1])
        defect=ratios[names.index(key),steps]*scale
        hist['R_'+key]=np.r_[0.,defect/np.maximum(ref,1.e-90)]
        m['R_'+key]=max(hist['R_'+key])
        m['tol_'+key]=max(defect/(absolute+m.get('residual',1e-6)*ref))

def metrics(path,checkpoint=False):
    a=json.loads((path/'case.json').read_text())
    with h5py.File(path/('output.h5.checkpoint.h5' if checkpoint else 'output.h5')) as h:
        t=h['grid/t'][:].ravel()
        if len(t)<2 or (not checkpoint and abs(t[-1]-a['duration'])>1e-14):raise ValueError('incomplete')
        dt=np.diff(t)
        if not (dt>0).all() or t[0]!=0.:raise ValueError('time grid')
        q=h['eqsys']
        full=a['arm']==2
        names=b''.join(h['ionmeta/names'][:]).decode().strip(';').split(';')
        Z=h['ionmeta/Z'][:].astype(int)
        assert len(Z)==len(names)
        N=dict(Dorig=2.e19,Dinj=a['light']*(1-a['hydrogen']),H=a['light']*a['hydrogen'],Ne=a['neon'])
        grids=[]
        for name,f in [('hottail','f_hot'),('runaway','f_re')]:
            if f not in q:continue
            g=h['grid/'+name]
            V=g['Vprime'][0]*np.outer(g['dp2'][:],g['dp1'][:])/h['grid/VpVol'][0]
            grids.append((g['p1'][:],g['p1_f'][1:],V,q[f][:,0]))
        p,pf,V,f=[np.concatenate(col,axis=-1) for col in zip(*grids)]
        xi=h['grid/hottail/p2'][:][:,None]
        dx=h['grid/hottail/dp2'][:][:,None]
        G=np.hypot(1,p)
        E=MC*EV*p**2/(G+1)
        n=f*V
        nc=q['n_cold'][:,0] if not full else np.zeros_like(t)
        Wcold=q['W_cold'][:,0] if not full else np.zeros_like(t)
        T=q['T_cold'][:,0]
        ni=q['n_i'][:,:,0]
        ions=q['W_i'][:].reshape(len(t),-1)
        Wi=ions.sum(axis=1)
        Q=h['other/fluid']
        power=Q['kineticPower'][:,:,0]
        line,ion,cap,rec,ff,hc,heat,edge,moment,projection=power.T
        impact=Q['impactRates'][:,:,0]
        capture=Q['captureRates'][:,:,0]
        photon=line+rec+ff
        def cum(x):
            return np.concatenate([np.zeros_like(x[:1]),np.cumsum(x*dt.reshape((-1,)+(1,)*(x.ndim-1)),axis=0)])
        def rates(x): return np.concatenate([np.zeros_like(x[:1]),x])
        def peak(x):return float(np.max(np.abs(x)))
        ne=np.zeros_like(t)
        U=np.zeros_like(t)
        hist=dict(t=t,nc=nc,T=T,ni=ni,W_i=ions,Wc=Wcold,Wi=Wi,impact=rates(impact),capture_rates=rates(capture))
        tv=np.zeros_like(dt)
        inventory,rate_error,ion_neg=0.,0.,0.
        off=0
        m=dict(label=path.name,**a,nt=len(dt),dt_min=dt.min(),dt_max=dt.max(),t_end=t[-1],
            max_iters=int(h['solver/iterations'][:].max()))
        solver_stats(h,t,hist,m)
        for k,(name,z) in enumerate(zip(names,Z)):
            idx=slice(off,off+z+1)
            pop=ni[:,idx]
            den=pop.sum(axis=1)
            assert np.isclose(den[0],N[name],rtol=1.e-10) and np.isclose(pop[0,int(name=='Dorig')],N[name])
            fr=pop/den[:,None]
            tv=np.maximum(tv,.5*abs(np.diff(fr,axis=0)).sum(axis=1))
            cost=EV*np.r_[0,np.cumsum([binding(z,j) for j in range(z)])]
            U+=pop@cost
            ne+=pop@np.arange(z+1)
            prev=np.pad(impact[:,idx][:,:-1],((0,0),(1,0)))
            nxt=np.pad(capture[:,idx][:,1:],((0,0),(0,1)))
            source=prev+nxt-impact[:,idx]-capture[:,idx]
            rate_error=max(rate_error,abs(np.diff(pop,axis=0)-dt[:,None]*source).sum()/den[0])
            inventory=max(inventory,peak(den/den[0]-1.))
            ion_neg=max(ion_neg,peak(np.minimum(fr,0)))
            hist['fractions_'+name]=fr
            hist['charge_'+name]=fr@np.arange(z+1)
            hist['Ti_'+name]=ions[:,k]/(1.5*EV*den)
            m['q_'+name]=hist['charge_'+name][-1]
            m['qmax_'+name]=hist['charge_'+name].max()
            m['Ti_'+name]=hist['Ti_'+name][-1]
            if 'linePower' in Q:
                for key in ['linePower','continuumPower']:
                    hist[key+'_'+name]=cum(Q[key][:,:,0][:,idx].sum(axis=1))
                    m[key+'_'+name]=hist[key+'_'+name][-1]
            off+=z+1
        assert off==ni.shape[1]
        if 'linePower' in Q:
            for key,ref in [('linePower',line),('continuumPower',rec+ff),('recoilPower',heat)]:
                values=Q[key][:].reshape(len(dt),-1)
                hist[key]=cum(values)
                m[key+'_check']=np.dot(dt,abs(values.sum(axis=1)-ref))
            th=Q['thermalBudget'][:,:,0]
            hist['thermalBudget']=cum(th)
            err=hist['thermalBudget'][-1]
            for j,key in enumerate(('PLT','SCD','ACD','PRB')):
                m['thermal_'+key]=err[j]/max(err[4+j],1.e-40)
            m['thermal_total']=err[:4].sum()/max(sum(err[4:]),1.e-40)
            if a.get('bath_recoil',False):
                hist['bathRecoilPower']=cum(Q['bathRecoilPower'][:,:,0])
                m['bath_heat']=hist['bathRecoilPower'][-1].sum()
        # Reconstruct the electric work across faces, including upwind at 1.2.
        field=q['E_field'][1:,0][:,None,None]
        force=EV*field/(ME*C)*xi
        donor=np.where(force>0,f[1:],np.pad(f[1:,:,1:],((0,0),(0,0),(0,1))))
        if a['centered']:
            i=np.flatnonzero((pf[:-1]!=1.2) | (not a['split']))
            left=(p[i+1]-pf[i])/(p[i+1]-p[i])
            donor[:,:,i]=left*f[1:,:,i]+(1-left)*f[1:,:,i+1]
        accel=(2*np.pi*dx*pf**2*donor*np.r_[np.diff(E),0.]*force).sum(axis=(1,2))
        ohm=0 if full else q['E_field'][1:,0]*q['j_ohm'][1:,0]
        work=accel+ohm
        physical=field[:,0,0]*(EV*C*(n[1:]*xi*(p/G)).sum(axis=(1,2)))+ohm
        Wk=(n*E).sum(axis=(1,2))
        W=Wk+Wcold
        Te=2*W/(3*EV*ne)
        defect=np.diff(W+Wi+U)+(photon-work)*dt
        turnover=dt*(abs(photon)+abs(ion)+abs(cap)+abs(work)+abs(hc)+abs(heat))
        nr=n[:,:,p>=1.2].sum(axis=(1,2))
        transfer=Q['gammaFhot'][:,0] if a['split'] else np.zeros_like(dt)
        total=n.sum(axis=(1,2))+nc
        source=(impact-capture).sum(axis=1)
        combined=n.copy()
        if not full:
            b=V*np.exp(-(E-E[0])/(EV*T[:,None,None]))
            combined+=b*(nc/b.sum(axis=(1,2)))[:,None,None]
            m['step_bath_n']=peak(np.diff(nc)/nc[:-1])
            m['step_bath_t']=peak(np.diff(T)/T[:-1])
            m['bath_identity']=peak(Wcold/(1.5*EV*nc*T)-1.)
        else:
            mask=(p<1.2) if a['split'] else np.ones_like(p,dtype=bool)
            bulk=n[:,:,mask]
            pressure=(bulk*MC*(p*p/G)[mask]).sum(axis=(1,2))/(3*bulk.sum(axis=(1,2)))
            m['pressure_identity']=peak(pressure/T-1.)
        for cut,key in [(.2,'02'),(.6,'06'),(1.,'10')]:
            mask=p>=cut
            hist['above'+key]=combined[:,:,mask].sum(axis=(1,2))
            hist['Wabove'+key]=(combined[:,:,mask]*E[mask]).sum(axis=(1,2))
        def region(cut):
            mass=combined[:,:,p>=cut]
            return mass.sum(axis=(1,2)),EV*C*(mass*xi*(p/G)[p>=cut]).sum(axis=(1,2))
        tail,j=region(1.)
        core=combined[:,:,p<.2]
        Tcore=(core*MC*(p*p/G)[p<.2]).sum(axis=(1,2))/(3*core.sum(axis=(1,2)))
        neg=-np.minimum(n,0.).sum(axis=(1,2))
        hist.update(ne=ne,U=U,Te=Te,tail=tail,jtail=j,receiver=nr,
            Tcore=Tcore,W=W,Wk=Wk,neg=neg,delta_charge=rates(tv),nj=total,balance=np.r_[0,np.cumsum(defect)],
            abs_balance=np.r_[0,np.cumsum(abs(defect))],turnover=np.r_[0,np.cumsum(turnover)],
            projection=rates(projection),jtot=q['j_tot'][:,0])
        for key,x in dict(photon=photon,line=line,ion=ion,cap=cap,rec=rec,ff=ff,hc=hc,heat=heat,edge=edge,
                          moment=moment,work=work,physical=physical,transfer=transfer).items():
            hist['P_'+key]=rates(x)
            hist['int_'+key]=cum(x)
            m[key]=hist['int_'+key][-1]
        m.update(classify(t,Te,W))
        m.update(T0=Te[0],Te=Te[-1],Tmin=Te.min(),T_model_max=T.max(),T_model_min=T.min(),nmax=ne.max(),nmin=ne.min(),
            W0=W[0],We=W[-1],Wfrac=W[-1]/W[0],ne=ne[-1],tail=tail[-1],tail0=tail[0],
            above06=hist['above06'][-1],jtail=j[-1],peak_current=peak(hist['jtot']),Wi0=Wi[0],Wi=Wi[-1],dU=U[-1]-U[0],
            neg=peak(neg/ne),neg_ions=ion_neg,neutrality=peak(total/ne-1),inventory=inventory,charge_eq=rate_error,
            binding_err=sum(abs(np.diff(U)-dt*(ion-cap)))/W[0],step_n=peak(np.diff(ne)/ne[:-1]),
            step_w=peak(np.diff(W)/W[:-1]),step_t=peak(np.diff(Te)/Te[:-1]),step_q=peak(tv),
            step_rad=peak(dt*photon/W[0]),photon_peak=photon.max(),t_peak=t[1:][np.argmax(photon)],
            energy_abs=sum(abs(defect)),energy_bias=sum(defect),energy_init=sum(abs(defect))/W[0],
            closure=sum(abs(defect))/max(sum(turnover),1e-40),projection=peak(projection),
            charge_budget=sum(abs(np.diff(total)-dt*source))/max(ne),
            work_check=abs(m['physical']-m['work'])/max(abs(m['physical']),1e-40),
            Wmax=W.max(),time_Wmax=t[W.argmax()],heat_all=Wi[-1]-Wi[0],
            rad_fraction=m['photon']/W[0],Wtail_final=hist['Wabove10'][-1],
            nr0=nr[0],nr=nr[-1],min_f=f.min(), min_ion_T=min(hist['Ti_'+s].min() for s in names))
        if a['split']:
            m.update(rec_error=sum(abs(np.diff(nr)-dt*transfer))/max(ne),
                     rec_relative=sum(abs(np.diff(nr)-dt*transfer))/max(max(abs(nr)),sum(abs(dt*transfer)),1.),
                     donor_error=sum(abs(np.diff(total-nr)-dt*(source-transfer)))/max(ne),
                     transfer_peak=peak(transfer),receiver_eq=peak(nr-q['n_re'][:,0])/max(ne))
        if full:
            m['source_moment']=np.dot(dt,abs(moment-photon-ion+cap-heat))/W[0]
            m['electron_balance']=sum(abs(np.diff(W)+dt*(moment-work)))/W[0]
        if full or a.get('bath_recoil',False):
            m['recoil_balance']=sum(abs(np.diff(Wi)-dt*heat))/W[0]
            m['total_e_balance']=sum(abs(np.diff(W)+dt*(photon+ion-cap+heat-work)))/W[0]
        if not all(np.isfinite(v).all() for v in hist.values()):raise ValueError('nonfinite')
        return hist,{k:(v.item() if isinstance(v,np.generic) else v) for k,v in m.items()}

def process(label,save=True):
    path=RUN/label
    hist,m=metrics(path)
    if (path/'status.json').exists():m.update(json.loads((path/'status.json').read_text()))
    m['retries']=(path/'log').read_text(errors='replace').count('Retrying ionization step')
    if save:
        (path/'metrics.json').write_text(json.dumps(m,indent=2,allow_nan=False)+'\n')
        np.savez_compressed(path/'history.npz',**hist)
    return hist,m

def write_csv(rows,path):
    with open(path,'w') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    rows=[]
    for name in (sys.argv[1:] or [p.parent.name for p in sorted(RUN.glob('*/status.json')) if json.loads(p.read_text())['complete']]):
        hist,m=process(name)
        rows.append(m)
        print(name,m['nt'],m['retries'],' '.join(f'{m[k]:.5g}' for k in
            ('Te','Wfrac','photon','step_n','step_q','step_rad','closure','neutrality','neg','neg_ions')),m['quenched'])
    if len(sys.argv)==1 and rows:write_csv(rows,DATA/'summary.csv')
