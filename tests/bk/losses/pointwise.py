"""Independent shell-by-shell calculation using charge tables and ADAS.

The temperature and density are fixed parameters of each probe, not the
moments of a single-energy distribution. No rate in the evaluated DREAM
output is used to calculate the reference rates, primary stopping, net
births or net energy. Index i labels the combined momentum grid.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from quench import Case,centres,faces
from thermal import RATES
from shell_test import shapes
from diagnostics import MC,EV,write_csv
from quench import DATA
OPER=DATA/'operator'

def coeff(E,V,n,T,z,q,table,project):
    I,d,m,f=table[z,q]
    ix=m[:,0]
    # The probe density is one of the stored density knots.
    assert n==1.e21
    interp=lambda arr:np.array([np.interp(E,ix,a) for a in arr.T])
    raw=interp(m[:,1:])
    S,A,L,B=RATES['D' if z==1 else 'Ne'](n,T)[:,q]
    target=np.array([L/EV,S,A,B/EV])
    w=V*np.exp(-(E-E[0])/T);w/=sum(w)
    y=np.clip((E-I)/(12*min(T,8000))-1.,0.,1.)
    h=(1.-y)**2*(1.+2*y)
    # Choose the continuum part carried by the Born term.
    ff=raw[3]
    b=np.clip((target[3]-w@(ff*(1-h)))/(w@(ff*h)),0,1)
    ff=ff*((1.-h)+b*h)
    target[3]=max(0.,target[3]-w@ff)
    # Capture and the remaining continuum are only soft.
    capture=h/np.sqrt(E+.01)
    rec=capture*(I+E)
    capture*=target[2]/(w@capture)
    rec*=target[3]/(w@rec)
    beyond=max(0.,rec[0]-capture[0]*(I+E[0]))
    rec[:2]+=np.array([-beyond,beyond*w[0]/w[1]])
    ff[:2]=[0.,ff[1]+ff[0]*w[0]/w[1]]
    impact=interp(f[-2,:,:2]) if project else raw[:2].copy()
    for j,cost in enumerate((d+E[0],I+2*E[0])):
        k=impact[j]
        k[E<cost]=0.
        if not project:continue
        support=h*np.maximum(0.,1.-cost/E)
        soft=w@(h*k)
        goal=max(0.,target[j]-w@((1-h)*k))
        scale=goal/soft if soft>0. else 0.
        aux=0.
        if target[j]<=[1.e-22,1.e-28][j]:
            scale=min(scale,1.)
        elif goal>100.*soft:
            scale=100.
            if w@support>1.e-10:
                aux=min((goal-scale*soft)/(w@support),1000*max(k))
        impact[j]=k*((1.-h)+scale*h)+aux*support
    prob=raw[12:20]
    mean=(prob*np.clip(raw[4:12],E[0],.5*(E-I))).sum(axis=0)/prob.sum(axis=0)
    primary=impact[0]+(I+mean)*impact[1]
    return np.vstack([impact,capture,rec+ff]),primary,I

def audit(label,filename,project=True):
    df=pd.read_csv(OPER/f'beam-{label}.csv.gz',float_precision='round_trip')
    table=shapes(filename)
    grid=faces(Case(mesh=128,grading='focused'))
    p=centres(grid);V=p*p*np.diff(grid)
    records=[];channels=['lp','iz','rc','prb']
    for (n,T),multi in df.groupby(['n','T']):
        P,forward,backward,W=np.zeros((4,len(p)))
        for (z,q,s),d in multi.groupby(['Z','q','species']):
            E=d.E.values
            np.testing.assert_array_equal(d.i,np.arange(len(p)))
            np.testing.assert_allclose(E,MC*p*p/(1.+np.hypot(1.,p)),rtol=3.e-9)
            R,Q,I=coeff(E,V,n,T,z,q,table,project)
            lo,hi=d.Nlower.values,d.Nupper.values
            forward+=R[1]*lo
            backward+=R[2]*hi
            P+=Q*lo
            W+=(R[0]+I*R[1])*lo+(R[3]-I*R[2])*hi
            for key,ref in zip(channels,R):
                act=d[key].values
                scale=max(abs(ref).max(),abs(act).max(),1.e-200)
                j=np.argmax(abs(ref-act))
                records.append(dict(label=label,T=T,n=n,species=s,charge=q,channel=key,
                       cells=len(E),scaled=abs(ref[j]-act[j])/scale,peak=scale,E=E[j],
                       reference=ref[j],native=act[j]))
        nu=P*(1.+E/MC)/(E*(2.+E/MC))
        for key,ref,scale in [('nu',nu,np.maximum(nu,1.e-40)),('number',forward-backward,forward+backward),
                              ('work',W,np.maximum(abs(W),np.maximum(P,1.e-30)))]:
            # At near cancelling work the result is limited by the separate
            # electron-ion heat subtraction. Retain the absolute errors too.
            act=d[key].values
            err=abs(act-ref)/np.maximum(scale,1.e-80)
            j=np.argmax(err)
            records.append(dict(label=label,T=T,n=n,species='all',charge=-1,channel=key,cells=len(E),
                       scaled=err[j],peak=scale[j],E=E[j],reference=ref[j],native=act[j]))
    return records

def run(tags=None):
    rows=[]
    for label,filename in (('corrected','neon.dat'),('transitions','neon.dat'),
                           ('alternative','inverse.dat'),('bare','neon.dat')):
        if tags and label not in tags:continue
        rows.extend(audit(label,filename,label!='bare'))
    dest=OPER/'pointwise.csv'
    write_csv(rows,dest)
    d=pd.DataFrame(rows)
    worst=d.groupby(['label','channel']).scaled.max().unstack()
    print(worst.to_string())
    for name in sorted(set(d.channel)):
        print(d[d.channel==name].nlargest(1,'scaled').iloc[0].to_dict())
    return worst

if __name__=='__main__':run(sys.argv[1:])
