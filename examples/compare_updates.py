"""Controlled formula comparison on archived forces. Does not run Sella or VASP."""
import sys, json
import numpy as np
from pathlib import Path
from numpy.linalg import norm
data = Path(__file__).resolve().parent
sys.path.insert(0, str(data.parent))
from scheme_c import core,geometry
from ase.io import read


def getpoints(key):
    with np.load(data/key/'reference_002.npz', allow_pickle=False) as a:
        return [dict(x=x, forces=f, kind=k) for x,f,k in zip(a['x'], a['forces'], a['kind'])]

def ts(B,S,Y):
    S,Y = [v.reshape(len(B),-1) for v in (S,Y)]
    w,V = np.linalg.eigh(B)
    A = V@(abs(w)[:,None]*(V.T@S))
    W = Y@(Y.T@S) + A@(A.T@S)
    U = np.linalg.solve((S.T@W).T,W.T).T
    R = Y-B@S
    C = B+R@U.T+U@R.T-U@(R.T@S)@U.T
    assert norm(C-C.T)<1e-8 and norm(C@S-Y)<1e-8
    return (C+C.T)/2

def aug(m,g,alpha):
    parts=[]
    for j,ind in [(0,slice(0,1)),(1,slice(1,None))]:
        v=m.vec[:,ind]
        b=v.T@g
        t=alpha**(-.5)
        A=np.diag(np.r_[m.eig[ind]*t*t,0.])
        A[:-1,-1]=A[-1,:-1]=t*b
        z=np.linalg.eigh(A)[1][:, -1 if j==0 else 0]
        parts.append(v@(t*z[:-1]/z[-1]))
    return sum(parts)

S0=np.eye(3)[:,:2]
Y0=np.array([[-1.,0],[0,1],[0,2]])
print("toy",ts(2*np.eye(3),S0,Y0),core.initialize(S0,Y0,2*np.eye(3)).B)

for key in ['o50','o74']:
    folder=data/key
    a=read(folder/'POSCAR',format='vasp')
    M=geometry.prior(a,json.loads((folder/'case.json').read_text('utf8'))['prior'])
    T=core.basis(len(a))
    if key=='o50':
        f=np.load(folder/'reference.npz', allow_pickle=False)
        r=[dict(x=x,forces=y,kind='refresh' if i in [13,22,27] else 'trial')
         for i,(x,y) in enumerate(zip(f['x'],f['forces']))]+getpoints('o50')
    else: r=getpoints('o74')
    x=np.array([p['x'] for p in r]).reshape(len(r),-1)
    g=-np.array([p['forces'] for p in r]).reshape(len(r),-1)@T
    S=T.T@(x[[1,3]]-x[[2,4]]).T/.02
    Y=(g[[1,3]]-g[[2,4]]).T/.02
    I=np.eye(len(M))
    print(key,len(r),np.trace(M)/len(M),norm(a.positions.ravel()-x[0]))
    Q,A,w,V,err=core.measured(S,Y)
    m=core.initialize(S,Y,M)
    for beta in [2.,5.,10.]:
        F=A@V-(Q@V)*w
        f=w*(w*w+beta*w+2*beta**2)/(w*w+beta**2)**2
        P=I-Q@Q.T
        assert norm(P@ts(beta*I,Q,A)@P-beta*P-(F*f)@F.T)<1e-8
    B=ts(M,Q,A)
    lam,U=np.linalg.eigh(B)
    print("init",w,err,norm(m.hq-w[0]*m.q)/abs(w[0]),m.eig[:2],lam[:2],
       abs(U[:,0]@m.n),norm(B-m.B),norm((B-m.B)@Q))
    print("step test",norm(aug(m,g[0],1)-core.step(m,g[0],100)),
       norm(aug(m,g[0],200)-core.step(m,g[0],norm(aug(m,g[0],200)))))
    j=0; rows=[]; ratios=[]; damp=0; drift=[]; diff=[]; mismatch=[]
    for i in range(5,len(r)):
        s=T.T@(x[i]-x[j]); y=g[i]-g[j]
        if r[i]['kind']=='refresh':
            d=s/norm(s)
            assert abs(norm(s)-.01)<1e-8 and d@m.n>1-1e-9
            h=y/.01; k=d@h
            ratios.append([i+1,k,norm(h-k*d)/abs(k)])
            old=m
            m=core.refresh(m,d,h)
            a=old.B; u=h-a@d
            assert norm(m.B-(a+np.outer(u,d)+np.outer(d,u)-(d@u)*np.outer(d,d)))<1e-8
            print('rotation',i+1,abs(m.n@d),norm(h-k*d),m.eig[0])
            continue
        assert norm(s-core.step(m,g[j],norm(s)+1e-11))<1e-8
        if i==5:
            print("trial1",*[norm(b@s-y)/norm(y) for b in (m.B,B)])
        R=ts(m.B,s,y)
        mismatch.append(abs(m.q@y-m.hq@s)/norm(s))
        drift.append(norm(R@m.q-m.hq))
        m,info=core.update(m,s,y)
        diff.append(norm(m.B@m.q-m.hq))
        damp+=int(info["theta"]<1)
        j=i
        if r[i+1]['kind']=='trial':
            sn=T.T@(x[i+1]-x[i]); yn=g[i+1]-g[i]
            rows.append([norm(b@sn-yn)/norm(yn) for b in (m.B,R)])
    print("drift C max, TS min median max, mismatch median, damp",
       max(diff),min(drift),np.median(drift),max(drift),np.median(mismatch),damp)
    print("probes",np.round(ratios,5))
    e=np.array(rows)
    print("next",len(e),np.median(e,axis=0),np.mean(e,axis=0),sum(e[:,0]<e[:,1]))
