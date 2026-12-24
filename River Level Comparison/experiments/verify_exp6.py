"""Separate recomputation for experiment 6: own cleaning, symbols, windows, memory filter, history chain and ranges, starting from the hourly levels.
Uses only the saved operators (T, K) and validation scores. python -B verify_exp6.py"""
import os,glob,sys,numpy as np,datetime as dt; Z=np.load('fresh-rivers/fresh_hourly.npz'); R=[k[:-3] for k in Z.files if k.endswith('_t0')]; DEF={'original':(.02,.75),'wide':(.05,.90),'narrow':(.01,.50)}; ID={'quantum 2':0,'quantum 3':1,'quantum 4':2,'classical 2':3,'classical 3':4,'classical 4':5,'classical 5':6,'classical 9':7,'classical 16':8}
h0=lambda y:int((dt.datetime(y,1,1)-dt.datetime(1970,1,1)).total_seconds()//3600); g=np.random.default_rng(777)
def levels(n):
    h=Z[n].astype(float).copy(); N=len(h); t=0
    for t in range(N-1):                                # jump above 10 ft within one hour that reverses within 3 hours
        if abs(h[t+1]-h[t])>10:
            size=abs(h[t+1]-h[t]); a=h[t]
            for k in (2,3,4):
                if t+k<N and np.isfinite(h[t+k]) and abs(h[t+k]-a)<size/2: h[t+1:t+k]=np.nan; break
    miss=np.isnan(h); t=0
    while t<N:
        if miss[t]:
            e=t
            while e<N and miss[e]: e+=1
            if e-t<=3 and t>0 and e<N:
                for q in range(t,e): h[q]=h[t-1]+(h[e]-h[t-1])*(q-t+1)/(e-t+1)
            t=e
        else: t+=1
    return h,int(Z[n+'_t0'])
def windows(n,name):
    s,p=DEF[name]; h,t0=levels(n); first=next(i for i in range(3) if (t0+i)%3==0); L=h[first::3]; k0=(t0+first)//3; c=L[1:]-L[:-1]; step=k0+1+np.arange(len(c)); tr=(step>=h0(2012)//3)&(step<h0(2019)//3); big=np.quantile(c[tr][c[tr]>s],p); y=np.full(len(c),-1)
    ok=~np.isnan(c); y[ok&(c<-s)]=0; y[ok&(np.abs(c)<=s)]=1; y[ok&(c>s)&(c<=big)]=2; y[ok&(c>big)]=3; at=dict(zip(step.tolist(),range(len(step)))); out={}
    for lab,a,b in(('va',2019,2021),('te',2021,2025)):
        W=[];B=[]; lo,hi=h0(a)//3,h0(b)//3
        for blk in range(lo//72,hi//72+1):
            s0=blk*72
            if s0<lo or s0+72>hi or s0-24 not in at: continue
            i=at[s0-24]; w=y[i:i+96]
            if len(w)==96 and (w>=0).all(): W.append(w); B.append(blk)
        out[lab]=np.array(W); out[lab+'b']=np.array(B)
    return out,y[tr]
def quantum(K,x):
    d=K.shape[1]; r=np.repeat(np.eye(d,dtype=complex)[None]/d,len(x),0); o=np.zeros(len(x))
    for t in range(96): A=K[x[:,t]]; r=A@r@A.conj().transpose(0,2,1); w=np.trace(r,axis1=1,axis2=2).real; r/=w[:,None,None]; o-=np.log2(w)*(t>=24)
    return o/72
def classical(T,x):
    d=T.shape[1]; p=np.full((len(x),1,d),1/d); o=np.zeros(len(x))
    for t in range(96): p=p@T[x[:,t]]; w=p.sum((1,2)); p/=w[:,None,None]; o-=np.log2(w)*(t>=24)
    return o/72
def chain(train,x,k):                                   # next symbol after the last k symbols, each count table smoothed with weight 4 towards the shorter one
    P=None
    for m in range(k+1):
        N={}
        for i in range(m,len(train)):
            q=train[i-m:i+1]
            if (q>=0).all(): N[tuple(q)]=N.get(tuple(q),0)+1
        prev=P; P={}
        for q in np.ndindex(*(4,)*(m+1)): tot=sum(N.get(q[:-1]+(z,),0) for z in range(4)); P[q]=(N.get(q,0)+4*(.25 if prev is None else prev[q[1:]]))/(tot+4)
    return np.array([-np.mean([np.log2(P[tuple(w[t-k:t+1])]) for t in range(24,96)]) for w in x])
def table(V,BL,col,pairs,ref):
    u=sorted(set(np.concatenate(BL).tolist())); pos={b:i for i,b in enumerate(u)}; S=np.zeros((len(V),len(u),len(col))); C=np.zeros((len(V),len(u)))
    for i,(v,b) in enumerate(zip(V,BL)):
        for q,z in zip(v,b): S[i,pos[z]]=q; C[i,pos[z]]=1
    M=S.sum(1)/C.sum(1)[:,None]; D=[]
    for _ in range(3000): b=g.integers(0,len(u),len(u)); r=g.integers(0,len(V),len(V)); w=np.bincount(b,minlength=len(u)); n=C[r]@w; D.append(np.nanmean(np.einsum('b,rbk->rk',w,S[r])/np.where(n>0,n,np.nan)[:,None],0))
    D=np.array(D); same=0
    for a,b in pairs:
        i,j=col.index(a),col.index(b); d=M[:,i]-M[:,j]; lo,hi=np.percentile(D[:,i]-D[:,j],[2.5,97.5]); w=int((d<0).sum()); lab='HELPS' if hi<0 and w>=.75*len(V) else 'HURTS' if lo>0 and len(V)-w>=.75*len(V) else 'NO CLEAR DIFFERENCE'
        L=[l for l in ref.split('\n') if l.strip().startswith(a) and f'against {b} ' in l]; assert len(L)==1,(a,b,L); ok=f'{M[:,i].mean():.4f} {M[:,j].mean():.4f}  {d.mean():+.4f}' in L[0] and f'quantum better {w}/{len(V)}' in L[0] and L[0].endswith('  '+lab); same+=ok
        print(f'  {a:14s}{b:13s}{M[:,i].mean():.4f} {M[:,j].mean():.4f} {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] {w}/{len(V)} {lab} {"= saved table" if ok else "DIFFERENT FROM SAVED: "+L[0]}')
    return same
def one(a):
    n,name=a; W,train=windows(n,name); gap=0; o=[]; val=[]
    for k,i in ID.items():
        f=f'repeat/{name}/{n}_{i}.npz'
        if not os.path.exists(f): continue
        z=np.load(f); assert np.array_equal(W['te'],z['te']) and np.array_equal(W['va'],z['va']) and np.array_equal(W['teb'],z['blocks']),(n,name,'windows differ')
        s,v=(quantum(z['K'],W['te']),quantum(z['K'],W['va'])) if i<3 else (classical(z['T'],W['te']),classical(z['T'],W['va'])); gap=max(gap,np.abs(s-z['test']).max(),abs(v.mean()-z['val'].min())); o.append(s); val.append(z['val'].min())
    if name=='original': cv=[chain(train,W['va'],k).mean() for k in range(1,6)]; o+=[chain(train,W['te'],1+int(np.argmin(cv))),o[int(np.argmin(val[:3]))]]
    return np.stack(o,1),W['teb'],gap
if __name__=='__main__':
    from multiprocessing import Pool
    T=open('repeat.txt',encoding='utf-8').read(); SAME=[(f'quantum {q}',f'classical {q}') for q in(2,3,4)]; PAR=[(f'quantum {q}',f'classical {q+1}') for q in(2,3,4)]; ST=[('quantum 2','classical 4'),('quantum 3','classical 9'),('quantum 4','classical 16')]; tot=good=0
    with Pool(8) as p:
        for name in DEF:
            X=p.map(one,[(n,name) for n in R]); V,B=[x[0] for x in X],[x[1] for x in X]; print(name,sum(map(len,V)),'test windows rebuilt from the hourly levels; largest score difference',f'{max(x[2] for x in X):.1e}'); assert max(x[2] for x in X)<1e-9
            if name=='original': ref=T.split('6A-1')[1].split('average over all 20')[0]; pr=SAME+PAR+ST+[('best quantum','chain')]; col=list(ID)+['chain','best quantum']; assert f'{sum(map(len,V))} test windows' in T
            else: ref=T.split(f'6B {name}')[1].split('share of steps')[0]; pr=SAME; col=list(ID)[:6]
            good+=table(V,B,col,pr,ref); tot+=len(pr)
    print(f'{good} of {tot} comparisons agree in averages, river counts and label'); sys.exit(good!=tot)
