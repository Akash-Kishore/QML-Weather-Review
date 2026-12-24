"""Checks for the shared scoring code: python -B check_scoring.py"""
import numpy as np
from series import *; from exp2 import chain, chain_bits
# labels, lower is better, 40 rivers
assert label(1,[-1]*2,[-2]*2,[-.1]*2,[30,40],40)=='HELPS'; assert label(1,[-1]*2,[-2]*2,[-.1]*2,[29,40],40)=='NO CLEAR DIFFERENCE'
assert label(1,[-1,1],[-2,.1],[-.1,2],[40,10],40)=='HURTS'; assert label(1,[-1,1],[-2,.1],[-.1,2],[40,11],40)=='NO CLEAR DIFFERENCE'; assert label(1,[-1,-1],[-2,-2],[-.1,.1],[40,40],40)=='NO CLEAR DIFFERENCE'
print('labels follow the rules at their limits')
# bootstrap against a plain loop with the same random draws
g=np.random.default_rng(3); bl=[np.sort(g.choice(30,20,False)) for _ in range(6)]; V=[g.normal(size=(20,3)) for _ in range(6)]; B=boot(V,bl,50,5)
r=np.random.default_rng(5); u=np.unique(np.concatenate(bl)); W=r.multinomial(len(u),np.full(len(u),1/len(u)),50); C=[]
for i in range(50):
    m=[]
    for k in r.integers(6,size=6): w=np.array([W[i][list(u).index(b)] for b in bl[k]]); m.append((V[k]*w[:,None]).sum(0)/w.sum())
    C.append(np.mean(m,0))
print('bootstrap matches a plain loop, largest difference',np.abs(B-np.array(C)).max()); assert np.allclose(B,C)
# coverage: with no true difference the 95% range should miss zero about 5% of the time
miss=0
for s in range(300):
    g=np.random.default_rng(s); re=g.normal(size=(40,1))*.1; be=g.normal(size=(150,1))*.1; V=[re[k]+be+g.normal(size=(150,1)) for k in range(40)]; b=boot(V,[np.arange(150)]*40,300,s)[:,0]; lo,hi=np.quantile(b,[.025,.975]); miss+=lo>0 or hi<0
print('false alarms when nothing differs:',round(miss/300,3)); assert miss/300<.09
# cleaning, 3-hour steps, calendar windows
h=np.full(200,5.); h[50]=40; h[80:82]=np.nan; h[100:110]=np.nan; h[150:]=30; c,d=clean(h); assert c[50]==5 and d==1 and c[80]==5 and np.isnan(c[100:110]).all() and c[150]==30; print('cleaning: false spike removed, short gap filled, long gap kept, real lasting rise kept')
for t0 in (0,1,2,7):
    H=np.arange(3000.); 
    for p in range(3): l,s=three_hourly(H,t0,p); assert (l+t0)[0]%3==p and (int(l[0])+t0-p)//3==s
    l,s=three_hourly(H,t0); sym=(np.arange(len(l))+s)%4; w,k=calendar_windows(sym,s,0,1000); assert all((x[WARM]==(q*SCORED)%4) for x,q in zip(w,k)) and (k*SCORED+SCORED<=1000).all() and len(np.unique(k))==len(k)
print('calendar windows line up for every start hour')
# history chain against direct counting
s=np.random.default_rng(1).integers(4,size=3000); P=chain(s); assert np.allclose(P[2].sum(-1),1) and np.isclose(P[0].sum(),1); w=np.lib.stride_tricks.sliding_window_view(s,L)[:7]
print('chain check',np.allclose(chain_bits(P,2,w),[[ -np.log2(P[2][x[t-2],x[t-1],x[t]]) for t in range(WARM,L)] for x in w] if False else np.array([[-np.log2(P[2][x[t-2],x[t-1],x[t]]) for t in range(WARM,L)] for x in w]).mean(1)))
