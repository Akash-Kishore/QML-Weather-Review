"""Choose 40 fresh rivers by RULES-1-4-FINAL.md and build the inputs. python -I -B choose_final.py Hourly2.zip outdir   |   python -I -B choose_final.py --rows levels.npz (check only)"""
import sys,os,json,zipfile,time; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import numpy as np, choose; from series import clean
def features(s,t0,years):
    """years: last training year, last validation year. Same inputs and target as rivers.py, on a cleaned record."""
    N=len(s); lag=lambda k:np.r_[np.full(k,np.nan),s[:N-k]]; past=np.lib.stride_tricks.sliding_window_view(np.r_[np.full(72,np.nan),s],73); fut=np.lib.stride_tricks.sliding_window_view(np.r_[s,np.full(24,np.nan)],25)[:,1:]
    X=np.c_[s,s-lag(3),s-lag(12),s-lag(24),past.max(1)-s,past.mean(1)]; z=fut.max(1); t=t0+np.arange(N); yr=t.astype('datetime64[h]').astype('datetime64[Y]').astype(int)+1970; grid=t%3==0; ok=np.isfinite(X).all(1)&np.isfinite(z)&grid
    sp=np.where(yr<=years[0],0,np.where(yr<=years[1],1,2)); use=[ok[grid&(sp<2)].mean(),ok[grid&(sp==2)].mean()]; X,z,sp,t=X[ok],z[ok],sp[ok],t[ok]; high=np.quantile(X[sp==0,0],.95) if (sp==0).any() else np.nan; ev=[]
    for m in (sp<2,sp==2): p=t[m&(X[:,0]<high)&(z>=high)]; ev.append(int((np.diff(p)>72).sum()+(len(p)>0)))
    return dict(X=X,z=z,split=sp,t=t,high=high),ev,use
if __name__=='__main__':
    path,out=sys.argv[1:3]; t=time.time(); os.makedirs(out,exist_ok=True); R=json.load(open(HERE+'/new-rivers/scan.json')); ex=set(open(HERE+'/excluded_gauges.txt').read().split()); used={k[:-3] for k in np.load(HERE+'/new-rivers/new_hourly.npz').files if k.endswith('_t0')}
    E=[g for g in sorted(R) if g not in ex and R[g].get('p1',0)>=.85 and R[g]['p2']>=.85 and R[g].get('moves',0)>=.05 and max(R[g]['corr12'],R[g]['corr24'])<.5]; print('eligible',len(E)); E=[g for g in E if g not in used]; print('after leaving out rivers of experiments 2 and 3',len(E)); np.random.default_rng(20261224).shuffle(E)
    o,n,seen,few,gaps={}, {},0,0,0; pick=[]
    with zipfile.ZipFile(path) as z:
        for g in E:
            if len(pick)==40: break
            if n.get(g[:2],0)>=4: continue
            seen+=1; h,_=choose.read(z,f'Hourly2/{g}_hourly.nc','water_level'); s,_=clean(h*3.280839895); F,ev,use=features(s,choose.H0,(2018,2020))
            if min(use)<.6: gaps+=1; continue
            if min(ev)<5: few+=1; continue
            pick.append(g); n[g[:2]]=n.get(g[:2],0)+1; [o.__setitem__(f'{g}_{k}',v) for k,v in F.items()]; print(g,'events before/after 2021',ev,'usable rows',np.round(use,2),'positive share in test years',round(float(((F['z']>=F['high'])[(F['split']==2)&(F['X'][:,0]<F['high'])]).mean()),4))
    print(f'opened {seen} gauges: {gaps} had too many gaps, {few} had too few events, {len(pick)} taken'); print('by prefix',dict(sorted(n.items()))); assert len(pick)==40 and not set(pick)&(used|ex); np.savez(f'{out}/features.npz',**o); print(f'{time.time()-t:.0f} s')
