"""Experiment 6, scoring and labels. No torch. python -B exp6.py dir_original dir_wide dir_narrow [exp2 fit dir for the combined table]"""
import os,sys,glob,numpy as np; from series import boot,label,L,WARM; from exp2 import chain,chain_bits
from exp6_fit import DEF; import series
ID={'quantum 2':0,'quantum 3':1,'quantum 4':2,'classical 2':3,'classical 3':4,'classical 4':5,'classical 5':6,'classical 9':7,'classical 16':8}
rivers=lambda d:sorted({os.path.basename(f)[:-6] for f in glob.glob(f'{d}/*_0.npz')})
def load(d,names): R=rivers(d); return R,[{k:dict(np.load(f'{d}/{n}_{ID[k]}.npz')) for k in names} for n in R]
def simple(f,R,O):                                     # chain of the last 1-5 steps, as in experiment 2
    z=np.load(f); out=[]
    for n,o in zip(R,O):
        h,_=series.clean(z[n]); y=z[n+'_years']; lev,s0=series.three_hourly(h,int(z[n+'_t0'])); c=np.diff(lev); s0+=1; a,b=[series.hour(v)//3 for v in(y[0],y[1]+1)]; tr=slice(max(a-s0,0),b-s0); st=series.symbols(c,series.big_rise(c[tr]))[tr]; P=chain(st); va,te=o['quantum 2']['va'],o['quantum 2']['te']; k=1+int(np.argmin([chain_bits(P,k,va).mean() for k in range(1,6)])); out.append(chain_bits(P,k,te))
    return out
def table(title,V,blocks,col,pairs):
    M=np.array([v.mean(0) for v in V]); B=boot(V,blocks); n=len(V); print(title)
    for a,b in pairs: i,j=col.index(a),col.index(b); d=M[:,i]-M[:,j]; lo,hi=np.quantile(B[:,i]-B[:,j],[.025,.975]); w=int((d<0).sum()); print(f'  {a:14s}against {b:13s}{M[:,i].mean():.4f} {M[:,j].mean():.4f}  {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] quantum better {w}/{n}  {label(1,[d.mean()],[lo],[hi],[w],n)}')
    return M
SAME=[(f'quantum {q}',f'classical {q}') for q in(2,3,4)]; PAR=[(f'quantum {q}',f'classical {q+1}') for q in(2,3,4)]; STORE=[('quantum 2','classical 4'),('quantum 3','classical 9'),('quantum 4','classical 16')]
if __name__=='__main__':
    f,a,w,nr=sys.argv[1:5]; R,O=load(a,ID); ch=simple(f,R,O); best=[min((0,1,2),key=lambda q:o[f'quantum {q+2}']['val'].min()) for o in O]; col=list(ID)+['chain','best quantum']; bl=[o['quantum 2']['blocks'] for o in O]; V=[np.stack([o[k]['test'] for k in ID]+[c,o[f'quantum {q+2}']['test']],1) for o,c,q in zip(O,ch,best)]
    print(len(R),'rivers,',sum(map(len,V)),'test windows; bits per 3-hour step, lower is better; quantum size chosen',np.bincount(best,minlength=3)); table('\n6A-1 same number of states',V,bl,col,SAME); table('6A-2 similar number of parameters',V,bl,col,PAR); table('6A-3 against simple history',V,bl,col,[('best quantum','chain')]); table('6A-4 same stored numbers when simulated',V,bl,col,STORE)
    Vm=[np.stack([o[k]['mean'] for k in list(ID)[:7]],1) for o in O]; table('average over all 20 starts, same states and similar parameters (secondary)',Vm,bl,list(ID)[:7],SAME+PAR)
    for name,d in(('wide',w),('narrow',nr)):
        k6=list(ID)[:6]; R2,O2=load(d,k6); assert R2==R; table(f'6B {name}: steady within {DEF[name][0]} ft, big rise above percentile {DEF[name][1]*100:.0f}',[np.stack([o[k]['test'] for k in k6],1) for o in O2],[o['quantum 2']['blocks'] for o in O2],k6,SAME); print('   share of steps (fall, steady, rise, big rise)',np.round(np.mean([np.bincount(o['quantum 2']['te'][:,WARM:].ravel(),minlength=4)/o['quantum 2']['te'][:,WARM:].size for o in O2],0),3))
    if len(sys.argv)>5:
        R3,O3=load(sys.argv[5],ID); V3=[np.stack([o[k]['test'] for k in ID],1) for o in O3]+[v[:,:9] for v in V]; table(f'all {len(V3)} rivers together (descriptive)',V3,[o['quantum 2']['blocks'] for o in O3]+bl,list(ID),SAME+PAR+STORE)
    print('\nby river: '+', '.join(col)); [print(f'{n:14s}'+' '.join(f'{x:.3f}' for x in v.mean(0))) for n,v in zip(R,V)]
