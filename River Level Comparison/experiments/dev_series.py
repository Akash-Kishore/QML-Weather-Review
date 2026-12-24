"""Hourly levels (ft) of the eight development rivers, in the same format the new rivers will use."""
import sys,numpy as np
SRC,OUT=sys.argv[1:3]; H=3600*10**9; o={}
P=[np.load(f'{SRC}/FD Tributaries/{f}.npz') for f in('past','test')]
for sid,name in((0,'FortDodge'),(1,'CedarRapids')):
    T=np.concatenate([p['t'][p['site']==sid]//H for p in P]); W=np.concatenate([p['h'][p['site']==sid] for p in P]); t0=T.min()-72; a=np.full(T.max()-t0+1,np.nan)
    for j in range(73): a[T-72+j-t0]=W[:,j]
    o[name]=a; o[name+'_t0']=t0; o[name+'_years']=[2012,2018,2020,2024]
for k in('ERKM7','KINN7','MRRM6','WTVO1','RMDV2','Chehalis'): o[k]=np.load(f'{SRC}/FD External/{k}.npz')['s'][::4]; o[k+'_t0']=int(np.datetime64('2021-01-01T00','h').astype(int)); o[k+'_years']=[2021,2022,2023,2025]
np.savez(OUT+'/dev_hourly.npz',**o)
