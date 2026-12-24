# River level -> 3-hourly symbols. Reads frozen files, writes to scratch only.
import sys,numpy as np
src,out=sys.argv[1:3]; H=3600*10**9
S={}
z=np.load(src+'/FD Tributaries/past.npz')
for sid,name in [(0,'FortDodge'),(1,'CedarRapids')]:
    m=z['site']==sid; t=z['t'][m]//H; h=z['h'][m]; t0=t.min()-72; a=np.full(t.max()-t0+1,np.nan)
    for j in range(73): a[t-72+j-t0]=h[:,j]
    S[name]=(t0,a)
for f in ['ERKM7','KINN7','MRRM6','WTVO1','RMDV2','Chehalis']:
    a=np.load(f'{src}/FD External/{f}.npz')['s'][::4]; S[f]=(np.datetime64('2021-01-01T00','h').astype(int),a)
d={}
for n,(t0,a) in S.items():
    off=(-t0)%3; b=a[off:][::3]; tt=(t0+off)+3*np.arange(len(b)); yr=tt.astype('datetime64[h]').astype('datetime64[Y]').astype(int)+1970
    c=np.r_[np.nan,np.diff(b)]; tr=yr<(2018 if t0<np.datetime64('2020-01-01T00','h').astype(int) else 2024)
    q=np.nanquantile(c[tr&(c>.02)],.75)
    s=np.where(np.isnan(c),-1,np.where(c>q,3,np.where(c>.02,2,np.where(c<-.02,1,0))))
    d[n+'_s']=s; d[n+'_tr']=tr; d[n+'_lev']=b; d[n+'_t']=tt
    print(n,len(s),'train',int((tr&(s>=0)).sum()),'held-out',int((~tr&(s>=0)).sum()),'big-rise cut ft/3h',round(q,3),'freq',np.round(np.bincount(s[s>=0],minlength=4)/(s>=0).sum(),3))
np.savez(out+'/sym.npz',**d)
