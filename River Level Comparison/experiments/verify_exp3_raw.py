"""One river-year rebuilt from the raw archive with no project code: plain forecaster and 'no change' error. python -I -B verify_exp3_raw.py Hourly2.zip GAUGE YEAR saved.npz"""
import os,sys; os.environ['OMP_NUM_THREADS']='1'
import zipfile,io,h5py,numpy as np,pandas as pd; from sklearn.ensemble import HistGradientBoostingRegressor as H
z,g,y,s=sys.argv[1],sys.argv[2],int(sys.argv[3]),np.load(sys.argv[4])
with h5py.File(io.BytesIO(zipfile.ZipFile(z).read(f'Hourly2/{g}_hourly.nc'))) as f: x=pd.Series(f['water_level'][...].astype(float)*3.280839895,index=pd.Timestamp('1980-01-01')+pd.to_timedelta(f['time'][...],unit='h'))
x=x['2012':'2024']; run=x.isna().groupby(x.notna().cumsum()).transform('sum'); x=x.where(~(x.isna()&(run<=3)),x.interpolate(limit_area='inside'))
F=pd.concat([x]+[x.shift(k)-x for k in range(1,73)],axis=1); F.columns=range(73); Y=pd.concat([x.shift(-k) for k in range(1,25)],axis=1).max(axis=1,skipna=False)-x; ok=F.notna().all(axis=1)&Y.notna()
t0=pd.Timestamp(y,1,1); hr=(x.index-pd.Timestamp('1970-01-01'))//pd.Timedelta('1h'); tr=ok&(x.index>=pd.Timestamp(y-3,1,1)+pd.Timedelta('72h'))&(x.index+pd.Timedelta('24h')<t0)&(hr%3==0); te=ok&(x.index>=t0)&(x.index<pd.Timestamp(y+1,1,1))
A,b,C,d=F[tr].to_numpy(np.float32),Y[tr].to_numpy(),F[te].to_numpy(np.float32),Y[te].to_numpy(); e=[np.abs(H(loss='absolute_error',max_iter=100,max_bins=127,max_features=.5,early_stopping=False,random_state=r).fit(A,b).predict(C)-d).sum() for r in range(20)]
print(g,y,'training rows',len(A),'test hours',len(C),'saved',int(s['n'].sum())); print('no-change error: rebuilt',round(np.abs(d).sum(),4),'saved',round(float(s['zero'].sum()),4)); print('plain forecaster error: rebuilt',round(float(np.mean(e)),4),'saved',round(float(s['err'][:,0].sum()),4))
assert np.isclose(np.abs(d).sum(),s['zero'].sum(),rtol=1e-4) and np.isclose(np.mean(e),s['err'][:,0].sum(),rtol=5e-3)
