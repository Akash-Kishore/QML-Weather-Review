"""Rebuild every fresh river's inputs from the raw archive with pandas and no project code, then compare. python -I -B verify_exp1_raw.py Hourly2.zip features.npz"""
import sys,zipfile,io,h5py,numpy as np,pandas as pd
z=zipfile.ZipFile(sys.argv[1]); F=np.load(sys.argv[2]); R=[k[:-5] for k in F.files if k.endswith('_high')]; worst=0; spikes=0; rows=0
for g in R:
    with h5py.File(io.BytesIO(z.read(f'Hourly2/{g}_hourly.nc'))) as f: x=pd.Series(f['water_level'][...].astype(float)*3.280839895,index=pd.Timestamp('1980-01-01')+pd.to_timedelta(np.round(f['time'][...]),unit='h'))
    x=x['2012':'2024'].asfreq('h').reindex(pd.date_range('2012-01-01','2024-12-31 23:00',freq='h')); v=x.to_numpy().copy(); jump=np.abs(np.diff(v))
    for i in range(len(jump)):
        if jump[i]>10:
            for back in (2,3,4):
                if i+back<len(v) and abs(v[i+back]-v[i])<jump[i]/2: v[i+1:i+back]=np.nan; spikes+=1; break
    x=pd.Series(v,x.index); run=x.isna().groupby(x.notna().cumsum()).transform('sum'); x=x.where(~(x.isna()&(run<=3)),x.interpolate(limit_area='inside'))
    X=pd.DataFrame({'now':x,'d3':x-x.shift(3),'d12':x-x.shift(12),'d24':x-x.shift(24),'below':x.rolling(73,min_periods=73).max()-x,'mean':x.rolling(73,min_periods=73).mean()}); peak=x[::-1].rolling(24,min_periods=24).max()[::-1].shift(-1)
    hr=((x.index-pd.Timestamp('1970-01-01'))//pd.Timedelta('1h')).to_numpy(); ok=(X.notna().all(axis=1)&peak.notna()).to_numpy()&(hr%3==0); X,peak,hr,yr=X[ok].to_numpy(),peak[ok].to_numpy(),hr[ok],x.index.year.to_numpy()[ok]
    sp=np.where(yr<=2018,0,np.where(yr<=2020,1,2)); assert np.array_equal(hr,F[g+'_t']) and np.array_equal(sp,F[g+'_split']),g
    e=max(np.abs(X-F[g+'_X']).max(),np.abs(peak-F[g+'_z']).max(),abs(np.quantile(X[sp==0,0],.95)-F[g+'_high'])); worst=max(worst,e); rows+=len(hr); assert e<1e-6,(g,e)
print(len(R),'rivers rebuilt,',rows,'rows, all times and splits identical; largest difference in any input or target',worst,'ft; spikes removed',spikes)
