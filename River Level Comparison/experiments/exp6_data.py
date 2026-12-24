"""Hourly levels in feet of the 40 rivers of experiments 1 and 4, same format as new_hourly.npz. python -I -B exp6_data.py Hourly2.zip out.npz"""
import sys,os,zipfile; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); import numpy as np,choose
R=[k[:-5] for k in np.load(H+'/fresh-rivers/features.npz').files if k.endswith('_high')]; o={}
with zipfile.ZipFile(sys.argv[1]) as z:
    for g in R: h,_=choose.read(z,f'Hourly2/{g}_hourly.nc','water_level'); o[g]=h*3.280839895; o[g+'_t0']=choose.H0; o[g+'_years']=[2012,2018,2020,2024]
np.savez(sys.argv[2],**o); print(len(R),'rivers written; hours present, lowest',round(min(float(np.isfinite(o[g]).mean()) for g in R),3))
