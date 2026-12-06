"""Plot archived review-triage scores and the paired forecast comparison."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ROOT=Path(__file__).resolve().parent
data=json.loads((ROOT/'results'/'scores.json').read_text())['historical']
triage=data['offline_triage']['average_precision']
contrasts=data['contrasts']
fig,(a,b)=plt.subplots(1,2,figsize=(10,3.3),layout='constrained')
methods={'raw':'Raw patches','fourier':'Fourier','hqcnn':'HQCNN','no_cnot':'CNOT-free'}
colors=['#1d587b','#a45a24']
for i,(label,color) in enumerate(zip(('1','0'),colors)):
    ys=np.arange(len(methods))+(i-.5)*.24
    for j,key in enumerate(methods):
        values=[row[label] for name,row in triage.items() if name==key or name.startswith(key+'_')]
        a.scatter(values,np.full(len(values),ys[j]),s=15,alpha=.56,color=color)
        a.plot(np.mean(values),ys[j],marker='|',markersize=12,color=color,label=('Hard positives','Hard negatives')[i] if j==0 else None)
a.axvline(data['offline_triage']['hard_positive_issues']/data['positives'],ls=':',color='#686b70',lw=.9,
          label='Hard-positive prevalence')
a.set(yticks=np.arange(len(methods)),yticklabels=list(methods.values()),xlabel='Average precision',xlim=(.135,.72))
a.invert_yaxis()
a.set_title('A   Post-event retrieval',loc='left',fontsize=11,weight='bold')
a.legend(loc='upper center',bbox_to_anchor=(.55,-.18),frameon=False,ncol=2,fontsize=8)
items={'hqcnn-fourier@1':'HQCNN − Fourier','hqcnn-uniform@1':'HQCNN − uniform','hqcnn-no_cnot@1':'HQCNN − CNOT-free'}
est=np.array([contrasts[key]['mean'] for key in items])*1e5
low,high=(np.array([contrasts[key]['intervals']['14'] for key in items])*1e5).T
b.axvline(0,ls=':',color='#686b70',lw=.9)
b.errorbar(est,np.arange(len(items)),xerr=[est-low,high-est],fmt='o',color='#1d587b',capsize=3)
b.set(yticks=np.arange(len(items)),yticklabels=list(items.values()),xlabel=r'Brier difference ($\times 10^{-5}$)')
b.invert_yaxis()
b.set_title('B   Classical forecast after weighting',loc='left',fontsize=11,weight='bold')
for ax in (a,b):
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(labelsize=9)
fig.savefig(ROOT/'results'/'offline_comparison.pdf')
