import sys,glob,re,numpy as np
o=sys.argv[1]; B={}
for f in glob.glob(o+'/fit_*_*_*_*.npz'):
    m=re.search(r'fit_(h?q?mm)_(\d+)_(\d+)_([\d.]+)\.npz',f)
    if not m: continue
    g=np.load(f)
    for r in range(8):
        i=r*4+g['train'][r*4:r*4+4].argmin(); k=(m[1]+m[2],r)
        if k not in B or g['train'][i]<B[k][0]: B[k]=(g['train'][i],g['test'][i])
rng=np.random.default_rng(0)
def cmp(a,b):
    d=[(lambda x:x[np.isfinite(x)])(B[a,r][1]-B[b,r][1]) for r in range(8)]; m=[x.mean() for x in d]; bs=[]
    for _ in range(4000):
        rs=rng.integers(0,8,8); bs.append(np.mean([d[r][(rng.integers(0,len(d[r]),len(d[r])//3+1)[:,None]+np.arange(3)).ravel()%len(d[r])].mean() for r in rs]))
    print(f'{a} - {b}: {np.mean(m):+.4f} bits/step  95% [{np.quantile(bs,.025):+.4f},{np.quantile(bs,.975):+.4f}]  quantum lower on {sum(x<0 for x in m)}/8')
for a,b in [('hqmm2','hmm2'),('hqmm3','hmm3'),('hqmm4','hmm4'),('hqmm2','hmm3'),('hqmm2','hmm4'),('hqmm3','hmm9'),('hqmm4','hmm16')]: cmp(a,b)
print('free numbers: classical d(4d-1)=',{d:d*(4*d-1) for d in(2,3,4,9,16)},' quantum 7d^2+1 (after removing basis choice)=',{d:2*4*d*d-d*d-(d*d-1) for d in(2,3,4)})
