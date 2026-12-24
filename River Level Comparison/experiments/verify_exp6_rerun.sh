# Exact rerun of experiment 6 fits for two rivers, all three definitions, into a separate folder; then compare with the saved scores.
set -e; out="$1"; for d in original wide narrow; do python -B exp6_fit.py fresh-rivers/fresh_hourly.npz "$out/$d" 8 $d 05549000,06294000; done
python -B - "$out" <<'P'
import numpy as np,glob,os,sys
o=sys.argv[1]; n=0; m=0
for f in glob.glob(o+'/*/*.npz'):
    a,b=np.load(f),np.load(os.path.join('repeat',os.path.basename(os.path.dirname(f)),os.path.basename(f))); n+=1; assert set(a.files)==set(b.files)
    for k in ('test','val'): m=max(m,float(np.abs(a[k]-b[k]).max()))
print(n,'models fitted again; largest difference in any score',m); assert n==42
P
