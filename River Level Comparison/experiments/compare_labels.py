"""Labels of cost.txt against those recomputed by verify_exp5_table.py"""
import re
lab={}; sec=q=s=None
for l in open('cost.txt'):
    l=l.rstrip(); sec={'5D':'D','5B':'B','5C':'C'}.get(l[:2],sec); m=re.search(r'(HELPS|HURTS|NO CLEAR DIFFERENCE)',l)
    if re.match(r' \d states',l): q=l.split()[0]; s=l.split(', ')[1] if ', ' in l else None
    if m: lab[{'D':lambda:'full quantum '+re.search(r'quantum (\d)',l)[1],'B':lambda:f'noise {q} '+l[2:24].strip(),'C':lambda:f'runs {q} {s} '+l.split()[0].replace(',','')}[sec]()]=m[1]
own={l[:36].strip():re.search(r'(HELPS|HURTS|NO CLEAR DIFFERENCE)$',l.strip())[1] for l in open('cost-verify.txt') if re.search(r'(HELPS|HURTS|NO CLEAR DIFFERENCE)$',l.strip())}
print(len(lab),'labels,',len(own),'recomputed; different:',{k:(lab[k],own.get(k)) for k in lab if own.get(k)!=lab[k]})
