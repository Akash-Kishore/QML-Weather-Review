"""Every number used in the paper, computed again from the result files and compared with numbers.csv.
python -B check_numbers.py            compare
python -B check_numbers.py write      write numbers.csv"""
import csv, os, sys
from facts import load
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'numbers.csv'); sys.stdout.reconfigure(encoding='utf-8')
def same(a, b):
    try: a, b = float(a), float(b); return a == b or abs(a - b) <= 1e-9 * max(abs(a), abs(b))
    except ValueError: return a == b
if __name__ == '__main__':
    N = [[k, str(v), s] for k, (v, s) in load().items()]
    if 'write' in sys.argv[1:]:
        with open(P, 'w', encoding='utf-8', newline='') as f: csv.writer(f, lineterminator='\n').writerows([['name', 'value', 'source'], *N])
        print(len(N), 'numbers written')
    else:
        with open(P, encoding='utf-8', newline='') as f: S = {k: v for k, v, _ in list(csv.reader(f))[1:]}
        bad = [(k, v, S.get(k)) for k, v, _ in N if k not in S or not same(v, S[k])] + [(k, None, v) for k, v in S.items() if k not in {n[0] for n in N}]
        print(f'{len(N)} numbers computed again, {len(bad)} differ from numbers.csv', bad[:5] if bad else ''); sys.exit(bool(bad))
