"""Join files that are stored in parts (*.part1, *.part2, ...). python -B join_parts.py
GitHub holds fresh-rivers/features.npz in parts, and Zenodo also holds fresh-rivers/fresh_hourly.npz and new-rivers/new_hourly.npz in parts."""
import glob, os
H = os.path.dirname(os.path.abspath(__file__))
for first in glob.glob(f'{H}/**/*.part1', recursive=True):
    p = first[:-6]
    if os.path.exists(p): print(os.path.relpath(p, H), 'is already there'); continue
    with open(p + '.tmp', 'wb') as out:
        for q in sorted(glob.glob(glob.escape(p) + '.part*')):
            with open(q, 'rb') as f: out.write(f.read())
    os.replace(p + '.tmp', p); print(os.path.relpath(p, H), 'written')
