"""Fetch the exact linked USGS station record used in the original evidence seal."""
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen


def main():
    folder = Path(__file__).resolve().parent / 'Candidate B' / 'raw' / 'fort_dodge'
    source = next(row for row in json.loads((folder / 'metadata_manifest.json').read_text(encoding='utf-8'))
                  if row['file'] == 'station_history.pdf')
    target = folder / source['file']
    with urlopen(source['url'], timeout=30) as response:
        contents = response.read(5_000_001)
    if len(contents) > 5_000_000 or sha256(contents).hexdigest() != source['sha256']:
        raise SystemExit('The official file differs from the recorded source vintage. The evidence seal requires the recorded SHA-256.')
    if target.exists():
        if target.read_bytes() != contents:
            raise SystemExit('A different PDF already exists at the target path.')
    else:
        target.write_bytes(contents)
    print('Official station-history PDF matches the original seal.')


if __name__ == '__main__':
    main()
