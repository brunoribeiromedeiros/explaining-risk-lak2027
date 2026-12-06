# Download the ASSISTments E-TRIALS experiment data (Prihar et al., EDM 2022) from OSF project 59shv.
# The ASSISTments terms of use forbid redistribution, so the data stay out of git and are fetched here.
# Every file is checked against the SHA-256 that OSF publishes. Run from the repository root:
#   uv run python src/fetch_etrials.py
import hashlib
import json
import os
import urllib.request

LISTING = 'https://api.osf.io/v2/nodes/59shv/files/osfstorage/?page%5Bsize%5D=100'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'etrials')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(OUT, exist_ok=True)
    with urllib.request.urlopen(LISTING) as r:
        files = json.load(r)['data']
    for item in files:
        a = item['attributes']
        if a['kind'] != 'file':
            continue
        path = os.path.join(OUT, a['name'])
        expected = a['extra']['hashes']['sha256']
        if not (os.path.exists(path) and sha256(path) == expected):
            print(f"downloading {a['name']} ({a['size'] / 1e6:.1f} MB)")
            urllib.request.urlretrieve(item['links']['download'], path)
        status = 'ok' if sha256(path) == expected else 'HASH MISMATCH'
        print(f"{status:>13}  {a['name']}")


if __name__ == '__main__':
    main()
