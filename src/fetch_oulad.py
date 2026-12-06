# Download the Open University Learning Analytics Dataset (Kuzilek, Hlosta & Zdrahal, 2017), CC BY 4.0.
# The Open University link returns 404 since 2026, so the UCI Machine Learning Repository copy is used and
# checked against the SHA-256 recorded when it was first downloaded on 16 Sept 2026. Run from the repository root:
#   uv run python src/fetch_oulad.py
import hashlib
import os
import urllib.request
import zipfile

URL = 'https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip'
SHA256 = 'f2ed1902616c1fe8d2824d872c0b7d2d72be435bf0124d077044fe4be2c6d3e4'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'oulad')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, 'oulad_uci.zip')
    if not (os.path.exists(path) and sha256(path) == SHA256):
        print('downloading OULAD (46.7 MB)')
        urllib.request.urlretrieve(URL, path)
    if sha256(path) != SHA256:
        raise SystemExit('HASH MISMATCH: the UCI archive differs from the one this study used')
    with zipfile.ZipFile(path) as z:
        z.extractall(OUT)
    print('ok', sorted(os.listdir(OUT)))


if __name__ == '__main__':
    main()
