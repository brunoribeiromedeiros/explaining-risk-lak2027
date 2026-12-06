# Download the Student Performance data of Cortez and Silva (2008) from the UCI Machine Learning Repository,
# CC BY 4.0, and keep the mathematics file, student-mat.csv. Line endings are normalized to LF before the file is
# checked against the SHA-256 of the copy this study used, since text tools may convert them. Run from the
# repository root:
#   uv run python src/fetch_cortez.py
import hashlib
import io
import os
import urllib.request
import zipfile

URL = 'https://archive.ics.uci.edu/static/public/320/student+performance.zip'
NAME = 'student-mat.csv'
SHA256 = 'e47f9ee225e1ee6e69b7564e6dac7123e80b8486677fe111f351964cef5dec80'  # of the file with LF line endings
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'cortez')


def find(z):
    """Return the bytes of student-mat.csv from the archive, looking inside nested zip files as well."""
    for info in z.infolist():
        if os.path.basename(info.filename) == NAME:
            return z.read(info)
    for info in z.infolist():
        if info.filename.endswith('.zip'):
            found = find(zipfile.ZipFile(io.BytesIO(z.read(info))))
            if found is not None:
                return found
    return None


def main():
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, NAME)
    if os.path.exists(path) and hashlib.sha256(open(path, 'rb').read()).hexdigest() == SHA256:
        print('ok, already present', path)
        return
    print('downloading the UCI Student Performance archive')
    with urllib.request.urlopen(URL) as r:
        data = find(zipfile.ZipFile(io.BytesIO(r.read())))
    if data is None:
        raise SystemExit(f'{NAME} not found in the UCI archive')
    data = data.replace(b'\r\n', b'\n')
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit(f'HASH MISMATCH: the UCI {NAME} differs from the one this study used')
    with open(path, 'wb') as fh:
        fh.write(data)
    print('ok', path)


if __name__ == '__main__':
    main()
