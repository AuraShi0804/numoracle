"""Verified upstream-only snapshot from the existing v2.1 historical experiment."""
import hashlib
import json
from pathlib import Path
import zipfile

ARCHIVE = Path(__file__).with_name('frozen_sources.zip')
ARCHIVE_SHA256 = 'c36216cb4b4211ffcd9c58d4e63496208bcd2302e2cec29036e4fe4dbb1637b7'


def ensure_sources(root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[2]/'third_party'/('historical_'+ARCHIVE_SHA256[:12])
    root = root.resolve()
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError('Historical source archive hash mismatch')
    with zipfile.ZipFile(ARCHIVE) as z:
        manifest = json.loads(z.read('manifest.json'))
        if not (root/'manifest.json').is_file():
            root.mkdir(parents=True, exist_ok=True)
            for name in z.namelist():
                p = Path(name)
                if p.is_absolute() or '..' in p.parts or p.parts[0]=='project':
                    raise ValueError('Invalid upstream snapshot path: '+name)
                dst = root/p; dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(z.read(name))
    for name, info in manifest['files'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != info['sha256']:
            raise ValueError('Historical source changed: '+name)
    return root
