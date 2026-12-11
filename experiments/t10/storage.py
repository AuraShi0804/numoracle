"""Atomic per-instance checkpoints, Drive mirroring and private GitHub delivery."""
import gzip
import hashlib
import json
import os
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=True))
    os.replace(temp, path)


class Journal:
    def __init__(self, root, manifest):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.cases = self.root/'cases'
        self.cases.mkdir(exist_ok=True)
        self.digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        path = self.root/'manifest.json'
        if path.exists():
            previous = json.loads(path.read_text())
            if previous['sha256'] != self.digest:
                raise ValueError('Resume manifest differs: source/GPU/plan/baseline/settings changed; use a new RUN_ID')
        else:
            atomic_json(path, dict(sha256=self.digest, manifest=manifest))

    @staticmethod
    def key(case):
        return hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()[:24]

    def done(self, case):
        return (self.cases/(self.key(case)+'.json.gz')).exists()

    def commit(self, case, rows, ratios, adjustments):
        key = self.key(case)
        if ratios:
            tmp = self.cases/(key+'.npz.tmp')
            with open(tmp, 'wb') as f:
                np.savez_compressed(f, **ratios)
            os.replace(tmp, self.cases/(key+'.npz'))
        tmp = self.cases/(key+'.json.gz.tmp')
        with gzip.open(tmp, 'wt') as f:
            json.dump(dict(case=case, rows=rows, adjustments=adjustments), f)
        # Completion marker last, so interrupted work is retried as one unit.
        os.replace(tmp, self.cases/(key+'.json.gz'))

    def records(self):
        for path in sorted(self.cases.glob('*.json.gz')):
            with gzip.open(path, 'rt') as f:
                yield json.load(f)


def mirror(source, destination):
    """Copy atomic checkpoint files only; preserve unfinished files on source."""
    source, destination = Path(source), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    # Copy npz before completion markers, including on Drive restoration.
    files = sorted(source.rglob('*'), key=lambda p: (p.name.endswith('.json.gz'), str(p)))
    for src in files:
        if not src.is_file() or src.name.endswith('.tmp'):
            continue
        dst = destination/src.relative_to(source)
        if dst.exists() and dst.stat().st_size == src.stat().st_size and dst.stat().st_mtime >= src.stat().st_mtime:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        temp = dst.with_name(dst.name+'.tmp')
        shutil.copy2(src, temp)
        os.replace(temp, dst)


def results_zip(root, path):
    """Delivery ZIP keeps raw run records and aggregates; element ratios stay on Drive."""
    root, path = Path(root), Path(path)
    omitted = [str(p.relative_to(root)) for p in root.rglob('*.npz')]
    atomic_json(root/'archive_contents.json', dict(
        omitted_element_ratios=omitted,
        reason='Exact element ratios are retained in the Drive checkpoint; summaries are included here.'))
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file() and p.suffix != '.npz' and not p.name.endswith('.tmp') and p.resolve() != path.resolve():
                z.write(p, p.relative_to(root))
    return path


def push_zip(path, repo, source_sha, token, branch='codex/t10-results'):
    """Private repository only; reject collisions; no token in URL, argv or logs."""
    import base64
    import urllib.request
    import urllib.error
    from urllib.parse import quote
    def api(method, route, payload=None):
        req = urllib.request.Request('https://api.github.com/repos/'+repo+route,
              data=None if payload is None else json.dumps(payload).encode(), method=method,
              headers={'Authorization': 'Bearer '+token, 'Accept': 'application/vnd.github+json',
                       'Content-Type': 'application/json', 'X-GitHub-Api-Version': '2022-11-28'})
        try:
            with urllib.request.urlopen(req, timeout=180) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f'GitHub {method} failed with HTTP {e.code}; Drive copy remains available') from None
    if not api('GET', '')['private']:
        raise RuntimeError('T10 delivery requires the private project repository')
    refs = api('GET', '/git/matching-refs/heads/'+quote(branch, safe=''))
    if not refs:
        try:
            api('POST', '/git/refs', dict(ref='refs/heads/'+branch, sha=source_sha))
        except RuntimeError:
            # Another GPU may have created the same branch concurrently.
            if not api('GET', '/git/matching-refs/heads/'+quote(branch, safe='')):
                raise
    path = Path(path)
    # GitHub has a per-file limit. Large outputs are standard split ZIP volumes
    # (concatenate before unzip), with checksums; usually records fit one ZIP.
    size = 40 * 1024**2
    parts = []
    with open(path, 'rb') as f:
        for n in range((path.stat().st_size+size-1)//size):
            b = f.read(size)
            name = path.name if path.stat().st_size <= size else path.name+f'.part{n:03d}'
            route = '/contents/T10/'+quote(name, safe='')
            payload = dict(message='T10: save '+name, branch=branch,
                           content=base64.b64encode(b).decode())
            for attempt in range(4):
                try:
                    response = api('PUT', route, payload)
                    break
                except RuntimeError:
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
            parts.append(dict(name=name, sha256=hashlib.sha256(b).hexdigest(),
                              url=response['content']['html_url']))
    return parts
