"""Source hashes complement the Git commit when experiments run from an uncommitted checkout."""
import hashlib
import subprocess
from pathlib import Path


def source_provenance():
    root = Path(__file__).resolve().parents[1]
    files = sorted(p for folder in ('numoracle', 'experiments') for p in (root / folder).rglob('*.py'))
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    dirty = subprocess.run(['git', '-C', str(root), 'status', '--porcelain'], capture_output=True, text=True)
    return dict(source_sha256=hashes, working_tree_dirty=bool(dirty.stdout.strip()))
