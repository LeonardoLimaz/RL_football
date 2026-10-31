"""Archive experiment outputs, with a SHA-256 inventory, for a GitHub release."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()

def eligible(path):
    parts = path.relative_to(ROOT).parts
    if path.is_symlink(): return False
    if any(p in {'__pycache__', '.pytest_cache', '.venv', 'github-export'} or
           p.endswith('.writing') or p.startswith('pytest-') for p in parts): return False
    if path.name in {'STOP', '.lock', '.env'}: return False
    if path.suffix in {'.pyc', '.tmp', '.pid'}: return False
    if parts[0] == 'logs' and any(p.startswith(('active-', 'github-', 'publish_')) for p in parts[1:]): return False
    return True

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'logs/github-export')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = {'schema': 1, 'created_at': datetime.now(timezone.utc).isoformat(),
                'repository': 'LeonardoLimaz/RL_football', 'archives': []}
    groups = {'training-runs.zip': ['runs'], 'diagnostic-results.zip': ['results'],
              'agents-and-videos.zip': ['submissions', 'videos'], 'provenance-logs.zip': ['logs']}
    for name, directories in groups.items():
        target = a.out / name
        files = []
        with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for directory in directories:
                for path in sorted((ROOT / directory).rglob('*')):
                    if not path.is_file() or not eligible(path) or a.out.resolve() in path.resolve().parents: continue
                    relative = path.relative_to(ROOT).as_posix()
                    entry = {'path': relative, 'bytes': path.stat().st_size, 'sha256': digest(path)}
                    z.write(path, relative)
                    files.append(entry)
        record = {'name': name, 'bytes': target.stat().st_size, 'sha256': digest(target), 'files': files}
        manifest['archives'].append(record)
        print(f'{name}: {len(files)} files, {record["bytes"]} bytes', flush=True)
    (a.out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

if __name__ == '__main__': main()
