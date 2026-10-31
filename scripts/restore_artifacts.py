"""Verify release checksums and restore artifacts without overwriting local work."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile

ALLOWED = {'runs', 'results', 'submissions', 'videos', 'logs'}

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()

def safe_target(root, name):
    posix = PurePosixPath(name)
    if ('\\' in name or ':' in name or posix.is_absolute() or '..' in posix.parts or
            not posix.parts or posix.parts[0] not in ALLOWED):
        raise ValueError(f'Unsafe artifact path: {name}')
    target = root.joinpath(*posix.parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Path escapes destination: {name}')
    return target

def restore(downloads, root, verify_only=False):
    manifest = json.loads((downloads / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['schema'] != 1: raise ValueError('Unsupported manifest schema')
    seen = set()
    # Preflight every archive and existing destination before writing any files.
    for archive in manifest['archives']:
        name = archive['name']
        if Path(name).name != name or '/' in name or '\\' in name or ':' in name:
            raise ValueError('Unsafe archive name')
        path = downloads / name
        if path.stat().st_size != archive['bytes'] or digest(path) != archive['sha256']:
            raise ValueError(f'Archive checksum mismatch: {name}')
        expected = {entry['path']: entry for entry in archive['files']}
        if len(expected) != len(archive['files']): raise ValueError('Duplicate manifest path')
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            if len(names) != len(set(names)) or set(names) != set(expected):
                raise ValueError(f'Archive inventory mismatch: {name}')
            for entry in archive['files']:
                relative = entry['path']
                if relative in seen: raise ValueError(f'Duplicate artifact: {relative}')
                seen.add(relative)
                target = safe_target(root, relative)
                if z.getinfo(relative).file_size != entry['bytes']:
                    raise ValueError(f'File size mismatch: {relative}')
                with z.open(relative) as stream:
                    h = hashlib.sha256()
                    for chunk in iter(lambda: stream.read(1024 * 1024), b''): h.update(chunk)
                if h.hexdigest() != entry['sha256']: raise ValueError(f'File checksum mismatch: {relative}')
                if target.exists() and (not target.is_file() or digest(target) != entry['sha256']):
                    raise FileExistsError(f'Local file differs; use a separate clone: {relative}')
        print(f'Verified {name}', flush=True)
    if verify_only: return
    for archive in manifest['archives']:
        with zipfile.ZipFile(downloads / archive['name']) as z:
            for entry in archive['files']:
                target = safe_target(root, entry['path'])
                if target.exists(): continue
                target.parent.mkdir(parents=True, exist_ok=True)
                fd, temporary = tempfile.mkstemp(prefix='.restore-', dir=target.parent)
                try:
                    with os.fdopen(fd, 'wb') as output, z.open(entry['path']) as source:
                        shutil.copyfileobj(source, output)
                    # Refuse a conflicting file created since preflight.
                    if target.exists():
                        if digest(target) != entry['sha256']: raise FileExistsError(str(target))
                    else:
                        # Exclusive creation preserves concurrent local work.
                        with target.open('xb') as output, open(temporary, 'rb') as source:
                            shutil.copyfileobj(source, output)
                finally:
                    Path(temporary).unlink(missing_ok=True)
    print(f'Restored {len(seen)} artifacts into {root.resolve()}')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('downloads', type=Path)
    p.add_argument('--destination', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--verify-only', action='store_true')
    a = p.parse_args()
    restore(a.downloads, a.destination, a.verify_only)

if __name__ == '__main__': main()
