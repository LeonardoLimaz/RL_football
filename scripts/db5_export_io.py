"""E9 operational export: stage on local disk, publish files, commit with a marker.

No directory rename on the Docker/Windows bind mount. Interrupted publications
are incomplete until the final marker and can be rebuilt on resume.
"""
import json
from pathlib import Path
import tempfile
from scripts.db5_runtime import export_policy as legacy_export, sha
from core.file_io import replace_with_retry, atomic_write_json

MARKER = 'export_complete.json'


def export_policy(model, folder, checkpoint=None):
    folder = Path(folder)
    checkpoint_hash = sha(checkpoint) if checkpoint else None
    marker = folder / MARKER
    if marker.exists():
        saved = json.loads(marker.read_text(encoding='utf-8'))
        if saved['checkpoint_sha256'] != checkpoint_hash:
            raise ValueError('Existing export belongs to a different checkpoint')
        for name, expected in saved['files_sha256'].items():
            if Path(name).name != name or sha(folder / name) != expected:
                raise ValueError(f'Published export integrity failure: {name}')
        return str(folder)
    # tempfile is /tmp in the training container, outside the Windows mount.
    with tempfile.TemporaryDirectory(prefix='e9-export-') as temporary:
        prepared = Path(temporary) / folder.name
        legacy_export(model, prepared, checkpoint)
        folder.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for source in sorted(prepared.iterdir()):
            if not source.is_file():
                raise ValueError(f'Unexpected export entry: {source}')
            target = folder / source.name
            staging_file = target.with_name(target.name + '.publishing')
            data = source.read_bytes()
            with staging_file.open('wb') as stream:
                stream.write(data)
                stream.flush()
                import os
                os.fsync(stream.fileno())
            replace_with_retry(staging_file, target)
            hashes[source.name] = sha(target)
            if hashes[source.name] != sha(source):
                raise ValueError(f'Export copy mismatch: {source.name}')
        atomic_write_json(marker, dict(version=1, checkpoint_sha256=checkpoint_hash,
                                       files_sha256=hashes))
    return str(folder)
