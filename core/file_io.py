"""Atomic replacement resilient to temporary Windows/bind-mount file locks."""
from pathlib import Path
import json
import os
import time


def replace_with_retry(source, target, attempts=24):
    """Keep the old file intact while retrying temporary access-denied errors.

    Readers on Windows can briefly hold a handle that denies replacement, also
    when the writer runs in a Linux Docker bind mount. Never unlink the target
    as a workaround: readers must always see a complete old or new file.
    Persistent permission errors and other I/O failures still propagate.
    """
    if attempts < 1:
        raise ValueError('attempts must be positive')
    for attempt in range(attempts):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt + 1 == attempts:
                raise
            time.sleep(min(.025 * 2 ** attempt, .25))


def atomic_write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    replace_with_retry(temporary, path)
