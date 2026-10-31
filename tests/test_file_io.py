import json

import pytest

from core import file_io
from core.checkpoint import save_checkpoint, load_checkpoint


def test_transient_reader_lock_retries_without_removing_old_status(tmp_path, monkeypatch):
    target = tmp_path / 'status.json'
    target.write_text('{"step": 1}')
    real_replace = file_io.os.replace
    calls, waits = [], []

    def locked_twice(source, destination):
        calls.append(1)
        assert json.loads(target.read_text()) == {'step': 1}
        if len(calls) < 3:
            raise PermissionError(13, 'reader holds file')
        real_replace(source, destination)

    monkeypatch.setattr(file_io.os, 'replace', locked_twice)
    monkeypatch.setattr(file_io.time, 'sleep', waits.append)
    file_io.atomic_write_json(target, {'step': 2})
    assert json.loads(target.read_text()) == {'step': 2}
    assert waits == [.025, .05]
    assert not target.with_suffix('.json.tmp').exists()


def test_persistent_permission_error_is_bounded_and_preserves_target(tmp_path, monkeypatch):
    target, source = tmp_path / 'old', tmp_path / 'new'
    target.write_text('old'); source.write_text('new')
    calls = []
    def locked(*args):
        calls.append(1)
        raise PermissionError(13, 'persistent')
    monkeypatch.setattr(file_io.os, 'replace', locked)
    monkeypatch.setattr(file_io.time, 'sleep', lambda _: None)
    with pytest.raises(PermissionError):
        file_io.replace_with_retry(source, target, attempts=3)
    assert len(calls) == 3
    assert target.read_text() == 'old' and source.read_text() == 'new'


def test_other_io_errors_are_not_retried(tmp_path, monkeypatch):
    calls = []
    def broken(*args):
        calls.append(1)
        raise OSError(28, 'no space')
    monkeypatch.setattr(file_io.os, 'replace', broken)
    with pytest.raises(OSError, match='no space'):
        file_io.replace_with_retry(tmp_path / 'a', tmp_path / 'b')
    assert len(calls) == 1


def test_checkpoint_replacement_survives_transient_lock(tmp_path, monkeypatch):
    path = save_checkpoint(tmp_path, 10, {'value': 1})
    real_replace = file_io.os.replace
    calls = []
    def locked_once(source, target):
        calls.append(1)
        if len(calls) == 1:
            assert load_checkpoint(path)['algorithm']['value'] == 1
            raise PermissionError(13, 'reader holds checkpoint')
        real_replace(source, target)
    monkeypatch.setattr(file_io.os, 'replace', locked_once)
    monkeypatch.setattr(file_io.time, 'sleep', lambda _: None)
    save_checkpoint(tmp_path, 10, {'value': 2})
    assert load_checkpoint(path)['algorithm']['value'] == 2
