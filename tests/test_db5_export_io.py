from pathlib import Path
import pytest
import torch
from networks.db5_ippo import DB5Policy
from scripts import db5_export_io as exporter
from core import file_io


def test_transient_file_lock_and_actor_equivalence(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    real_replace = file_io.os.replace
    failures = []
    def transient(source, target):
        if str(target).endswith('policy.pt') and not failures:
            failures.append(True)
            raise PermissionError('simulated Windows sharing violation')
        return real_replace(source, target)
    monkeypatch.setattr(file_io.os, 'replace', transient)
    monkeypatch.setattr(file_io.time, 'sleep', lambda _: None)
    model = DB5Policy().eval()
    folder = tmp_path / 'agent'
    exporter.export_policy(model, folder)
    assert failures and (folder / exporter.MARKER).exists()
    x = torch.randn(4,133); x[:,:19]=1
    loaded = torch.jit.load(str(folder/'policy.pt'))
    torch.testing.assert_close(loaded(x),model(x))


def test_interrupted_copy_is_uncommitted_and_rebuilds(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    model = DB5Policy().eval(); folder=tmp_path/'agent'
    real = exporter.replace_with_retry
    def fail(source,target):
        if Path(target).name=='policy.pt': raise PermissionError('persistent lock')
        return real(source,target)
    with monkeypatch.context() as patch:
        patch.setattr(exporter,'replace_with_retry',fail)
        with pytest.raises(PermissionError): exporter.export_policy(model,folder)
    assert folder.exists() and not (folder/exporter.MARKER).exists()
    exporter.export_policy(model,folder)
    assert (folder/exporter.MARKER).exists()
    with monkeypatch.context() as patch:
        patch.setattr(exporter,'legacy_export',lambda *args: pytest.fail('valid export must be reused'))
        exporter.export_policy(model,folder)
    (folder/'agent.py').write_text('corrupted')
    with pytest.raises(ValueError,match='integrity'): exporter.export_policy(model,folder)


def test_rejects_a_different_checkpoint(tmp_path):
    torch.set_num_threads(1)
    checkpoint=tmp_path/'checkpoint.pt'; checkpoint.write_bytes(b'one')
    model=DB5Policy().eval(); folder=tmp_path/'agent'
    exporter.export_policy(model,folder,checkpoint)
    checkpoint.write_bytes(b'two')
    with pytest.raises(ValueError,match='different checkpoint'):
        exporter.export_policy(model,folder,checkpoint)
