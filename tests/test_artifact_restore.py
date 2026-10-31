import hashlib
import json
from pathlib import Path
import zipfile
import pytest
from scripts.restore_artifacts import restore

def bundle(tmp_path, name='runs/example/checkpoint.txt'):
    downloads=tmp_path/'downloads'; downloads.mkdir()
    payload=b'checkpoint fixture'
    archive=downloads/'training.zip'
    with zipfile.ZipFile(archive,'w') as z: z.writestr(name,payload)
    entry=dict(name=archive.name,bytes=archive.stat().st_size,
               sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
               files=[dict(path=name,bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest())])
    (downloads/'manifest.json').write_text(json.dumps(dict(schema=1,archives=[entry])))
    return downloads,tmp_path/'restored',payload

def test_restore_and_repeat_preserve_content(tmp_path):
    downloads,root,payload=bundle(tmp_path)
    restore(downloads,root)
    restore(downloads,root)
    assert (root/'runs/example/checkpoint.txt').read_bytes()==payload

def test_existing_modified_checkpoint_is_never_overwritten(tmp_path):
    downloads,root,_=bundle(tmp_path)
    target=root/'runs/example/checkpoint.txt'; target.parent.mkdir(parents=True)
    target.write_bytes(b'new training progress')
    with pytest.raises(FileExistsError): restore(downloads,root)
    assert target.read_bytes()==b'new training progress'

@pytest.mark.parametrize('name',['runs/../../outside','/absolute','runs\\..\\outside','runs/file:stream'])
def test_unsafe_archive_paths_rejected(tmp_path,name):
    downloads,root,_=bundle(tmp_path,name)
    with pytest.raises(ValueError): restore(downloads,root)
    assert not root.exists()

def test_corrupt_archive_rejected_before_extraction(tmp_path):
    downloads,root,_=bundle(tmp_path)
    with (downloads/'training.zip').open('ab') as stream: stream.write(b'corrupt')
    with pytest.raises(ValueError,match='checksum'): restore(downloads,root)
    assert not root.exists()
