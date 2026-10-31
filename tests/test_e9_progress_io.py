import json
from scripts import run_db5_attack_experiment as runner


class FlakyStatus:
    def __init__(self, replies):
        self.replies=iter(replies)
    def read_text(self, **kwargs):
        reply=next(self.replies)
        if isinstance(reply,Exception): raise reply
        return reply


def test_transient_missing_file_then_updated_progress(monkeypatch):
    monkeypatch.setattr(runner.time,'sleep',lambda _:None)
    path=FlakyStatus([FileNotFoundError('replacement'),PermissionError('locked'),
                      json.dumps({'global_step':364544,'state':'running'})])
    assert runner.read_progress(path,{'global_step':363520})['global_step']==364544


def test_persistent_failure_preserves_last_timestamp(monkeypatch):
    monkeypatch.setattr(runner.time,'sleep',lambda _:None)
    previous={'global_step':363520,'updated_at':'old'}
    path=FlakyStatus([FileNotFoundError('missing') for _ in range(5)])
    assert runner.read_progress(path,previous)==previous


def test_partial_json_and_wrong_schema_are_retried(monkeypatch):
    monkeypatch.setattr(runner.time,'sleep',lambda _:None)
    path=FlakyStatus(['{','[]','{"state":"completed"}'])
    assert runner.read_progress(path)=={'state':'completed'}
