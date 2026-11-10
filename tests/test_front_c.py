from pathlib import Path

import pytest
from core.population import distribution
from scripts.run_front_c import choose
from scripts.evaluate_population import summarize, fingerprint


def test_harder_opponents_get_more_games_without_losing_anchors():
    base={'a':.5,'b':.25,'c':.25}
    p=distribution(base, {'a':1.,'b':0.,'c':.5})
    assert sum(p.values()) == pytest.approx(1)
    assert p['b'] > p['c'] and p['b'] > base['b']
    assert all(p[i] >= base[i]/2 for i in p)
    assert distribution(base, dict.fromkeys(base,.5)) == pytest.approx(base)
    p=distribution(base,None,['s1','s2'])
    assert p['s1']==p['s2']==.1
    assert p['a']==.4
    with pytest.raises(ValueError): distribution(base,{'a':.5})
    with pytest.raises(ValueError): distribution(base,recent=['a'])


def test_panel_ranking_and_ties_use_earlier_step():
    def entry(step,a,b):
        return dict(step=step,summary={k:{'score':s,'goal_diff':0} for k,s in [('a',a),('b',b)]})
    winner=choose([entry(0,.5,.5),entry(8192,1.,0.),entry(16384,.6,.6)],['a','b'])
    assert winner['step']==16384
    assert choose([entry(8192,1.,0.),entry(0,.5,.5)],['a','b'])['step']==0


def test_paired_results_include_draws_and_both_sides():
    rows=[dict(opponent='X',candidate_side=side,goals_for=gf,goals_against=ga,
               football_counters={'owned_steps':7}) for side,gf,ga in [('left',2,2),('right',0,1)]]
    s=summarize(rows)['X']
    assert (s['wins'],s['draws'],s['losses'],s['score'])==(0,1,1,.25)
    assert s['football_counters']['owned_steps']==14


def test_checkpoint_identity_changes_with_weights(tmp_path):
    for name in ('manifest.yml','agent.py','policy.pt'):
        (tmp_path/name).write_bytes(b'original')
    first=fingerprint(str(tmp_path))
    (tmp_path/'probe.pkl').write_bytes(b'probe')
    assert fingerprint(str(tmp_path))==first
    (tmp_path/'policy.pt').write_bytes(b'different')
    assert fingerprint(str(tmp_path))!=first
