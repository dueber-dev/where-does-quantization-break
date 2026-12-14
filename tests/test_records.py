import json
import pytest
from evaluation.records import ObservationStore, atomic_json


def test_resume_uses_only_committed_observations_and_preserves_results(tmp_path):
    store = ObservationStore(tmp_path/'records')
    store.put('fp16','gsm',0,{'prediction':'12'})
    pending=store.path('fp16','gsm',1).with_suffix('.json.tmp')
    pending.write_text('{truncated')
    resumed=ObservationStore(tmp_path/'records')
    assert resumed.get('fp16','gsm',1) is None
    resumed.put('fp16','gsm',1,{'prediction':'13'})
    resumed.put('fp16','gsm',0,{'prediction':'12'})
    with pytest.raises(ValueError,match='differs'):
        resumed.put('fp16','gsm',0,{'prediction':'14'})
    resumed.export('fp16','gsm',2,tmp_path/'gsm.jsonl')
    assert [json.loads(s)['prediction'] for s in (tmp_path/'gsm.jsonl').read_text().splitlines()]==['12','13']


def test_export_refuses_missing_and_extra_records(tmp_path):
    store=ObservationStore(tmp_path/'records')
    store.put('4','arc',1,{'correct':True})
    with pytest.raises(ValueError): store.export('4','arc',2,tmp_path/'arc.jsonl')
    store.put('4','arc',0,{'correct':False})
    with pytest.raises(ValueError): store.export('4','arc',1,tmp_path/'arc.jsonl')


def test_nonfinite_output_never_replaces_valid_checkpoint(tmp_path):
    path=tmp_path/'state.json'
    atomic_json(path,{'nll':1.0})
    with pytest.raises(ValueError): atomic_json(path,{'nll':float('nan')})
    assert json.loads(path.read_text())=={'nll':1.0}
