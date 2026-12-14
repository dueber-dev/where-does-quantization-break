"""Freeze 200 new-to-our-runs GSM items before E1b outcome evaluation."""
from datetime import datetime,timezone
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import yaml
from datasets import load_dataset
from transformers import AutoTokenizer
from evaluation.benchmarks import extract_gsm_answer,gsm_user_prompt
from evaluation.e1b import select_unseen_indices
from prepare_pilot import dump


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def text_sha(text):return hashlib.sha256(text.encode()).hexdigest()


def main():
    path=ROOT/'configs/e1b-3b-group-size-v1.yaml';config=yaml.safe_load(path.read_text())
    exp=ROOT/'experiments'/config['experiment_id'];private=ROOT/'.cache/e1b-data'/config['experiment_id']
    previous=json.loads((exp/'manifest.json').read_text()) if (exp/'manifest.json').exists() else None
    if previous and previous['config_sha256']!=sha(path):raise ValueError('Existing E1b config differs; preserve the frozen experiment')
    model=json.loads((ROOT/'.cache/model-manifests/llama-3.2-3b-instruct.json').read_text())
    assert model['model_id']==config['model_id'] and model['revision']==config['model_revision']
    tok=AutoTokenizer.from_pretrained(model['snapshot_path'],local_files_only=True,trust_remote_code=False)
    excluded=set();exclusions={}
    for rel in config['excluded_manifests']:
        source=ROOT/rel;m=json.loads(source.read_text())['tasks']['gsm']
        assert m['dataset']==config['gsm']['dataset'] and m['revision']==config['gsm']['revision']
        excluded.update(x['row_index'] for x in m['selection']);exclusions[rel]=sha(source)
    item=config['gsm'];dataset=load_dataset(item['dataset'],item['subset'],revision=item['revision'],split=item['split'],cache_dir=str(ROOT/'.cache/datasets'))
    indices=select_unseen_indices(len(dataset),excluded,item['n'],config['selection_seed'])
    selected=[];public=[]
    for i in indices:
        row=dict(dataset[i]);gold=extract_gsm_answer(row['answer']);assert gold is not None
        prompt=tok.apply_chat_template([{'role':'user','content':gsm_user_prompt(row['question'])}],tokenize=False,add_generation_prompt=True)
        token_ids=tok(prompt,add_special_tokens=False).input_ids
        assert len(token_ids)+item['max_new_tokens']<=2048
        meta={'example_id':f'test:{i}','row_index':i,'question_sha256':text_sha(row['question']),'gold':gold,
              'prompt_sha256':text_sha(prompt),'input_token_ids_sha256':text_sha(json.dumps(token_ids,separators=(',',':'))),'input_tokens':len(token_ids)}
        selected.append({**row,**meta});public.append(meta)
    dump(private/'gsm.json',selected)
    # PPL data is reused as input text, not reused loss observations; score all four models.
    item=config['wikitext'];wiki=load_dataset(item['dataset'],item['subset'],revision=item['revision'],split=item['split'],cache_dir=str(ROOT/'.cache/datasets'))
    text='\n\n'.join(wiki['text']);ids=tok(text,add_special_tokens=False).input_ids;length=item['window_length']
    windows=[{'start':i,'length':len(ids[i:i+length]),'scored_next_token_targets':len(ids[i:i+length])-1} for i in range(0,len(ids),length) if len(ids[i:i+length])>=2]
    dump(private/'wikitext.json',{'input_ids':ids})
    train=load_dataset(config['gsm']['dataset'],config['gsm']['subset'],revision=config['gsm']['revision'],split='train',cache_dir=str(ROOT/'.cache/datasets'))
    dump(private/'training-controls.json',[{'example_id':f'train:{i}','question':train[i]['question'],'question_sha256':text_sha(train[i]['question'])} for i in [0,1]])
    manifest={'experiment_id':config['experiment_id'],'prepared_utc':datetime.now(timezone.utc).isoformat(),'config_sha256':sha(path),
      'selection_seed':config['selection_seed'],'selection_rule':'sorted(Random(seed).sample(sorted(all test indices excluding union of prior manifests),200))',
      'exclusion_manifest_sha256':exclusions,'excluded_indices':sorted(excluded),'eligible_count':len(dataset)-len(excluded),
      'chat_template_sha256':text_sha(tok.get_chat_template()),'tasks':{
        'gsm':{'dataset':config['gsm']['dataset'],'revision':config['gsm']['revision'],'subset':config['gsm']['subset'],'split':'test','split_length':len(dataset),'n':len(public),'selection':public},
        'wikitext':{'dataset':item['dataset'],'revision':item['revision'],'subset':item['subset'],'split':'test','rows':len(wiki),
           'full_joined_text_sha256':text_sha(text),'join_separator':'\\n\\n','add_special_tokens':False,'total_tokens':len(ids),
           'used_token_ids_sha256':text_sha(json.dumps(ids,separators=(',',':'))),'windows':windows,'scored_targets':sum(w['scored_next_token_targets'] for w in windows),
           'tail_policy':'all tokens; final short window retained if at least two; first token of each window context only','previously_used_in_e1':True}},
      'training_only_controls':{'split':'train','indices':[0,1],'purpose':'feasibility/timing, not task scoring or calibration'}}
    if previous:
        old=dict(previous);new=dict(manifest);old.pop('prepared_utc');new.pop('prepared_utc')
        if old!=new:raise ValueError('Pinned E1b manifest mismatch')
    else:dump(exp/'manifest.json',manifest)
    assert not set(indices)&excluded
    print(json.dumps({'selected':len(indices),'excluded':len(excluded),'eligible':len(dataset)-len(excluded),'disjoint':True,'windows':len(windows),'scored_targets':manifest['tasks']['wikitext']['scored_targets']},indent=2),flush=True)


if __name__=='__main__':main()
