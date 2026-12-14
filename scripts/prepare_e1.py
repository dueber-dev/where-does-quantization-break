"""Pin real dataset selections and a manifest before any formal E1 variant scoring."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from datasets import load_dataset
from transformers import AutoTokenizer
import yaml
from evaluation.benchmarks import arc_context, arc_continuation, extract_gsm_answer


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError(f"Existing prepared data differs: {path.name}")
        return
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    config_path=ROOT/'configs/e1-3b-rtn-v1.yaml'
    config=yaml.safe_load(config_path.read_text())
    out=ROOT/'experiments'/config['experiment_id']
    existing=json.loads((out/'manifest.json').read_text(encoding='utf-8')) if (out/'manifest.json').exists() else None
    config_sha=hashlib.sha256(config_path.read_bytes()).hexdigest()
    if existing and existing['config_sha256']!=config_sha:
        raise ValueError('Frozen manifest config differs; create a new explicitly named experiment')
    manifest_model=json.loads((ROOT/'.cache/model-manifests/llama-3.2-3b-instruct.json').read_text())
    assert manifest_model['model_id']==config['model_id'] and manifest_model['revision']==config['model_revision']
    tokenizer=AutoTokenizer.from_pretrained(manifest_model['snapshot_path'],local_files_only=True,trust_remote_code=False)
    private=ROOT/'.cache/e1-data'/config['experiment_id']
    public={
        'experiment_id':config['experiment_id'],'prepared_utc':datetime.now(timezone.utc).isoformat(),
        'config_sha256':hashlib.sha256(config_path.read_bytes()).hexdigest(),
        'selection':'sorted random.Random(seed).sample(range(split_length), n), independently per dataset',
        'seed':config['seed'],'tasks':{},
    }
    for name in ['arc','gsm','wikitext']:
        item=config[name]
        print(f"Loading pinned {name}: {item['dataset']}@{item['revision']}",flush=True)
        dataset=load_dataset(item['dataset'],item['subset'],revision=item['revision'],split=item['split'],cache_dir=str(ROOT/'.cache/datasets'))
        meta={'dataset':item['dataset'],'revision':item['revision'],'subset':item['subset'],'split':item['split'],
              'split_length':len(dataset),'datasets_fingerprint':dataset._fingerprint}
        if name in ['arc','gsm']:
            indices=sorted(random.Random(config['seed']).sample(range(len(dataset)),item['n']))
            rows=[]; selections=[]
            for index in indices:
                row=dict(dataset[index]); row['row_index']=index
                row['example_id']=row['id'] if name=='arc' else f"test:{index}"
                row['question_sha256']=sha(row['question'])
                if name=='arc':
                    assert row['answerKey'] in row['choices']['label']
                    context=tokenizer(arc_context(row['question']),add_special_tokens=False).input_ids
                    for text in row['choices']['text']:
                        combined=tokenizer(arc_context(row['question'])+arc_continuation(text),add_special_tokens=False).input_ids
                        assert combined[:len(context)]==context and len(combined)>len(context),'ARC token boundary changed'
                        assert len(combined)<=2048, 'ARC context budget exceeded'
                    gold=str(row['answerKey'])
                else:
                    gold=extract_gsm_answer(row['answer'])
                    assert gold is not None,'Invalid source numeric gold'
                row['gold']=gold
                if name=='gsm':
                    from evaluation.benchmarks import gsm_user_prompt
                    prompt=tokenizer.apply_chat_template([{'role':'user','content':gsm_user_prompt(row['question'])}],tokenize=False,add_generation_prompt=True)
                    assert len(tokenizer(prompt,add_special_tokens=False).input_ids)+config['gsm']['max_new_tokens']<=2048, 'GSM protocol context budget exceeded'
                rows.append(row)
                selections.append({'example_id':row['example_id'],'row_index':index,'question_sha256':row['question_sha256'],'gold':gold,
                                   **({'choices_sha256':sha(json.dumps(row['choices'],sort_keys=True,ensure_ascii=False))} if name=='arc' else {})})
            dump(private/f'{name}.json',rows)
            meta['selection']=selections
            meta['n']=len(rows)
        else:
            text='\n\n'.join(dataset['text'])
            ids=tokenizer(text,add_special_tokens=False).input_ids
            assert item['token_limit'] is None
            limit=len(ids)
            used=ids
            windows=[{'start':i,'length':len(ids[i:i+item['window_length']]),'scored_next_token_targets':len(ids[i:i+item['window_length']])-1} for i in range(0,limit,item['window_length']) if len(ids[i:i+item['window_length']])>=2]
            dump(private/'wikitext.json',{'input_ids':used})
            meta.update(full_joined_text_sha256=sha(text),join_separator='\\n\\n',add_special_tokens=False,
                        total_tokens=len(ids),used_tokens=limit,used_token_ids_sha256=sha(json.dumps(used,separators=(',',':'))),
                        windows=windows, scored_targets=sum(w['scored_next_token_targets'] for w in windows),
                        tail_policy='all test tokens; retain final short window if >=2 tokens; first token per independent window context only; singleton tail has no target')
        public['tasks'][name]=meta
        print(f"Prepared {name}",flush=True)
    if existing:
        for task,meta in public['tasks'].items():
            old=dict(existing['tasks'][task]); new=dict(meta)
            old.pop('datasets_fingerprint',None); new.pop('datasets_fingerprint',None)
            if old!=new:
                raise ValueError(f'Pinned {task} data no longer matches the frozen manifest')
    else:
        dump(out/'manifest.json',public)
    print(f"Frozen manifest: {out/'manifest.json'}",flush=True)


if __name__=='__main__':
    main()
