"""Run formal-scope E1 with atomic observation checkpoints and strict resume.

Use prepare_e1.py first. Resume requires identical source, protocol, data and hardware.
Only six completed, integrity-checked variants can be analyzed as complete E1.
"""
from __future__ import annotations
from copy import deepcopy
from datetime import datetime,timezone
import argparse,hashlib,json,os
from pathlib import Path
import subprocess,sys,time,uuid,gc

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

import numpy as np
import torch
from torch.nn import functional as F
import yaml
from transformers import AutoModelForCausalLM,AutoTokenizer
from evaluation.benchmarks import arc_context,arc_continuation,gsm_user_prompt,extract_gsm_answer
from filelock import FileLock
from evaluation.records import ObservationStore,atomic_json
from evaluation.scoring import continuation_log_probability,window_negative_log_likelihood
from quantization.rtn import plan_rtn,quantize_model_rtn_
from run_rtn_smoke import configure_seed,fingerprint


def digest(path):
    with path.open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',type=Path)
    args=parser.parse_args()
    config_path=ROOT/'configs/e1-3b-rtn-v1.yaml'
    config=yaml.safe_load(config_path.read_text())
    exp=ROOT/'experiments'/config['experiment_id']
    manifest=json.loads((exp/'manifest.json').read_text())
    assert manifest['config_sha256']==digest(config_path)
    assert config['variants']==['fp16',8,6,4,3,2]
    model_manifest=json.loads((ROOT/'.cache/model-manifests/llama-3.2-3b-instruct.json').read_text())
    assert model_manifest['revision']==config['model_revision'] and model_manifest['model_id']==config['model_id']
    private=ROOT/'.cache/e1-data'/config['experiment_id']
    arc=json.loads((private/'arc.json').read_text(encoding='utf-8'))
    gsm=json.loads((private/'gsm.json').read_text(encoding='utf-8'))
    wiki=json.loads((private/'wikitext.json').read_text())['input_ids']
    for name,rows in [('arc',arc),('gsm',gsm)]:
        expected=manifest['tasks'][name]['selection']
        assert len(rows)==len(expected)==config[name]['n']
        for row,item in zip(rows,expected):
            assert row['example_id']==item['example_id'] and row['row_index']==item['row_index'] and row['gold']==item['gold']
            assert hashlib.sha256(row['question'].encode()).hexdigest()==item['question_sha256']
            if name=='arc':
                assert hashlib.sha256(json.dumps(row['choices'],sort_keys=True,ensure_ascii=False).encode()).hexdigest()==item['choices_sha256']
            else:assert extract_gsm_answer(row['answer'])==item['gold']
    assert hashlib.sha256(json.dumps(wiki,separators=(',',':')).encode()).hexdigest()==manifest['tasks']['wikitext']['used_token_ids_sha256']
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no offload/fallback')
    out=args.resume.resolve() if args.resume else ROOT/'results/raw'/f"{config['experiment_id']}-{uuid.uuid4().hex[:12]}"
    if args.resume and not (out/'run.json').exists(): raise ValueError('No run to resume')
    out.mkdir(parents=True,exist_ok=bool(args.resume))
    lock=FileLock(out/'.runner.lock',timeout=0)
    with lock:
        execute(out,args,config_path,config,exp,manifest,model_manifest,arc,gsm,wiki)


def execute(out,args,config_path,config,exp,manifest,model_manifest,arc,gsm,wiki):
    old=json.loads((out/'run.json').read_text()) if args.resume else None
    store=ObservationStore(out/'observations')
    source_paths=['scripts/run_e1.py','scripts/run_rtn_smoke.py','src/quantization/rtn.py','src/quantization/__init__.py',
                  'src/evaluation/benchmarks.py','src/evaluation/scoring.py','src/analysis/paired.py',
                  'scripts/prepare_e1.py','scripts/analyze_e1.py','scripts/verify_e1.py',
                  'tests/test_metrics.py','tests/test_rtn.py','tests/test_records.py','src/evaluation/records.py','requirements.lock','pyproject.toml']
    sources={}
    for rel in source_paths:
        target=out/'source'/rel; target.parent.mkdir(parents=True,exist_ok=True)
        if not old: target.write_bytes((ROOT/rel).read_bytes())
        if target.read_bytes()!=(ROOT/rel).read_bytes(): raise ValueError('Resume source differs: '+rel)
        sources[rel]=digest(target)
    for target,source in [('config.yaml',config_path),('manifest.json',exp/'manifest.json'),('protocol.md',exp/'protocol.md')]:
        if not old: (out/target).write_bytes(source.read_bytes())
        if (out/target).read_bytes()!=source.read_bytes(): raise ValueError('Resume protocol/data/config differs')
    snapshot=Path(model_manifest['snapshot_path'])
    weight_files=sorted(snapshot.glob('*.safetensors'))
    if not weight_files: raise ValueError('No checkpoint shards')
    checkpoint_hashes=lambda: {p.name:digest(p) for p in weight_files}
    state={
        'experiment_id':config['experiment_id'],'record_type':'formal_scope_e1_single_checkpoint_descriptive',
        'started_utc':datetime.now(timezone.utc).isoformat(),'config':config,'config_sha256':digest(config_path),
        'manifest_sha256':digest(exp/'manifest.json'),'protocol_sha256':digest(exp/'protocol.md'),
        'source_sha256':sources,'model_id':config['model_id'],'model_revision':config['model_revision'],
        'checkpoint_sha256_before':checkpoint_hashes(),'gpu':torch.cuda.get_device_name(0),
        'compute_capability':list(torch.cuda.get_device_capability(0)),'cuda_runtime':torch.version.cuda,
        'driver':subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip(),
        'versions':{p:__import__('importlib.metadata',fromlist=['version']).version(p) for p in ['torch','transformers','datasets','numpy','accelerate']},
        'runs':[],'passed':False,
    }
    if old:
        for key in ['config_sha256','manifest_sha256','protocol_sha256','source_sha256',
                    'checkpoint_sha256_before','gpu','compute_capability','cuda_runtime','driver','versions']:
            if old[key]!=state[key]: raise ValueError('Resume environment/provenance differs: '+key)
        if old['passed']:
            print('Already complete; analyze this preserved run.',flush=True)
            return
        state=old
        state.setdefault('resumed_utc',[]).append(datetime.now(timezone.utc).isoformat())
        state.pop('error_type',None)
    def save(): atomic_json(out/'run.json',state)
    save();print(f'E1 output: {out}',flush=True)
    tokenizer=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False)
    tokenizer.padding_side='left'
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    template=tokenizer.get_chat_template()
    state['chat_template_sha256']=hashlib.sha256(template.encode()).hexdigest()
    original_state_hash=state['runs'][0]['initial_model_sha256'] if state['runs'] else None
    try:
        for variant in config['variants']:
            label=str(variant)
            previous=next((r for r in state['runs'] if r['variant']==variant),None)
            if previous and previous.get('completed'):
                for name,expected in previous['raw_sha256'].items():
                    if digest(out/name)!=expected: raise ValueError('Completed variant record changed')
                continue
            configure_seed(config['seed']);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            print(f'Loading pristine model for {variant}',flush=True)
            model=AutoModelForCausalLM.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,
                  dtype=torch.float16,attn_implementation=config['attention_implementation']).to('cuda').eval()
            assert {str(p.dtype) for p in model.parameters()}=={'torch.float16'}
            assert {str(p.device) for p in model.parameters()}=={'cuda:0'}
            before=fingerprint(model)
            if original_state_hash is None:original_state_hash=before
            assert before==original_state_hash,'Variant initialization differs from baseline'
            plan=plan_rtn(model);selected={id(p) for _,p in plan.targets};excluded_before=fingerprint(model,selected)
            record={'variant':variant,'initial_model_sha256':before,'excluded_sha256_before':excluded_before,
                    'parameter_bytes':sum(p.numel()*p.element_size() for p in model.parameters()),'tasks':{}}
            if previous:
                if previous['initial_model_sha256']!=before: raise ValueError('Resume model differs')
                state['runs'].remove(previous)
            state['runs'].append(record);save()
            if variant!='fp16':
                start=time.perf_counter()
                record['quantization']=quantize_model_rtn_(model,variant,config['group_size'],config['rows_per_chunk'],
                    progress=lambda done,total,name:print(f'{variant}-bit RTN {done}/{total}',flush=True) if done%28==0 else None)
                torch.cuda.synchronize();record['quantization_seconds']=time.perf_counter()-start
            else:record['quantization']=None
            record['excluded_sha256_after_quantization']=fingerprint(model,selected)
            assert record['excluded_sha256_after_quantization']==excluded_before
            after_quant=fingerprint(model)
            record['model_sha256_after_quantization']=after_quant
            assert (after_quant==before) if variant=='fp16' else (after_quant!=before)
            if previous and previous.get('model_sha256_after_quantization'):
                assert previous['model_sha256_after_quantization']==after_quant, 'Resume quantized state differs'
            if variant=='fp16' and 'real_model_ppl_integration_check' not in state:
                # Compare memory-bounded PPL against a direct causal-LM forward.
                check_ids=wiki[:64]
                optimized=window_negative_log_likelihood(model,check_ids,64)
                with torch.inference_mode():
                    ids=torch.tensor([check_ids],device='cuda')
                    logits=model(input_ids=ids[:,:-1],use_cache=False).logits.float()
                    reference=float(F.cross_entropy(logits[0],ids[0,1:],reduction='none').double().sum())
                assert abs(optimized['nll_sum']-reference)<=1e-5*abs(reference)+1e-4
                state['real_model_ppl_integration_check']={'targets':63,'optimized_nll_sum':optimized['nll_sum'],'direct_nll_sum':reference,'passed':True}
                del logits,ids
            torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            length=config['wikitext']['window_length']
            for index,offset in enumerate(range(0,len(wiki),length)):
                if len(wiki[offset:offset+length])<2: continue
                if store.get(label,'wikitext',index) is not None: continue
                value=window_negative_log_likelihood(model,wiki[offset:offset+length],config['wikitext']['lm_head_chunk_tokens'])
                store.put(label,'wikitext',index,{'variant':variant,'window_id':index,'start':offset,**value})
                print(f'{variant} WikiText {index+1}/{len(manifest['tasks']['wikitext']['windows'])}',flush=True)
            store.export(label,'wikitext',len(manifest['tasks']['wikitext']['windows']),out/f'{label}-wikitext.jsonl')
            torch.cuda.synchronize()
            record['tasks']['wikitext']={'completed':True,'windows':len(manifest['tasks']['wikitext']['windows']),'seconds':time.perf_counter()-start,
                                        'peak_allocated_bytes':torch.cuda.max_memory_allocated()};save()
            torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            for index,row in enumerate(arc):
                if store.get(label,'arc',index) is not None: continue
                context_text=arc_context(row['question'])
                context=tokenizer(context_text,add_special_tokens=False).input_ids
                options=[]
                for text in row['choices']['text']:
                    full=tokenizer(context_text+arc_continuation(text),add_special_tokens=False).input_ids
                    assert full[:len(context)]==context and len(full)>len(context)
                    assert len(full)<=2048,'ARC input exceeds untruncated protocol budget'
                    options.append(continuation_log_probability(model,context,full[len(context):]))
                primary=int(np.argmax([s['mean_log_probability'] for s in options]))
                secondary=int(np.argmax([s['sum_log_probability'] for s in options]))
                prediction=str(row['choices']['label'][primary]);raw_prediction=str(row['choices']['label'][secondary])
                store.put(label,'arc',index,{'variant':variant,'example_id':row['example_id'],'row_index':row['row_index'],
                       'question_sha256':row['question_sha256'],'gold':row['gold'],'prediction':prediction,'correct':prediction==row['gold'],
                       'sum_score_prediction':raw_prediction,'sum_score_correct':raw_prediction==row['gold'],'option_scores':options,
                       'prompt':context_text,'context_token_ids':context,'choices':row['choices']})
                if (index+1)%16==0:print(f'{variant} ARC {index+1}/{len(arc)}',flush=True)
            torch.cuda.synchronize()
            store.export(label,'arc',len(arc),out/f'{label}-arc.jsonl')
            record['tasks']['arc']={'completed':True,'examples':len(arc),'seconds':time.perf_counter()-start,
                                   'peak_allocated_bytes':torch.cuda.max_memory_allocated()};save()
            generation=deepcopy(model.generation_config)
            generation.do_sample=False;generation.num_beams=1
            generation.temperature=1.;generation.top_p=1.;generation.top_k=50
            generation.max_new_tokens=config['gsm']['max_new_tokens'];generation.use_cache=True
            generation.pad_token_id=tokenizer.pad_token_id
            record['gsm_generation_settings']=generation.to_dict()
            eos=generation.eos_token_id or tokenizer.eos_token_id
            eos=set(eos if isinstance(eos,list) else [eos])
            torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            batch_size=config['gsm']['batch_size']
            for offset in range(0,len(gsm),batch_size):
                batch=gsm[offset:offset+batch_size]
                if all(store.get(label,'gsm',offset+i) is not None for i in range(len(batch))) and store.get(label,'gsm-batches',offset//batch_size) is not None: continue
                prompts=[tokenizer.apply_chat_template([{'role':'user','content':gsm_user_prompt(row['question'])}],tokenize=False,add_generation_prompt=True) for row in batch]
                encoded=tokenizer(prompts,add_special_tokens=False,padding=True,return_tensors='pt').to('cuda')
                assert encoded['input_ids'].shape[1]+generation.max_new_tokens<=2048
                torch.cuda.synchronize();batch_start=time.perf_counter()
                with torch.inference_mode():generated=model.generate(**encoded,generation_config=generation)
                torch.cuda.synchronize();batch_seconds=time.perf_counter()-batch_start
                for index,row in enumerate(batch):
                    ids=generated[index,encoded['input_ids'].shape[1]:].tolist()
                    stop=next((i for i,value in enumerate(ids) if value in eos),None)
                    if stop is not None:ids=ids[:stop+1]
                    completion=tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                    prediction=extract_gsm_answer(completion)
                    input_ids=encoded['input_ids'][index][encoded['attention_mask'][index].bool()].tolist()
                    store.put(label,'gsm',offset+index,{'variant':variant,'example_id':row['example_id'],'row_index':row['row_index'],
                         'question_sha256':row['question_sha256'],'gold':row['gold'],'prediction':prediction,
                         'correct':prediction==row['gold'],'parse_valid':prediction is not None,
                         'termination':'eos' if stop is not None else 'max_new_tokens','generated_tokens':len(ids),
                         'batch_id':offset//batch_size,'prompt':prompts[index],'input_token_ids':input_ids,
                         'output_token_ids':ids,'completion':completion})
                if store.get(label,'gsm-batches',offset//batch_size) is None:
                    store.put(label,'gsm-batches',offset//batch_size,{'batch_id':offset//batch_size,'examples':len(batch),'generation_seconds':batch_seconds})
                print(f'{variant} GSM {min(offset+batch_size,len(gsm))}/{len(gsm)} ({batch_seconds:.1f}s batch)',flush=True)
                del generated,encoded
            store.export(label,'gsm',len(gsm),out/f'{label}-gsm.jsonl')
            store.export(label,'gsm-batches',(len(gsm)+batch_size-1)//batch_size,out/f'{label}-gsm-batches.jsonl')
            record['tasks']['gsm']={'completed':True,'examples':len(gsm),'seconds':time.perf_counter()-start,
                                   'peak_allocated_bytes':torch.cuda.max_memory_allocated()}
            record['model_state_unchanged_during_evaluation']=fingerprint(model)==after_quant
            assert record['model_state_unchanged_during_evaluation']
            record['raw_sha256']={p.name:digest(p) for p in out.glob(f'{label}-*.jsonl')}
            record['timing_scope']='Current attempt only; skip/resume and cache state preclude speedup comparisons'
            record['completed']=True;save()
            del model,plan;gc.collect();torch.cuda.empty_cache()
        state['checkpoint_sha256_after']=checkpoint_hashes()
        assert state['checkpoint_sha256_before']==state['checkpoint_sha256_after']
        state['passed']=True;state['completed_utc']=datetime.now(timezone.utc).isoformat();save()
    except Exception as exc:
        state['error_type']=type(exc).__name__;save();raise
    print(f'Completed E1: {out}',flush=True)


if __name__=='__main__':main()
