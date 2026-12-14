"""Run the frozen real-data 1B FP16/RTN4/RTN2 exploratory benchmark pilot.

Use prepare_pilot.py first. Partial raw records are preserved on failure; only a
completed passed run can be analyzed as the final pilot.
"""
from __future__ import annotations
from copy import deepcopy
from datetime import datetime,timezone
import hashlib,json,os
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
from evaluation.scoring import continuation_log_probability,window_negative_log_likelihood
from quantization.rtn import plan_rtn,quantize_model_rtn_
from run_rtn_smoke import configure_seed,fingerprint


def digest(path):
    with path.open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def append(path,row):
    with path.open('a',encoding='utf-8') as handle:handle.write(json.dumps(row,ensure_ascii=False)+'\n')


def main():
    config_path=ROOT/'configs/pilot-1b-rtn-v1.yaml'
    config=yaml.safe_load(config_path.read_text())
    exp=ROOT/'experiments'/config['experiment_id']
    manifest=json.loads((exp/'manifest.json').read_text())
    assert manifest['config_sha256']==digest(config_path)
    assert config['variants']==['fp16',4,2]
    model_manifest=json.loads((ROOT/'.cache/model-manifests/llama-3.2-1b-instruct.json').read_text())
    assert model_manifest['revision']==config['model_revision'] and model_manifest['model_id']==config['model_id']
    private=ROOT/'.cache/pilot-data'/config['experiment_id']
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
    out=ROOT/'results/raw'/f"{config['experiment_id']}-{uuid.uuid4().hex[:12]}"
    out.mkdir(parents=True,exist_ok=False)
    source_paths=['scripts/run_pilot.py','scripts/run_rtn_smoke.py','src/quantization/rtn.py','src/quantization/__init__.py',
                  'src/evaluation/benchmarks.py','src/evaluation/scoring.py','src/analysis/paired.py',
                  'scripts/prepare_pilot.py','tests/test_metrics.py','tests/test_rtn.py']
    sources={}
    for rel in source_paths:
        target=out/'source'/rel; target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((ROOT/rel).read_bytes());sources[rel]=digest(target)
    (out/'config.yaml').write_bytes(config_path.read_bytes())
    (out/'manifest.json').write_bytes((exp/'manifest.json').read_bytes())
    (out/'protocol.md').write_bytes((exp/'protocol.md').read_bytes())
    snapshot=Path(model_manifest['snapshot_path'])
    weight_file=snapshot/'model.safetensors'
    state={
        'experiment_id':config['experiment_id'],'record_type':'exploratory_real_benchmark_pilot_not_formal_e1',
        'started_utc':datetime.now(timezone.utc).isoformat(),'config':config,'config_sha256':digest(config_path),
        'manifest_sha256':digest(exp/'manifest.json'),'protocol_sha256':digest(exp/'protocol.md'),
        'source_sha256':sources,'model_id':config['model_id'],'model_revision':config['model_revision'],
        'checkpoint_sha256_before':digest(weight_file),'gpu':torch.cuda.get_device_name(0),
        'compute_capability':list(torch.cuda.get_device_capability(0)),'cuda_runtime':torch.version.cuda,
        'driver':subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip(),
        'versions':{p:__import__('importlib.metadata',fromlist=['version']).version(p) for p in ['torch','transformers','datasets','numpy','accelerate']},
        'runs':[],'passed':False,
    }
    def save():
        tmp=out/'run.json.tmp';tmp.write_text(json.dumps(state,indent=2)+'\n',encoding='utf-8');tmp.replace(out/'run.json')
    save();print(f'Pilot output: {out}',flush=True)
    tokenizer=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False)
    tokenizer.padding_side='left'
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    template=tokenizer.get_chat_template()
    state['chat_template_sha256']=hashlib.sha256(template.encode()).hexdigest()
    original_state_hash=None
    try:
        for variant in config['variants']:
            label=str(variant)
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
            if variant=='fp16':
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
                value=window_negative_log_likelihood(model,wiki[offset:offset+length],config['wikitext']['lm_head_chunk_tokens'])
                append(out/f'{label}-wikitext.jsonl',{'variant':variant,'window_id':index,'start':offset,**value})
                print(f'{variant} WikiText {index+1}/{len(wiki)//length}',flush=True)
            torch.cuda.synchronize()
            record['tasks']['wikitext']={'completed':True,'windows':len(wiki)//length,'seconds':time.perf_counter()-start,
                                        'peak_allocated_bytes':torch.cuda.max_memory_allocated()};save()
            torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            for index,row in enumerate(arc):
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
                append(out/f'{label}-arc.jsonl',{'variant':variant,'example_id':row['example_id'],'row_index':row['row_index'],
                       'question_sha256':row['question_sha256'],'gold':row['gold'],'prediction':prediction,'correct':prediction==row['gold'],
                       'sum_score_prediction':raw_prediction,'sum_score_correct':raw_prediction==row['gold'],'option_scores':options,
                       'prompt':context_text,'context_token_ids':context,'choices':row['choices']})
                if (index+1)%16==0:print(f'{variant} ARC {index+1}/{len(arc)}',flush=True)
            torch.cuda.synchronize()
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
                prompts=[tokenizer.apply_chat_template([{'role':'user','content':gsm_user_prompt(row['question'])}],tokenize=False,add_generation_prompt=True) for row in batch]
                encoded=tokenizer(prompts,add_special_tokens=False,padding=True,return_tensors='pt').to('cuda')
                assert encoded['input_ids'].shape[1]+generation.max_new_tokens<2048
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
                    append(out/f'{label}-gsm.jsonl',{'variant':variant,'example_id':row['example_id'],'row_index':row['row_index'],
                         'question_sha256':row['question_sha256'],'gold':row['gold'],'prediction':prediction,
                         'correct':prediction==row['gold'],'parse_valid':prediction is not None,
                         'termination':'eos' if stop is not None else 'max_new_tokens','generated_tokens':len(ids),
                         'batch_id':offset//batch_size,'prompt':prompts[index],'input_token_ids':input_ids,
                         'output_token_ids':ids,'completion':completion})
                append(out/f'{label}-gsm-batches.jsonl',{'batch_id':offset//batch_size,'examples':len(batch),'generation_seconds':batch_seconds})
                print(f'{variant} GSM {min(offset+batch_size,len(gsm))}/{len(gsm)} ({batch_seconds:.1f}s batch)',flush=True)
                del generated,encoded
            record['tasks']['gsm']={'completed':True,'examples':len(gsm),'seconds':time.perf_counter()-start,
                                   'peak_allocated_bytes':torch.cuda.max_memory_allocated()}
            record['model_state_unchanged_during_evaluation']=fingerprint(model)==after_quant
            assert record['model_state_unchanged_during_evaluation']
            record['completed']=True;save()
            del model,plan;gc.collect();torch.cuda.empty_cache()
        state['checkpoint_sha256_after']=digest(weight_file)
        assert state['checkpoint_sha256_before']==state['checkpoint_sha256_after']
        state['passed']=True;state['completed_utc']=datetime.now(timezone.utc).isoformat();save()
    except Exception as exc:
        state['error_type']=type(exc).__name__;save();raise
    print(f'Completed pilot: {out}',flush=True)


if __name__=='__main__':main()
