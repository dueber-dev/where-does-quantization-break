"""Controlled memory and training-only timing check, before E1b test outcomes."""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from quantization.rtn import quantize_model_rtn_
from evaluation.scoring import window_negative_log_likelihood
from evaluation.benchmarks import gsm_user_prompt
from run_rtn_smoke import configure_seed
from e1b_common import digest


def main():
    info=json.loads((ROOT/'.cache/model-manifests/llama-3.2-3b-instruct.json').read_text())
    controls=json.loads((ROOT/'.cache/e1b-data/e1b-3b-group-size-v1/training-controls.json').read_text())
    record={'started_utc':datetime.now(timezone.utc).isoformat(),'source_sha256':digest(__file__),
        'purpose':'Memory controls and two training-only timing prompts; no E1b test scoring or prompt optimization',
        'gpu':torch.cuda.get_device_name(0),'physical_vram_bytes':torch.cuda.get_device_properties(0).total_memory,'checks':[],'passed':False}
    configure_seed(20261210)
    model=AutoModelForCausalLM.from_pretrained(info['snapshot_path'],local_files_only=True,trust_remote_code=False,dtype=torch.float16,attn_implementation='sdpa').to('cuda').eval()
    tok=AutoTokenizer.from_pretrained(info['snapshot_path'],local_files_only=True,trust_remote_code=False)
    pattern=tok('Controlled E1b memory check. ',add_special_tokens=False).input_ids
    ids=(pattern*2048)[:2048]
    try:
        for label in ['fp16','g32']:
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            if label=='g32':
                quantize_model_rtn_(model,3,32,128)
                record['checks'].append({'label':label,'task':'conversion','peak_allocated_bytes':torch.cuda.max_memory_allocated()})
                torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                inputs=torch.tensor([ids],device='cuda')
                result=model(input_ids=inputs,use_cache=True,logits_to_keep=1)
                decoded=model(input_ids=inputs[:,:1],past_key_values=result.past_key_values,use_cache=True,logits_to_keep=1)
                assert torch.isfinite(decoded.logits).all()
            torch.cuda.synchronize()
            record['checks'].append({'label':label,'task':'2048_prefill_plus_cached_decode','peak_allocated_bytes':torch.cuda.max_memory_allocated()})
            del result,decoded,inputs;torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            value=window_negative_log_likelihood(model,ids,32)
            record['checks'].append({'label':label,'task':'controlled_ppl','targets':value['target_count'],'peak_allocated_bytes':torch.cuda.max_memory_allocated()})
        generation=deepcopy(model.generation_config)
        generation.do_sample=False;generation.num_beams=1;generation.temperature=1.;generation.top_p=1.;generation.top_k=50
        generation.max_new_tokens=128;generation.pad_token_id=tok.eos_token_id
        for row in controls:
            prompt=tok.apply_chat_template([{'role':'user','content':gsm_user_prompt(row['question'])}],tokenize=False,add_generation_prompt=True)
            encoded=tok(prompt,add_special_tokens=False,return_tensors='pt').to('cuda')
            torch.cuda.synchronize();start=time.perf_counter()
            with torch.inference_mode():generated=model.generate(**encoded,generation_config=generation)
            torch.cuda.synchronize()
            record['checks'].append({'label':'g32','task':'training_timing','example_id':row['example_id'],
               'max_new_tokens':128,'generated_tokens':generated.shape[1]-encoded['input_ids'].shape[1],'seconds':time.perf_counter()-start})
            del generated,encoded
        record['passed']=all(c.get('peak_allocated_bytes',0)<=record['physical_vram_bytes'] for c in record['checks'])
        if not record['passed']:raise RuntimeError('Controlled allocation exceeded physical VRAM')
    except Exception as exc:
        record['error_type']=type(exc).__name__;raise
    finally:
        record['completed_utc']=datetime.now(timezone.utc).isoformat()
        path=ROOT/'results/raw'/('e1b-preflight-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json')
        path.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':main()
