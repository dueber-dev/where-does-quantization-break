"""Shared E1b integrity checks and optional weight diagnostics; E1 is unchanged."""
from pathlib import Path
import hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import torch
from evaluation.e1b import reconstruction_statistics
from quantization.rtn import fake_quantize_rtn,plan_rtn


def digest(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


@torch.no_grad()
def weight_diagnostics(model,bits,group_size,rows_per_chunk):
    """Simulate reconstruction without mutating the pristine model, one tensor at a time."""
    result=[]
    for index,(name,weight) in enumerate(plan_rtn(model).targets):
        reconstructed=fake_quantize_rtn(weight,bits,group_size,rows_per_chunk)
        result.append({'name':name,**reconstruction_statistics(weight,reconstructed,rows_per_chunk)})
        del reconstructed
        if (index+1)%28==0:print(f'group{group_size} diagnostics {index+1}',flush=True)
    error=sum(v['squared_error_sum'] for v in result);energy=sum(v['original_squared_sum'] for v in result)
    return {'per_layer':result,'selected_squared_error_sum':error,'selected_original_squared_sum':energy,
            'selected_normalized_mse':error/energy if energy else None,
            'definition':'sum((original-reconstruction)^2) / sum(original^2), selected Linear weights only; FP64 sums',
            'group_size':group_size,'bits':bits}
