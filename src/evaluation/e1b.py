"""Pure E1b selection, checkpoint labels and numerical diagnostics."""
from __future__ import annotations
import math,random
import torch
from evaluation.records import ObservationStore


LABELS=('fp16','g128','g64','g32')


def select_unseen_indices(length,excluded,n,seed):
    excluded=set(excluded)
    if any(not isinstance(i,int) or isinstance(i,bool) or i<0 or i>=length for i in excluded):
        raise ValueError('Excluded indices do not match the pinned split')
    available=[i for i in range(length) if i not in excluded]
    if not 0<n<=len(available):raise ValueError('Insufficient previously unused items')
    return sorted(random.Random(seed).sample(available,n))


class E1bStore(ObservationStore):
    def path(self,label,task,index):
        if label not in LABELS or task not in {'gsm','gsm-batches','wikitext'} or index<0:
            raise ValueError('Invalid E1b observation key')
        return self.root/label/task/f'{index:06d}.json'


@torch.no_grad()
def reconstruction_statistics(original,reconstructed,rows_per_chunk=128):
    """FP64 sums for an explicitly defined weight-space diagnostic, not accuracy."""
    if original.shape!=reconstructed.shape or rows_per_chunk<1:raise ValueError('Invalid diagnostic shapes/chunk')
    width=original.shape[-1];a=original.reshape(-1,width);b=reconstructed.reshape(-1,width)
    energy=0.;error=0.
    for start in range(0,len(a),rows_per_chunk):
        x=a[start:start+rows_per_chunk].double();y=b[start:start+rows_per_chunk].double()
        energy+=float(x.square().sum());error+=float((x-y).square().sum())
    if not math.isfinite(energy+error):raise ValueError('Nonfinite reconstruction diagnostic')
    return {'squared_error_sum':error,'original_squared_sum':energy,'elements':original.numel(),
            'mse':error/original.numel(),'normalized_mse':error/energy if energy else None}
