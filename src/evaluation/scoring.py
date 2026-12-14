"""Small explicit Llama scoring primitives with inspectable token accounting."""
from __future__ import annotations

import torch
from torch.nn import functional as F


@torch.inference_mode()
def continuation_log_probability(model, context_ids: list[int], continuation_ids: list[int]):
    if not context_ids or not continuation_ids:
        raise ValueError('Context and continuation must be nonempty')
    device=next(model.parameters()).device
    all_ids=torch.tensor([context_ids+continuation_ids],dtype=torch.long,device=device)
    # The final k input positions predict exactly the k continuation tokens.
    k=len(continuation_ids)
    output=model(input_ids=all_ids[:,:-1],use_cache=False,logits_to_keep=k)
    logits=output.logits[0].float()
    targets=all_ids[0,-k:]
    if logits.shape[0]!=k:
        raise AssertionError('Model did not return the requested continuation logits')
    losses=F.cross_entropy(logits,targets,reduction='none')
    if not torch.isfinite(losses).all().item():
        raise FloatingPointError('Nonfinite continuation loss')
    total=-float(losses.double().sum().item())
    return {'sum_log_probability':total,'token_count':k,'mean_log_probability':total/k}


@torch.inference_mode()
def window_negative_log_likelihood(model, token_ids: list[int], head_chunk_tokens: int = 64):
    if len(token_ids)<2 or head_chunk_tokens<1:
        raise ValueError('A window needs at least two tokens and a positive head chunk size')
    device=next(model.parameters()).device
    ids=torch.tensor([token_ids],dtype=torch.long,device=device)
    hidden=model.model(input_ids=ids[:,:-1],use_cache=False,return_dict=True).last_hidden_state
    total=0.0
    count=len(token_ids)-1
    for start in range(0,count,head_chunk_tokens):
        end=min(start+head_chunk_tokens,count)
        logits=model.lm_head(hidden[:,start:end]).float()
        losses=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),ids[:,start+1:end+1].reshape(-1),reduction='none')
        if not torch.isfinite(losses).all().item():
            raise FloatingPointError('Nonfinite WikiText loss')
        total+=float(losses.double().sum().item())
    return {'nll_sum':total,'target_count':count}
