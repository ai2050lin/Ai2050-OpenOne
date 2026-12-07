"""Reconstruct the two projected BF16 token logits from independently read local bytes on CPU."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tests/gpt5'))
from matched_colour_first_report import OUT,MDL,matched,read,save,file_sha


def check():
    torch.set_num_threads(2)
    raw=OUT/'last-position-bf16.npz'
    if not raw.exists():
        save(OUT/'raw-check.json',dict(available=False))
        return
    lens=read(OUT/'layers.json')
    project=matched.native.branch.old.base.organ.matrix
    gamma=torch.from_numpy(project('model.norm.weight')).to(torch.bfloat16)
    eps=read(MDL/'config.json')['rms_norm_eps']
    counts=[]
    with np.load(raw,allow_pickle=False) as buf:
        ids=buf['ids'].tolist()
        assert set(ids)==set(lens)
        fields=buf['fields']
        assert fields.dtype==np.uint16 and fields.shape==(len(ids),41,5120)
        for cid,bits in zip(ids,fields):
            recorded=lens[cid]
            x=torch.from_numpy(bits).view(torch.bfloat16).float()
            w=torch.from_numpy(project('lm_head.weight',[recorded['reference_id'],recorded['rival_id']])).float()
            norm=(x*torch.rsqrt(x.square().mean(-1,keepdim=True)+eps)).to(torch.bfloat16)*gamma
            estimate=(norm.float()@w.T).to(torch.bfloat16).float().numpy()
            diff=np.abs(estimate-np.array(recorded['values']))
            counts.append(dict(case_id=cid,exact=int((diff==0).sum()),max_abs=float(diff.max()),final_max_abs=float(diff[-1].max())))
    save(OUT/'raw-check.json',dict(available=True,positions=len(ids)*41,scalar_values=len(ids)*82,rows=counts,
        raw_sha=file_sha(raw),script=file_sha(Path(__file__)),description='CPU reconstruction on original BF16 bits and weights; FP32 dot rounded to BF16, without GPU.'))
    print('exact',sum(r['exact'] for r in counts),'/',len(ids)*82,'max',max(r['max_abs'] for r in counts))


if __name__=='__main__':check()
