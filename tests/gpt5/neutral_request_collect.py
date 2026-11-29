"""Persist the first native vocabulary from the existing single-GPU free-generation runner."""
from unittest.mock import patch
import os
import numpy as np
from neutral_request_material import D, ROOT, read, save, checked_dir, file_sha, lines


def collect(entry):
    checked_dir(D,3*2**30,operation='请求词对照采集与可恢复词表')
    tmp=checked_dir(D/'tmp',2**30,operation='Qwen 本地缓存')
    for name in ('TEMP','TMP','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR'):os.environ[name]=str(tmp)
    import torch
    import unaided_colour_run as runner
    rows=lines(D/'questions.jsonl');names=[];offset=0
    actual=runner.logits_info
    def capture(logits,choices):
        nonlocal offset
        assert logits.dtype==torch.bfloat16 and list(logits.shape)==[8,151936]
        panel=rows[offset:offset+8];n=len(panel)
        assert n>0
        name=f'first-words-{len(names):03}.npz'
        bits=logits[:n].contiguous().cpu().view(torch.uint16).numpy()
        np.savez_compressed(D/name,ids=[q['case_id'] for q in panel],bf16=bits)
        names.append(name);offset+=n
        checked_dir(D,512*2**20,operation='逐批确认本地词表空间')
        return actual(logits,choices)
    with patch.object(runner,'D',D),patch.object(runner,'ENTRY',entry),patch.object(runner,'logits_info',capture):
        runner.collect()
    assert offset==len(rows) and read(D/'native.json')['exact']
    save(D/'vocab.json',dict(files={n:file_sha(D/n) for n in names},rows=offset))
