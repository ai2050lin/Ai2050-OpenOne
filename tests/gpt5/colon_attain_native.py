"""Observe the exact old operation on four original pilot trajectories."""
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from unittest.mock import patch
import os,sys,time
import numpy as np
from colon_attain import D,PARENT,read,rows,save,file_sha,digest,checked_dir
from colon_attain_solver import bench,move,rank
import colon_source_native as old

class Observer:
    def __init__(self,n):
        self.n=n;self.emit=old.deliver;self.base=[];self.endpoint=[];self.old_scale=[];self.parity=0
        self.scales=[rank(x) for x in (0.,.25,.5,.75,1.)]+[rank(.5)-1,rank(.5)+1]
    def __call__(self,t,base,d,tau):
        original=self.emit(t,base,d,tau)
        ctx=sys._getframe(1).f_locals
        arm=ctx['arm'];endpoint=ctx['endpoint']
        if arm=='restore':return original
        assert arm==('noun','context','rotated')[len(self.base)%3]
        actual=endpoint.float()-base.float()
        if arm=='rotated':actual=old.rotate(actual)
        assert t.equal(actual,d)
        b=old.bits(t,base[:self.n]);dd=d[:self.n].cpu().numpy()
        self.base.append(b);self.endpoint.append(old.bits(t,endpoint[:self.n]))
        origin=base.float();norm=d.norm(dim=-1);best_scale=t.zeros_like(tau);err=tau.clone();left=t.zeros_like(tau);right=t.ones_like(tau)
        scale=(tau/norm.clamp_min(1e-20)).clamp(0,1)
        for _ in range(11):
            state=(origin+d*scale[:,None]).to(base.dtype)
            amp=(state.float()-origin).norm(dim=-1);diff=(amp-tau).abs()
            selected=(diff<err)&(amp<=norm+1e-6)
            best_scale=t.where(selected,scale,best_scale);err=t.where(selected,diff,err)
            left=t.where(amp<=tau,scale,left);right=t.where(amp>tau,scale,right);scale=(left+right)*.5
        actual=(origin+d*best_scale[:,None]).to(base.dtype)
        assert t.equal(actual,original)
        old_s=best_scale[:self.n].cpu().numpy()
        self.old_scale.append(old_s)
        wide=old.bf16(b)
        for k in self.scales:
            s=float(np.uint32(k).view(np.float32))
            cuda=((origin+d*s).to(base.dtype).float()-origin)[:self.n].cpu().numpy()
            assert np.array_equal(move(wide,dd,k),cuda)
            self.parity+=cuda.size
        vals=(original.float()-origin)[:self.n].cpu().numpy()
        assert all(np.array_equal(move(wide[j],dd[j],rank(old_s[j])),vals[j]) for j in range(self.n))
        return original

def run():
    plan=read(D/'protocol.json');assert digest(plan)==read(D/'preflight.json')['plan_sha256']
    assert read(D/'registration.json')['state']=='running'
    assert all(file_sha(Path(__file__).with_name(k))==v for k,v in plan['analysis']['selection']['versions'].items())
    assert file_sha(D/'questions.jsonl')==plan['dataset']['content_sha256']
    checked_dir(D,2*2**30,operation='四道已曝光题的绝对基值捕获')
    scratch=checked_dir(D/'tmp',64*2**20,operation='临时缓存')
    for k,n in [('TMP',''),('TEMP',''),('TORCHINDUCTOR_CACHE_DIR','inductor'),('TRITON_CACHE_DIR','triton')]:os.environ[k]=str(scratch/n)
    os.environ['HF_HUB_OFFLINE']='1'
    import torch as t
    from kv_bf_q14 import Engine
    from long_color_binding import checked_model_snapshot
    from shared.dist_protocol.mechanism_trace import GpuLease
    from safetensors import safe_open
    from b29_within_layout import D as CACHE
    qq=rows(D/'questions.jsonl');choices=read(PARENT/'capture.json')['choices'];punct=read(CACHE/'capture.json')['punctuation_ids']
    with (D/'output.log').open('a',encoding='utf8',buffering=1) as log,redirect_stdout(log):
        print('Starting 4-case calibration and native base capture.',flush=True)
        benchmark=bench();checked_model_snapshot();observer=Observer(len(qq))
        with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),t.inference_mode():
            model=Engine()
            try:
                assert all(model.tok.encode(r['prompt'],add_special_tokens=False)==r['input_ids'] and r['first']==25 for r in qq)
                with patch.object(old,'D',D),patch.object(old,'deliver',observer):
                    rr,files=old.sweep(model,qq,'pilot',choices,punct)
            finally:model.close()
        ids=[r['case_id'] for r in rr];checks={}
        for n in files:
            with np.load(D/n) as a,np.load(PARENT/n) as b:
                checks[n]=set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k]) for k in a.files)
        prior=rows(PARENT/'pilot-cases.jsonl')
        checks['metrics']=all(a['case_id']==b['case_id'] and a['metrics']==b['metrics'] and a['checks']==b['checks'] for a,b in zip(rr,prior))
        assert len(observer.base)==120
        vec=lambda v:np.stack(v,axis=1).reshape(4,40,3,5120)
        np.savez_compressed(D/'absolute.npz',ids=ids,base=vec(observer.base),endpoint=vec(observer.endpoint),old_scale=np.stack(observer.old_scale,axis=1).reshape(4,40,3))
        save(D/'capture.json',dict(run=read(D/'registration.json')['id'],files=files+['absolute.npz'],checks=checks,passed=all(checks.values()),cuda_numpy_parity=observer.parity,old_scalar_checks=480,benchmark=benchmark))
        print('Finished native calibration',checks,'scalar parity coordinates',observer.parity,flush=True)
