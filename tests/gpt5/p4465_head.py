"""Recover native BF16 final norm and projection for already saved states only."""
from p4465_predict import np,need,read,save,parent,file_sha,check_write,runtime_identity,SCALES
import os,time
def native_head(d,q):
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_CACHE_DISABLE='1',USE_PYTORCH_KERNEL_CACHE='0')
    import torch as tt,psutil
    import p4440_order as old
    from safetensors import safe_open
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
    from p4465_trial import D as trial
    old.t=tt
    start=time.monotonic()
    def log(i):
        elapsed=time.monotonic()-start
        line=(f'{parent.now()} head {i}/5 elapsed_s={elapsed:.2f} ETA_s={round(elapsed*(5-i)/i,1) if i else None} '
             f'allocated_MiB={tt.cuda.memory_allocated()/2**20:.1f} peak_MiB={tt.cuda.max_memory_allocated()/2**20:.1f} '
             f'free_MiB={tt.cuda.mem_get_info()[0]/2**20:.1f} shared_MiB={old.shared()}')
        with (d/'output.log').open('a',encoding='utf-8') as f:print(line,file=f)
        print(line,flush=True)
        check_write(d,2**29)
        need(elapsed<600 and tt.cuda.mem_get_info()[0]>2*2**30,'budget')
    need(tt.cuda.is_bf16_supported() and tt.cuda.mem_get_info()[0]>8*2**30 and min(parent.ram())>6*2**30,'resources')
    log(0)
    save(d/'runtime.json',dict(runtime=runtime_identity(),machine=tt.cuda.get_device_name(),plan=file_sha(d.parent/'plan.json'),
        receipt=file_sha(d.parent/'preflight.json'),snapshot=q['snapshot']))
    ind=read(parent.MDL/'model.safetensors.index.json')['weight_map']
    fn=ind['lm_head.weight']
    ids=sum(q['design']['choices'],[])
    need(fn==ind['model.norm.weight'] and file_sha(parent.MDL/fn)==q['snapshot']['hashes'][fn],'shard')
    cache={}
    with tt.inference_mode(),safe_open(str(parent.MDL/fn),framework='pt',device='cpu') as f,np.load(trial/'states.npz') as states,np.load(trial/'observed.npz') as obs:
        layer=Qwen3RMSNorm(5120,eps=1e-6)
        layer.weight=tt.nn.Parameter(f.get_tensor('model.norm.weight').cuda(),requires_grad=False)
        W=f.get_tensor('lm_head.weight').cuda()
        for i,key in enumerate(['base']+list(SCALES),1):
            xs=tt.from_numpy(states[key+'40']).view(tt.bfloat16).cuda()
            scores=[];norms=[]
            for x in xs.split(64):
                y=layer(x)
                z=tt.nn.functional.linear(y,W).float()
                top,who=z.topk(2,1)
                scores.append(tt.cat([who,top,z[:,ids]],1).cpu().numpy())
                norms.append(old.bits(y))
            observed=np.concatenate(scores)
            need(np.array_equal(observed,obs[key]),'native replay '+key)
            cache[key]=np.concatenate(norms)
            log(i)
    np.savez(d/'native.npz',**cache)
