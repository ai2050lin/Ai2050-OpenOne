"""Validate every certificate endpoint/witness on the old CUDA BF16 operation."""
import numpy as np
from colon_attain import D, read, rows, save
from colon_attain_solver import MAX_RANK, move
from b29_cache_review import bf16

def run():
    import torch as t
    from shared.dist_protocol.mechanism_trace import GpuLease
    checked=0;worst=0.
    certs=rows(D/'certificates.jsonl')
    with GpuLease(),t.inference_mode(),np.load(D/'absolute.npz') as f,np.load(D/'pilot-fields-000.npz') as z:
        ids=f['ids'].tolist();bases=bf16(f['base']);writes=z['write']
        for c in certs:
            b=c['layer'];a=('noun','context','rotated').index(c['arm']);i=ids.index(c['case_id'])
            base=bases[i,b,a];delta=writes[i,b,a+3]
            ranks={c['old']['k'],*(v['k'] for v in c['edges'])}
            for lo,hi,_ in c['cover']:ranks.update([lo,hi])
            if c['witness']:ranks.add(c['witness']['k'])
            ranks=sorted(ranks);scales=np.array(ranks,dtype=np.uint32).view(np.float32)
            r=t.from_numpy(base.copy()).cuda();d=t.from_numpy(delta.copy()).cuda()
            actual=(r+d*t.from_numpy(scales).cuda()[:,None]).bfloat16().float()-r
            ref=np.stack([move(base,delta,k) for k in ranks])
            assert np.array_equal(actual.cpu().numpy(),ref)
            norms=actual.norm(dim=-1);g=norms.cpu().numpy()
            cosine=((actual*d).sum(-1)/(norms*d.norm()).clamp_min(1e-20)).cpu().numpy()
            near=c['bracket'];low,high=c['band'];lookup=dict(zip(ranks,g))
            if c['status']=='impossible-amplitude':
                assert near[0]==near[1]+1
                assert (near[0]>MAX_RANK or lookup[near[0]]>high) and (near[1]<0 or lookup[near[1]]<low)
            if c['witness']:
                j=ranks.index(c['witness']['k']);assert low<=g[j]<=high and cosine[j]>=.95 and g[j]<=float(d.norm())+2e-5
            checked+=len(ranks);worst=max(worst,float(np.max(abs(g-np.linalg.norm(ref.astype(float),axis=1)))))
    save(D/'hardware-audit.json',dict(rays=len(certs),rank_evaluations=checked,coordinates=checked*5120,bit_exact=True,worst_L2_absolute=worst))
    print(checked,'CUDA scalar boundary checks',flush=True)
if __name__=='__main__':run()
