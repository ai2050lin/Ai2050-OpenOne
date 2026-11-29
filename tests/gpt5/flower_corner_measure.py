"""Form three matched signed combinations before scoring any of the held targets."""
import ctypes
from ctypes import wintypes
import hashlib
import os
import shutil
import time
import numpy as np
import torch
from safetensors import safe_open
from scipy.special import log_softmax
from colour_community_fields import bits,MODEL
from colour_unit_community import lines,write_lines
from colour_net_token import ARC,WORK
from colour_net_token_score import describe
from flower_missing_corner import OUT,PARENT,PRIOR,NEW,BASELINES,SIGNS,read,save,file_sha
from flower_corner_score import assess
from shared.dist_protocol.mechanism_trace import GpuLease
from shared.dist_protocol.natural_register_runner import snapshot


def shared_mib():
    if os.name!='nt':return None
    query=ctypes.c_void_p();counter=ctypes.c_void_p()
    pdh=ctypes.WinDLL('pdh')
    if pdh.PdhOpenQueryW(None,0,ctypes.byref(query)):return None
    try:
        if pdh.PdhAddEnglishCounterW(query,r'\GPU Process Memory(*)\Shared Usage',0,ctypes.byref(counter)):return None
        if pdh.PdhCollectQueryData(query):return None
        n=wintypes.DWORD();count=wintypes.DWORD()
        pdh.PdhGetFormattedCounterArrayW(counter,0x400,ctypes.byref(n),ctypes.byref(count),None)
        if not n.value:return None
        data=ctypes.create_string_buffer(n.value)
        if pdh.PdhGetFormattedCounterArrayW(counter,0x400,ctypes.byref(n),ctypes.byref(count),data):return None
        class Value(ctypes.Structure):_fields_=[('status',wintypes.DWORD),('value',ctypes.c_int64)]
        class Item(ctypes.Structure):_fields_=[('name',wintypes.LPWSTR),('v',Value)]
        entries=ctypes.cast(data,ctypes.POINTER(Item))
        vals=[entries[j].v.value for j in range(count.value) if entries[j].name.startswith('pid_'+str(os.getpid())+'_') and entries[j].v.status in (0,1)]
        return sum(vals)/2**20 if vals else None
    finally:pdh.PdhCloseQuery(query)


def prepare(ids,h,y):
    ix={k:i for i,k in enumerate(ids)}
    q=[{k:r[k] for k in ('case_id','family_id','stage','i','j','frame')} for r in lines(OUT/'questions.jsonl')]
    by={(r['family_id'],r['i'],r['j'],r['frame']):r['case_id'] for r in q}
    with np.load(PARENT/'predictions.npz',allow_pickle=False) as z:means=z['means']
    correction=means-(means[0]+means[1])/2
    rows=[];updates=[];states=[];sensitivity={}
    for r in q:
        if r['stage']!='confirm' or r['frame']<2:continue
        i,j,f,k,fam=r['i'],r['j'],r['frame'],r['case_id'],r['family_id']
        donors=[[by[fam,g,e,d] for d in (0,1)] for g,e in ((i,1-j),(1-i,j),(1-i,1-j))]
        pos=np.asarray([[ix[one] for one in two] for two in donors])
        values=bits(y[pos]).astype('f8')-bits(h[pos])
        terms=values.mean(1)
        u=np.stack([sum(sign*v for sign,v in zip(signs,terms))+correction[f] for signs in SIGNS])
        forecast=torch.from_numpy(bits(h[ix[k]]).astype('f8')+u).bfloat16().view(torch.uint16).numpy()
        rows.append(dict(case_id=k,family=fam,i=i,j=j,frame=f,donors=donors))
        updates.append(u);states.append(forecast)
        d=values[:,1]-values[:,0];diag=float(np.square(d).sum());total=float(np.square(d[0]+d[1]-d[2]).sum())
        sensitivity[f'{fam}/{i}/{j}']=dict(diagonal=diag,total=total,cross=total-diag)
    states=np.stack(states)
    assert states.shape==(384,3,5120) and len(sensitivity)==96
    np.savez_compressed(OUT/'predictions.npz',ids=[r['case_id'] for r in rows],arms=NEW,states=states,correction=correction)
    save(OUT/'frozen-forecast.json',dict(rows=rows,states_sha=file_sha(OUT/'predictions.npz'),signs=SIGNS))
    save(OUT/'donor-sensitivity.json',sensitivity)
    return rows,np.stack(updates),states


def run(p):
    start=time.monotonic()
    torch.set_num_threads(4)
    print('0/384; preparing held-corner forecasts before scoring.',flush=True)
    with np.load(PARENT/'native-endpoints.npz',allow_pickle=False) as f:
        ids=f['ids'].tolist();h=f['post'];y=f['y']
    ix={k:i for i,k in enumerate(ids)}
    rows,updates,states=prepare(ids,h,y)
    print('Signed forecasts saved',file_sha(OUT/'predictions.npz'),flush=True)
    for name in ('native-endpoints.npz','lookup.json'):shutil.copyfile(PARENT/name,OUT/name)
    references={}
    for source,pattern in [(PARENT,'new-reference-*.npz'),(PRIOR,'reference-logits-*.npz')]:
        for shard in sorted(source.glob(pattern)):
            with np.load(shard,allow_pickle=False) as f:
                for k,v in zip(f['ids'].tolist(),f['logits']):
                    assert k not in references
                    references[k]=v
    assert set(references)=={r['case_id'] for r in rows}
    old={r['case_id']:r for r in lines(PARENT/'endpoint-scores.jsonl')}
    raw={r['case_id']:r for r in lines(PARENT/'case_results.jsonl')}
    assert file_sha(WORK/'protocol.json')==read(PRIOR/'history.json')['parents'][ARC.name]['files']['protocol.json']
    choices=read(WORK/'protocol.json')['analysis']['selection']['choices']
    max_kl=0.;max_z=0.;max_group=0.;bit_equal=0;eligible=0;samples=[];records=[]
    with GpuLease(),torch.inference_mode():
        kg=read(PRIOR/'weight-identity.json')
        assert torch.cuda.is_available() and snapshot(MODEL)==p['acquisition']['model_snapshot']==kg['snapshot']
        wm=read(MODEL/'model.safetensors.index.json')['weight_map']
        def load(name):
            with safe_open(MODEL/wm[name],framework='pt',device='cpu') as sf:weight=sf.get_tensor(name)
            assert weight.dtype==torch.bfloat16 and hashlib.sha256(memoryview(weight.view(torch.uint16).numpy()).cast('B')).hexdigest()==kg['tensors'][name]['tensor_sha256']
            return weight.cuda()
        head=load('lm_head.weight');gain=load('model.norm.weight')
        def project(b):
            x=torch.from_numpy(np.ascontiguousarray(b)).view(torch.bfloat16).cuda().float()
            assert x.shape==(8,5120)
            norm=(x*torch.rsqrt(x.square().mean(-1,keepdim=True)+kg['epsilon'])).bfloat16()
            return torch.nn.functional.linear(norm*gain,head)
        for n in range(0,384,8):
            batch=rows[n:n+8];logits=project(y[[ix[r['case_id']] for r in batch]])
            ref=logits.view(torch.uint16).cpu().numpy()
            z=logits.float().logsumexp(-1).cpu().tolist()
            groups=torch.stack([logits[:,c].float().logsumexp(-1) for c in choices],1).cpu().numpy()
            preds=[bits(project(states[n:n+8,a]).view(torch.uint16).cpu().numpy()) for a in range(3)]
            for j,r in enumerate(batch):
                k=r['case_id'];target=raw[k];prior=old[k];t=target['first_token_id'];c=target['calibration']
                v=bits(ref[j]);check=np.array_equal(ref[j],references[k]);bit_equal+=int(check)
                ez=abs(z[j]-c['original_z']);eg=float(max(abs(groups[j]-np.asarray(c['original_groups']))));max_z=max(max_z,ez);max_group=max(max_group,eg)
                valid=bool(check and v.argmax()==t and ez<=1e-4 and eg<=1e-4)
                eligible+=int(valid);logp=log_softmax(v.astype('f8'))
                actual=bits(y[ix[k]]).astype('f8')-bits(h[ix[k]])
                scores={a:prior['scores'][a] for a in BASELINES}
                for a,arm in enumerate(NEW):
                    pred=preds[a][j];s=describe(v,pred,t)
                    independent=np.sum(np.exp(logp)*(logp-log_softmax(pred.astype('f8'))))
                    max_kl=max(max_kl,abs(s['kl']-independent))
                    s['rmse']=float(np.sqrt(np.mean(np.square(actual-updates[n+j,a]))));scores[arm]=s
                records.append(r|{key:prior[key] for key in ('name','original','token','expected','grade','changed','correct','wrong','ties','strict_pair','reference')}|
                               dict(scores=scores,eligible=valid,z_error=ez,group_error=eg,
                               genus_better=scores['genus']['kl']<scores['add']['kl'],same_better=scores['same']['kl']<scores['add']['kl'],
                               misplaced_better=min(scores[a]['kl'] for a in NEW[1:])<scores['add']['kl']))
            if n in (0,120,248,376):
                elapsed=time.monotonic()-start
                s=dict(completed=n+8,total=384,elapsed=elapsed,eta=elapsed*(376-n)/(n+8),cuda_mib=torch.cuda.max_memory_allocated()/2**20,shared_mib=shared_mib())
                samples.append(s);print(s,flush=True)
        assert torch.cuda.max_memory_allocated()<3*1024**3
    assert max_kl<1e-9
    write_lines(OUT/'corner-scores.jsonl',records)
    completed={r['case_id'] for r in records}
    write_lines(OUT/'case_results.jsonl',[r|dict(corner_scored=k in completed,missing_corner=None if k in completed else ('发现家族' if r['stage']=='discovery' else '供体问法')) for k,r in raw.items()])
    save(OUT/'readout.json',dict(eligible=eligible,bit_equal=bit_equal,max_z=max_z,max_group=max_group,max_kl_check=max_kl,samples=samples,weights=kg))
    s=assess(records,eligible==bit_equal==384)
    save(OUT/'conclusion.json',s)
    print(s['superiority_gate'],s['hits'],s['equivalence'],flush=True)
