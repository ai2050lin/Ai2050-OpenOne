"""Forecast open taxa using only discovery writes and two earlier donor frames."""
import csv
import hashlib
import os
import shutil
import subprocess
import time
import numpy as np
import torch
from safetensors import safe_open
from scipy.special import log_softmax
from colour_community_fields import MODEL,bits
from colour_net_token import ARC,WORK
from colour_net_token_score import describe
from colour_unit_community import lines,write_lines
from species_write_transfer import ARMS,OUT,PARENT,RAW,read,save,file_sha
from species_write_metrics import summarize
from shared.dist_protocol.mechanism_trace import GpuLease
from shared.dist_protocol.natural_register_runner import snapshot


def encode(x):
    return torch.as_tensor(x).bfloat16().view(torch.uint16).numpy()


def plan_states(design,ix,post,y):
    by={(q['family_id'],q['i'],q['j'],q['frame']):q['case_id'] for q in design}
    def observed(k):
        return bits(y[ix[k]]).astype('f8')-bits(post[ix[k]])
    means=np.stack([np.mean([observed(q['case_id']) for q in design if q['stage']=='discovery' and q['frame']==f],axis=0) for f in range(6)])
    base=(means[0]+means[1])*.5
    records=[];states=[];updates=[]
    for q in design:
        if q['stage']!='confirm' or q['frame']<2:
            continue
        fam,i,j,f,k=q['family_id'],q['i'],q['j'],q['frame'],q['case_id']
        donors={};values=[]
        for a,g,e in [('same',i,j),('genus',i,1-j),('epithet',1-i,j),('neither',1-i,1-j)]:
            two=[by[fam,g,e,t] for t in (0,1)]
            donors[a]=two
            values.append((observed(two[0])+observed(two[1]))*.5+(means[f]-base))
        values.extend([means[f],np.zeros_like(base)])
        update=np.stack(values)
        states.append(encode(bits(post[ix[k]]).astype('f8')+update))
        updates.append(update)
        records.append(dict(case_id=k,family=fam,frame=f,i=i,j=j,donors=donors))
    states=np.stack(states)
    assert states.shape==(384,6,5120)
    np.savez_compressed(OUT/'predictions.npz',ids=[r['case_id'] for r in records],arms=ARMS,states=states,means=means)
    save(OUT/'forecast-design.json',dict(rows=records,predictions_sha256=file_sha(OUT/'predictions.npz')))
    return records,states,updates


def process_shared():
    if os.name!='nt':
        return None
    query=chr(92)+'GPU Process Memory(pid_'+str(os.getpid())+'* )'+chr(92)+'Shared Usage'
    try:
        cmd=['typeperf',query.replace('* )','*)'),'-sc','1']
        p=subprocess.run(cmd,capture_output=True,timeout=6)
        text=p.stdout.decode('mbcs',errors='replace')
        rows=list(csv.reader(text.splitlines()))
        sample=next(v for v in rows if len(v)>1 and all(s.replace('.','',1).isdigit() for s in v[1:]))
        return sum(float(v) for v in sample[1:])/2**20
    except (StopIteration,OSError,subprocess.TimeoutExpired):
        return None


def run(p):
    start=time.monotonic()
    print('Starting; 0/384. Checking resources and freezing forecasts.',flush=True)
    torch.set_num_threads(4)
    with np.load(PARENT/'native-endpoints.npz',allow_pickle=False) as z:
        ids=z['ids'].tolist();post=z['post'];y=z['y']
    ix={k:i for i,k in enumerate(ids)}
    design=[{k:q[k] for k in ('case_id','family_id','frame','stage','i','j')} for q in lines(OUT/'questions.jsonl')]
    rows,states,updates=plan_states(design,ix,post,y)
    print('Predictions frozen',file_sha(OUT/'predictions.npz'),flush=True)
    expected_hash=read(PARENT/'history.json')['parents'][ARC.name]['files']['protocol.json']
    assert file_sha(WORK/'protocol.json')==expected_hash
    choices=read(WORK/'protocol.json')['analysis']['selection']['choices']
    cases={q['case_id']:q for q in lines(PARENT/'case_results.jsonl')}
    colours={}
    for edge in lines(RAW/'pairs.jsonl'):
        for k,correct in zip(edge['ids'],edge['correct']):
            colours[k]=(bool(correct),edge['strict_match'])
    old={}
    for shard in sorted(PARENT.glob('reference-logits-*.npz')):
        with np.load(shard,allow_pickle=False) as z:old.update(zip(z['ids'].tolist(),z['logits']))
    assert len(old)==192
    shutil.copyfile(PARENT/'native-endpoints.npz',OUT/'native-endpoints.npz')
    shutil.copyfile(PARENT/'lookup.json',OUT/'lookup.json')
    max_kl=0.;same_bits=0;calibrated=0;max_z=0.;max_group=0.;extra_ids=[];extra_logits=[]
    results=[];samples=[]
    with GpuLease(),torch.inference_mode():
        assert torch.cuda.is_available() and snapshot(MODEL)==p['acquisition']['model_snapshot']
        key=read(PARENT/'weight-identity.json')
        weight_map=read(MODEL/'model.safetensors.index.json')['weight_map']
        def load(name):
            with safe_open(MODEL/weight_map[name],framework='pt',device='cpu') as f:t=f.get_tensor(name)
            assert t.dtype==torch.bfloat16 and list(t.shape)==key['tensors'][name]['shape']
            assert hashlib.sha256(memoryview(t.view(torch.uint16).numpy()).cast('B')).hexdigest()==key['tensors'][name]['tensor_sha256']
            return t.cuda()
        head=load('lm_head.weight');gain=load('model.norm.weight')
        def project(raw):
            assert raw.shape==(8,5120)
            h=torch.from_numpy(np.ascontiguousarray(raw)).view(torch.bfloat16).cuda().float()
            normalized=(h*torch.rsqrt(h.square().mean(-1,keepdim=True)+key['epsilon'])).bfloat16()
            return torch.nn.functional.linear(normalized*gain,head)
        for n in range(0,len(rows),8):
            batch=rows[n:n+8]
            measured=project(y[[ix[r['case_id']] for r in batch]])
            winners=measured.argmax(-1).cpu().tolist()
            z=measured.float().logsumexp(-1).cpu().numpy()
            groups=torch.stack([measured[:,c].float().logsumexp(-1) for c in choices],dim=1).cpu().numpy()
            ref=measured.view(torch.uint16).cpu().numpy()
            forecasts=[bits(project(states[n:n+8,i]).view(torch.uint16).cpu().numpy()) for i in range(6)]
            for j,r in enumerate(batch):
                k=r['case_id'];orig=cases[k];cal=orig['calibration'];t=orig['first_token_id']
                err_z=abs(z[j].item()-cal['original_z'])
                err_c=float(max(abs(groups[j]-np.array(cal['original_groups']))))
                match=np.array_equal(ref[j],old[k]) if k in old else None
                same_bits+=match is True
                if match is None:
                    extra_ids.append(k);extra_logits.append(ref[j].copy())
                valid=winners[j]==t and max(err_z,err_c)<=1e-4 and match is not False
                calibrated+=bool(valid);max_z=max(max_z,err_z);max_group=max(max_group,err_c)
                obs=bits(ref[j]);prob=log_softmax(obs.astype('f8'));truth=describe(obs,obs,t)
                actual=bits(y[ix[k]]).astype('f8')-bits(post[ix[k]])
                scores={}
                for i,a in enumerate(ARMS):
                    v=forecasts[i][j];s=describe(obs,v,t)
                    kl=float(np.sum(np.exp(prob)*(prob-log_softmax(v.astype('f8')))))
                    max_kl=max(max_kl,abs(s['kl']-kl))
                    s['rmse']=float(np.sqrt(np.mean(np.square(actual-updates[n+j][i]))))
                    scores[a]=s
                pre=scores['pre'];correct,strict=colours[k]
                results.append(r|dict(name=orig['noun'],original=orig['output'],token=t,expected=orig['expected'],grade=orig['grade'],
                        eligible=bool(valid),z_error=err_z,group_error=err_c,old_replay_equal=match,reference=truth,scores=scores,
                        changed=len(pre['top_ids'])==len(truth['top_ids'])==1 and pre['top']!=t,
                        ties=len(pre['top_ids'])>1 or len(truth['top_ids'])>1,correct=correct,wrong=not correct,strict_pair=strict,
                        opposite_genus=scores['same']['kl']>scores['genus']['kl'],opposite_epithet=scores['same']['kl']>scores['epithet']['kl'],
                        opposite_frame=scores['same']['kl']>scores['frame']['kl']))
            if n in (0,120,248,376):
                elapsed=time.monotonic()-start
                sample=dict(completed=n+8,total=384,elapsed=elapsed,eta=elapsed*(384-n-8)/(n+8),
                            cuda_mib=torch.cuda.max_memory_allocated()/2**20,shared_mib=process_shared())
                samples.append(sample);print(sample,flush=True)
        assert torch.cuda.max_memory_allocated()<3*1024**3
    assert len(extra_ids)==192 and max_kl<1e-9
    for n in range(0,192,32):
        np.savez_compressed(OUT/f'new-reference-{n//32:02d}.npz',ids=extra_ids[n:n+32],logits=np.stack(extra_logits[n:n+32]))
    save(OUT/'readout.json',dict(weights=key,old_replay_equal=same_bits,checked_old=192,calibrated=calibrated,targets=384,
            max_log_z_error=max_z,max_color_group_error=max_group,max_kl_error=max_kl,samples=samples,
            old_reference_source=read(PARENT/'closeout.json')['run']))
    write_lines(OUT/'endpoint-scores.jsonl',results)
    selected={r['case_id'] for r in results}
    write_lines(OUT/'case_results.jsonl',[r|dict(endpoint_forecast=k if k in selected else None,
        missing_endpoint_forecast=None if k in selected else ('发现家族' if r['stage']=='discovery' else '供体问法')) for k,r in cases.items()])
    c=summarize(results,calibrated==384 and same_bits==192)
    save(OUT/'conclusion.json',c)
    print(c['gates'],c['hits'],{a:v['kl'] for a,v in c['totals'].items()},flush=True)
