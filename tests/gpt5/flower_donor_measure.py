"""Choose donors by pre-write JS distance, seal forecasts, then score actual answers."""
import hashlib
import shutil
import time
import numpy as np
import torch
from safetensors import safe_open
from scipy.special import softmax,rel_entr,log_softmax
from colour_unit_community import lines,write_lines
from colour_community_fields import MODEL,bits
from flower_corner_measure import shared_mib
from colour_net_token_score import describe
from flower_donor_score import evaluate
from flower_prewrite_donor import OUT,PARENT,PRIOR,CAND,ARMS,read,save,file_sha
from shared.dist_protocol.mechanism_trace import GpuLease
from shared.dist_protocol.natural_register_runner import snapshot

METHODS=('nearest','farthest','genus','uniform')

def choose(qs,pre,ix):
    by={(q['family_id'],q['i'],q['j'],q['frame']):q['case_id'] for q in qs}
    byfam={}
    for q in qs:byfam.setdefault(q['family_id'],[]).append(q)
    rows=[]
    for fam,members in byfam.items():
        priors={};donors={}
        for i in (0,1):
            for j in (0,1):
                keys=[by[fam,i,j,f] for f in (0,1)]
                donors[i,j]=keys
                priors[i,j]=np.mean([softmax(bits(pre[ix[k]]).astype('f8')) for k in keys],axis=0)
        for q in members:
            f,i,j,k=q['frame'],q['i'],q['j'],q['case_id']
            if f<2:continue
            p=softmax(bits(pre[ix[k]]).astype('f8'));dist={};ids={};dtops={}
            for a,coord in zip(CAND,((i,1-j),(1-i,j),(1-i,1-j))):
                v=priors[coord];mix=(v+p)/2
                js=float(np.sqrt(max(0.,(rel_entr(p,mix).sum()+rel_entr(v,mix).sum())/2)))
                dist[a]=js;ids[a]=donors[coord];dtops[a]=int(v.argmax())
            key=lambda a:hashlib.sha256((k+'|'+ids[a][0]).encode('utf8')).hexdigest()
            order=sorted(CAND,key=lambda a:(dist[a],key(a)))
            far=min(CAND,key=lambda a:(-dist[a],key(a)));near=order[0]
            gap=dist[order[1]]-dist[near]
            rows.append(dict(case_id=k,family=fam,frame=f,i=i,j=j,dist=dist,order=order,near=near,far=far,gap=gap,
                   near_tie=gap<=.001,tied_near=[a for a in CAND if dist[a]==dist[near]],tied_far=[a for a in CAND if dist[a]==dist[far]],
                   donors=ids,target_pre_top=int(p.argmax()),donor_pre_tops=dtops))
    assert len(rows)==384
    save(OUT/'selections.json',dict(rows=rows,distance='sqrt(Jensen-Shannon divergence), natural logarithm'))
    return rows


def run(plan):
    start=time.monotonic();torch.set_num_threads(4)
    print('0/576 prewrite readouts; checking native snapshot and disk.',flush=True)
    # Do not decompress y or consult case outcomes while selecting.
    qs=[{k:q[k] for k in ('case_id','stage','family_id','frame','i','j')} for q in lines(OUT/'questions.jsonl') if q['stage']=='confirm']
    with np.load(PARENT/'native-endpoints.npz',allow_pickle=False) as z:
        ids=z['ids'].tolist();h=z['post']
    ix={k:i for i,k in enumerate(ids)};keys=[q['case_id'] for q in qs];pi={k:i for i,k in enumerate(keys)}
    assert len(keys)==576 and len(pi)==576
    statuses=[]
    def progress(step,n,total,phase):
        elapsed=time.monotonic()-phase
        row=dict(step=step,done=n,total=total,elapsed=time.monotonic()-start,stage_eta=elapsed*(total-n)/n,
                 cuda_mib=torch.cuda.max_memory_allocated()/2**20,shared_mib=shared_mib())
        statuses.append(row);print(row,flush=True)
    with GpuLease(),torch.inference_mode():
        weights=read(PRIOR/'weight-identity.json');assert torch.cuda.is_available() and snapshot(MODEL)==plan['acquisition']['model_snapshot']==weights['snapshot']
        wm=read(MODEL/'model.safetensors.index.json')['weight_map']
        def load(name):
            with safe_open(MODEL/wm[name],framework='pt',device='cpu') as sf:t=sf.get_tensor(name)
            assert hashlib.sha256(memoryview(t.view(torch.uint16).numpy()).cast('B')).hexdigest()==weights['tensors'][name]['tensor_sha256']
            return t.cuda()
        head=load('lm_head.weight');gain=load('model.norm.weight')
        def project(raw):
            assert raw.shape==(8,5120)
            x=torch.from_numpy(np.ascontiguousarray(raw)).view(torch.bfloat16).cuda().float()
            norm=(x*torch.rsqrt(x.square().mean(-1,keepdim=True)+weights['epsilon'])).bfloat16()
            return torch.nn.functional.linear(norm*gain,head).view(torch.uint16).cpu().numpy()
        pre=np.empty((576,head.shape[0]),np.uint16)
        phase=time.monotonic()
        for n in range(0,576,8):
            pre[n:n+8]=project(h[[ix[k] for k in keys[n:n+8]]])
            if n in (0,280,568):progress('pre',n+8,576,phase)
        for n in range(0,576,32):
            np.savez_compressed(OUT/f'pre-logits-{n//32:02d}.npz',ids=keys[n:n+32],logits=pre[n:n+32])
        rows=choose(qs,pre,pi)
        print('Selection saved',file_sha(OUT/'selections.json'),flush=True)
        with np.load(PARENT/'native-endpoints.npz',allow_pickle=False) as z:y=z['y']
        with np.load(PARENT/'predictions.npz',allow_pickle=False) as z:means=z['means']
        corr=means-means[:2].mean(0)
        states=[];updates=[]
        for r in rows:
            k=r['case_id'];donor={}
            for a,two in r['donors'].items():
                ii=[ix[o] for o in two];donor[a]=(bits(y[ii]).astype('f8')-bits(h[ii])).mean(0)
            u=np.stack([donor[r['near']],donor[r['far']],donor['genus'],np.stack(list(donor.values())).mean(0)])+corr[r['frame']]
            updates.append(u);states.append(torch.from_numpy(bits(h[ix[k]]).astype('f8')+u).bfloat16().view(torch.uint16).numpy())
        states=np.stack(states)
        np.savez_compressed(OUT/'predictions.npz',ids=[r['case_id'] for r in rows],arms=METHODS,states=states,correction=corr)
        save(OUT/'forecast-identity.json',dict(selections=file_sha(OUT/'selections.json'),states=file_sha(OUT/'predictions.npz')))
        print('All choices and forecast states frozen; opening target scores.',flush=True)
        # Only now open old predictions, reference logits, original answers and external labels.
        parent={r['case_id']:r for r in lines(PARENT/'endpoint-scores.jsonl')}
        source={r['case_id']:r for r in lines(PARENT/'case_results.jsonl')}
        refs={}
        for d,pattern in ((PARENT,'new-reference-*.npz'),(PRIOR,'reference-logits-*.npz')):
            for shard in sorted(d.glob(pattern)):
                with np.load(shard,allow_pickle=False) as z:refs.update(zip(z['ids'].tolist(),z['logits']))
        assert len(refs)==384
        with np.load(PARENT/'predictions.npz',allow_pickle=False) as z:
            oldix={k:i for i,k in enumerate(z['ids'].tolist())};oldarms=z['arms'].tolist();oldstates=z['states']
        res=[];valid_count=0;max_kl=0.;max_old=0.;prior_state_checks=0;phase=time.monotonic()
        for n in range(0,384,8):
            estimates=[bits(project(states[n:n+8,m])) for m in range(4)]
            for j,r in enumerate(rows[n:n+8]):
                k=r['case_id'];orig=parent[k];t=orig['token'];x=bits(pre[pi[k]]);v=bits(refs[k]);s0=orig['scores']['pre']
                top=np.flatnonzero(x==x.max()).tolist();rank=int(np.sum(x>x[t]))+1
                valid=bool(top==s0['top_ids'] and top[0]==r['target_pre_top'] and rank==s0['rank'] and orig['eligible'] and v.argmax()==t)
                scores={a:orig['scores'][a] for a in ('same','pre')}
                actual=bits(y[ix[k]]).astype('f8')-bits(h[ix[k]])
                logp=log_softmax(v.astype('f8'))
                for m,arm in enumerate(METHODS):
                    pred=estimates[m][j];s=describe(v,pred,t)
                    kl=np.sum(np.exp(logp)*(logp-log_softmax(pred.astype('f8'))))
                    max_kl=max(max_kl,abs(kl-s['kl']))
                    s['rmse']=float(np.linalg.norm(actual-updates[n+j][m])/np.sqrt(5120));scores[arm]=s
                    if m<3:
                        oldarm=(r['near'],r['far'],'genus')[m]
                        state_matches=np.array_equal(states[n+j,m],oldstates[oldix[k],oldarms.index(oldarm)])
                        prior_state_checks+=int(state_matches)
                        old=orig['scores'][oldarm];err=abs(s['kl']-old['kl']);max_old=max(max_old,err)
                        valid=bool(valid and state_matches and err<1e-9 and s['top_ids']==old['top_ids'])
                valid_count+=int(valid)
                min_kl=min(orig['scores'][a]['kl'] for a in CAND)
                res.append(r|{a:orig[a] for a in ('name','original','token','expected','grade','reference','correct','wrong','changed','strict_pair','ties')}|
                           dict(eligible=valid,scores=scores,oracle=[a for a in CAND if orig['scores'][a]['kl']==min_kl],oracle_kl=min_kl,
                                candidate_losses={a:orig['scores'][a]['kl'] for a in CAND}))
            if n in (0,184,376):progress('score',n+8,384,phase)
        assert torch.cuda.max_memory_allocated()<3*1024**3 and max_kl<1e-9
    write_lines(OUT/'donor-scores.jsonl',res)
    for name in ('native-endpoints.npz','lookup.json'):shutil.copyfile(PARENT/name,OUT/name)
    covered={r['case_id'] for r in res}
    write_lines(OUT/'case_results.jsonl',[r|dict(scored_donor=k in covered,missing_donor=None if k in covered else ('发现家族' if r['stage']=='discovery' else '供体问法')) for k,r in source.items()])
    save(OUT/'readout.json',dict(valid=valid_count,old_states=prior_state_checks,kl_error=max_kl,max_previous=max_old,weights=weights,progress=statuses))
    c=evaluate(res,valid_count==384)
    save(OUT/'conclusion.json',c)
    print('Selection counts, power and gates',c['near_counts'],c['selection_gate'],c['superiority'],flush=True)
