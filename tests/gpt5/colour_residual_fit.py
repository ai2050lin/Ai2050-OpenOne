"""Family-balanced means and cross-family residual forecasts for native BF16 A."""
from collections import Counter,defaultdict
import shutil
import time
import numpy as np
from threadpoolctl import threadpool_limits
from colour_word_residual import OUT,PARENT,FILES,read,save,lines,file_sha,write_lines
from colour_community_fields import bits
from epithet_repeat_score import score

def cell_keys(frame,token):
    return f'w{frame}/t{token}',f't{token}',f'w{frame}'

def estimate(a,rows,labels,mode,keep):
    members=defaultdict(lambda:defaultdict(list))
    for i,q in enumerate(rows):
        if q['stage']=='discovery':
            for key in cell_keys(q['frame'],labels[i]):members[key][q['family_id']].append(i)
    strata={}
    for k,groups in members.items():
        family_means={f:np.mean(a[ix],axis=0,dtype='f8') for f,ix in groups.items()}
        strata[k]=(np.sum(list(family_means.values()),axis=0),family_means)
    bank={};meta=[];mu=np.empty(a.shape,dtype='f8')
    for i,q in enumerate(rows):
        excl=q['family_id'] if q['stage']=='discovery' else None
        options=list(zip(('exact','token','frame'),cell_keys(q['frame'],labels[i])))
        if mode=='word':options=options[1:]
        if mode=='frame':options=options[-1:]
        for level,key in options:
            if key not in strata:continue
            total,fms=strata[key];n=len(fms)-int(excl in fms)
            if n<4:continue
            value=(total-fms[excl])/n if excl in fms else total/n
            mu[i]=value
            if keep:
                meta.append(dict(key=key,level=level,n=n,excluded=excl))
                if excl is None:bank[key]=value
            break
        else:raise ValueError('Discovery family support missing for frame')
    return mu,bank,meta

def block_permutations(rows):
    fam=sorted({q['family_id'] for q in rows if q['stage']=='discovery'});assert len(fam)==24
    rng=np.random.default_rng(3235);seen=set()
    while len(seen)<19:
        p=tuple(rng.permutation(len(fam)).tolist())
        if any(i==t for i,t in enumerate(p)) or p in seen:continue
        seen.add(p);yield {f:fam[j] for f,j in zip(fam,p)}

def shuffled(rows,mapping):
    by={(q['family_id'],q['i'],q['j'],q['frame']):q['first_token_id'] for q in rows}
    return [by[mapping.get(q['family_id'],q['family_id']),q['i'],q['j'],q['frame']] for q in rows]

def prepare(rows,edges):
    ix={q['case_id']:i for i,q in enumerate(rows)}
    left=np.array([ix[e['ids'][0]] for e in edges]);right=np.array([ix[e['ids'][1]] for e in edges])
    eix={(e['family'],e['genus_index'],e['frame']):i for i,e in enumerate(edges)}
    own=np.array([[eix[e['family'],e['genus_index'],w] for w in (0,1)] for e in edges])
    peer=np.array([[eix[e['family'],1-e['genus_index'],w] for w in (0,1)] for e in edges])
    tr=np.array([i for i,e in enumerate(edges) if e['stage']=='discovery' and e['frame'] in (2,3)])
    held=np.array([i for i,e in enumerate(edges) if e['is_held']])
    assert len(tr)==96 and len(held)==192
    return left,right,own,peer,tr,held

def forecast(center,raw_delta,index,full):
    l,r,oi,pi,train,held=index
    C=center[r]-center[l];R=raw_delta-C
    def donor(indices,sel,field):
        return .5*(field[indices[sel,0]]+field[indices[sel,1]])
    fit={};out={}
    for n,k in [('own',oi),('peer',pi)]:
        V=donor(k,train,R)
        xy=np.einsum('ij,ij->',V,R[train]);xx=np.einsum('ij,ij->',V,V)
        assert xx>0
        fit[n]=float(np.clip(xy/xx,0,1.5))
    zero=np.zeros(R.shape[1],dtype='f8')
    for i in held:
        v=donor(oi,i,R);z=donor(pi,i,R);o=fit['own']*v;p=fit['peer']*z
        if full:
            out[int(i)]=dict(own=score(R[i],o),peer=score(R[i],p),zero=score(R[i],zero),
                 own_raw=score(R[i],v),peer_raw=score(R[i],z),mean_only=score(raw_delta[i],C[i]),
                 total_own=score(raw_delta[i],C[i]+o),total_peer=score(raw_delta[i],C[i]+p),
                 mean_transfer_own=score(C[i],donor(oi,i,C)),mean_transfer_peer=score(C[i],donor(pi,i,C)),
                 mean_transfer_zero=score(C[i],zero))
        else:
            def loss(d):return float(np.sqrt(np.mean(d*d)))
            out[int(i)]=dict(own=loss(R[i]-o),peer=loss(R[i]-p),mean_only=loss(R[i]))
    return fit,out

def run(plan):
    with threadpool_limits(limits=3):
        t=time.monotonic();print('1/23 验证已有题号、单元与父档，CPU',flush=True)
        parent_files=read(OUT/'history.json')['parents'][PARENT.name]['files']
        assert all(file_sha(PARENT/n)==parent_files[n] for n in FILES)
        source=lines(PARENT/'case_results.jsonl');lookup={q['case_id']:q for q in source}
        shutil.copyfile(PARENT/'native.npz',OUT/'native.npz')
        with np.load(OUT/'native.npz') as f:
            ids=f['ids'].tolist();a=bits(f['a'])
        rows=[lookup[k] for k in ids];assert len(rows)==1152
        assert all(q['generated_ids'][0]==q['first_token_id'] for q in rows)
        edges=lines(PARENT/'pairs.jsonl');ix=prepare(rows,edges)
        l,r,own,peer,tr,held=ix;raw=a[r].astype('f8')-a[l];labels=[q['first_token_id'] for q in rows]
        parent=read(PARENT/'conclusion.json')
        fits={};results={};pseudo={};assignments=[];meta=[]
        for step,mode in enumerate(['frame','word','genuine']+['shuffle']*19,2):
            if mode=='shuffle':
                if not assignments: perms=iter(block_permutations(rows))
                perm=next(perms);local=shuffled(rows,perm)
                assert all(Counter(t for t,q in zip(labels,rows) if q['frame']==w and q['stage']=='discovery')==
                    Counter(t for t,q in zip(local,rows) if q['frame']==w and q['stage']=='discovery') for w in range(6))
                assignments.append(perm);name='shuffle'+str(len(assignments))
            else:local=labels;name=mode
            center,bank,info=estimate(a,rows,local,mode,mode=='genuine')
            f,pred=forecast(center,raw,ix,mode!='shuffle')
            fits[name]=f
            if mode=='shuffle':pseudo[name]=pred
            else:results[name]=pred
            if mode=='genuine':
                meta=info;keys=sorted(bank)
                np.savez_compressed(OUT/'held-means.npz',keys=keys,means=np.stack([bank[k] for k in keys]))
            del center,bank
            elapsed=time.monotonic()-t;print(f'{step}/23 {name} 已完成，已用 {elapsed:.1f}s，预计剩余 {elapsed*(23-step)/step:.1f}s',flush=True)
        save(OUT/'fit.json',dict(coefficients=fits,shuffles=assignments))
        write_lines(OUT/'case_results.jsonl',[q|dict(mean=meta[i]) for i,q in enumerate(rows)])
        selected=[]
        for i in held:
            e=edges[i];parent_score=e['scores'];g=results['genuine'][i];f=results['frame'][i]
            for old,new in [('own_scaled','own'),('peer_scaled','peer'),('zero','zero')]:
                assert abs(parent_score[old]['rmse']-f[new]['rmse'])<1e-10
            occ=[i,*own[i],*peer[i]]
            ids10=[j for edge in occ for j in (l[edge],r[edge])]
            support=Counter(meta[j]['level'] for j in ids10)
            record={k:v for k,v in e.items() if k!='scores'}
            selected.append(record|dict(support=dict(support),all_exact=support['exact']==10,
                scores=g,frame_scores=f,word_scores=results['word'][i],
                raw_parent_gap=parent_score['peer_scaled']['rmse']-parent_score['own_scaled']['rmse'],
                pseudo={name:p[i] for name,p in pseudo.items()}))
        write_lines(OUT/'residual-edges.jsonl',selected)
        from colour_residual_evaluate import evaluate
        save(OUT/'conclusion.json',evaluate(selected,meta,rows,parent))
