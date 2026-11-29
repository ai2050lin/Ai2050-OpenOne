"""Freeze discovery rankings and disjoint variance-matched controls, then score."""
from pathlib import Path
import shutil
import time
import numpy as np
from threadpoolctl import threadpool_limits
from colour_unit_gain import OUT,RAW,CONDITIONAL,FILES,read,save,file_sha
from colour_unit_community import lines,write_lines
from colour_community_fields import bits
from colour_residual_fit import estimate
from colour_gain_evaluate import evaluate

WIDTH=17408
BUDGET=(1,4,16,32)

def matching(top,variance,rng=None):
    # The candidate with the fewest plausible peers can legitimately have no match.
    available=np.ones(WIDTH,dtype=bool);available[top]=False
    logv=np.log(np.maximum(variance,np.finfo(float).tiny))
    pairs=[]
    for j in top:
        distance=np.abs(logv-logv[j])
        choices=np.flatnonzero(available & (distance<=np.log(1.25)))
        if len(choices):
            other=int(choices[np.argmin(distance[choices])] if rng is None else rng.choice(choices))
            available[other]=False;pairs.append([int(j),other])
    return pairs

def select(gain,target):
    variance=target.var(axis=0)
    avg=gain.mean(axis=0);rank=np.argsort(-avg,kind='stable')
    vrank=np.argsort(-variance,kind='stable')
    rng=np.random.default_rng(3236)
    groups={}
    for k in BUDGET:
        top=rank[:k];random=[rng.choice(WIDTH,k,replace=False).tolist() for _ in range(128)]
        groups[str(k)]=dict(top=top.tolist(),variance=vrank[:k].tolist(),nearest=matching(top,variance),
            matched=[matching(top,variance,rng) for _ in range(128)],random=random)
    return groups,avg,variance

def fields(cases,native,ids,stage):
    ix=[i for i,k in enumerate(ids) if cases[k]['stage']==stage]
    rows=[cases[ids[i]] for i in ix];a=bits(native[ix]).astype('f8')
    if stage=='discovery':
        mu,_,info=estimate(a,rows,[q['first_token_id'] for q in rows],'genuine',True)
        assert all(m==q['mean'] for m,q in zip(info,rows))
    else:
        with np.load(CONDITIONAL/'held-means.npz') as z:bank=dict(zip(z['keys'].tolist(),z['means']))
        mu=np.stack([bank[q['mean']['key']] for q in rows])
    return {q['case_id']:i for i,q in enumerate(rows)},dict(raw=a,residual=a-mu)

def comparisons(edges,stage,indices,table,field,coeff):
    lookup={(e['family'],e['genus_index'],e['frame']):[indices[k] for k in e['ids']] for e in edges if e['stage']==stage}
    vec=table[field]
    def delta(f,g,w):
        l,r=lookup[f,g,w];return vec[r]-vec[l]
    chosen=[e for e in edges if e['stage']==stage and e['frame'] in ((4,5) if stage=='discovery' else (2,3,4,5))]
    targets=[];owns=[];peers=[]
    for e in chosen:
        f,g,w=e['family'],e['genus_index'],e['frame']
        targets.append(delta(f,g,w))
        owns.append(.5*coeff['own']*(delta(f,g,0)+delta(f,g,1)))
        peers.append(.5*coeff['peer']*(delta(f,1-g,0)+delta(f,1-g,1)))
    return chosen,*(np.stack(v) for v in (targets,owns,peers))

def run():
    started=time.monotonic()
    def progress(n,label):
        t=time.monotonic()-started
        print(f'{n}/7 {label}，已用 {t:.1f}s，预计剩余 {t*(7-n)/n:.1f}s，CPU',flush=True)
    with threadpool_limits(limits=3):
        parents=read(OUT/'history.json')['parents']
        for folder,files in FILES.items():
            assert all(file_sha(folder/n)==parents[folder.name]['files'][n] for n in files)
        progress(1,'已核对两份档案与原值哈希')
        qs=lines(CONDITIONAL/'case_results.jsonl');cases={q['case_id']:q for q in qs}
        edges=lines(RAW/'pairs.jsonl')
        with np.load(CONDITIONAL/'native.npz') as z:ids=z['ids'].tolist();native=z['a']
        assert len(ids)==len(cases)==1152 and native.shape==(1152,WIDTH)
        assert file_sha(RAW/'native.npz')==file_sha(CONDITIONAL/'native.npz')
        coeff=dict(raw={k:v['coefficient'] for k,v in read(RAW/'fit.json').items()},residual=read(CONDITIONAL/'fit.json')['coefficients']['genuine'])
        ix,planes=fields(cases,native,ids,'discovery');selection={};arrays={}
        for field in coeff:
            ds,t,o,p=comparisons(edges,'discovery',ix,planes,field,coeff[field]);assert len(ds)==96
            groups,mean,var=select((t-p)**2-(t-o)**2,t)
            selection[field]=groups
            arrays[field+'_discovery_mean']=mean;arrays[field+'_discovery_variance']=var
        save(OUT/'frozen-units.json',dict(coefficients=coeff,groups=selection,discovery_edges=[e['id'] for e in ds]))
        sha=file_sha(OUT/'frozen-units.json');progress(2,'已冻结两个名单和全部对照 '+sha[:12])
        del ix,planes,ds,t,o,p
        ix,planes=fields(cases,native,ids,'confirm')
        parent={e['id']:e for e in lines(CONDITIONAL/'residual-edges.jsonl')}
        records={};result={}
        for n,field in enumerate(coeff):
            part,t,o,p=comparisons(edges,'confirm',ix,planes,field,coeff[field])
            assert len(part)==192 and len({e['family'] for e in part})==24
            own_mse=((t-o)**2).mean(1);peer_mse=((t-p)**2).mean(1)
            gain=(t-p)**2-(t-o)**2
            for i,e in enumerate(part):
                old=parent[e['id']]['scores' if field=='residual' else 'frame_scores']
                assert abs(np.sqrt(own_mse[i])-old['own']['rmse'])<1e-10 and abs(np.sqrt(peer_mse[i])-old['peer']['rmse'])<1e-10
                r=records.setdefault(e['id'],{k:parent[e['id']][k] for k in ('id','ids','names','family','frame','outputs','references','all_exact','changes','strict_match','support')})
                r[field]=dict(total=float(gain[i].sum()),own_rmse=float(np.sqrt(own_mse[i])),peer_rmse=float(np.sqrt(peer_mse[i])),
                    positive=float(np.maximum(gain[i],0).sum()),negative=float(np.minimum(gain[i],0).sum()))
                for k in BUDGET:
                    s=selection[field][str(k)]['top']
                    r[field][str(k)]=float(gain[i,s].sum())
                for tag,j in [('min',int(np.argmin(gain[i]))),('max',int(np.argmax(gain[i]))),('worst_own',int(np.argmax(abs(o[i]-t[i]))))]:
                    r[field][tag]=dict(unit=j,target=float(t[i,j]),own=float(o[i,j]),peer=float(p[i,j]),gain=float(gain[i,j]))
            result[field],more=evaluate(part,gain,selection[field],parent,own_mse,peer_mse)
            arrays.update({field+'_'+k:v for k,v in more.items()})
            progress(3+n,'已核验留出 '+field)
        np.savez_compressed(OUT/'unit-summary.npz',**arrays)
        write_lines(OUT/'edge-results.jsonl',list(records.values()))
        parent_gates=read(CONDITIONAL/'conclusion.json')
        save(OUT/'conclusion.json',dict(fields=result,frozen_sha256=sha,older_rmse_gap=parent_gates['gap'],
            concentration=all(r['concentration'] for r in result.values()),remainder=all(r['remainder'] for r in result.values()),
            beyond_variance=all(r['beyond_variance'] for r in result.values()),strict_edges=4,strict_families=1,eligible_physical=0))
        progress(5,'逐题全部单元收益核算完毕')
        for name in ('native.npz','case_results.jsonl','lookup.json'):
            shutil.copyfile(CONDITIONAL/name,OUT/name)
        progress(6,'原题、索引和原生数值已关联')
        assert file_sha(OUT/'frozen-units.json')==sha
        progress(7,'本地评分结束')
