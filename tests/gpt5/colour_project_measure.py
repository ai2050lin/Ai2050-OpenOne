"""Project fixed forecast errors and compare their exact group/complement geometry."""
import shutil
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from colour_write_gain import OUT,RAW,CONDITIONAL,PRIOR,FILES,read,save,file_sha
from colour_unit_community import lines,write_lines
from colour_gain_measure import fields
from colour_project_boundary import weights,measure
from colour_project_score import summarize

def norm2(v):return np.einsum('ij,ij->i',v,v)

def run(plan):
    start=time.monotonic()
    def step(n,label):
        elapsed=time.monotonic()-start
        print(f'{n}/8 {label}，已用 {elapsed:.1f}s，预计剩余 {elapsed*(8-n)/max(n,1):.1f}s，CPU',flush=True)
    torch.set_num_threads(6)
    with threadpool_limits(limits=6):
        step(0,'校验开放材料及模型权重')
        h=read(OUT/'history.json')['parents']
        for d,files in FILES.items():assert all(file_sha(d/n)==h[d.name]['files'][n] for n in files)
        assert file_sha(OUT/'frozen-units.json')==plan['analysis']['selection']['frozen_units']
        w,identity=weights(plan);save(OUT/'weight-identity.json',identity);step(1,'快照与 B39 下投影身份已核对')
        cases={q['case_id']:q for q in lines(PRIOR/'case_results.jsonl')}
        with np.load(PRIOR/'native.npz') as z:ids=z['ids'].tolist();native=z['a']
        assert len(cases)==len(ids)==1152
        per,boundary=measure(cases,ids,native,w);write_lines(OUT/'boundary.jsonl',per);save(OUT/'boundary.json',boundary)
        step(2,'核对1152个原题写入前后残差')
        ix,state=fields(cases,native,ids,'confirm')
        all_pairs=lines(RAW/'pairs.jsonl')
        pairs=[e for e in all_pairs if e['stage']=='confirm'];assert len(pairs)==288
        held=[e for e in pairs if e['is_held']];assert len(held)==192
        eix={(e['family'],e['genus_index'],e['frame']):i for i,e in enumerate(pairs)}
        lookup={e['id']:i for i,e in enumerate(pairs)}
        target=[lookup[e['id']] for e in held]
        def donor(e,own):
            g=e['genus_index'] if own else 1-e['genus_index']
            return [eix[e['family'],g,j] for j in (0,1)]
        oi=np.array([donor(e,True) for e in held]);pi=np.array([donor(e,False) for e in held])
        l,r=np.array([[ix[k] for k in e['ids']] for e in pairs]).T
        selection=read(OUT/'frozen-units.json');diag=np.einsum('ji,ji->i',w,w)
        results={};archive={'ids':[e['id'] for e in pairs]};controls_data={}
        meta={e['id']:e for e in lines(CONDITIONAL/'residual-edges.jsonl')}
        parent={e['id']:e for e in lines(PRIOR/'edge-results.jsonl')}
        records=[{k:meta[e['id']][k] for k in ('id','ids','family','names','frame','references','outputs','changes','all_exact','strict_match')} for e in held]
        for n,f in enumerate(('raw','residual')):
            sel=selection['groups'][f]['32'];idx=sel['top'];c=selection['coefficients'][f]
            x=state[f][r]-state[f][l];z=x@w.T;zs=x[:,idx]@w[:,idx].T
            archive[f+'_all']=z;archive[f+'_small']=zs
            def make_errors(v):
                t=v[target]
                return dict(own=t-c['own']*v[oi].mean(1),peer=t-c['peer']*v[pi].mean(1),zero=t)
            e=make_errors(x);y=make_errors(z);ys=make_errors(zs)
            dual={key:y[key]@w for key in ('own','peer')}
            arms={}
            for key in e:
                er=e[key];whole=y[key];small=ys[key];rest=whole-small
                arms[key]=dict(units=norm2(er),diagonal=np.square(er)@diag,total=norm2(whole),top=norm2(small),
                    rest=norm2(rest),cross=2*np.einsum('ij,ij->i',small,rest))
                assert np.allclose(arms[key]['total'],arms[key]['top']+arms[key]['rest']+arms[key]['cross'],rtol=1e-11,atol=1e-8)
            step(3+2*n,f+' 完整写入与交叉项已计算')
            # For any equal-budget set, e_S^T (W^T W e)_S equals group energy plus half the cross-term.
            def control(indices):
                stats=[]
                for key in ('own','peer'):
                    es=np.ascontiguousarray(e[key][:,indices]);ws=w[:,indices]
                    small=norm2(es@(np.linalg.cholesky(ws.T@ws)))
                    sym=np.einsum('ij,ij->i',es,dual[key][:,indices]);cross=2*(sym-small)
                    stats.append(np.stack([small,arms[key]['total']-small-cross,cross,sym]))
                return np.stack(stats)
            cont=np.stack([control(g) for g in [idx,sel['variance'],*sel['random']]])
            controls_data[f]=cont
            for j,key in enumerate(('own','peer')):
                for pos,name in enumerate(('top','rest','cross')):
                    assert np.allclose(cont[0,j,pos],arms[key][name],atol=1e-8,rtol=1e-8)
            diff=cont[:,1,3]-cont[:,0,3]
            sets=dict(variance=diff[1],random=diff[2:])
            results[f],gains=summarize(held,arms,sets,meta)
            for j,rec in enumerate(records):
                assert abs(gains['units'][j]-parent[rec['id']][f]['total'])<1e-6
                rec[f]=dict(arms={name:{k:float(v[j]) for k,v in data.items()} for name,data in arms.items()},
                    gain={k:float(v[j]) for k,v in gains.items()})
            step(4+2*n,f+' 方差与128套随机对照已核对')
        np.savez_compressed(OUT/'write-fields.npz',**archive)
        np.savez_compressed(OUT/'control-energies.npz',**controls_data,edge_ids=[e['id'] for e in held],
            controls=['top','variance',*['random'+str(i) for i in range(128)]],arms=['own','peer'],terms=['small','rest','cross','symmetric'])
        write_lines(OUT/'write-edges.jsonl',records);step(7,'逐题能量与写入坐标已保存')
        save(OUT/'conclusion.json',dict(fields=results,boundary=boundary,primary=all(v['primary'] for v in results.values()),
            remainder=all(v['remainder'] for v in results.values()),majority=all(v['majority'] for v in results.values()),strict_edges=4,strict_families=1,eligible_physical=0))
        shutil.copyfile(PRIOR/'case_results.jsonl',OUT/'case_results.jsonl');shutil.copyfile(PRIOR/'lookup.json',OUT/'lookup.json')
        step(8,'完成写入空间的留出检验')
