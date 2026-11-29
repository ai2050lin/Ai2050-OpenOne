"""Recheck projected errors and residual endpoints, and render the portable replay."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from threadpoolctl import threadpool_limits
from colour_write_gain import OUT,RAW,PRIOR,CONDITIONAL,read,save
from colour_unit_community import lines
from colour_community_fields import MODEL,bits
from colour_factor_view import pack

PAGE='物品原值-3D.html'

def review():
    cases={q['case_id']:q for q in lines(OUT/'case_results.jsonl')}
    edges=lines(RAW/'pairs.jsonl')
    scored={e['id']:e for e in lines(OUT/'write-edges.jsonl')}
    by={(e['family'],e['genus_index'],e['frame']):e['id'] for e in edges}
    fit=read(OUT/'frozen-units.json')
    wmeta=read(OUT/'weight-identity.json')
    with safe_open(MODEL/wmeta['shard'],framework='pt',device='cpu') as handle:
        wt=handle.get_tensor(wmeta['tensor'])
        assert hashlib.sha256(memoryview(wt.view(torch.uint16).numpy()).cast('B')).hexdigest()==wmeta['tensor_sha256']
        coords=np.random.default_rng(3237).choice(5120,48,replace=False)
        w=wt[coords].to(torch.float64).numpy()
    with np.load(PRIOR/'native.npz') as z:a=bits(z['a']);ix={k:i for i,k in enumerate(z['ids'].tolist())}
    with np.load(CONDITIONAL/'held-means.npz') as z:mu=dict(zip(z['keys'].tolist(),z['means']))
    with np.load(OUT/'native-endpoints.npz') as z:
        ids=z['ids'].tolist();post=z['post'];y=z['y']
    assert len(ids)==len(ix)==1152 and all(ix[k]==i for i,k in enumerate(ids))
    boundary=lines(OUT/'boundary.jsonl');assert [r['case'] for r in boundary]==ids
    assert sum(r['equal'] for r in boundary)==read(OUT/'boundary.json')['equal']
    for i,k in enumerate(ids):
        val=np.linalg.norm(bits(y[i]).astype('f8')-bits(post[i]))
        assert abs(val-boundary[i]['observed_write_norm'])<1e-8
    with np.load(OUT/'write-fields.npz') as z:
        keys=z['ids'].tolist();table={f:dict(zip(keys,z[f])) for f in ('raw_all','raw_small','residual_all','residual_small')}
    peak=0.;energy_err=0.;rows=[];details={}
    for e in edges:
        eid=e['id'];f,g=e['family'],e['genus_index'];ends=e['ids']
        donors=[by[f,gen,d] for gen in (g,1-g) for d in (0,1)]
        row={k:e[k] for k in ('id','ids','names','frame','stage')}
        row.update(donors=donors,scores=None)
        if eid in table['raw_all']:
            l,r=ends;raw=a[ix[r]].astype('f8')-a[ix[l]]
            md=mu[cases[r]['mean']['key']]-mu[cases[l]['mean']['key']]
            for field,t in [('raw',raw),('residual',raw-md)]:
                subset=fit['groups'][field]['32']['top']
                for key,vv in [('all',w@t),('small',w[:,subset]@t[subset])]:
                    peak=max(peak,float(np.max(abs(table[field+'_'+key][eid][coords]-vv))))
        if eid in scored:
            row['scores']={field:scored[eid][field] for field in ('raw','residual')}
            for field in ('raw','residual'):
                coeff=fit['coefficients'][field]
                for i,arm in enumerate(('own','peer')):
                    mats=[]
                    for key in ('all','small'):
                        mat=table[field+'_'+key];actual=mat[eid]
                        pred=coeff[arm]*(mat[donors[2*i]]+mat[donors[2*i+1]])*.5
                        mats.append((actual,pred))
                    t,p=mats[0];s,sp=mats[1];err=t-p;small=s-sp;rest=err-small
                    # Recover the mixed term by polarization, independently of the inner product in scoring.
                    energies=dict(total=err@err,top=small@small,rest=rest@rest,cross=(err@err)-(small@small)-(rest@rest))
                    score=scored[eid][field]['arms'][arm]
                    energy_err=max(energy_err,max(abs(v-score[k]) for k,v in energies.items()))
                    j=int(np.argmax(abs(err)))
                    details[eid,field,arm]=dict(unit=j,values=[float(v[j]) for v in (t,p,err,small,rest,2*small*rest)])
        rows.append(row)
    assert peak<1e-8 and energy_err<1e-6
    out=read(OUT/'conclusion.json')
    corr={}
    for field in ('raw','residual'):
        for n in ('total','cross','top','rest'):
            v=np.mean([r[field]['gain'][n] for r in scored.values()])
            assert abs(v-out['fields'][field]['gain'][n]['mean'])<1e-7
        corr[field]=sum(e[field]['gain']['total']<0 for e in scored.values())
    worst=min(scored.values(),key=lambda e:e['residual']['gain']['total'])
    enhance=max(scored.values(),key=lambda e:e['residual']['gain']['cross'])
    strict=next(e for e in scored.values() if e['strict_match'])
    boundary_worst=out['boundary']['worst'];bw=next(e for e in edges if boundary_worst in e['ids'])
    discover=next(e for e in edges if e['stage']=='discovery' and not e['is_held'])
    probes=[]
    for e in (worst,enhance,strict,bw,discover):
        eid=e['id']
        if any(q['pair']==eid for q in probes):continue
        rec=next(r for r in rows if r['id']==eid);ref=eid in scored
        j=details[eid,'residual','own']['unit'] if ref else 23
        expected={}
        for field in ('raw','residual') if ref else ():
            expected[field]={}
            for i,arm in enumerate(('own','peer')):
                defs=[]
                for side in ('all','small'):
                    mat=table[field+'_'+side];d=rec['donors'][2*i:2*i+2]
                    defs.append((mat[eid][j],fit['coefficients'][field][arm]*(mat[d[0]][j]+mat[d[1]][j])/2))
                (t,p),(ts,ps)=defs;full=t-p;sm=ts-ps;rr=full-sm
                expected[field][arm]=[float(v) for v in (t,p,full,sm,rr,2*sm*rr)]
        ends=rec['ids']
        probes.append(dict(pair=eid,case=ends[1],name=rec['names'][1],unit=j,expected=expected,
            native=[[float(bits(post[ix[k]])[j]),float(bits(y[ix[k]])[j])] for k in ends],
            tokens=[[cases[k]['position'],cases[k]['input_token']] for k in ends],output=[cases[k]['output'] for k in ends]))
    save(OUT/'view-check.json',dict(probes=probes))
    save(OUT/'validation.json',dict(cases=len(ids),projected_pairs=len(keys),held=len(scored),checked_weight_rows=coords.tolist(),
        max_vector_error=peak,max_energy_error=energy_err,opposite=corr,worst=worst['id'],positive_cross=enhance['id']))
    encode=lambda v:json.dumps(v,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    # Native endpoints stay in the principal file. All projection payloads are packed losslessly.
    vectors={field:{k:pack(v.astype('<f8').tobytes()) for k,v in bank.items()} for field,bank in table.items()}
    (OUT/'write-vectors.js').write_text('const writeFields='+encode(vectors)+';',encoding='utf8')
    here=Path(__file__).parent
    base=(here/'epithet_pair_view.html').read_text('utf8');events=base[base.index('plot.onpointerdown'):base.index("el('query').value=decodeURIComponent")]
    css=(here/'colour_factor_view.html').read_text('utf8').split('<style>',1)[1].split('</style>',1)[0]
    html=(here/'colour_write_view.html').read_text('utf8').replace('/*STYLE*/',css).replace('/*EVENTS*/',events)
    compact={k:{f:q[f] for f in ('prompt','g_positions','e_positions','position','input_ids','output','first_token_id','expected','grade')} for k,q in cases.items()}
    buf={k:pack(np.concatenate((post[i],y[i])).astype('<u2').tobytes()) for i,k in enumerate(ids)}
    for name,val in [('ROWS',rows),('QS',compact),('NATIVE',buf),('SCALE',fit['coefficients'])]:
        html=html.replace('/*'+name+'*/',encode(val))
    (OUT/PAGE).write_text(html,encoding='utf8')
    print('Verified independent weight coordinates, paired error decompositions and native residuals.',flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=4):review()
