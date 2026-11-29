"""Recompute blind donor selection from persisted probability inputs and build 3D."""
from pathlib import Path
import json
import hashlib
import numpy as np
import torch
from scipy.special import logsumexp
from scipy.spatial.distance import jensenshannon
from tokenizers import Tokenizer
from colour_community_fields import MODEL,bits
from colour_factor_view import PAGE,pack
from colour_unit_community import lines
from flower_prewrite_donor import CAND,OUT,PARENT,read,save,file_sha

METHODS=('nearest','farthest','genus','uniform')

def review():
    torch.set_num_threads(4)
    cases={q['case_id']:q for q in lines(OUT/'case_results.jsonl')}
    scores={r['case_id']:r for r in lines(OUT/'donor-scores.jsonl')}
    seals=read(OUT/'forecast-identity.json')
    assert seals['selections']==file_sha(OUT/'selections.json') and seals['states']==file_sha(OUT/'predictions.npz')
    with np.load(OUT/'native-endpoints.npz',allow_pickle=False) as z:
        ids=z['ids'].tolist();raw=z['post'];y=z['y']
    ix={k:i for i,k in enumerate(ids)}
    u=bits(y).astype('f8')-bits(raw).astype('f8')
    with np.load(OUT/'predictions.npz',allow_pickle=False) as z:
        ordered=z['ids'].tolist();states=z['states'];corr=z['correction']
    px={k:i for i,k in enumerate(ordered)}
    pre={}
    for shard in sorted(OUT.glob('pre-logits-*.npz')):
        with np.load(shard,allow_pickle=False) as z:
            for k,row in zip(z['ids'].tolist(),z['logits']):
                assert k not in pre;pre[k]=row
    assert len(pre)==576 and set(pre)=={k for k,q in cases.items() if q['stage']=='confirm'}
    def distribution(k):
        x=bits(pre[k]).astype('f8')
        return np.exp(x-logsumexp(x))
    old=read(PARENT/'conclusion.json')
    cached={};error=0.;loss_error=0.
    for k,r in scores.items():
        target=distribution(k);ds={};means={}
        for a in CAND:
            two=tuple(r['donors'][a]);assert all(cases[v]['noun']!=cases[k]['noun'] and cases[v]['family_id']==r['family'] for v in two)
            if two not in cached:cached[two]=(distribution(two[0])+distribution(two[1]))*.5
            ds[a]=float(jensenshannon(target,cached[two]))
            error=max(error,abs(ds[a]-r['dist'][a]))
            means[a]=u[[ix[v] for v in two]].mean(0)
        rule=lambda a:hashlib.sha256((k+'|'+r['donors'][a][0]).encode()).hexdigest()
        near=min(CAND,key=lambda a:(ds[a],rule(a)));far=min(CAND,key=lambda a:(-ds[a],rule(a)))
        assert (near,far)==(r['near'],r['far']) and r['target_pre_top']==int(target.argmax())
        reference=u[ix[k]]
        for m,(a,estimate) in enumerate(zip(METHODS,(means[near],means[far],means['genus'],sum(means.values())/3))):
            update=estimate+corr[r['frame']]
            output=torch.from_numpy(bits(raw[ix[k]]).astype('f8')+update).bfloat16().view(torch.uint16).numpy()
            assert np.array_equal(output,states[px[k],m])
            loss_error=max(loss_error,abs(np.sqrt(np.mean((reference-update)**2))-r['scores'][a]['rmse']))
    assert error<1e-8 and loss_error<1e-9 and len(scores)==384
    c=read(OUT/'conclusion.json')
    for a in ('genus','same','pre'):
        assert abs(old['totals'][a]['kl']-c['totals'][a]['kl'])<1e-10
    different=[r for r in scores.values() if r['near']!='genus']
    criterion=lambda r:r['scores']['nearest']['kl']-r['scores']['genus']['kl']
    pool=different or list(scores.values())
    selected=[max(pool,key=criterion)['case_id'],min(pool,key=criterion)['case_id'],min(scores.values(),key=lambda r:r['gap'])['case_id'],
              next(k for k,q in cases.items() if q['stage']=='discovery'),next(k for k,q in cases.items() if q['stage']=='confirm' and q['frame']==0)]
    for flag in ('wrong','changed','ties'):selected.extend([k for k,r in scores.items() if r[flag]][:1])
    probes=[]
    for k in dict.fromkeys(selected):
        q=cases[k];i=ix[k];j=int(np.argmax(abs(u[i])))
        p=dict(case=k,name=q['noun'],unit=j,native=[float(bits(raw[i])[j]),float(bits(y[i])[j])],output=q['output'],token=[q['position'],q['input_token']],values=[],parts=[])
        if k in scores:
            p['values']=bits(states[px[k]])[:,j].tolist()
            p['parts']=[[float(u[ix[v],j]) for v in scores[k]['donors'][a]] for a in CAND]
        probes.append(p)
    save(OUT/'validation.json',dict(cases=len(cases),pre_logit_vectors=len(pre),js_distances=384*3,max_js_error=error,verified_vectors=384*4,max_rmse_error=loss_error))
    save(OUT/'view-check.json',dict(probes=probes))
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    words={i for r in scores.values() for s in r['scores'].values() for i in s['top_ids']}
    words.update(r['token'] for r in scores.values());words.update(r['target_pre_top'] for r in scores.values())
    words={i:tok.decode([i],skip_special_tokens=False) for i in words};save(OUT/'words.json',words)
    qs={k:dict(name=q['noun'],frame=q['frame'],prompt=q['prompt'],output=q['output'],token=q['first_token_id'],expected=q['expected'],missing=q['missing_donor'],
               spans=[[j,q['input_ids'][j]] for j in q['g_positions']+q['e_positions']+[q['position']]]) for k,q in cases.items()}
    def encode(x):return json.dumps(x,ensure_ascii=False,separators=(',',':')).replace('<',chr(92)+'u003c')
    for part in range(2):
        d={k:pack(states[px[k]].tobytes()) for k in ordered[192*part:192*(part+1)]}
        (OUT/f'prediction-fields-{part}.js').write_text('const predict'+str(part)+'='+encode(d)+';',encoding='utf8')
    native={k:pack(np.concatenate([raw[i],y[i]]).tobytes()) for i,k in enumerate(ids)}
    here=Path(__file__).parent;events=(here/'epithet_pair_view.html').read_text('utf8');events=events[events.index('plot.onpointerdown'):events.index("el('query').value=decodeURIComponent")]
    css=(here/'colour_factor_view.html').read_text('utf8').split('<style>',1)[1].split('</style>',1)[0]
    page=(here/'flower_donor_view.html').read_text('utf8').replace('/*STYLE*/',css).replace('/*EVENTS*/',events)
    for name,value in [('CASES',qs),('NATIVE',native),('SCORES',scores),('WORDS',words),('ARMS',METHODS)]:
        page=page.replace('/*'+name+'*/',encode(value))
    (OUT/PAGE).write_text(page,encoding='utf8')
    print('Verified JS distances, donor rankings, writes and all 1536 states; 3D complete.',flush=True)

if __name__=='__main__':review()
