"""Rebuild forecasts and review the native single-question evidence."""
import json
from pathlib import Path
import numpy as np
import torch
from scipy.special import logsumexp
from tokenizers import Tokenizer
from colour_community_fields import bits,MODEL
from colour_factor_view import pack,PAGE
from colour_unit_community import lines
from species_write_transfer import ARMS,OUT,PARENT,read,save


def review():
    torch.set_num_threads(4)
    cases={q['case_id']:q for q in lines(OUT/'case_results.jsonl')}
    scores={r['case_id']:r for r in lines(OUT/'endpoint-scores.jsonl')}
    with np.load(OUT/'native-endpoints.npz',allow_pickle=False) as n:
        ids=n['ids'].tolist();post=n['post'];y=n['y']
    with np.load(OUT/'predictions.npz',allow_pickle=False) as z:
        predicted=z['states'];stored_means=z['means'];pk=z['ids'].tolist()
    ix={k:i for i,k in enumerate(ids)};out_ix={k:i for i,k in enumerate(pk)}
    actual=bits(y).astype('f8')-bits(post).astype('f8')
    discovery=[[ix[k] for k,q in cases.items() if q['stage']=='discovery' and q['frame']==f] for f in range(6)]
    assert all(len(group)==96 for group in discovery)
    # First average within each family, then across families.
    means=[]
    for group in discovery:
        families={}
        for i in group:families.setdefault(cases[ids[i]]['family_id'],[]).append(actual[i])
        assert len(families)==24 and all(len(v)==4 for v in families.values())
        means.append(np.mean([np.mean(v,0) for v in families.values()],0))
    means=np.asarray(means);assert np.max(abs(means-stored_means))<1e-12
    by={(q['family_id'],q['i'],q['j'],q['frame']):k for k,q in cases.items()}
    max_rmse=0.
    for k,r in scores.items():
        i,j,f,row=r['i'],r['j'],r['frame'],ix[k]
        correction=means[f]-(means[0]+means[1])/2
        for a,arm in enumerate(ARMS):
            if a<4:
                g=1-i if a in (2,3) else i
                e=1-j if a in (1,3) else j
                donor=[by[r['family'],g,e,m] for m in (0,1)]
                assert donor==r['donors'][arm]
                u=(actual[ix[donor[0]]]+actual[ix[donor[1]]])/2+correction
            else:
                u=means[f] if a==4 else np.zeros(5120)
            check=torch.from_numpy(bits(post[row]).astype('f8')+u).bfloat16().view(torch.uint16).numpy()
            assert np.array_equal(check,predicted[out_ix[k],a])
            max_rmse=max(max_rmse,abs(np.linalg.norm(u-actual[row])/np.sqrt(5120)-r['scores'][arm]['rmse']))
    assert max_rmse<1e-10
    seen=set();max_p=0.
    for folder,pattern in ((PARENT,'reference-logits-*.npz'),(OUT,'new-reference-*.npz')):
        for shard in sorted(folder.glob(pattern)):
            with np.load(shard,allow_pickle=False) as z:
                for k,raw in zip(z['ids'].tolist(),z['logits']):
                    assert k not in seen;seen.add(k)
                    x=bits(raw).astype('f8');t=cases[k]['first_token_id'];r=scores[k]['reference']
                    assert r['top']==int(x.argmax()) and r['rank']==1+np.sum(x>x[t])
                    max_p=max(max_p,abs(r['probability']-np.exp(x[t]-logsumexp(x))))
    assert seen==set(scores) and max_p<1e-10
    c=read(OUT/'conclusion.json')
    for a in ARMS:
        assert abs(np.mean([r['scores'][a]['kl'] for r in scores.values()])-c['totals'][a]['kl'])<1e-10
    chosen=[max(scores.values(),key=lambda r:r['scores']['same']['kl']-r['scores']['genus']['kl'])['case_id'],
            max(scores.values(),key=lambda r:r['scores']['genus']['kl']-r['scores']['same']['kl'])['case_id'],
            next(k for k,r in scores.items() if r['wrong']),next(k for k in cases if cases[k]['stage']=='discovery'),
            next(k for k in cases if cases[k]['stage']=='confirm' and cases[k]['frame']==0)]
    for key in ('changed','ties'):
        chosen.extend([k for k,r in scores.items() if r[key]][:1])
    probes=[]
    for k in dict.fromkeys(chosen):
        q=cases[k];i=ix[k];j=int(np.argmax(abs(actual[i])))
        probes.append(dict(case=k,name=q['noun'],unit=j,native=[float(bits(post[i])[j]),float(bits(y[i])[j])],output=q['output'],
                           token=[q['position'],q['input_token']],values=bits(predicted[out_ix[k]])[:,j].tolist() if k in scores else []))
    save(OUT/'view-check.json',dict(probes=probes))
    save(OUT/'validation.json',dict(cases=len(ids),verified_states=384*6,checked_logits=len(seen),max_probability_error=max_p,
                                    rmse_max_error=max_rmse))
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    words={i:tok.decode([i],skip_special_tokens=False) for r in scores.values() for a in ARMS for i in r['scores'][a]['top_ids']}
    save(OUT/'words.json',words)
    qs={k:dict(name=q['noun'],prompt=q['prompt'],output=q['output'],token=q['first_token_id'],frame=q['frame'],expected=q['expected'],
               spans=[[j,q['input_ids'][j]] for j in q['g_positions']+q['e_positions']+[q['position']]],missing=q['missing_endpoint_forecast']) for k,q in cases.items()}
    def encode(v):
        return json.dumps(v,ensure_ascii=False,separators=(',',':')).replace('<',chr(92)+'u003c')
    for part in (0,1):
        bank={k:pack(predicted[out_ix[k]].tobytes()) for k in pk[part*192:(part+1)*192]}
        (OUT/f'prediction-fields-{part}.js').write_text('const predict'+str(part)+'='+encode(bank)+';',encoding='utf8')
    bank={k:pack(np.concatenate([post[i],y[i]]).tobytes()) for i,k in enumerate(ids)}
    here=Path(__file__).parent;events=(here/'epithet_pair_view.html').read_text('utf8')
    events=events[events.index('plot.onpointerdown'):events.index("el('query').value=decodeURIComponent")]
    css=(here/'colour_factor_view.html').read_text('utf8').split('<style>',1)[1].split('</style>',1)[0]
    page=(here/'species_write_view.html').read_text('utf8').replace('/*STYLE*/',css).replace('/*EVENTS*/',events)
    for key,value in [('CASES',qs),('NATIVE',bank),('SCORES',scores),('WORDS',words),('ARMS',ARMS)]:
        page=page.replace('/*'+key+'*/',encode(value))
    (OUT/PAGE).write_text(page,encoding='utf8')
    print('Independently checked all 2304 forecasts, 384 references, family averages and generated 3D.',flush=True)

if __name__=='__main__':review()
