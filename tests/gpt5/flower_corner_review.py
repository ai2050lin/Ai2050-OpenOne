"""Independent numerical checks and portable 3D corner reconstruction."""
from pathlib import Path
import json
import numpy as np
import torch
from tokenizers import Tokenizer
from colour_community_fields import MODEL,bits
from colour_factor_view import PAGE,pack
from colour_unit_community import lines
from flower_missing_corner import OUT,PARENT,NEW,SIGNS,read,save


def review():
    torch.set_num_threads(4)
    cases={r['case_id']:r for r in lines(OUT/'case_results.jsonl')}
    scores={r['case_id']:r for r in lines(OUT/'corner-scores.jsonl')}
    with np.load(OUT/'native-endpoints.npz',allow_pickle=False) as z:
        ids=z['ids'].tolist();post=z['post'];y=z['y']
    with np.load(OUT/'predictions.npz',allow_pickle=False) as z:
        ordered=z['ids'].tolist();pred=z['states'];offset=z['correction']
    assert set(scores)==set(ordered) and len(ordered)==384
    ix={k:i for i,k in enumerate(ids)};pix={k:i for i,k in enumerate(ordered)}
    u=bits(y).astype('f8')-bits(post).astype('f8')
    means=np.stack([u[[ix[k] for k,q in cases.items() if q['stage']=='discovery' and q['frame']==f]].mean(0) for f in range(6)])
    assert np.max(abs(offset-(means-(means[0]+means[1])/2)))<1e-10
    calc_err=0.;sensitivity=read(OUT/'donor-sensitivity.json')
    for k,r in scores.items():
        q=cases[k];f=q['frame'];ind=np.asarray([[ix[v] for v in pair] for pair in r['donors']])
        assert [[(cases[v]['i'],cases[v]['j'],cases[v]['frame']) for v in two] for two in r['donors']]==[[(g,e,t) for t in (0,1)] for g,e in ((q['i'],1-q['j']),(1-q['i'],q['j']),(1-q['i'],1-q['j']))]
        assert all(cases[v]['family_id']==q['family_id'] and cases[v]['noun']!=q['noun'] for two in r['donors'] for v in two)
        pair=u[ind].mean(1);summed=pair.sum(0)
        for m,(a,neg) in enumerate(zip(NEW,(2,0,1))):
            predicted=summed-2*pair[neg]+offset[f]
            rounded=torch.from_numpy(bits(post[ix[k]]).astype('f8')+predicted).bfloat16().view(torch.uint16).numpy()
            assert np.array_equal(rounded,pred[pix[k],m])
            loss=np.linalg.norm(predicted-u[ix[k]])/np.sqrt(5120)
            calc_err=max(calc_err,abs(loss-r['scores'][a]['rmse']))
        drift=u[ind[:,1]]-u[ind[:,0]]
        cross=2*(drift[0]@drift[1]-drift[0]@drift[2]-drift[1]@drift[2])
        study=sensitivity["{}/{}/{}".format(q['family_id'],q['i'],q['j'])]
        assert abs(cross-study['cross'])<1e-7
    assert calc_err<1e-10
    c=read(OUT/'conclusion.json')
    fam=sorted({r['family'] for r in scores.values()})
    draws=np.random.default_rng(3240).integers(0,24,(10000,24))
    for m in ('kl','rmse','hit'):
        x=np.asarray([[np.mean([r['scores'][a][m] for r in scores.values() if r['family']==f]) for a in ('add','same')] for f in fam])
        chosen=x[draws].sum(1)
        dist=chosen[:,0]/chosen[:,1] if m!='hit' else (chosen[:,0]-chosen[:,1])/24
        assert np.allclose(np.percentile(dist,[2.5,97.5]),c['equivalence'][m]['ci'],rtol=0,atol=1e-12)
    delta=lambda r:r['scores']['add']['kl']-r['scores']['genus']['kl']
    targets=[max(scores.values(),key=delta)['case_id'],min(scores.values(),key=delta)['case_id'],
             next(k for k,r in scores.items() if r['wrong']),next(k for k in cases if cases[k]['stage']=='discovery'),
             next(k for k in cases if cases[k]['stage']=='confirm' and cases[k]['frame']==0)]
    for cond in ('ties','changed','misplaced_better'):
        targets.extend([k for k,r in scores.items() if r[cond]][:1])
    probes=[]
    for k in dict.fromkeys(targets):
        q=cases[k];i=ix[k];j=int(np.argmax(abs(u[i])))
        pr=dict(case=k,name=q['noun'],unit=j,native=[float(bits(post[i])[j]),float(bits(y[i])[j])],token=[q['position'],q['input_token']],output=q['output'],arms={})
        if k in scores:
            r=scores[k];du=np.asarray([[u[ix[v],j] for v in pair] for pair in r['donors']])
            for a,arm in enumerate(NEW):
                signed=np.asarray(SIGNS[a])*du.mean(1)
                pr['arms'][arm]=dict(terms=np.column_stack((du,signed)).tolist(),sum=[offset[q['frame'],j],float(signed.sum()+offset[q['frame'],j]),u[i,j]],
                                     pred=float(bits(pred[pix[k],a])[j]))
        probes.append(pr)
    save(OUT/'view-check.json',dict(probes=probes))
    save(OUT/'validation.json',dict(cases=len(ids),checked_states=384*3,checked_donor_ids=384*6,rmse_error=calc_err,
                                    sensitivity_taxa=len(sensitivity),equivalence_intervals=3))
    tok=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    words={i:tok.decode([i],skip_special_tokens=False) for r in scores.values() for s in r['scores'].values() for i in s['top_ids']}
    save(OUT/'words.json',words)
    qs={k:dict(name=q['noun'],frame=q['frame'],prompt=q['prompt'],output=q['output'],token=q['first_token_id'],expected=q['expected'],missing=q['missing_corner'],
               spans=[[j,q['input_ids'][j]] for j in q['g_positions']+q['e_positions']+[q['position']]]) for k,q in cases.items()}
    def encode(v):return json.dumps(v,ensure_ascii=False,separators=(',',':')).replace('<',chr(92)+'u003c')
    for part in (0,1):
        d={k:pack(pred[pix[k]].tobytes()) for k in ordered[192*part:192*(part+1)]}
        (OUT/f'prediction-fields-{part}.js').write_text('const predict'+str(part)+'='+encode(d)+';',encoding='utf8')
    native={k:pack(np.concatenate([post[i],y[i]]).tobytes()) for i,k in enumerate(ids)}
    here=Path(__file__).parent;events=(here/'epithet_pair_view.html').read_text('utf8')
    events=events[events.index('plot.onpointerdown'):events.index("el('query').value=decodeURIComponent")]
    css=(here/'colour_factor_view.html').read_text('utf8').split('<style>',1)[1].split('</style>',1)[0]
    page=(here/'flower_corner_view.html').read_text('utf8').replace('/*STYLE*/',css).replace('/*EVENTS*/',events)
    for name,val in [('CASES',qs),('NATIVE',native),('SCORES',scores),('WORDS',words),('ARMS',NEW),('SIGNS',SIGNS),('CORRECTION',offset.tolist())]:
        page=page.replace('/*'+name+'*/',encode(val))
    (OUT/PAGE).write_text(page,encoding='utf8')
    print('Verified donor identities, 1152 predicted vectors, intervals and shown terms.',flush=True)

if __name__=='__main__':review()
