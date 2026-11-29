"""Independently recompute stored forecasts and verify reference logits before rendering."""
from pathlib import Path
import json
import numpy as np
import torch
from tokenizers import Tokenizer
from scipy.special import logsumexp
from colour_net_token import OUT, RAW, WORK, read, save
from colour_net_token_score import ARMS
from colour_community_fields import MODEL, bits
from colour_factor_view import pack, PAGE
from colour_unit_community import lines


def review():
    pairs=lines(RAW/'pairs.jsonl')
    cases={r['case_id']:r for r in lines(OUT/'case_results.jsonl')}
    edges={e['id']:e for e in lines(OUT/'token-edges.jsonl')}
    native=np.load(OUT/'native-endpoints.npz',allow_pickle=False)
    ix={s:i for i,s in enumerate(native['ids'].tolist())}
    post=bits(native['post']).astype('f8')
    y=bits(native['y']).astype('f8')
    delta=y-post
    slopes=read(RAW/'fit.json')
    frozen=np.load(OUT/'forecast-states.npz',allow_pickle=False)
    ix_pair={s:i for i,s in enumerate(frozen['ids'].tolist())}
    by={(e['family'],e['genus_index'],e['frame']):e['ids'] for e in pairs}
    scores=read(OUT/'conclusion.json')
    max_prob=0.
    observed=set()
    groups=read(WORK/'protocol.json')['analysis']['selection']['choices']
    max_lse=0.
    for shard in sorted(OUT.glob('reference-logits-*.npz')):
        with np.load(shard,allow_pickle=False) as z:
            for k,raw in zip(z['ids'].tolist(),z['logits']):
                assert k not in observed
                observed.add(k)
                a=bits(raw).astype('f8')
                q=cases[k]
                s=q['calibration']
                assert a.argmax()==s['top']
                max_lse=max(max_lse,abs(logsumexp(a)-s['original_z']),
                            max(abs(logsumexp(a[g])-v) for g,v in zip(groups,s['original_groups'])))
                t=q['first_token_id']
                er=next(e['reference_readout'] for e in edges.values() if e['ids'][1]==k)
                max_prob=max(max_prob,abs(np.exp(a[t]-logsumexp(a))-er['probability']))
                assert er['rank']==1+np.sum(a>a[t])
    assert observed=={e['ids'][1] for e in edges.values()} and max_prob<1e-10 and max_lse<1e-4
    rows=[]
    for r in pairs:
        small={k:r[k] for k in ('id','names','ids','stage','frame')}
        e=edges.get(r['id'])
        if e:
            left,right=map(ix.get,r['ids'])
            updates=[]
            for m,gen in [('own',r['genus_index']),('peer',1-r['genus_index'])]:
                donor=np.array([[ix[k] for k in by[r['family'],gen,f]] for f in (0,1)])
                avg=delta[donor[:,1]].mean(0)-delta[donor[:,0]].mean(0)
                updates.append(post[right]+delta[left]+avg*slopes[m]['coefficient'])
            updates.extend([post[right]+delta[left],post[right]])
            check=torch.from_numpy(np.stack(updates)).bfloat16().view(torch.uint16).numpy()
            small.update(scores=e['scores'],donors=e['donors'])
            small['_check']=check
        rows.append(small)
    states=frozen['states']
    for row in rows:
        if '_check' in row:
            assert np.array_equal(row.pop('_check'),states[ix_pair[row['id']]])
    assert len(edges)==192 and len(cases)==1152
    examples=[max(edges.values(),key=lambda e:e['scores']['own']['kl']-e['scores']['peer']['kl']),
              max(edges.values(),key=lambda e:e['scores']['peer']['kl']-e['scores']['own']['kl']),
              next(e for e in edges.values() if e['strict_match']),next(e for e in pairs if e['stage']=='discovery')]
    for condition in ('write_changed','wrong_external','ties'):
        ex=next((e for e in edges.values() if e[condition]),None)
        if ex:examples.append(ex)
    probes=[]
    for e in examples:
        if e['id'] in [p['pair'] for p in probes]:continue
        j=int(np.argmax(abs(y[ix[e['ids'][1]]])))
        vals=bits(states[ix_pair[e['id']]])[:,j].tolist() if e['id'] in edges else []
        probes.append(dict(pair=e['id'],case=e['ids'][1],name=e['names'][1],unit=j,values=vals,
                    tokens=[[cases[k]['position'],cases[k]['input_token']] for k in e['ids']],
                    native=[[post[ix[k],j],y[ix[k],j]] for k in e['ids']],output=e['outputs']))
    save(OUT/'view-check.json',dict(probes=probes))
    save(OUT/'validation.json',dict(checked_vectors=len(edges)*4,case_count=len(cases),reference_probability_error=max_prob,
                                    kl_independent_error=scores['independent_kl_error'],reference_rows=len(observed),
                                    independently_checked_logz_and_groups_max_error=float(max_lse)))
    tk=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    words={i:tk.decode([i],skip_special_tokens=False) for e in edges.values() for m in ARMS for i in e['scores'][m]['top_ids']}
    save(OUT/'winning-words.json',words)
    compact={k:{f:q[f] for f in ('output','first_token_id','prompt','expected','input_ids')} |
                  dict(positions=q['g_positions']+q['e_positions']+[q['position']],eligible=q['calibration']['eligible']) for k,q in cases.items()}
    raw_post=native['post'];raw_y=native['y']
    native_bytes={k:pack(np.concatenate([raw_post[i],raw_y[i]]).tobytes()) for k,i in ix.items()}
    forecast_bytes={k:pack(states[i].tobytes()) for k,i in ix_pair.items()}
    here=Path(__file__).parent
    old=(here/'epithet_pair_view.html').read_text('utf8')
    events=old[old.index('plot.onpointerdown'):old.index("el('query').value=decodeURIComponent")]
    css=(here/'colour_factor_view.html').read_text('utf8').split('<style>',1)[1].split('</style>',1)[0]
    html=(here/'colour_net_token_view.html').read_text('utf8').replace('/*STYLE*/',css).replace('/*EVENTS*/',events)
    for n,val in [('ROWS',rows),('QS',compact),('NATIVE',native_bytes),('FORECASTS',forecast_bytes),('WORDS',words)]:
        html=html.replace('/*'+n+'*/',json.dumps(val,ensure_ascii=False,separators=(',',':')).replace('<',chr(92)+'u003c'))
    (OUT/PAGE).write_text(html,encoding='utf8')
    print('Verified forecast states and native-token probability and rank; 3D built.',flush=True)


if __name__=='__main__':
    review()
