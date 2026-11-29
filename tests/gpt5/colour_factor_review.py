"""Independently verify all primary forecast errors against the archived vectors."""
from collections import Counter, defaultdict
import numpy as np
from colour_activation_readout import OUT,PARENT,BASE,ROOT,file_sha,lines,read,save
from colour_community_fields import bits


def review():
    rows=lines(OUT/'case_results.jsonl'); summary=read(OUT/'conclusion.json')
    parent={r['case_id']:r for r in lines(PARENT/'case_results.jsonl')}
    fields={};fitbins=defaultdict(list);panel=defaultdict(list)
    for split in ('discovery','holdout'):
        with np.load(PARENT/f'{split}-fields.npz',allow_pickle=False) as f:
            ids=f['ids'].tolist();a=bits(f['a']);s=f['attr']
        with np.load(OUT/f'{split}-sensitivity.npz',allow_pickle=False) as f:
            ids_g=f['ids'].tolist();g=f['g']
        old={cid:i for i,cid in enumerate(ids)}
        for j,cid in enumerate(ids_g):
            i=old[cid]
            assert np.array_equal(g[j]*a[i],s[i]),cid
            fields[cid]=(a[i],g[j],s[i])
    for r in rows:
        ref=parent[r['case_id']]
        assert all(r[k]==ref[k] for k in ('top_id','first','expected','span','source_run','input_token','complete_answer','position','input_ids'))
        k=(r['domain'],r['top_id'])
        if r['native_valid'] and r['colour'] and r['representative']:
            if r['split']=='discovery' and r['frame']==0:
                fitbins[k].append(r)
            elif r['split']=='holdout' and r['frame']==1:
                panel[k].append(r)
    all_valid=[]; method_names=('only_A','only_g','A_calibrated_g','mean_s')
    grouped={}
    for k,rs in panel.items():
        tr=fitbins[k]
        if min(len(tr),len(rs))<4:
            continue
        x=np.stack([fields[r['case_id']][0] for r in tr]).astype(float)
        grad=np.stack([fields[r['case_id']][1] for r in tr]).astype(float)
        target=np.stack([fields[r['case_id']][2] for r in tr]).astype(float)
        avgscale=np.mean(np.linalg.norm(target,axis=1)/np.sqrt(target.shape[1]))
        averaged=np.mean(grad/np.array([r['q'] for r in tr])[:,None],axis=0)
        for r in rs:
            a,g,s=fields[r['case_id']]
            preds=[a*grad.mean(0),g*x.mean(0),a*averaged*r['q'],target.mean(0)]
            for name,p in zip(method_names,preds):
                delta=p-s;err=float(np.linalg.norm(delta)/np.sqrt(s.size)/avgscale)
                v=r['scores'][name]
                assert abs(err-v['nrmse'])<1e-9 and np.abs(delta).argmax()==v['worst_unit']
            all_valid.append(r)
        grouped[k]=rs
    assert len(all_valid)==sum(bool(r['scores']) for r in rows)==summary['families']
    def stats(rs):
        return {m:float(np.mean([r['scores'][m]['nrmse'] for r in rs])) for m in method_names}
    def checked_macro(cells):
        return {m:float(np.mean([stats(rs)[m] for rs in cells])) for m in method_names}
    check=checked_macro(grouped.values())
    assert all(abs(check[m]-summary['macro'][m])<1e-10 for m in method_names)
    shape=BASE/'unaided_colour_shape_request_v1';h=read(OUT/'history.json')
    assert file_sha(shape/'case_results.jsonl')==h['shape_files']['case_results.jsonl']
    sh=[r for r in lines(shape/'case_results.jsonl') if r['attribute']=='shape']
    assert sh
    tokens={r['top_id'] for r in all_valid}
    same=[r for r in sh if r['first_id'] in tokens]
    sample=next(n for n in h['shape_files'] if n.startswith('name-field-') and n.endswith('.npz'))
    assert file_sha(shape/sample)==h['shape_files'][sample]
    with np.load(shape/sample,allow_pickle=False) as z:
        channels=z.files
    compare_wrong=[r for r in all_valid if not r['correct_first']]
    examples={}
    for name in ['hill','Graderia scabra','lettuce','cement']:
        example=next((r for r in all_valid if r['name']==name),None)
        if example:
            examples[name]=dict(case=example['case_id'],expected=example['expected'],first=example['first'],p=example['p'],
                        scores={m:example['scores'][m] for m in method_names})
    save(OUT/'validation.json',dict(cases=len(rows),values=len(rows)*17408,exact_products=len(fields)*17408,
        explicit_A_zeros=sum(r['zero_A'] for r in rows),full_answer=sum(r['complete_answer'] is not None for r in rows),
        eligible=len(all_valid),word_ids=sorted(tokens),equal_family=stats(all_valid),
        count_only_g_better=sum(r['scores']['only_g']['nrmse']<r['scores']['only_A']['nrmse'] for r in all_valid),
        leave_one_cell_out={str(k):checked_macro([v for key,v in grouped.items() if key!=k]) for k in grouped},
        correct=stats([r for r in all_valid if r['correct_first']]),incorrect=stats(compare_wrong) if compare_wrong else None,
        examples=examples,shape_rows=len(sh),shape_same_first=len(same),shape_same_families=sorted({r['family_id'] for r in same}),
        shape_fields=channels,wrong_first=summary['wrong_first'],outside_model_forwards=0))
    print('Rebuilt discovery centers, 40 complete forecasts and all exact products.',flush=True)


if __name__=='__main__':
    review()
