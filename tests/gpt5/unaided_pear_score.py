"""Verify serialized inputs, native readouts and all frozen pear predictions."""
import shutil
from pathlib import Path
import numpy as np
from unaided_pear_alias import ROOT, MODEL, OLD, FILES, SITES, read, save, lines, write_lines, file_sha

FIELDS=('embed','before20','write20','after20','after39')
def fp(bits):return (bits.astype(np.uint32)<<16).view(np.float32)

def score(w):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    native=read(w/'native.json');qs=lines(w/'questions.jsonl');old={q['case_id']:q for q in lines(w/'parent-cases.jsonl')}
    forecasts={q['id']:q for q in read(w/'predictions-before.json')};ans={q['case_id']:q for q in lines(w/'native-answers.jsonl')}
    refs={};bridge={};count=0
    for filename in ('control-0-B39.npz','calibration-0-B39.npz'):
        with np.load(OLD/filename,allow_pickle=False) as d:
            for i,cid in enumerate(d['ids'].tolist()):
                if cid in old:refs[cid]=d['y'][i].copy()
    assert set(refs)==set(old)
    ordered=sorted(refs);np.savez_compressed(w/'parent-last-B39.npz',ids=ordered,after39=np.stack([refs[k] for k in ordered]))
    assert native['positions']==SITES
    qmap={r['case_id']:r for r in qs};seen=set()
    for n,h in native['files'].items():
        assert file_sha(w/n)==h
        with np.load(w/n,allow_pickle=False) as d:
            a=(fp(d['before20'])+fp(d['write20'])).view(np.uint32)
            assert np.array_equal(((a+0x7fff+((a>>16)&1))>>16).astype(np.uint16),d['after20']);count+=a.size
            for j,cid in enumerate(d['ids'].tolist()):
                assert cid not in seen;seen.add(cid)
                logits=fp(d['logits'][j]);assert np.isfinite(logits).all() and logits.argmax()==ans[cid]['generated_ids'][0]
                if qmap[cid]['task']=='bridge':
                    q=qmap[cid];o=old[q['parent']];new=d['after39'][j,-1];prev=refs[q['parent']]
                    assert q['actual_input']==o['actual_input'] and q['input_ids']==o['input_ids']
                    bridge[cid]=dict(full_ids_equal=ans[cid]['generated_ids']==o['old_ids'],equal=int((new==prev).sum()),
                                     coordinates=len(new),max_abs=float(abs(fp(new)-fp(prev)).max()))
    assert seen==set(ans)==set(qmap) and count==len(qs)*4*5120
    rows=[]
    for q in qs:
        cid=q['case_id'];a=ans[cid];ids=a['generated_ids'];end=a['eos'];raw=a['output'];target=q['target']
        assert tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids']
        assert end==(ids[-1] in native['eos']) and tok.decode(ids[:-1] if end else ids,skip_special_tokens=False)==raw
        if q['task'] in ('bridge','colour'):correct=end and raw==target
        else:
            aliases={target.lower()}
            if target=='pear':aliases.add('pears')
            if target in ('Bosc','Bartlett'):aliases.add(target.lower()+' pear')
            correct=end and raw.strip().lower().removesuffix('.') in aliases
        r={k:q[k] for k in ('case_id','name','task','common','target','frame','state','parent')}|a|dict(correct=bool(correct),
             forecast=forecasts.get(cid),counterexample=None if correct else '答色、名称或结束格式与冻结标准不符')
        rows.append(r)
    by={r['case_id']:r for r in rows};primary=[r for r in rows if r['task']=='colour' and not r['case_id'].startswith('calebasse/')]
    secondary=[r for r in rows if r['task']=='colour' and r['case_id'].startswith('calebasse/')]
    def statistics(rr):
        n=len(rr);assert n
        return dict(n=n,hits=sum(r['correct'] for r in rr),
            forecast_physical_hits={k:sum(r['forecast'][k]==r['target'] for r in rr) for k in ('original','crop_stage','stage')},
            answers_matching_forecast={k:sum(r['eos'] and r['output']==r['forecast'][k] for r in rr) for k in ('original','crop_stage','stage')})
    a=statistics(primary);gates=dict(bridges=len(bridge)==2 and all(r['full_ids_equal'] for r in bridge.values()),
        primary_eos=all(r['eos'] for r in rows if not r['case_id'].startswith('calebasse/')),
        crop=all(by[k+'/crop']['correct'] for k in ('williams','apremont')),
        market=by['blank/market']['correct'] and all(by[k+'/market']['correct'] for k in ('williams','apremont')),
        both_stages_frames=a['hits']==8,beat_baselines=a['hits']>=max(a['forecast_physical_hits'].values())+2)
    write_lines(w/'case_results.jsonl',rows);save(w/'validation.json',dict(verified_inputs=len(qs),parent_inputs=len(old),full_vocab=len(seen),coordinates_b20=count,bridge=bridge))
    save(w/'conclusion.json',dict(run=read(w/'registration.json')['id'],questions=len(rows),ended=sum(r['eos'] for r in rows),
         primary=a,secondary=statistics(secondary),gates=gates,passed=all(gates.values()),independent_crops=1,interventions=0))
    roles={n:'native_field' for n in native['files']};roles.update({'parent-last-B39.npz':'native_field','native.json':'reproducibility',
           'native-answers.jsonl':'evidence','validation.json':'evidence','registration.json':'reproducibility','preflight.json':'reproducibility'})
    roles.update({n:'evidence' for n in FILES})
    for n in read(w/'protocol.json')['analysis']['selection']['dependencies']:
        shutil.copyfile(ROOT/n,w/Path(n).name);roles[Path(n).name]='reproducibility'
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in roles.items()]))
    print('Frozen behavioural gates',gates,'primary',a,flush=True)
