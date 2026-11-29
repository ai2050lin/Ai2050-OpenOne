"""Frozen free-response, red/green logit, role-interaction and label-swap checks."""
import shutil
import numpy as np
from unaided_flame_roles import ROOT,PARENT,MODEL,read,save,lines,write_lines,file_sha
from unaided_pear_score import fp

def score(w):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    panel=lines(w/'panel.jsonl');mat=read(w/'material.json');forms=mat['forms'];out={};checked=0
    assert all(read(w/'native.json')[k]==read(PARENT/'native.json')[k] for k in ('weights','positions','width','start'))
    for folder,old in [(w,False),(PARENT,True)]:
        required={(q['source'] or q['case_id']):q for q in panel if bool(q['source'])==old}
        source={q['case_id']:q for q in lines(folder/'questions.jsonl')};answers={r['case_id']:r for r in lines(folder/'native-answers.jsonl')}
        native=read(folder/'native.json')
        for n,h in native['files'].items():
            assert file_sha(folder/n)==h
            with np.load(folder/n,allow_pickle=False) as a:
                for j,cid in enumerate(a['ids'].tolist()):
                    if cid not in required:continue
                    q=required[cid];r=answers[cid];sq=source[cid];assert sq['input_ids']==q['input_ids']==tok(q['actual_input'],add_special_tokens=False).input_ids
                    assert sq['sites'][-1]==len(q['input_ids'])-1
                    logits=fp(a['logits'][j]).astype(np.float64);seq=r['generated_ids'];end=r['eos']
                    assert np.isfinite(logits).all() and logits.argmax()==seq[0] and (seq[-1] in native['eos'])==end
                    assert tok.decode(seq[:-1] if end else seq,skip_special_tokens=False)==r['output']
                    add=(fp(a['before20'][j])+fp(a['write20'][j])).view(np.uint32)
                    assert np.array_equal(((add+0x7fff+((add>>16)&1))>>16).astype(np.uint16),a['after20'][j]);checked+=add.size
                    logmass={c:float(np.logaddexp.reduce(logits[ix])) for c,ix in forms.items()}
                    m=logmass['red']-logmass['green'];probs=np.exp(logits-np.logaddexp.reduce(logits))
                    assert abs(m-np.log(probs[forms['red']].sum()/probs[forms['green']].sum()))<1e-10
                    low=mat['lower'];lk=logits[low['red']]-logits[low['green']]
                    key=q['case_id'];assert key not in out
                    out[key]={k:q[k] for k in ('case_id','source','name','obj','role','descriptor','frame','order')}|dict(
                        output=r['output'],generated_ids=seq,eos=end,margin=m,lower=float(lk),logmass=logmass,
                        sites=sq['sites'],span=sq.get('span'),file=n,row=j,geometry=q['sites'],red=end and r['output']=='red',green=end and r['output']=='green')
    assert len(out)==len(panel) and checked==len(out)*4*5120
    contrasts=[];summary={}
    for d in (0,1):
        gates={k:[] for k in ('role','swap','lot','words')}
        for f in (0,1):
            def cell(key,role):return out[f'{key}/{role}/{d}/{f}']
            def diff(a,b,k='margin'):return a[k]-b[k]
            def lift(key,other,role):
                a,b=cell(key,role),cell(other,role)
                return dict(red=a['red'],green_control=b['green'],delta=diff(a,b),low=diff(a,b,'lower'))
            def enough(z):return z['red'] and z['green_control'] and z['delta']>=0.5 and z['low']>0
            p=lift('flame','orbit','cultivar');lot=lift('flame','orbit','lot')
            word=lift('word_flame','word_orbit','lot');torch=lift('torch','orbit','lot')
            inter=p['delta']-lot['delta'];low=p['low']-lot['low']
            rg=p['red'] and p['green_control'] and cell('flame','lot')['green'] and lot['green_control'] and inter>=0.5 and low>0
            swaps=[]
            for order in ('cultivar-first','lot-first'):
                a,b=[out[f'swap/{r}/{order}/{d}/{f}'] for r in ('cultivar','lot')]
                swaps.append(dict(order=order,outputs=[a['output'],b['output']],delta=diff(a,b),low=diff(a,b,'lower'),
                     passed=a['red'] and b['green'] and diff(a,b)>=0.5 and diff(a,b,'lower')>0))
            data=dict(descriptor=d,frame=f,cultivar=p,lot=lot,word=word,torch=torch,interaction=inter,lower_interaction=low,
                role=rg,swaps=swaps,lot_pass=enough(lot),words_pass=enough(word) and enough(torch))
            contrasts.append(data)
            for k,v in [('role',rg),('swap',all(z['passed'] for z in swaps)),('lot',enough(lot)),('words',data['words_pass'])]:gates[k].append(v)
        summary[str(d)]={k:all(v) for k,v in gates.items()}
    rows=[out[q['case_id']] for q in panel]
    write_lines(w/'case_results.jsonl',rows);write_lines(w/'contrasts.jsonl',contrasts)
    save(w/'validation.json',dict(argmax=len(out),bf16_checks=checked,geometry_matched=True,inputs_verified=len(out)))
    save(w/'conclusion.json',dict(new=sum(not q['source'] for q in panel),reused=sum(bool(q['source']) for q in panel),
         ended=sum(r['eos'] for r in rows),new_ended=sum(r['eos'] for r in rows if not r['source']),gates=summary,
         strong_role=all(z['role'] and z['swap'] for z in summary.values()),interventions=0,held_measured=0))
    roles={n:'native_field' for n in read(w/'native.json')['files']}
    roles.update(dict.fromkeys(['material.json','panel.jsonl','contrasts.jsonl','native-answers.jsonl','validation.json'],'evidence'))
    roles.update(dict.fromkeys(['native.json','registration.json','preflight.json','history.json'],'reproducibility'))
    for rel in read(w/'protocol.json')['analysis']['selection']['deps']:
        src=ROOT/rel;shutil.copyfile(src,w/src.name);roles[src.name]='reproducibility'
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=r,retention='important') for n,r in roles.items()]))
    print('Scored all cases and all role and order contrasts.',summary,flush=True)
