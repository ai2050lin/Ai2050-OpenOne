"""Preregistered natural-answer scoring, empirical and upper-bound controls."""
from collections import Counter
import re
import shutil
import unicodedata
import numpy as np
from hydration_colour import ROOT, MODEL, REF, SITES, GROUPS, FRAMES, read, save, lines, write_lines, file_sha
from unaided_pear_score import fp

ALIASES={'grayish-white':'grayish white','greyish white':'grayish white','greyish-white':'grayish white','off white':'off-white','rose':'pink','rose pink':'pink','rose-red':'red','rose red':'red','reddish-purple':'red-purple','purplish-red':'red-purple','reddish purple':'red-purple','purplish red':'red-purple','red purple':'red-purple','violet':'purple','pale gray':'light gray','light grey':'light gray','pale grey':'light gray','colourless':'colorless','grey':'gray'}
HUES={'white','light gray','grayish white','blue','pink','red','red-purple','purple','black','colorless','yellow','green','orange','brown','gray','off-white'}
def parse(raw):
    s=unicodedata.normalize('NFKC',raw).strip().lower().strip(' .!"*').strip()
    parts=re.split(r'\s+(?:to|or|and)\s+|\s*/\s*',s)
    out=[]
    for v in parts:
        v=ALIASES.get(v,v)
        if v not in HUES:
            v=re.sub(r'^(?:(?:very|light|dark|bright|deep|pale|sky)\s+)+','',v)
            v=ALIASES.get(v,v)
        if v not in HUES:return []
        out.append(v)
    return sorted(set(out))

def target(k,n):return set(REF[k][4 if n=='0' else 5])

def evaluate(stage,rows):
    data={r['case_id']:r for r in rows};group=GROUPS[stage];frames=[];pairs=[]
    def oracle(groups):
        return sum(max(Counter(h for ys in cells for h in ys).values()) for cells in groups)
    limits=[oracle([[target(k,n) for n in ('0',REF[k][3])] for k in group]),oracle([[target(k,n) for k in group] for n in ('0',REF[group[0]][3])])]
    for f in FRAMES[stage]:
        score=0;comp=[0,0];missing=[[],[]]
        for k in group:
            for m in ('name','formula'):
                endpoints=[]
                for n in ('0',REF[k][3]):
                    r=data[f'{k}/{m}/{f}/{n}'];endpoints.append(r);score+=int(r['hit'])
                    for j,cid in enumerate((f'{k}/{m}/{f}/unspecified',f'anonymous/anon/{f}/{n}')):
                        control=data[cid]
                        if not control['eos'] or len(control['hues'])!=1:missing[j].append(cid)
                        else:comp[j]+=int(control['hues'][0] in target(k,n))
                a,b=endpoints;switch=target(k,'0').isdisjoint(target(k,REF[k][3]))
                both=a['hit'] and b['hit']
                ok=both and (len(a['hues'])==len(b['hues'])==1 and a['hues']!=b['hues'] if switch else bool(set(a['hues'])&set(b['hues'])))
                pairs.append(dict(salt=k,mode=m,frame=f,expected='switch' if switch else 'retain',ids=[a['case_id'],b['case_id']],both=both,correct=ok))
        oracle_bounds=[2*v for v in limits]
        upper=[c+len(keys) for c,keys in zip(comp,missing)]
        frame_ok=all(score>x for x in oracle_bounds+comp) and not any(missing)
        frames.append(dict(frame=f,total=8,score=score,oracle=oracle_bounds,observed=[None if e else n for n,e in zip(comp,missing)],missing=missing,possible_upper=upper,above_pessimistic=score>max(upper+oracle_bounds),passed=frame_ok))
    return dict(pairs=pairs,frames=frames,passed=all(r['correct'] for r in pairs) and all(f['passed'] for f in frames))

def score(stage,w,d,rows,files):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);qs={q['case_id']:q for q in lines(d/'questions.jsonl')}
    answers={r['case_id']:r for r in lines(d/'native-answers.jsonl')};meta=read(d/'native.json')
    assert meta['positions']==SITES and meta['width']==128 and set(qs)==set(answers)
    local=[]
    for fname,h in meta['files'].items():
        path=d/fname;assert file_sha(path)==h
        newname=stage+'-'+fname
        with np.load(path,allow_pickle=False) as a:
            for j,key in enumerate(a['ids'].tolist()):
                q=qs[key];out=answers[key];raw=out['output'];seq=out['generated_ids'];eos=out['eos']
                assert tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids'] and tok.decode(seq[:-1] if eos else seq,skip_special_tokens=False)==raw
                logits=fp(a['logits'][j]);assert len(logits)==151936 and np.isfinite(logits).all() and int(logits.argmax())==seq[0] and eos==(seq[-1] in meta['eos'])
                z=(fp(a['before20'][j])+fp(a['write20'][j])).view(np.uint32)
                assert z.shape==(4,5120) and np.array_equal(((z+0x7fff+((z>>16)&1))>>16).astype(np.uint16),a['after20'][j])
                k=q['obj'];n=q['count'];ref=sorted(target(k,n)) if k in REF and n!='unspecified' else None
                hues=parse(raw);hit=bool(hues and eos and set(hues)<=set(ref)) if ref is not None else None
                local.append({i:q[i] for i in ('case_id','obj','stage','mode','frame','count','value')}|out|dict(expected=ref,hues=hues,hit=hit,file=newname,row=j))
        assert not (w/newname).exists();path.rename(w/newname);files[newname]=h
    assert len(qs)==len(local)==len({r['case_id'] for r in local});rows.extend(local)
    panel=evaluate(stage,rows);save(w/(stage+'-score.json'),panel)
    shutil.copyfile(d/'native.json',w/(stage+'-native.json'));return panel

def finish(w,rows,panels,plan):
    assert len(rows)==len({r['case_id'] for r in rows})==58
    save(w/'conclusion.json',dict(new=len(rows),ended=sum(r['eos'] for r in rows),panels=panels,independent_salts=4,interventions=0))
    save(w/'validation.json',dict(argmax=len(rows),coordinates=len(rows)*4*5120,one_token_pairs=16,independent_salts=4))
    roles={n:'native_field' for n in read(w/'native.json')['files']}
    for name in ('native.json','history.json','material.json','registration.json','preflight.json','discovery-native.json','transfer-native.json'):roles[name]='reproducibility'
    for name in ('validation.json','native-answers.jsonl','discovery-score.json','transfer-score.json'):roles[name]='evidence'
    for rel in plan['analysis']['selection']['deps']:
        src=ROOT/rel;shutil.copyfile(src,w/src.name);roles[src.name]='reproducibility'
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in roles.items()]))
