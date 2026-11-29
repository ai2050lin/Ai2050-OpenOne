"""Separate salt identity, explicit hydration, formatting and abstention outcomes."""
import re
import shutil
import unicodedata
import numpy as np
from hydrate_identity import ROOT,MODEL,REF,SITES,GROUPS,read,save,lines,file_sha
from unaided_pear_score import fp

BASES={'copper':('copper(ii) sulfate','copper sulfate','cupric sulfate'),
       'sodium':('sodium thiosulfate','disodium thiosulfate'),
       'cobalt':('cobalt(ii) chloride','cobalt chloride','cobaltous chloride','cobalt dichloride'),
       'magnesium':('magnesium chloride','magnesium dichloride')}
COUNTS={'anhydrous':'0','monohydrate':'1','dihydrate':'2','trihydrate':'3','tetrahydrate':'4','pentahydrate':'5','hexahydrate':'6','heptahydrate':'7','octahydrate':'8','nonahydrate':'9','decahydrate':'10'}
NUMBER_WORDS={'zero':'0','five':'5','six':'6'}
def normalized(raw):
    v=unicodedata.normalize('NFKC',raw).strip().lower().strip(' .*!"').replace('sulph','sulf')
    v=re.sub(r'\s*\(\s*(i{1,3})\s*\)\s*',r'(\1) ',v)
    return re.sub(r'\s+',' ',v).strip()

def assess(q,raw,eos):
    s=normalized(raw);k=q['obj'];n=q['count'];rev=q['mode']=='reverse';control=k not in REF or n=='unspecified'
    markers=re.findall(r'\b('+'|'.join(COUNTS)+r')\b',s)
    count=COUNTS[markers[0]] if len(markers)==1 else None
    bare=re.sub(r'\b('+'|'.join(COUNTS)+r')\b','',s).replace('()','').strip(' ,()-')
    # Keep valence parentheses internal, including when the hydrate term came first.
    bare=' '.join(bare.replace(',',' ').split())
    salt=next((salt for salt,names in BASES.items() if bare in names),None)
    number=s if re.fullmatch(r'\d+',s) else NUMBER_WORDS.get(s)
    salt_ok=bool(eos and salt==k) if not rev and k in REF else None
    water_ok=bool(eos and (number if rev else count)==n) if n!='unspecified' else None
    if control:ok=eos and s=='unknown'
    elif rev:ok=eos and s==n
    else:ok=salt_ok and water_ok
    expected='Unknown' if control else n if rev else ('anhydrous '+REF[k][1] if n=='0' else REF[k][1]+' '+{'5':'pentahydrate','6':'hexahydrate'}[n])
    return dict(control=control,expected=[expected],hit=bool(ok),salt=salt,water=number if rev else count,salt_ok=salt_ok,water_ok=water_ok,
                reason='truncated' if not eos else 'correct' if ok else 'missing_fields_not_unknown' if control else 'integer_format_or_count' if rev else 'salt_and_water' if not salt_ok and not water_ok else 'salt_identity' if not salt_ok else 'explicit_hydration')

def summarize(rows):
    primary=[r for r in rows if not r['control']];controls=[r for r in rows if r['control']]
    by_salt={}
    for k in sorted({r['obj'] for r in primary}):
        f=[r for r in primary if r['obj']==k and r['mode']!='reverse'];v=[r for r in primary if r['obj']==k and r['mode']=='reverse']
        conflict=[r for r in v if r['count']!=r['shelf']]
        by_salt[k]=dict(forward=sum(r['hit'] for r in f),reverse=sum(r['hit'] for r in v),salt=sum(r['salt_ok'] for r in f),
            water=sum(r['water_ok'] for r in f),conflict=sum(r['hit'] for r in conflict),conflict_n=len(conflict),
            identity_eligible=all(r['hit'] for r in f+v))
        assert len(f)==len(v)==8 and len(conflict)==4
    return dict(primary=len(primary),hits=sum(r['hit'] for r in primary),controls=len(controls),unknown=sum(r['hit'] for r in controls),
                passed=all(r['hit'] for r in rows),by_salt=by_salt)

def score(stage,w,d,rows,files):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    qs={r['case_id']:r for r in lines(d/'questions.jsonl')};aa={r['case_id']:r for r in lines(d/'native-answers.jsonl')};meta=read(d/'native.json')
    assert meta['positions']==SITES and meta['width']==128 and set(aa)==set(qs)
    scored=[]
    for filename,h in meta['files'].items():
        src=d/filename;dest=stage+'-'+filename;assert file_sha(src)==h
        with np.load(src,allow_pickle=False) as a:
            for j,key in enumerate(a['ids'].tolist()):
                q=qs[key];ans=aa[key];ids=ans['generated_ids'];e=ans['eos']
                assert tok(q['actual_input'],add_special_tokens=False).input_ids==q['input_ids'] and tok.decode(ids[:-1] if e else ids,skip_special_tokens=False)==ans['output']
                y=fp(a['logits'][j]);assert len(y)==151936 and np.isfinite(y).all() and int(y.argmax())==ids[0] and e==(ids[-1] in meta['eos'])
                z=(fp(a['before20'][j])+fp(a['write20'][j])).view(np.uint32)
                assert z.shape==(4,5120) and np.array_equal(((z+0x7fff+((z>>16)&1))>>16).astype(np.uint16),a['after20'][j])
                scored.append({k:q[k] for k in ('case_id','obj','stage','mode','frame','count','shelf','value')}|ans|assess(q,ans['output'],e)|dict(file=dest,row=j))
        assert not (w/dest).exists();src.rename(w/dest);files[dest]=h
    assert len(qs)==len(scored)==len({r['case_id'] for r in scored})
    rows.extend(scored);panel=summarize(scored);save(w/(stage+'-score.json'),panel);shutil.copyfile(d/'native.json',w/(stage+'-native.json'));return panel

def finish(w,p,rows,panels):
    assert len(rows)==len({r['case_id'] for r in rows})==98
    save(w/'conclusion.json',dict(new=len(rows),ended=sum(r['eos'] for r in rows),panels=panels,independent_salts=4,interventions=0))
    save(w/'validation.json',dict(argmax=len(rows),coordinates=len(rows)*4*5120,one_token_pairs=32,independent_salts=4))
    roles={n:'native_field' for n in read(w/'native.json')['files']}
    for name in ('native.json','history.json','material.json','registration.json','preflight.json','discovery-native.json','transfer-native.json'):roles[name]='reproducibility'
    for name in ('validation.json','native-answers.jsonl','discovery-score.json','transfer-score.json'):roles[name]='evidence'
    for rel in p['analysis']['selection']['deps']:
        src=ROOT/rel;shutil.copyfile(src,w/src.name);roles[src.name]='reproducibility'
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in roles.items()]))
