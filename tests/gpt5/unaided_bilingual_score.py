"""Score paired free responses without using answer labels during colour extraction."""
from collections import Counter
import shutil
import subprocess
import unicodedata
import numpy as np
from unaided_bilingual_colour import ROOT,ENTRY,MODEL,COLORS,LANGS,read,save,lines,write_lines,file_sha

ZH={'black':['黑','黑色'],'blue':['蓝','藍','蓝色','藍色'],'brown':['棕','棕色','褐','褐色'],
    'gray':['灰','灰色'],'green':['绿','綠','绿色','綠色'],'orange':['橙','橙色','橘','橘色','橘黄色','橘黃色'],
    'pink':['粉','粉色','粉红','粉紅','粉红色','粉紅色'],'purple':['紫','紫色'],'red':['红','紅','红色','紅色'],
    'white':['白','白色'],'yellow':['黄','黃','黄色','黃色']}
LEX={v:(k,'Chinese') for k,vs in ZH.items() for v in vs}
LEX.update({v:(v,'English') for v in COLORS});LEX['grey']=('gray','English')

def extract(text,eos):
    if not eos:return None,None,'达到生成上限'
    s=unicodedata.normalize('NFKC',text).strip().lower()
    if s.endswith(('.','。')):s=s[:-1].strip()
    for op,cl in [('**','**'),('"','"'),("'","'"),('“','”'),('「','」')]:
        if s.startswith(op) and s.endswith(cl) and len(s)>len(op)+len(cl):
            s=s[len(op):-len(cl)].strip();break
    if s.endswith(('.','。')):s=s[:-1].strip()
    if s not in LEX:return None,None,'无可评分的单一基本色词'
    return *LEX[s],'单一基本色词'

def score(w):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    qs=lines(w/'questions.jsonl');ans=lines(w/'native-answers.jsonl');native=read(w/'native.json')
    prov=dict(git_sha=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        git_dirty=bool(subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'status','--short'],cwd=ROOT)),
        model_path=str(MODEL),model_revision=native['weights'],seed=3200)
    rows=[];assert set(ZH)==set(COLORS)
    for q,a in zip(qs,ans,strict=True):
        assert q['case_id']==a['case_id'];ids=a['generated_ids'];end=ids[-1] in native['eos']
        raw=tok.decode(ids[:-1] if end else ids,skip_special_tokens=False)
        assert a['output']==raw and a['eos']==end
        hue,lang,reason=extract(raw,end)
        rows.append(dict(case_id=q['case_id'],noun=q['noun'],family=q['family_id'],frame=q['frame'],language=q['language'],reference=q['expected'],
            output=raw,eos=end,generated_ids=ids,first_id=a['first_id'],hue=hue,output_language=lang,reason=reason,
            format_ok=lang==q['language'],hit=lang==q['language'] and hue==q['expected'],provenance=prov))
    pairs=[];cells=[]
    for f in (0,1):
        en,zh=([r for r in rows if r['frame']==f and r['language']==l] for l in LANGS)
        for l,g in zip(LANGS,(en,zh)):
            n=len(g);eos=sum(r['eos'] for r in g);fmt=sum(r['format_ok'] for r in g);hit=sum(r['hit'] for r in g)
            cells.append(dict(frame=f,language=l,n=n,eos=eos,format=fmt,hit=hit,passed=eos/n>=.90 and fmt/n>=.85 and hit/n>=.65))
        assert [r['family'] for r in en]==[r['family'] for r in zh]
        for a,b in zip(en,zh,strict=True):
            same=a['format_ok'] and b['format_ok'] and a['hue']==b['hue']
            pairs.append(dict(frame=f,noun=a['noun'],family=a['family'],expected=a['reference'],english=a['output'],chinese=b['output'],
                same=same,both_correct=a['hit'] and b['hit'],same_wrong=same and not a['hit']))
    rng=np.random.default_rng(3200);n=len(en);perm=np.stack([rng.permutation(n) for _ in range(1999)])
    null=[];observed=[];both=[]
    for f in (0,1):
        halves=[[r for r in rows if r['frame']==f and r['language']==l] for l in LANGS]
        codes=[np.array([COLORS.index(r['hue']) if r['format_ok'] else -(j+1) for r in h]) for j,h in enumerate(halves)]
        null.append((codes[0][None,:]==codes[1][perm]).mean(1));observed.append(float(np.mean(codes[0]==codes[1])))
        both.append(sum(r['both_correct'] for r in pairs if r['frame']==f))
    null=np.stack(null);means=null.mean(1);delta=np.array(observed)-means
    maxnull=(null-means[:,None]).max(0);p=(1+(maxnull[:,None]>=delta).sum(0))/2000
    gate=all(c['passed'] for c in cells) and min(both)/n>=.60 and min(delta)>0 and max(p)<=.05
    write_lines(w/'case_results.jsonl',rows);save(w/'pairs.json',pairs)
    result=dict(run=read(w/'registration.json')['id'],families=n,cells=cells,names=len(rows),both_correct=both,
        same=[sum(r['same'] for r in pairs if r['frame']==f) for f in (0,1)],same_wrong=[sum(r['same_wrong'] for r in pairs if r['frame']==f) for f in (0,1)],
        permutation_expected=means.tolist(),p_adjusted=p.tolist(),discovery_gate=bool(gate),causal=False,provenance=prov)
    save(w/'conclusion.json',result)
    roles={n:'reproducibility' for n in ('preflight.json','registration.json','history.json','native.json')}
    roles.update({n:'evidence' for n in ('alias-pairs.json','pairs.json','native-answers.jsonl')});roles.update(dict.fromkeys(native['files'],'native_field'))
    for fn in ['unaided_bilingual_score.py','unaided_colour_aliases.py','unaided_colour_run.py','human_typical_colour.py','unaided_colour_memory.py','real_object_color_atlas.py']:
        shutil.copyfile(ENTRY.with_name(fn),w/fn);roles[fn]='reproducibility'
    save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in roles.items()]))
    print(result,flush=True)
