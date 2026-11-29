"""Three independent published sources of human colour judgments and archived unaided answers."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import re
import shutil
import subprocess
import sys

from memory_colours_novelty import (OUT as MEMORY, AUDIT, SURVEYS, COLORS, ROOT, Client, checked_dir,
    digest,file_sha,read,save,lines,normalized,taxonomy,validate_plan,write_lines,runtime_identity,WORDNET,WN_SHA)
from unaided_colour_memory import CUES

OUT=MEMORY.parent/'human_feature_colour_material_v1'
QWEN=MEMORY.parent/'unaided_name_colour_memory_v1'
ENTRY=Path(__file__).resolve()
METHOD='human-object-typical-colour-three-norms.v1'
WHY='合并三份人类直接判断的物体颜色，区分典型色认同与首先想到颜色；用独立人类参照复核无档案 Qwen 实际答词及物名前读出，同时核算真正未测物名的可用量。'
RULE=dict(
    source='Complete published Experiment 1 Appendix A of Tanaka & Presnell 1999 (48 item rows) and Nagai & Yokosawa 2003 (74 item rows, Japanese participants and prompts, author-supplied English labels). Include all 109 previously registered Memory Colors rows. Different participants; the 2003 study follows the earlier paradigm. Reviewed visible examples before preregistration. Never use features first mentioned as direct agreement.',
    identity='Join exact normalized full printed names with explicit schoolbus/school bus and sportscar/sports car equivalents only. Fix three ball OCR labels from printed page. Mark unreadable Pea agreement as missing. Keep source spellings, grey/gray, silver, gold, transparent, and multicolour without extra conversions. Exclude printed Neil/Pod from eligibility as referent unresolved. Restrict generic comparisons to simple article or no descriptor; fruit, animal, inside/outside records retained separately.',
    measure='Per source: direct typical-colour agreement at least 70 percent and exact basic colour. Memory Colors meets its documented 8/11 gate. For each generic name require a unique among qualifying source labels and no conflicting qualifying source. Also show direct US/Japan matches before/after both share at least 70 percent; include nonbasic and discordant comparisons. No extrapolation across cultures. Under each source, count strong-agreement objects with first mention below 35 percent, showing norms of salience need not be norms of correctness.',
    model='Join identical generic name to already published 3193 (both fit & eval; keep strata). Reference independent of Qwen answers. Per frame count EOS and archived parsed basic word equal external target vs CoDa. Never discard model errors or unparseable answers. For originally evaluated objects, compare frozen name_B20, last_embedding and asked_B39 predictions against external labels without any fitting. Keep missing fields. No positive generalization without 24 independent verified pairs, no causal inference.',
    capacity='Union distinct unambiguous strong basic-colour names. Remove direct previously measured spellings and positive known WordNet aliases of archived disambiguated items in the two original broad surveys, plus prior 3193 items. Exclude existing cue strings. Compute min(floor(N/2),N-largest group) as generous any-category pair bound; require at least 24 mutually independent same-class, different-colour pairs and three colours, genuine alternate names and unopened-family screening for future model acquisition. Missing exact/alias matching cannot certify novelty. Compare new coverage against 3197. No GPU on this registration.')
DEP=Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'

def key(name):
    s=normalized(name)
    return {'sportscar':'sports car','schoolbus':'school bus'}.get(s,s)

def extract(src,engine):
    index=12 if src=='tanaka' else 3
    path=OUT/(src+'.pdf')
    if engine=='plumber':
        import pdfplumber
        with pdfplumber.open(path) as f:text=f.pages[index].extract_text(x_tolerance=1,y_tolerance=2)
    else:
        from pypdf import PdfReader
        text=PdfReader(path).pages[index].extract_text(extraction_mode='layout')
    lines0=[' '.join(v.split()) for v in text.splitlines() if v.strip()]
    start=next(i for i,v in enumerate(lines0) if v.startswith(('Item Typical Color','Objects Typical Color')))+1
    counts=(24,24) if src=='tanaka' else (34,40)
    result=[];rx=re.compile(r'([A-Za-z0-9 ]+?) ([A-Za-z/]+) (\d+|:00) (\d+)(?= |$)')
    for i,line in enumerate(lines0[start:start+max(counts)]):
        entries=rx.findall(line)
        assert len(entries)==sum(i<v for v in counts),(src,line,entries)
        for c,(noun,color,agree,salience) in enumerate(entries):
            side=c if len(entries)==2 else 1
            original=noun.strip();proper={'Basebal1':'Baseball','Basketbal1':'Basketball','Tennis bal1':'Tennis ball'}.get(original,original)
            if src=='tanaka':proper={'School bus':'Schoolbus','Sports car':'Sportscar'}.get(proper,proper)
            result.append(dict(source=src,index=f'{side+1}.{i+1}',name=proper,printed=proper,scope='',label=color.lower().replace('grey','gray'),
                agreement=None if agree==':00' else int(agree),first=int(salience),uncertain=(src=='nagai' and proper in ['Neil','Pod'])))
    assert len(result)==sum(counts) and len({r['name'] for r in result})==sum(counts)
    return result

def material():
    s=read(OUT/'sources.json')
    assert all(file_sha(OUT/(k+'.pdf'))==s[k]['sha'] for k in ('nagai','tanaka'))
    arr=[]
    for k in ('tanaka','nagai'):
        ex=[json.loads(subprocess.check_output([str(DEP),'-B','-X','utf8',str(ENTRY),'extract',k,e],text=True,encoding='utf8')) for e in ('plumber','pypdf')]
        assert ex[0]==ex[1];arr+=ex[0]
    for r in lines(MEMORY/'case_results.jsonl'):
        arr.append(dict(source='memory',index=str(r['index']),name=r['noun'],printed=r['noun'],scope=r['descriptor'],
            label=r['reference'],agreement=None,first=None,uncertain=False))
    assert len(arr)==231
    grouped=defaultdict(list)
    for r in arr:grouped[key(r['name'])].append(r)
    return [dict(case_id=n,noun=n,refs=v) for n,v in sorted(grouped.items())]

def freeze(token):
    history=read(OUT/'history.json');assert next(v for v in history['queries'] if v['term']==METHOD)['total']==0
    for d,files in [(MEMORY,['case_results.jsonl']),(QWEN,['case_results.jsonl','questions.jsonl','物品原值-3D.html','native.json']),
                    *[(v,['questions.jsonl','case_results.jsonl']) for v in SURVEYS]]:
        receipt=read(d/'server-receipt.json');assert receipt['receipt_sha256']==history['parents'][d.name]['receipt']
        hashes={r['name']:r['sha256'] for r in receipt['artifacts']}
        assert all(hashes[n]==file_sha(d/n) for n in files)
        history['parents'][d.name]['inputs']={n:hashes[n] for n in files}
    save(OUT/'history.json',history)
    qs=material();write_lines(OUT/'questions.jsonl',qs)
    code=file_sha(ENTRY);sha=file_sha(OUT/'questions.jsonl');src=read(OUT/'sources.json')
    base=read(MEMORY/'protocol.json');snap=digest([src,history['parents']])
    acq=base['acquisition']|dict(model_id='Human direct typical-colour norms and existing 3193 Qwen outputs; CPU only',
       model_snapshot=snap,questions_file_sha256=sha,inputs_sha256=digest([sha,snap]),entrypoint_sha256=code,code_sha256=code,seed=3199,
       capture=dict(readouts=['reported label and agreement','first feature','audited model outputs and decoded colours'],layers=['archived B20 and B39 predictions'],boundary='cross-source comparison'))
    plan=base|dict(title='独立人类典型色能否复核无档案答词与提问前预测？',objective=WHY,principle=RULE['measure'],
        hypothesis='多来源的直接典型色判断既能形成新的同类异色物对，也能独立判定已测无档案模型在相同物名上的选词。',criteria=RULE['capacity'],alternatives=RULE['identity'],
        entrypoint_sha256=code,execution_args=['analyse'],acquisition=acq,dataset=base['dataset']|dict(id=METHOD,revision=snap,
            content_sha256=sha,questions_file_sha256=sha,case_count=len(qs),split_manifest_sha256=digest([r['noun'] for r in qs]),exposure=RULE['source']),
        analysis=base['analysis']|dict(method_version=METHOD,code_sha256=code,scoring_sha256=digest(RULE),
            selection=dict(rules=RULE,sources=src,entry=code,history=file_sha(OUT/'history.json'))))
    validate_plan(plan);save(OUT/'protocol.json',plan);c=Client(token_file=token);pf=c.preflight(plan);save(OUT/'preflight.json',pf)
    assert all('same_analysis_key' not in r['reasons'] for r in pf['matches'])
    reg=c.start(pf,'unaided-human-norms-'+digest(plan)[:17],'new_acquisition',WHY,history['parents'][MEMORY.name]['run'])
    save(OUT/'registration.json',reg);shutil.copyfile(ENTRY,OUT/'test.py');print('Registered',reg['id'],len(qs))

def strong(r):
    return r['source']=='memory' or (r['agreement'] is not None and r['agreement']>=70)

def generic(r):
    return not r['uncertain'] and r['scope'] in ('','a','an','the')

def analyse():
    plan=read(OUT/'protocol.json')
    assert read(OUT/'registration.json')['state']=='running' and file_sha(ENTRY)==plan['analysis']['selection']['entry']
    groups=lines(OUT/'questions.jsonl');assert file_sha(OUT/'questions.jsonl')==plan['dataset']['content_sha256']
    history=read(OUT/'history.json')
    for d in [MEMORY,QWEN,*SURVEYS]:
        assert all(file_sha(d/n)==v for n,v in history['parents'][d.name]['inputs'].items())
    measured=defaultdict(set);aliases=defaultdict(set)
    idx,syn,_,_=taxonomy();assert file_sha(WORDNET/'wordnet.zip')==WN_SHA
    for folder in SURVEYS:
        observed={r['case_id'] for r in lines(folder/'case_results.jsonl') if isinstance(r.get('output'),str) or r.get('generated_ids')}
        for q in lines(folder/'questions.jsonl'):
            if q['case_id'] not in observed:continue
            name=key(q['noun']);measured[name].add(folder.name)
            if q.get('family_id') in idx:
                for v in syn[idx[q['family_id']]][0]:aliases[key(v)].add(name)
    model=defaultdict(list)
    for r in lines(QWEN/'case_results.jsonl'):
        name=key(r['noun']);measured[name].add(QWEN.name);model[name].append(r)
    prov=read(QWEN/'conclusion.json').get('provenance') or lines(QWEN/'case_results.jsonl')[0].get('provenance') or {}
    prov=prov|dict(git_sha=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        git_dirty=bool(subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'status','--short'],cwd=ROOT)),seed=3199,
        model_path=str(ROOT/'models/hf/Qwen3-14B'),model_revision=read(QWEN/'native.json')['weights'])
    result=[];comparisons=[];human=[]
    for q in groups:
        n=q['noun'];refs=q['refs'];app=[r for r in refs if generic(r) and strong(r)]
        colors={r['label'] for r in app}
        target=next(iter(colors)) if len(colors)==1 and colors.issubset(COLORS) else None
        reasons=[]
        if not target:reasons.append('无单一高共识基本色')
        if n in measured:reasons.append('旧模型实测同名')
        if n in aliases:reasons.append('旧实测义项别名')
        if any(c in n for c in CUES):reasons.append('物名含颜色线索')
        by={r['source']:r for r in refs}
        if 'nagai' in by and 'tanaka' in by:
            a,b=by['nagai'],by['tanaka']
            human.append(dict(name=n,same=a['label']==b['label'],strong=strong(a) and strong(b),left=a['label'],right=b['label']))
        cases=[]
        for r in model.get(n,[]):
            rec={k:r[k] for k in ('case_id','frame','stage','output','word','correct','eos','expected','family_id')}
            rec['forecasts']={k:(r.get('predictions') or {}).get(k) for k in ('name_B20','asked_B39','last_embedding')}
            rec['external_hit']=bool(rec['eos'] and target==r['word']) if target else None
            cases.append(rec)
            if target:comparisons.append(rec|dict(target=target,noun=n))
        result.append(q|dict(external=target,strict_candidate=not reasons,reasons=reasons,known=sorted(measured.get(n,[])),
            known_alias=sorted(aliases.get(n,[])),cases=cases,provenance=prov,missing=None if cases else '3193 无此同名原题，无模型原场'))
    def bound(rows):
        c=Counter(r['external'] for r in rows);n=sum(c.values())
        return dict(names=n,classes=dict(c),pairs_upper=min(n//2,n-max(c.values(),default=0)))
    strict=[r for r in result if r['strict_candidate']]
    previous={r['normalized'] for r in lines(MEMORY/'case_results.jsonl') if r['strict_candidate']}
    cells=[]
    for stage in ('fit','eval'):
        for f in (0,1):
            rr=[r for r in comparisons if r['stage']==stage and r['frame']==f]
            cells.append(dict(stage=stage,frame=f,n=len(rr),families=len({r['family_id'] for r in rr}),eos=sum(r['eos'] for r in rr),
                same_ref=sum(r['expected']==r['target'] for r in rr),model_external=sum(r['external_hit'] for r in rr),
                model_coda=sum(r['correct'] for r in rr),forecasts={k:sum(r['forecasts'][k]==r['target'] for r in rr)
                if rr and all(r['forecasts'][k] is not None for r in rr) else None for k in ('name_B20','last_embedding','asked_B39')}))
    salience={}
    for src in ('tanaka','nagai'):
        eligible=[r for q in groups for r in q['refs'] if r['source']==src and strong(r)]
        salience[src]=dict(strong=len(eligible),rarely_first=sum(r['first']<35 for r in eligible))
    s=dict(provenance=prov,run=read(OUT/'registration.json')['id'],names=len(groups),source_rows=sum(len(r['refs']) for r in groups),
        any_bound=bound([r for r in result if r['external'] and not r['known']]),strict_bound=bound(strict),
        new_vs_old=sorted(r['noun'] for r in strict if r['noun'] not in previous),human_pairs=human,salience=salience,
        cells=cells,model_objects=len({r['noun'] for r in comparisons}),formal_pairs=0,model_forwards=0)
    write_lines(OUT/'case_results.jsonl',result);save(OUT/'conclusion.json',s)
    msg=f"两套 PDF 解析一致。{s['source_rows']} 项，{s['names']} 个名称；{s['model_objects']} 个有标注与无档案原题。未筛类属的上界 {s['strict_bound']}，既有模型分组 {cells}"
    (OUT/'output.log').write_text(msg+'\n','utf8');print(msg)

if __name__=='__main__':
    if sys.argv[1]=='extract':print(json.dumps(extract(*sys.argv[2:4])))
    elif sys.argv[1]=='freeze':freeze(sys.argv[2])
    elif sys.argv[1]=='analyse':analyse()
