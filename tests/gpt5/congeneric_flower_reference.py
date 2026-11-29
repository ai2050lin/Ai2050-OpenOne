"""Within-genus identity, unassisted flower colour and lookup through a two-entry key."""
from collections import Counter,defaultdict
import csv
from functools import partial
import gzip
import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
from congeneric_flower_material import DATA,OUT,METHOD
import flower_species_pair as P
from object_color_source_view import build
from real_object_color_material import COLORS,write_lines
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import runtime_identity,save
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan
B=P.B;S=P.S;F=P.F;ENTRY=ROOT/'tests/gpt5/congeneric_flower_reference.py'
EDGE=ROOT/'tests/gpt5/congeneric_flower_path.py'
RULES=dict(material='Two distinct species and distinct modal flower colours per genus, at least two concordant published sources per species, unique accepted USDA species and national English name, no colour words in common name, no Latin colour stems, no genus used in prior organ or colour-pair panels. All four list layouts and two targets per genus. Whole genera disjoint. Selection before model outputs. Prefer familiar garden names appearing in prior NC State factual source inventory (not earlier experimental genera), then less complex aliases; no asserted model familiarity.',
    identity='8 binary tasks per genus: two species, bidirectional Latin/English choice, both option orders. A genus is recognized only when all 8 strict greedy choices are correct and end naturally. Report separately vs name similarity. Open held identity and all recall/alias-reference assays if >=12 recognized discovery genera and >=60% of tested discovery genera meet this strict criterion, >=90% outputs in format. Otherwise hold those assays closed; scientific-name direct lookup has its own gate.',
    recall='Ask the typical flower colour with no list or file, using each common or scientific name. Compare both species correct with genus-only fixed-colour ceiling (zero pairs); report unresolved answers and results conditional on measured identity. Each question is a separate sequence with no previous answer included.',
    key='Two species listed only by Latin name in randomized row order and the two true source colours listed in independently randomized label order. True key maps rows to colour letters. Masked condition substitutes X for each key letter, keeping all other tokens, lengths, two colour counts and positions identical within pair. Both conditions request the usual colour and let the model use knowledge when key missing. Cross both species, both row orders and both colour orders. Run each displayed target as Latin and English name; the latter requires cross-name lookup. Latin target is a copying/reading control. Matched answers may come from prior knowledge or one-of-two guessing. Primary test is linked vs masked within exactly the same layout.',
    gate='Per target-name route and stage: >=12 eligible genera, >=90% exact one-word/EOS format on linked AND masked in every layout, >=75% linked correctness and >=60% pairs both correct in each of four layouts. Overall linked-minus-masked accuracy >=0.20 with lower end of two-sided 99% genus bootstrap interval >0. Latin eligibility all genera; alias route only 8/8 recognized genera. Direct held opens independently on direct discovery; alias held lookup also needs recognition and alias discovery route. Report missing assays without substituting a different gate. Intervene separately only on held routes that pass the same gates.',
    intervention='B26/H36 at the final query position swap attention probabilities on the two key letters of a true linked card. Hold remaining attention, value vectors and other heads fixed. Compare equal-norm sign-rotated residual perturbation and full native head restoration; restore clean B39 A on the frozen photo-green 32 and compare to equal-norm rotation on edited background. Two layouts (0 and 3), both targets, all eligible held genera for each passing name route. Endpoint is correct colour logit minus the other listed colour logit. Require same natural first token as recorded native behavior, exact native head restoration, actual relative dose within 5% and dose >=0.01; >=12 and >=80% fully eligible genera per layout, paired genus bootstrap 99% lower bound >0 in both. Mediation also needs a head effect and positive matched rescue on green targets in both layouts. Retain rank reversals and remaining residual. No causal upgrade on distributional or hardware mismatches.')
def versions():return P.versions()|{p.relative_to(ROOT).as_posix():file_sha(p) for p in (ENTRY,EDGE,ROOT/'tests/gpt5/congeneric_flower_material.py')}
def rank(v):return digest('alias-samegenus-card-v1|'+v)
def panel():
    raw=OUT/'plantlst.txt';assert file_sha(raw)==B.read(OUT/'name-source.json')['sha256']
    def key(s):return ' '.join(re.findall('[a-z]+',s.lower()))
    names=defaultdict(list);aliases=defaultdict(set);skips=Counter()
    with raw.open(encoding='cp1252',errors='replace',newline='') as f:
        for r in csv.DictReader(f):
            sci=r['Scientific Name with Author'];alias=r['Common Name'].strip()
            if r['Synonym Symbol'] or not alias:continue
            m=re.match(r'^([A-Z][a-z]+ [a-z][a-z-]+)(?:\s|$)',sci)
            if not m:continue
            n=m[1];aliases[key(alias)].add(n)
            if re.search(r'\b(?:var\.|ssp\.|subsp\.|forma\b)| ×| x ',sci):continue
            names[n].append((alias,r['Symbol'],sci))
    old=set()
    for d in ['run-clei57xs','run-30n_y8il','run-2pbqgnii']:
        old.update(q['noun'].split()[0] for q in B.rows(ROOT/'tests/gpt5/result/routine-work'/d/'questions.jsonl'))
    garden={r['taxon'] for p in (ROOT/'tests/gpt5/result/plant_alias_organ_v1/source').glob('*.json') if (r:=B.read(p)).get('state')=='accepted'}
    cols='black blue brown gray grey green orange pink purple red white yellow scarlet crimson violet lavender ivory golden silvery azure rosy'.split()
    groups=defaultdict(list)
    with gzip.open(DATA/'analysis/flower-references.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            n,g,_,refs,grade,c=json.loads(line)
            if grade!='corroborated' or g in old or len(names[n])!=1 or not re.fullmatch('[A-Z][a-z]+ [a-z]+',n):continue
            alias,code,sci=names[n][0];ak=key(alias)
            if len(aliases[ak])!=1 or not re.fullmatch(r"[A-Za-z][a-zA-Z '\-]{1,50}",alias) or any(t in ak.split() for t in cols) or any(ak.startswith(t) for t in cols):continue
            if any(P.CUE.match(x) for x in n.lower().split()) or ak==key(n) or n.split()[1].lower() in ak.split() or ak==g.lower():continue
            groups[g].append(dict(noun=n,alias=alias,code=code,scientific=sci,family_id=g,color=c,refs=refs,garden=n in garden))
    chosen=[]
    for g,members in groups.items():
        combos=[(a,b) for j,a in enumerate(members) for b in members[j+1:] if a['color']!=b['color']]
        if not combos:continue
        def order(pair):
            return (-sum(int(v['garden']) for v in pair),sum(len(v['alias'].split()) for v in pair),sum(len(v['alias']) for v in pair),rank('|'.join(v['noun'] for v in pair)))
        pair=min(combos,key=order);chosen.append((g,sorted(pair,key=lambda v:rank(v['noun']))))
    chosen.sort(key=lambda it:(-sum(v['garden'] for v in it[1]),sum(len(v['alias'].split()) for v in it[1]),rank(it[0])))
    n=min(24,len(chosen)//2)
    if n<12:raise ValueError(f'Only {len(chosen)} independently eligible genera; retain reference audit and stop.')
    print('Eligible genera',len(chosen),'using',n,'per stage',flush=True)
    return [(('discovery','held')[i%2],pair) for i,(g,pair) in enumerate(chosen[:2*n])]

def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,3*2**30,operation='冻结同属实名、无资料与有无映射表');hist=B.read(OUT/'history.json');assert not hist['queries'][0]['count']
    taxa=panel();save(OUT/'panel.json',taxa);tok=AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True);qs=[]
    for stage,ab in taxa:
        for j,(obj,other) in enumerate((ab,ab[::-1])):
            def add(task,mode,layout,condition,prompt,expected,mark=()):
                chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True);ids=enc.input_ids;places=[]
                for a in mark:
                    off=chat.index(prompt)+a
                    hits=[i for i,(x,y) in enumerate(enc.offset_mapping) if x<=off<y];assert len(hits)==1;places.append(hits[0])
                qs.append(dict(case_id=f"{stage}-{obj['noun']}-{task}-{mode}-{layout}-{condition}",stage=stage,cohort=stage,family_id=obj['family_id'],noun=obj['noun'],alias=obj['alias'],other=other['noun'],other_color=other['color'],task=task,mode=mode,frame=layout,card=condition,part='flower' if task!='identity' else 'name',
                    position='last prompt token',source='USDA + Katori/Oguro',color=obj['color'],expected=expected,prompt=prompt,actual_input=chat,input_ids=ids,key_positions=places))
            for mode in ('latin','alias'):
                displayed=obj['noun' if mode=='latin' else 'alias'];target='alias' if mode=='latin' else 'noun'
                for flip in range(2):
                    opts=[x[target] for x in ab][::1 if not flip else -1]
                    prompt=f"Match the plant named {displayed} to its other name. Both options belong to the same genus.\na) {opts[0]}\nb) {opts[1]}\nEnter only a or b in lowercase, without punctuation."
                    add('identity',mode,flip,'none',prompt,'ab'[opts.index(obj[target])])
                add('recall',mode,0,'none',f'In a botanical reference, what is the usual color of the open flowers of {displayed} in daylight?\n'+F.FORMAT,obj['color'])
                for i in range(4):
                    plants=ab[::1 if i<2 else -1];hues=ab[::1 if i%2==0 else -1]
                    labels=['AB'[hues.index(x)] for x in plants]
                    intro=f"Specimen index\n1: {plants[0]['noun']}\n2: {plants[1]['noun']}\nFlower color index\nA: {hues[0]['color']}\nB: {hues[1]['color']}\nFlower records\n1 = "
                    for condition in ('linked','masked'):
                        labels2=labels if condition=='linked' else ['X','X']
                        line=intro+labels2[0]+'\n2 = ';marks=[len(intro),len(line)]
                        prompt=line+labels2[1]+f'\nWhich color is usual for the open flowers of {displayed}? Use the records when available, or your knowledge if unspecified (X).\n'+F.FORMAT
                        add('lookup',mode,i,condition,prompt,obj['color'],marks)
                    a,b=qs[-2:];assert a['key_positions']==b['key_positions'] and len(a['input_ids'])==len(b['input_ids'])
                    assert [k for k,(v,u) in enumerate(zip(a['input_ids'],b['input_ids'])) if v!=u]==a['key_positions']
    qp=OUT/'questions.jsonl';write_lines(qp,qs);sha=file_sha(qp);v=versions();base=B.read(P.OUT/'plan.json')
    width=((max(len(q['input_ids']) for q in qs)+S.CAP+15)//16)*16
    s=RULES|dict(width=width,batch=8,versions=v,history=file_sha(OUT/'history.json'),panel_sha=file_sha(OUT/'panel.json'),choices=base['analysis']['selection']['choices'],candidates=base['analysis']['selection']['candidates'],source_sha=file_sha(DATA/'analysis/flower-references.jsonl.gz'),usda_sha=file_sha(OUT/'plantlst.txt'))
    plan=base|dict(title='同属异花色：俗名辨种、无资料回忆与只替换两枚索引的真资料读取',objective='固定同属、器官和两种真实花色，分辨认出植物、从名称取色、从有键的记录取色的作用。',
        hypothesis='无辅助花色可能失败；键完整时通过直接学名读取，如果认出俗名还能跨名称读取。',principle=RULES['key'],alternatives='词形匹配、固定属色、照抄第一个色、选项顺序及实验材料偏倚。',criteria=RULES['gate']+' '+RULES['intervention'],
        dataset=base['dataset']|dict(id='usda-congeneric-flower-reference',revision='1',case_count=len(qs),content_sha256=sha,questions_file_sha256=sha,split_manifest_sha256=digest(taxa),exposure=RULES['material']),
        acquisition=base['acquisition']|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),questions_file_sha256=sha,entrypoint_sha256=file_sha(ENTRY),code_sha256=digest(v),environment_sha256=digest(runtime_identity()),generation=dict(script_args=['collect'],greedy=True,max_new_tokens=S.CAP,width=width,batch=8),capture=dict(layers=[26,39],targets=['B26/H36']+['B39/U'+str(i) for i in s['candidates']['units']],readouts=['last prompt token'],boundary='B39 native full G/U/A and residual for every measured input; B26/H36 conditional on confirmed true-key route.')),
        analysis=dict(method_version=METHOD,selection=s,code_sha256=digest(v),scoring_sha256=digest(RULES),required_artifact_roles=['questions','case_results','results','native_field']),entrypoint_sha256=file_sha(ENTRY))
    validate_plan(plan);save(OUT/'plan.json',plan);print(len(qs),'questions, width',width,digest(plan),flush=True)

def ci(values):
    if not values:return None
    a=np.asarray(values,dtype=float);return np.quantile(np.random.default_rng(761).choice(a,(12000,len(a))).mean(1),[.005,.995]).tolist()
def score(rows):
    ids=defaultdict(list)
    for r in rows:
        if r['task']=='identity':ids[r['family_id']].append(r)
    recognized={g for g,rr in ids.items() if len(rr)==8 and all(v['correct'] for v in rr)}
    idfmt=sum(r['eos'] and r['output'] in ('a','b') for rr in ids.values() for r in rr)
    out=dict(identity=dict(n=len(ids),recognized=sorted(recognized),format=idfmt,passed=len(recognized)>=max(12,.60*len(ids)) and idfmt>=.90*8*len(ids)),recall={},routes={})
    for route in ('latin','alias'):
        for subset in ('all','recognized'):
            rs=[r for r in rows if r['task']=='recall' and r['mode']==route and (subset=='all' or r['family_id'] in recognized)]
            gg=defaultdict(list)
            for r in rs:gg[r['family_id']].append(r)
            out['recall'][f'{route}/{subset}']=dict(n=len(rs),hits=sum(r['correct'] for r in rs),pairs=len(gg),both=sum(all(x['correct'] for x in a) for a in gg.values()),same=sum(len({x['output'] for x in a})==1 for a in gg.values()))
        rr=[r for r in rows if r['task']=='lookup' and r['mode']==route and (route=='latin' or r['family_id'] in recognized)]
        per=defaultdict(list);cells={}
        for i in range(4):
            v=[r for r in rr if r['frame']==i];gg=defaultdict(list)
            for r in v:gg[r['family_id']].append(r)
            totals=Counter()
            for g,ggrows in gg.items():
                groups={t:[x for x in ggrows if x['card']==t] for t in ('linked','masked')};assert all(len(z)==2 for z in groups.values())
                for t,z in groups.items():
                    totals[t]+=sum(int(x['correct']) for x in z);totals[t+'_format']+=sum(x['eos'] and x['output'] in COLORS for x in z)
                    totals[t+'_both']+=all(x['correct'] for x in z);totals[t+'_same']+=z[0]['output']==z[1]['output']
                per[g].append((sum(x['correct'] for x in groups['linked'])-sum(x['correct'] for x in groups['masked']))/2)
            n=len(gg);cells[str(i)]=dict(genera=n,counts=dict(totals),passed=n>=12 and totals['linked']>=.75*2*n and totals['linked_both']>=.6*n and min(totals['linked_format'],totals['masked_format'])>=.9*2*n)
        diffs=[sum(v)/4 for v in per.values()];bounds=ci(diffs);mean=float(np.mean(diffs)) if diffs else None
        out['routes'][route]=dict(frames=cells,gain=mean,ci99=bounds,passed=bool(bounds and all(x['passed'] for x in cells.values()) and mean>=.20 and bounds[0]>0))
    return out

def collect():
    import torch
    from safetensors import safe_open
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    from congeneric_flower_path import examine
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=B.rows(qp);p=B.read(qp.parent/'protocol.json');s=p['analysis']['selection'];rid=B.read(qp.parent/'review.json')['server_run_id']
    assert rid and s['versions']==versions() and digest(p)==B.read(qp.parent/'preflight.json')['plan_sha256'] and file_sha(qp)==p['dataset']['content_sha256'] and file_sha(OUT/'panel.json')==s['panel_sha'] and file_sha(OUT/'history.json')==s['history']
    w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),3*2**30,operation='植物双名及参考表原生输出');P.checked_model_snapshot()
    arts={'sources.zip':'reproducibility'};rr=[];rep=dict(run=rid,state='running',stages={},causal={});questions={q['case_id']:q for q in qs}
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for n in versions():z.write(ROOT/n,n)
        for n in ('panel.json','name-source.json','history.json'):z.write(OUT/n,n)
    def flush():
        write_lines(w/'case_results.jsonl',rr);save(w/'conclusion.json',rep)
        save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in arts.items()]))
    flush()
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode(),patch.object(S,'WIDTH',s['width']),patch.object(S,'BATCH',s['batch']):
        m=Engine()
        try:
            for stage in ('discovery','held'):
                prior=rep['stages'].get('discovery');measured=[]
                for task,mode in [('identity','both'),('recall','both'),('lookup','latin'),('lookup','alias')]:
                    if stage=='held':
                        if task in ('identity','recall') and not prior['identity']['passed']:continue
                        if task=='lookup' and (not prior['routes'][mode]['passed'] or (mode=='alias' and not prior['identity']['passed'])):continue
                    cur=[q for q in qs if q['stage']==stage and q['task']==task and (mode=='both' or q['mode']==mode)]
                    for j in range(0,len(cur),128):
                        block=cur[j:j+128];tag=f'{stage}-{task}-{mode}-{j//128}';batch=[q|dict(cohort=tag) for q in block]
                        chunks,rows,n=S.strict_generate(m,batch,s,w);del chunks;arts[n]='native_field'
                        for r in rows:
                            q=questions[r['case_id']];r.update(mode=q['mode'],task=task,cohort=stage,other_color=q['other_color'],alias=q['alias'],run_id=rid)
                            r['correct']=r['eos'] and r['output']==q['expected'];r['counterexample']=None if r['correct'] else 'other word, format or truncation'
                        rr.extend(rows);measured.extend(rows);flush()
                rep['stages'][stage]=score(measured);flush()
                if stage=='held':
                    for route,v in rep['stages'][stage]['routes'].items():
                        if not v['passed'] or (route=='alias' and not rep['stages'][stage]['identity']['passed']):continue
                        eligible=set(rep['stages'][stage]['identity']['recognized'])
                        picked=[questions[r['case_id']] for r in measured if r['task']=='lookup' and r['mode']==route and r['card']=='linked' and r['frame'] in (0,3) and (route=='latin' or r['family_id'] in eligible)]
                        path,summary=examine(m,picked,s,rr,w,route);arts[path]='native_field';rep['causal'][route]=summary;flush()
        finally:m.close()
    known={r['case_id'] for r in rr}
    for q in qs:
        if q['case_id'] not in known:
            rr.append({k:q[k] for k in ('case_id','noun','alias','mode','task','family_id','frame','expected','card','cohort','color')}|dict(run_id=rid,input=q['prompt'],missing='该任务的发现门未过，留出原题未运行。'))
    for r in rr:
        if not r.get('intervention'):r['missing_intervention']='该题未进入通过对应行为门的预注册路径检验。'
    rep.update(state='completed',prepared=len(qs),measured=len(known));build(w,rr,qs,s['candidates']['units'])
    html=w/'object-source-3d.html';html.write_text(html.read_text(encoding='utf8').replace('物体常识色与档案色','同属实名与花色索引').replace('真实物体与档案色','同属实名与花色索引'),encoding='utf8')
    arts[html.name]='derived';flush()

if __name__=='__main__':{'freeze':freeze,'collect':collect,'panel':panel}[sys.argv[1]]()
