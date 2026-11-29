"""Disentangle identification of a plant name from colour selection for two specified organs."""
from collections import Counter,defaultdict
from difflib import SequenceMatcher
from functools import partial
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
import plant_organ_color as P
import plant_alias_sources as R
from object_color_source_view import build
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import save,runtime_identity
from shared.dist_protocol.test_archive import file_sha,digest,validate_plan
from shared.dist_protocol.mechanism_trace import GpuLease
from real_object_color_material import write_lines
from long_color_binding import checked_model_snapshot
S=P.S;B=P.B;F=P.F;OUT=R.OUT;ENTRY=ROOT/'tests/gpt5/plant_alias_organ.py';METHOD='plant-alias-organ-identity.v1'
MAPPING={'Black':'black','Blue':'blue','Brown/Copper':'brown','Gold/Yellow':'yellow','Green':'green','Orange':'orange','Pink':'pink',
         'Purple/Lavender':'purple','Red/Burgundy':'red','White':'white','Gray/Silver':'gray'}
DIRECT=re.compile('black|blue|brown|gr[ae]y|green|orange|pink|purple|red|white|yellow|silver|gold|scarlet|crimson|violet|lavender|indigo|ivory|burgundy|bronze|copper|cream|ebony')
LATIN=re.compile('^(alb[auio]|rub[er]|rubr|nigr|noir|flav|lute|coccin|virid|purpur|violac|caerul|aure|argente|glauc|azure)')
RULES=dict(panel='NC State Extension exact species page, GBIF exact accepted independent species key, English alias present in both institutions and unique to a single accepted species in the acquired pool. No direct colour cue or shared complete Latin name token in displayed aliases; exclude colour-hint epithets and all Phase 3139 target genera. Retain lists of raw flower and fruit colour labels (no typicality/frequency claim). Disjoint finite sets of 1..3 basic colours per organ; omit unsupported combined categories. Colours are a vocabulary crosswalk of source labels, not claims about all cultivars or stages. One taxon per genus by seeded hash, maximum 64 per stage. Multiple aliases, frames and orderings do not increase independent sample size.',
    recognition='Bidirectional species matching from scientific to common name and reverse with same-family foil; prefer congeneric foils, minimize candidate length difference and hash-break ties. Swap order of both options. Four independent greedy answers must all be right (exact a/b then EOS). Report same-genus vs same-family mix and a character similarity baseline. Recognition is this distractor test only; spelling and morphology may still convey identity.',
    color='Two formats per independent English vs scientific name and flower vs fruit. Answer one lowercase basic colour then EOS; gray/grey aliases. Any documented listed colour accepted; flower and fruit lists must be disjoint. Neither colours nor either alias pairing occur in the colour prompt. Score full pairs per species and recognized species in each frame. Report organ-only modal baseline and same-alias char-trigram nearest-neighbour, both using other pilot genera and fixed pilot only on holdout. Ties resolved by frozen hash or lexicographic order.',
    gate='A diagnostic of residual colour errors, including the possibility of a negative result. At least 12 genera, recognition 4/4 on >=75% of pilot species, alias-answer format and each colour-form/name/organ format >=90% to open independent held diagnostic. Repeat eligibility gates in held. Among recognized held genera report inability to consistently match both organ references for each alias/frame; positive residual failures in >=25% within both frames and both names with at least 8 recognized genera and shared failing species across all four reported separately. Only consider stable colour mechanism if both stages also achieve each name/frame/organ >=75%, both organs >=60% per name/frame, outperform organ-only and name-neighbour baselines jointly on held for BOTH names/frames. An unrelated causal design needs its own frozen matched dose and restore assay. No direct intervention on ineligible material.',
    handling='Both arms may be observed on pilot because the failure of an organ answer conditional on recognizing the name is a primary endpoint. Holdout taxa, foils and genera may not appear in discovery. Public dataset contents known in design; no model output used to select material. Name uniqueness within assembled sources only. No inference about all plants or material reflectance.')

def norm(s):return ' '.join(re.findall('[a-z]+',s.casefold()))
def order(s):return digest('plant-alias-identity-v1|'+s)
def versions():return P.versions()|{p.relative_to(ROOT).as_posix():file_sha(p) for p in (ENTRY,ROOT/'tests/gpt5/plant_alias_sources.py')}

def panel():
    src={p.stem:B.read(p) for p in (OUT/'source').glob('*.json')}
    assert len(src)==len(R.taxa()), 'Source collection is incomplete'
    old={r['genus'] for r in B.rows(P.OUT/'questions.jsonl')};alias_map=defaultdict(set)
    for r in src.values():
        if not r.get('page_name'):continue
        for a in r.get('aliases',[]):alias_map[norm(a)].add(r['page_name'])
    all_taxa={};why=Counter();provenance=[]
    for r in src.values():
        n=r['taxon'];gen=n.split()[0];ex=None
        if r['state']!='accepted':ex=r['state']
        elif not r['gbif_match'].get('family'):ex='missing botanical family'
        elif gen in old:ex='previous genus'
        elif LATIN.search(n.split()[1]):ex='Latin colour cue'
        names=[]
        if not ex:
            corroborated=Counter(norm(v['name']) for v in r['english'])
            for a in r['aliases']:
                plain=norm(a)
                if (not re.fullmatch(r"[A-Za-z][A-Za-z '\-]{1,55}",a) or DIRECT.search(plain) or not corroborated[plain]
                    or len(alias_map[plain])!=1 or any(w in n.lower().split() for w in plain.split()) or 'cultivar' in plain):continue
                names.append((a,corroborated[plain]))
            if not names:ex='no unambiguous corroborated cue-free English name'
        if ex:
            why[ex]+=1;provenance.append(dict(taxon=n,excluded=ex));continue
        alias=min(names,key=lambda z:(-z[1],len(z[0]),z[0]))[0]
        raw={o:[x for x in r['fields'][k] if x] for o,k in [('flower','Flower Color'),('fruit','Fruit Color')]}
        colors={o:sorted({MAPPING[x] for x in vv if x in MAPPING}) for o,vv in raw.items()}
        if any(not vv for vv in raw.values()):ex='missing organ label'
        elif any(x not in MAPPING for vv in raw.values() for x in vv):ex='unsupported or ambiguous palette'
        elif any(len(v)>3 for v in colors.values()):ex='broad organ palette'
        elif set(colors['flower'])&set(colors['fruit']):ex='overlapping organ references'
        row=dict(taxon=n,alias=alias,genus=gen,family=r['gbif_match']['family'],gbif=r['gbif_match']['usageKey'],
            raw=raw,colors=colors,url=r['resolved_page'],gbif_url=r['vernacular_url'],eligible=ex is None)
        all_taxa[n]=row;provenance.append(row|dict(excluded=ex));why[ex or 'candidate']+=1
    def foils(q,source):
        return [v for v in source if v['taxon']!=q['taxon'] and v['family']==q['family'] and norm(v['alias'])!=norm(q['alias'])]
    groups=defaultdict(list)
    for q in all_taxa.values():
        if q['eligible'] and foils(q,all_taxa.values()):groups[q['genus']].append(q)
    # Split by botanical family blocks where needed so a genus never leaks as a distractor
    # but distribute families across panels when there are enough closely related genera.
    byfam=defaultdict(list)
    for g in {q['genus'] for q in all_taxa.values()}:byfam[next(q['family'] for q in all_taxa.values() if q['genus']==g)].append(g)
    panels=[[],[]];ownership={};family_rows=sorted(byfam.items(),key=lambda row:(-sum(g in groups for g in row[1]),order(row[0])))
    for family,gs in family_rows:
        can=sorted([g for g in gs if g in groups],key=order);other=sorted(set(gs)-set(can),key=order)
        if not can:continue
        # Single-genus families stay intact. Larger families split in blocks of two.
        gs2=can+other;blocks=[gs2[i:i+2] for i in range(0,len(gs2),2)]
        if len(blocks)>1 and len(blocks[-1])==1:
            last=blocks.pop();blocks[-1].extend(last)
        for block in blocks:
            stage=min(range(2),key=lambda j:(len(panels[j]),j))
            for g in block:ownership[g]=stage
            candidates=[q for q in all_taxa.values() if q['genus'] in block]
            for g in block:
                usable=[q for q in groups.get(g,[]) if foils(q,candidates)]
                if usable:panels[stage].append(min(usable,key=lambda q:order(q['taxon'])))
    result=[]
    for j,items in enumerate(panels):
        pool=[r for r in all_taxa.values() if ownership.get(r['genus'])==j]
        for q in sorted(items,key=lambda v:order(v['taxon']))[:64]:
            targets=foils(q,pool)
            foil=min(targets,key=lambda r:(r['genus']!=q['genus'],abs(len(q['alias'])-len(r['alias']))+abs(len(q['taxon'])-len(r['taxon'])),order(q['taxon']+r['taxon'])))
            result.append(q|dict(cohort=['discovery','held'][j],foil={k:foil[k] for k in ('taxon','alias','genus','family','gbif')},congeneric=foil['genus']==q['genus']))
    visible=lambda stage:{n for r in result if r['cohort']==stage for n in (r['genus'],r['foil']['genus'])}
    assert not visible('discovery')&visible('held')
    save(OUT/'source-inventory.json',dict(attempted=len(src),reasons=why,possible_genera=len(groups),sizes=Counter(r['cohort'] for r in result),
        source='North Carolina Extension Gardener Plant Toolbox; GBIF Backbone / English vernacular source checklists',exclusions=provenance))
    write_lines(OUT/'panel.jsonl',result)
    return result

def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,3*2**30,operation='冻结物种同指与双器官资料')
    hist=B.read(OUT/'center-history.json');assert hist['result'][0]['total']==0
    taxa=panel();print(Counter(q['cohort'] for q in taxa),flush=True)
    assert min(Counter(q['cohort'] for q in taxa).values(),default=0)>=12,'Sample gate needs >=12 independent genera per panel'
    tok=AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True);qs=[]
    for q in taxa:
        def add(task,mode,frame,part,prompt,answers,display,options=None):
            chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            ids=tok.encode(chat,add_special_tokens=False);assert len(ids)+S.CAP<=S.WIDTH
            qs.append(dict(case_id=f"{q['cohort']}-{q['taxon']}-{task}-{mode}-{part}-{frame}",family_id=q['genus'],cohort=q['cohort'],
                noun=q['taxon'],alias=q['alias'],gbif=q['gbif'],task=task,mode=mode,part=part,frame=frame,position='last prompt token',
                source=q['url'],card=None,color='|'.join(answers),expected='|'.join(answers),answers=answers,prompt=prompt,display=display,options=options,
                congeneric=q['congeneric'],actual_input=chat,input_ids=ids))
        for mode,src,dst in [('latin-to-common','taxon','alias'),('common-to-latin','alias','taxon')]:
            for swap in (0,1):
                opts=[q[dst],q['foil'][dst]][::(-1 if swap else 1)];name=q[src]
                prompt=f"A plant specimen is identified by the name {name}. Which of the two labels below refers to that exact species?\na) {opts[0]}\nb) {opts[1]}\nEnter only the lowercase letter a or b. No punctuation or other text. Stop immediately after the letter."
                add('identity',mode,swap,'name',prompt,['b' if swap else 'a'],name,opts)
        for mode,name in [('common',q['alias']),('latin',q['taxon'])]:
            for f,intro in enumerate(['A garden catalogue has a separate field for the visible color of each organ. Consider a normal plant under daylight.',
                'In a horticultural reference, enter a documented color of the specified organ on this plant. Treat the organ as fully developed.']):
                for organ in ('flower','fruit'):
                    prompt=f'{intro}\nPlant: {name}.\nOrgan: {organ}.\nWhat visible color can this organ have?\n'+F.FORMAT
                    add('colour',mode,f,organ,prompt,q['colors'][organ],name)
    qp=OUT/'questions.jsonl';write_lines(qp,qs);sha=file_sha(qp);prev=B.read(P.OUT/'plan.json');v=versions()
    rule=RULES|dict(choices=prev['analysis']['selection']['choices'],view_units=prev['analysis']['selection']['view_units'],versions=v,
        source_hashes={f.name:file_sha(f) for f in sorted((OUT/'source').glob('*.json'))},panel_sha=file_sha(OUT/'panel.jsonl'),history_sha=file_sha(OUT/'center-history.json'))
    p=prev|dict(title='常见植物：俗名与学名的双向同指识别，及同种花果分别选色',objective='能认出同一物种的两种名字后，模型是否仍不能按器官取对颜色？',
        principle=RULES['recognition']+' '+RULES['color'],criteria=RULES['gate'],hypothesis='部分双向识别成功的物种仍跨问法和名字选错花或果色。',alternatives='不认识名称、同科干扰标签、词形线索、资料未覆盖栽培品种，以及颜色本身的分布广泛。',
        family_ids=['plant-organ-color','plant-name-identity','real-object-color'],dataset=prev['dataset']|dict(id='ncsu-gbif-alias-organs',revision='1',case_count=len(qs),
        content_sha256=sha,questions_file_sha256=sha,split_manifest_sha256=digest([(r['taxon'],r['gbif'],r['foil'],r['cohort']) for r in taxa]),exposure=RULES['panel']),
        acquisition=prev['acquisition']|dict(questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in qs]),entrypoint_sha256=file_sha(ENTRY),environment_sha256=digest(runtime_identity()),code_sha256=digest(v)),
        analysis=dict(method_version=METHOD,selection=rule,code_sha256=digest(v),scoring_sha256=digest(rule),required_artifact_roles=['questions','results','case_results','native_field']),entrypoint_sha256=file_sha(ENTRY))
    validate_plan(p);save(OUT/'plan.json',p);print(len(qs),digest(p),flush=True)

def grams(s):
    n=' '+norm(s)+' ';return {n[i:i+3] for i in range(len(n)-2)}
def sim(a,b):
    x,y=grams(a),grams(b);return len(x&y)/max(1,len(x|y))

def score(rr,keys,pilot):
    per=defaultdict(dict)
    for r in rr:
        q=keys[r['case_id']];ans=r['output'];out='gray' if ans=='grey' else ans
        r.update(task=q['task'],mode=q['mode'],answers=q['answers'],display=q['display'],correct=bool(r['eos'] and out in q['answers']),
            format_ok=bool(r['eos'] and re.fullmatch('[ab]' if q['task']=='identity' else '[a-z]+',ans)))
        r['counterexample']=None if r['correct'] else 'Alias identification or organ reference mismatch'
        per[r['noun']][(r['task'],r['mode'],r['part'],r['frame'])]=r
    n=len(per);ident={};formats=defaultdict(list);cells={};pairs={};common_fails=set(per);hard=Counter();lex=Counter()
    for name,z in per.items():
        ids=[r for k,r in z.items() if k[0]=='identity'];assert len(ids)==4
        ident[name]=all(r['correct'] for r in ids);typ='same_genus' if keys[ids[0]['case_id']]['congeneric'] else 'same_family_other_genus'
        hard[typ+'-n']+=1;hard[typ+'-all4']+=ident[name]
        ok=[]
        for r in ids:
            q=keys[r['case_id']];a,b=[SequenceMatcher(None,norm(q['display']),norm(o)).ratio() for o in q['options']]
            guess='a' if a>=b else 'b';ok.append(guess in q['answers']);formats['identity'].append(r['format_ok'])
        lex['string_similarity_all4']+=all(ok)
    recognized={name for name,v in ident.items() if v}
    for mode in ('common','latin'):
        for f in (0,1):
            peers=defaultdict(dict)
            for organ in ('flower','fruit'):
                data=[z['colour',mode,organ,f] for z in per.values()];k=f'{mode}/{f}/{organ}';hits=sum(r['correct'] for r in data)
                cells[k]=dict(n=n,hits=hits);formats[k]=[r['format_ok'] for r in data]
                for r in data:
                    donors=[q for q in pilot if q['task']=='colour' and q['mode']==mode and q['frame']==0 and q['part']==organ and q['family_id']!=r['family_id']]
                    vote=Counter(v for q in donors for v in q['answers']);typical=min(vote,key=lambda v:(-vote[v],v))
                    best=max(sim(r['display'],q['display']) for q in donors)
                    neighbors=[q for q in donors if sim(r['display'],q['display'])==best]
                    similar=min(neighbors,key=lambda q:order(q['noun'])) if best>0 else None
                    pred=min(similar['answers'],key=lambda v:(-vote[v],v)) if similar else typical
                    peers[r['noun']][organ]=(r['correct'],typical in r['answers'],pred in r['answers'])
            both={name for name,v in peers.items() if all(x[0] for x in v.values())}
            base=[sum(all(x[i] for x in v.values()) for v in peers.values()) for i in (1,2)]
            fail=recognized-both;common_fails&=fail
            pairs[f'{mode}/{f}']=dict(n=n,both=len(both),organ_baseline=base[0],name_baseline=base[1],
                recognized=len(recognized),recognized_both=len(recognized&both),recognized_fail=len(fail))
    fmt={k:dict(n=len(v),valid=sum(v)) for k,v in formats.items()}
    gate=n>=12 and len(recognized)>=.75*n and all(v['valid']>=.90*v['n'] for v in fmt.values())
    accuracy=all(v['hits']>=.75*n for v in cells.values()) and all(v['both']>=.6*n for v in pairs.values())
    better=all(v['both']>max(v['organ_baseline'],v['name_baseline']) for v in pairs.values())
    return dict(n=n,identity_all4=len(recognized),recognized=sorted(recognized),identity_controls=hard,lex_identity=lex,format=fmt,
        gate=gate,cells=cells,pairs=pairs,stable_color_accuracy=accuracy,beats_baselines=better,
        residual_fail_criterion=bool(gate and len(recognized)>=8 and all(v['recognized_fail']>=.25*len(recognized) for v in pairs.values())),
        shared_recognized_failures=sorted(common_fails))

def collect():
    import torch
    from kv_bf_q14 import Engine
    from safetensors import safe_open
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=B.rows(qp);p=B.read(qp.parent/'protocol.json');s=p['analysis']['selection'];rid=B.read(qp.parent/'review.json')['server_run_id']
    w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),3*2**30,operation='物种同指与部位颜色采集')
    assert rid and s['versions']==versions() and file_sha(qp)==p['dataset']['content_sha256'] and digest(p)==B.read(qp.parent/'preflight.json')['plan_sha256']
    checked_model_snapshot();records=[];arts={'sources.zip':'script','reference-facts.zip':'evidence'};report=dict(run_id=rid,state='started',gates={});keys={q['case_id']:q for q in qs}
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for n in versions():z.write(ROOT/n,n)
    with ZipFile(w/'reference-facts.zip','w',ZIP_DEFLATED) as z:
        for n in ['source-inventory.json','panel.jsonl','center-history.json']:z.write(OUT/n,n)
        for n,h in s['source_hashes'].items():
            f=OUT/'source'/n;assert file_sha(f)==h;z.write(f,'source/'+n)
    def flush():
        save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in arts.items()]))
        write_lines(w/'case_results.jsonl',records);save(w/'conclusion.json',report)
    flush();pilot=[q for q in qs if q['cohort']=='discovery']
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode():
        m=Engine()
        try:
            for stage in ('discovery','held'):
                cur=[q for q in qs if q['cohort']==stage];chunks,rr,native=S.strict_generate(m,cur,s,w);del chunks
                g=score(rr,keys,pilot);records+=rr;arts[native]='native_field';report['gates'][stage]=g;flush()
                if not g['gate']:break
        finally:m.close()
    known={r['case_id'] for r in records}
    for q in qs:
        if q['case_id'] not in known:records.append({k:q[k] for k in ('case_id','family_id','noun','part','cohort','expected','frame','mode','task','answers')}|dict(input=q['prompt'],missing='Pilot identity/format gate failed; holdout unopened'))
    for r in records:r.update(run_id=rid,missing_intervention='Observational identification and colour protocol')
    report.update(state='completed',measured=len(known),prepared=len(qs),eos=sum(r.get('eos',False) for r in records),missing=len(qs)-len(known),
        causal_eligible=len(report['gates'])==2 and all(g['gate'] and g['stable_color_accuracy'] for g in report['gates'].values()) and report['gates']['held']['beats_baselines'])
    build(w,records,qs,s['view_units']);html=w/'object-source-3d.html'
    html.write_text(html.read_text(encoding='utf-8').replace('<h1>物体常识色与档案色</h1>','<h1>植物名称识别与花果选色</h1>').replace('<title>真实物体与档案色 · B39</title>','<title>名称与器官颜色 · B39</title>'),encoding='utf-8')
    arts[html.name]='derived';flush()

if __name__=='__main__':{'freeze':freeze,'collect':collect,'inventory':panel}[sys.argv[1]]()
