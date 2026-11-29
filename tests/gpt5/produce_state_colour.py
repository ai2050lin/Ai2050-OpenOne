"""Real-cultivar surface colour: same identity, one state change, independent controls."""
from collections import Counter,defaultdict
from difflib import SequenceMatcher
from functools import partial
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import flower_species_pair as P
from produce_state_sources import OUT,METHOD
from produce_state_panel import keys,read
from real_object_color_material import COLORS,write_lines
from object_color_source_view import build
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import runtime_identity,save
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan
B,F,S=P.B,P.F,P.S
ENTRY=ROOT/'tests/gpt5/produce_state_colour.py'
RULES=dict(scope='CGN same accession AND experiment, with one consistent documented single basic hue at each stage. Crop-stage reference predictors count one vote per accession. UCR records pair skin color unripe and ripe within named heading. Californian pears and Cavendish are independent commercial calibration cases. Ripe for Solanaceae means botanical maturity, including an eggplant past its market stage. For the other crops both stages are after picking. D65 or exact physical illumination of source specimens is unknown; prompts hold neutral daylight constant. Collection varieties need not be familiar to the model.',
    panel='CGN preserved all missing or ambiguous, choose cultivar names with no overt colour cue. Balance ordinary versus atypical transitions separately per crop. UCR stable and changing independently sampled; distinct name roots across sampled entities. New cultivar families within crop are held. Only after a full discovery/held pass open a separate whole botanical family (two mango cultivars), which is a limited transfer diagnostic.',
    tasks='Each prompt independent, no answer word provided. Two English phrasings, both stages. Separate variety-only crop identification; name-only and stage-only baselines, both pure stage and crop+stage. Also frozen name-trigram predictor and empirical crop-stage predictor trained on unsampled reference rows. Whole answer and EOS, 12 tokens. A cultivar counts as pair-correct only when both physical states are correct. No consensus among different outputs is substituted for correctness.',
    gate='Per collection: each stratum, both frames, >=5 cultivars, >=90% strict basic-word+EOS, >=75% correct at each individual stage and >=60% both states correct. At least half the cultivars in each stratum must also identify their crop from the name alone. Per frame mean two-stage accuracy gain relative to the strongest aggregate baseline from object-only, crop-stage, stage-only, unsampled crop-stage and name-trigram >0.10 with 99% paired cultivar bootstrap lower >0; this incremental test uses exception strata (CGN) or both changed and stable (UCR). Bootstrap resamples cultivars, not prompts. No held opening if discovery fails. Report calibration separately and descriptive recognized-only subset. Family-transfer and up/downstream edits require same gate on new held cultivars. A standalone behavioral pass does not establish a head edge.',
    mechanism='Only after discovery behavior passes: source discovery/predictions are a separately frozen registered acquisition before opening any mechanistic holdout, using exact object/state spans and terminal readout. Search head residual writes and G/U contributions on discovery, freeze predicted direction and candidate edges before held. Head V/O path block, actual equal-dose rotation, physically restored native + B39 group-only rescue with matched control. Constrain claims to original crop/panel/endpoint; execution and missing paths explicitly recorded.')
def versions():
    return P.versions()|{(ROOT/'tests/gpt5'/n).relative_to(ROOT).as_posix():file_sha(ROOT/'tests/gpt5'/n)
        for n in ('produce_state_colour.py','produce_state_panel.py','produce_state_sources.py','cgn_produce_colours.py')}
def scope(row):return 'avocado' if row['crop']=='avocado' else 'genebank'
def gram(w):
    w=' '+w.lower()+' ';return {w[i:i+3] for i in range(len(w)-2)}
def predictions(panel):
    rows=B.rows(OUT/'accessions.jsonl')+read(OUT/'ucr-reference.json')['items']
    withheld=set().union(*(keys(r['name']) for r in panel))
    train=[r for r in rows if r['colors'] and not keys(r['name'])&withheld and r['id'] not in {p['id'] for p in panel}]
    out={}
    for obj in panel:
        subset=[r for r in train if r['crop']==obj['crop']]
        if not subset:continue
        def mode(rs):return [Counter(r['colors'][i] for r in rs).most_common(1)[0][0] for i in range(2)]
        def sim(r):
            a,b=gram(r['name']),gram(obj['name']);return (len(a&b)/max(1,len(a|b)),r['id'])
        near=sorted([r for r in subset if r['name']],key=sim,reverse=True)[:5]
        out[obj['id']]=dict(crop_state=mode(subset),spelling=mode(near),nearest=[r['id'] for r in near],reference_n=len(subset))
    return out
def stages(crop,frame):
    if crop in ('eggplant','pepper','tomato','plant-stage'):
        return (['immature, before final ripening','at full botanical ripeness, with fully developed seeds'] if not frame else
                ['while the fruit was still developing on the plant','once the fruit finished maturing on the plant'])
    return (['full-sized, freshly picked and still firm before ripening','fully ripe and ready to eat, before any spoilage'] if not frame else
            ['when first harvested, before softening','after normal postharvest ripening to eating quality'])

def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,2*2**30,operation='冻结果实状态原题和基线')
    panel=read(OUT/'panel.json');tok=AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True)
    assert not read(OUT/'history.json')['queries'][0]['total']
    qs=[]
    def make(obj,task,frame,state):
        name,crop=obj['name'],obj['crop'];specific=task in ('paired','object','identity')
        entity=(name+' '+crop) if specific else ('a '+crop if task=='crop-stage' else 'a fruit')
        state_text='' if state<0 else stages(crop,frame)[state]
        if task=='identity':
            prompt=f"A produce cultivar is named '{name}'. What kind of fruit or vegetable is this cultivar? Give only the common English crop name in lowercase, without punctuation."
            span=name;answer=crop
        else:
            context=state_text if state>=0 else ('stage not recorded' if frame==0 else 'without a maturity observation')
            if not frame:prompt=f'A produce inspection records the appearance of {entity} in neutral daylight. The stage of this intact fruit is {context}. What basic color would you usually see on its outer skin?'
            else:prompt=f'Consider {entity} {context}. An observer outdoors examines only the uncut exterior, away from glare or shadow. Fill in the single most typical visible surface hue.'
            prompt+='\n'+F.FORMAT;span=entity;answer=obj['colors'][state] if task=='paired' else None
        chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        enc=tok(chat,add_special_tokens=False,return_offsets_mapping=True)
        def locate(s):
            if not s:return []
            start=chat.index(prompt)+prompt.index(s);end=start+len(s)
            return [j for j,(a,b) in enumerate(enc.offset_mapping) if a<end and b>start]
        qs.append(dict(case_id=f"{obj['stage']}/{obj['id']}/{task}/{frame}/{state}",obj=obj['id'],family_id=obj['family_key'],noun=name+' '+crop if specific else entity,
            crop=crop,part='intact exterior',color=answer,expected=answer,reference_colors=obj['colors'],frame=frame,state=state,task=task,source=obj.get('source','baseline'),
            card=None,cohort=obj['stage'],sample_stage=obj['stage'],stratum=obj['stratum'],position='last prompt token',prompt=prompt,actual_input=chat,input_ids=enc.input_ids,
            entity_tokens=locate(span),state_tokens=locate(state_text)))
    for o in panel:
        make(o,'identity',0,-1)
        for f in (0,1):
            make(o,'object',f,-1)
            for st in (0,1):make(o,'paired',f,st)
    for crop in sorted({r['crop'] for r in panel}|{'plant-stage','harvest-stage'}):
        o=dict(id='control:'+crop,crop=crop,name='',stage='family-control' if crop=='mango' else 'control',stratum='baseline',colors=[None,None],family_key='control:'+crop)
        for f in (0,1):
            for st in (0,1):make(o,'state' if crop in ('plant-stage','harvest-stage') else 'crop-stage',f,st)
    assert len(qs)==len({q['case_id'] for q in qs})
    forecasts=predictions(panel);save(OUT/'baselines.json',forecasts)
    qp=OUT/'questions.jsonl';write_lines(qp,qs);h=file_sha(qp);old=read(P.OUT/'plan.json');v=versions()
    source_files=['history.json','source-summary.json','cgn-sources.json','ucr-reference.json','accessions.jsonl','paired-source-cells.jsonl.gz','baselines.json','panel.json','panel-selection.json']
    selection=RULES|dict(versions=v,files={n:file_sha(OUT/n) for n in source_files},
        width=((max(len(q['input_ids']) for q in qs)+S.CAP+15)//16)*16,batch=8,candidates=old['analysis']['selection']['candidates'],choices=old['analysis']['selection']['choices'])
    acq=old['acquisition']|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),questions_file_sha256=h,entrypoint_sha256=file_sha(ENTRY),environment_sha256=digest(runtime_identity()),code_sha256=digest(v),
        generation=dict(script_args=['collect'],greedy=True,max_new_tokens=S.CAP,thinking=False,batch=8,width=selection['width']),capture=dict(layers=[39],readouts=['last prompt token'],boundary='Full native BF16 G/U/A/post/y, token-level output IDs; object/state input spans indexed; upstream causal field requires new gated run.'))
    plan=old|dict(title='同一真实品种果皮在成熟前后何时改变选词：同色品种、物类先验和独立品种对照',objective='对象与部位不变，成熟状态改变时能否在两种问法上选对两端颜色，并超过物类加状态的先验？',
        hypothesis='常见阶段趋势可能容易命中；只有模型还能区分同作物的异例与不变色品种，才支持提取具体身份。',alternatives='物类先验、只看阶段、拼写猜色、答题格式和不同品种的外观差异。',principle=RULES['tasks'],criteria=RULES['gate'],
        family_ids=['real-object-color','fruit-surface-state','fixed-cultivar-two-stages'],dataset=old['dataset']|dict(id='cgn-ucr-named-produce-state',case_count=len(qs),content_sha256=h,questions_file_sha256=h,split_manifest_sha256=digest(panel),exposure=RULES['panel']),
        acquisition=acq,entrypoint_sha256=file_sha(ENTRY),analysis=dict(method_version=METHOD,selection=selection,code_sha256=digest(v),scoring_sha256=digest(RULES),required_artifact_roles=['questions','case_results','results','native_field']))
    validate_plan(plan);save(OUT/'plan.json',plan);print(len(qs),'frozen prompts; width',selection['width'],digest(plan),flush=True)

def score(records,stage,group,qs,forecasts):
    pool=[r for r in records if r['sample_stage']==stage and r['task']=='paired' and (group=='all' or scope(r)==group)]
    groups=defaultdict(list);by={(r['obj'],r['task'],r['frame'],r['state']):r for r in records}
    for r in pool:groups[r['obj']].append(r)
    cells=defaultdict(Counter);effects=defaultdict(list);examples={}
    def answer(r):return r['output'] if r and r['eos'] else None
    accepted={'pepper':('pepper','bell pepper','chili pepper','chilli pepper','sweet pepper','chili','chilli','capsicum'),'eggplant':('eggplant','aubergine')}
    for k,rr in groups.items():
        assert len(rr)==4
        r=rr[0];crop=r['crop'];label=crop+'/'+r['stratum'];identity=answer(by[k,'identity',0,-1]) in accepted.get(crop,(crop,))
        examples[k]=dict(identified=identity,frames={})
        for f in (0,1):
            a=sorted([r for r in rr if r['frame']==f],key=lambda v:v['state']);assert [r['state'] for r in a]==[0,1]
            expected=[r['expected'] for r in a];observed=[answer(r) for r in a]
            actual=sum(pred==tgt for pred,tgt in zip(observed,expected));stats=cells[f,label]
            stats.update(dict(n=1,identified=int(identity),fmt=sum(x in COLORS for x in observed),early=int(observed[0]==expected[0]),late=int(observed[1]==expected[1]),both=int(actual==2),
                recognized_both=int(identity and actual==2),same=int(observed[0]==observed[1]),text_both=int(all(pred==tgt for pred,tgt in zip(observed,expected)))))
            stage_control='plant-stage' if crop in ('eggplant','pepper','tomato') else 'harvest-stage'
            preds={'object':[answer(by[k,'object',f,-1])]*2,'crop_stage':[answer(by.get(('control:'+crop,'crop-stage',f,st))) for st in (0,1)],
                   'only_stage':[answer(by.get(('control:'+stage_control,'state',f,st))) for st in (0,1)]}
            if k in forecasts:preds.update(observed_crop=forecasts[k]['crop_state'],spelling=forecasts[k]['spelling'])
            hits={p:sum(x==y for x,y in zip(v,expected)) for p,v in preds.items()};examples[k]['frames'][str(f)]=dict(expected=expected,output=observed,hits=actual,baselines=hits)
            if r['stratum']=='exception' or group=='avocado':
                effects[f].append((actual,hits))
            for p,h in hits.items():stats['hits_'+p]+=h;stats['both_'+p]+=int(h==2)
    tests={}
    for f,data in effects.items():
        labels=sorted(set.intersection(*(set(x[1]) for x in data)));contrasts=np.array([[(x-y[k])/2 for k in labels] for x,y in data])
        delta=float(contrasts.mean(0).min());index=np.random.default_rng(3144).integers(0,len(data),(12000,len(data)))
        ci=np.quantile(contrasts[index].mean(1).min(1),[.005,.995]).tolist()
        tests[str(f)]=dict(n=len(data),delta=delta,ci99=ci,comparators=labels,passed=delta>.1 and ci[0]>0)
    table={str(f)+'/'+l:dict(v)|dict(passed=v['n']>=5 and v['fmt']>=1.8*v['n'] and min(v['early'],v['late'])>=.75*v['n'] and v['both']>=.6*v['n'] and v['identified']>=.5*v['n']) for (f,l),v in cells.items()}
    return dict(entities=len(groups),cells=table,effects=tests,passed=bool(table and all(v['passed'] for v in table.values()) and len(tests)==2 and all(v['passed'] for v in tests.values())),entities_detail=examples)

def collect():
    import torch
    from safetensors import safe_open
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);p=read(qp.parent/'protocol.json');s=p['analysis']['selection'];qs=B.rows(qp);qmap={q['case_id']:q for q in qs}
    rid=read(qp.parent/'review.json')['server_run_id'];assert rid and s['versions']==versions() and digest(p)==read(qp.parent/'preflight.json')['plan_sha256']
    assert file_sha(qp)==p['dataset']['content_sha256'] and all(file_sha(OUT/n)==v for n,v in s['files'].items())
    w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),2*2**30,operation='果实状态原生观测');P.checked_model_snapshot()
    forecasts=read(OUT/'baselines.json');arts={'sources.zip':'reproducibility'};rec=[];report=dict(run=rid,state='running',gates={},causal={})
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for n in versions():z.write(ROOT/n,n)
        for n in s['files']:z.write(OUT/n,n)
    def flush():
        write_lines(w/'case_results.jsonl',rec);save(w/'conclusion.json',report)
        save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in arts.items()]))
    flush()
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode(),patch.object(S,'WIDTH',s['width']),patch.object(S,'BATCH',s['batch']):
        m=Engine()
        try:
            for stage in ('control','calibration','discovery','held','family-control','family-transfer'):
                cur=[q for q in qs if q['sample_stage']==stage]
                if stage=='held':
                    cur=[q for q in cur if report['gates']['discovery/'+scope(q)]['passed']]
                if stage in ('family-control','family-transfer') and not any(report['gates'].get('held/'+g,{}).get('passed') for g in ('avocado','genebank')):continue
                for j in range(0,len(cur),96):
                    chunk=[q|dict(cohort=f'{stage}-{j//96}') for q in cur[j:j+96]]
                    native,rr,n=S.strict_generate(m,chunk,s,w);del native;arts[n]='native_field'
                    for r in rr:
                        q=qmap[r['case_id']]
                        for k in ('obj','crop','sample_stage','state','task','stratum'):r[k]=q[k]
                        r['run_id']=rid;r['correct']=r['eos'] and r['output']==q['expected'] if q['expected'] is not None else None
                        r['counterexample']='different or incomplete answer' if r['correct'] is False else None
                    rec+=rr;flush()
                if stage in ('calibration','discovery','held','family-transfer'):
                    for group in (('genebank','avocado') if stage in ('discovery','held') else ('all',)):
                        report['gates'][stage+'/'+group]=score(rec,stage,group,qmap,forecasts)
                    flush()
        finally:m.close()
    seen={r['case_id'] for r in rec}
    for q in qs:
        if q['case_id'] not in seen:rec.append({k:q[k] for k in ('case_id','obj','crop','noun','family_id','cohort','sample_stage','task','stratum','color','state','expected','frame','source','card')}|dict(run_id=rid,input=q['prompt'],missing='上一独立面板的冻结行为门未过，本题未运行。'))
    for r in rec:r['missing_intervention']='上游头和下游恢复只在独立行为通过后另行冻结验证。'
    build(w,rec,qs,s['candidates']['units'])
    html=w/'object-source-3d.html';html.write_text(html.read_text(encoding='utf8').replace('物体常识色与档案色','同一品种的果皮成熟状态').replace('真实物体与档案色','品种与果皮'),encoding='utf8')
    arts[html.name]='derived';report.update(state='completed',prepared=len(qs),measured=len(seen));flush()

if __name__=='__main__':{'freeze':freeze,'collect':collect}[sys.argv[1]]()
