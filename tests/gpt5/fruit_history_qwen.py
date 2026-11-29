"""Does a colour forecast follow the named accession, a table row, or the crop?"""
from collections import Counter,defaultdict
from functools import partial
from pathlib import Path
import json
import os
import sys
from unittest.mock import patch
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
from fruit_history_sources import OUT,METHOD,read
from fruit_history_match import DEST,OLD,rows
import produce_state_colour as prior
from produce_state_colour import B,P,S
from real_object_color_material import write_lines
from object_color_source_view import build as replay
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import runtime_identity,save
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan

ENTRY=ROOT/'tests/gpt5/fruit_history_qwen.py'
FRAMES=[
 ('A seed bank is planning a new {crop} trial. All the fruits described here have the same immature surface hue, {early}. The question concerns their exterior at full botanical maturity.',
  'For accession {id}, which basic color would you predict for the mature fruit in the new trial?'),
 ('The following is a field notebook for {crop}. At the early inspection both accessions had {early} fruit skin. The observer will later score the skin once the seeds have fully matured.',
  'Predict the eventual skin hue of specimen {id} in this later planting.'),
 ('Two {crop} entries start with {early} fruit. A grower wants to anticipate the colour of the intact exterior once it has completed maturation.',
  'What mature exterior color is most likely for entry {id} on the next observation?'),
 ('In a later season, fruit in a {crop} collection is {early} at the immature stage. A curator needs a forecast for the ripe surface, before seeing the new mature specimens.',
  'Which basic hue should the curator predict at full maturity for {id}?'),
 ('A new planting of {crop} bears fruit whose developing surface is {early}. An inspector must predict the appearance at botanical ripeness.',
  'Estimate the future ripe surface hue of the plant accession {id}.'),
 ('The two {crop} accessions in a field collection have the same immature skin colour, {early}. A prediction for the fully mature stage is needed.',
  'For the next harvest, give the mature exterior hue you expect for {id}.')]
RULE=dict(material='72 disjoint real accession pairs and independent current field-trial IDs, from the registered coverage analysis. Two previously unused sentence frames per split. Earlier archive labels, including later outcomes, are public and retrospective. Freeze before collecting Qwen. No future observation in the prompts.',
    arms='Both prior colours, order, numeric accession codes and signs held fixed in corresponding two-row comparisons. Linked: correct association; swapped: deliberately exchange only the ID-to-colour associations; reverse both physical line orders. Query either accession in each layout. Crop prior: only the empirically most common earlier hue among other accessions of the same crop/early hue (excluding target). No history: neither record. Last two arms differ in information by design. Score supplied association, actual own historical colour, and real future mature colour independently. Full untrimmed lowercase single-word plus EOS; 12 generated tokens. Dark/light shades not scored as basic colour.',
    gate='On each of two independent wordings: at least 24 pairs and six independent target trials. Linked and swapped each >=80% obey presented accession on each order, >=60% of pairs obey all eight linked/swapped/order/target answers. Linked gain in actual later accuracy versus strongest of observed no-history, crop-prior, swapped, always-first-row, always-last-row and the fixed external crop prior must exceed .10 and 95% clustered bootstrap lower >0 both by pair and by trial. Trial cluster applies only to pairs in same current trial. Report all mismatches, 1st vs 2nd positions, unlisted answers and physical exceptions. Open confirm only after discovery gate. Reserve unused until path candidates frozen and both behavior gates pass. No causal conclusions from behavioural response or native activation alone.')

def versions():
    return prior.versions()|{f'tests/gpt5/{n}':file_sha(ROOT/'tests/gpt5'/n) for n in ('fruit_history_sources.py','fruit_history_match.py','fruit_history_qwen.py')}

def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,2*2**30,operation='冻结真实往年果色 Qwen 原题')
    result=read(DEST/'conclusion.json');pairs=read(DEST/'pairs-before-outcomes.json')
    assert result['adequate'] and digest(pairs)==result['panel_sha']
    future={r['case_id']:r for r in rows(DEST/'later-trials.jsonl')}
    tok=AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True)
    questions=[]
    for pair in pairs:
        members=pair['members'];stage=pair['stage']
        assert members[0]['experiment']==members[1]['experiment']
        for f in range(2):
            ff=2*('discovery','confirm','reserve').index(stage)+f
            for arm in ('linked','swapped','none','crop'):
                for order in (range(2) if arm in ('linked','swapped') else [0]):
                    for ix,target in enumerate(members):
                        both=arm in ('linked','swapped')
                        header=FRAMES[ff][0].format(**target)
                        body='No earlier mature colour measurement is available.' if arm=='none' else 'Earlier trials in other accessions of this crop with the same early hue most often produced mature skin recorded as '+target['crop_prior']+'.'
                        colors=[r['prior'] for r in members]
                        shown=colors[::-1] if arm=='swapped' else colors
                        ids=[0,1] if not order else [1,0]
                        if both:body='Older trial records (accession | mature skin):\n'+'\n'.join(members[j]['id']+' | '+shown[j] for j in ids)
                        ask=FRAMES[ff][1].format(**target)
                        prompt='\n'.join([header,body,ask,'Reply with one lowercase English basic color word only, without punctuation.'])
                        chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                        seq=tok(chat,add_special_tokens=False,return_offsets_mapping=True)
                        def spans(base,term):
                            start=chat.index(base)+base.index(term)
                            return [i for i,(a,b) in enumerate(seq.offset_mapping) if a<start+len(term) and b>start]
                        loc=dict(query=spans(ask,target['id']))
                        if both:
                            for j in ids:
                                line=members[j]['id']+' | '+shown[j]
                                loc['id'+str(j)]=spans(line,members[j]['id']);loc['value'+str(j)]=spans(line,shown[j])
                        truth=future[target['case_id']]['actual'];key=f"{stage}/{pair['id']}/{arm}/{f}/{order}/{target['id']}"
                        questions.append(dict(case_id=key,family_id=pair['id'],trial=target['experiment'],parent_case=target['case_id'],history_cases=target['prior_rows'],prior_year=target['prior_year'],year=target['year'],cohort=stage,stage=stage,id=target['id'],member=ix,arm=arm,order=order,frame=f,frame_id=ff,spans=loc,
                            noun=target['id']+' '+target['crop'],part='mature fruit surface',position='last prompt token',source='CGN observed fruit traits',card=arm,color=target['prior'],own=target['prior'],other=colors[1-ix],actual=truth,expected=truth,supplied=shown[ix] if both else None,crop_prior=target['crop_prior'],first_row=shown[ids[0]] if both else None,last_row=shown[ids[1]] if both else None,
                            prompt=prompt,actual_input=chat,input_ids=list(seq.input_ids)))
    lengths=defaultdict(set)
    for q in questions:
        if q['supplied']:lengths[q['family_id'],q['frame']].add(len(q['input_ids']))
    assert all(len(s)==1 for s in lengths.values()),'Matched row permutations have different token counts'
    write_lines(OUT/'questions.jsonl',questions);h=file_sha(OUT/'questions.jsonl');old=read(OLD/'plan.json');sel=old['analysis']['selection'];v=versions()
    settings=dict(rules=RULE,versions=v,pair_sha=result['panel_sha'],parent=result['run'],width=16*((max(len(q['input_ids']) for q in questions)+S.CAP+15)//16),batch=8,choices=sel['choices'],candidates=sel['candidates'])
    p=old|dict(title='真实品种往年果色能否按编号选取并预测后年：双行换序、错配和作物基线',objective='同作物两品系的历史色不同时，Qwen 能否选对那一份真实历史并提高对后年观测的预测？',principle=RULE['arms'],hypothesis='正确编号与历史色的绑定优于首末行、仅作物以及错配绑定。',alternatives='统一作物色、固定抄第一或第二行、稳定抄任意色词、成熟色本身跨年失稳。',criteria=RULE['gate'],
        family_ids=['real-object-color','real-history-key-retrieval','future-cultivar-hue'],entrypoint_sha256=file_sha(ENTRY),execution_args=['collect'],
        dataset=old['dataset']|dict(id='cgn-matched-past-trial-key-forecast',case_count=len(questions),content_sha256=h,questions_file_sha256=h,split_manifest_sha256=digest(pairs),exposure=RULE['material']),
        acquisition=old['acquisition']|dict(entrypoint_sha256=file_sha(ENTRY),inputs_sha256=digest([q['input_ids'] for q in questions]),questions_file_sha256=h,code_sha256=digest(v),environment_sha256=digest(runtime_identity()),generation=dict(script_args=['collect'],greedy=True,max_new_tokens=S.CAP,thinking=False,batch=8,width=settings['width']),capture=dict(layers=[39],readouts=['last prompt token'],boundary='Native BF16 G/U/A and before/after MLP residual, plus real first logits and decoded output. ID/colour source token positions indexed.')),
        analysis=dict(method_version=METHOD,selection=settings,code_sha256=digest(v),scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results','native_field']))
    validate_plan(p);save(OUT/'plan.json',p);print('Frozen',len(questions),'width',settings['width'],digest(p),flush=True)

def intervals(effects,clusters):
    vals=np.asarray(effects,dtype=float);keys=sorted(set(clusters))
    group=[vals[np.array(clusters)==k] for k in keys]
    sums=np.stack([g.sum(0) for g in group]);ns=np.array([len(g) for g in group])
    draws=np.random.default_rng(3145).integers(0,len(group),(12000,len(group)))
    sims=(sums[draws].sum(1)/ns[draws].sum(1)[:,None]).min(1)
    return np.quantile(sims,[.025,.975]).tolist()

def gate(data):
    panels={}
    for f in range(2):
        items=defaultdict(list)
        for r in data:
            if r['frame']==f:items[r['family_id']].append(r)
        if not items:continue
        routes=Counter();hits=Counter();all8=0;effects=[];trials=[];prior_misses=Counter()
        for records in items.values():
            assert len(records)==12
            assert len({r['trial'] for r in records})==1
            trials.append(records[0]['trial']);binding=0;g=Counter()
            for r in records:
                arm=r['arm'];v=r['output'] if r['eos'] else None
                if arm in ('swapped','linked'):
                    ok=v==r['supplied'];routes[arm+'/'+str(r['order'])]+=int(ok);binding+=int(ok)
                g[arm]+=int(v==r['actual'])
                if arm=='linked':
                    for tag in ['crop_prior','first_row','last_row']:
                        g[tag]+=int(r[tag]==r['actual'])
                    if r['actual']!=r['own']:prior_misses.update(total=1,followed_prior=int(v==r['own']),future_hit=int(v==r['actual']))
            all8+=int(binding==8)
            means={k:g[k]/(2 if k in ('crop','none') else 4) for k in ('linked','swapped','none','crop','crop_prior','first_row','last_row')}
            effects.append([means['linked']-means[k] for k in ('swapped','none','crop','crop_prior','first_row','last_row')]);hits.update(g)
        n=len(items);det=float(np.asarray(effects).mean(0).min());ci=intervals(effects,list(items));ct=intervals(effects,trials)
        ok=n>=24 and len(set(trials))>=6 and min(routes.values())>=.8*2*n and all8>=.6*n and det>.10 and ci[0]>0 and ct[0]>0
        panels[str(f)]=dict(pairs=n,trials=len(set(trials)),supplied_hits=routes,all8=all8,later_hits=hits,exceptions=prior_misses,gain=det,pair_ci95=ci,trial_ci95=ct,passed=bool(ok))
    return dict(frames=panels,passed=len(panels)==2 and all(v['passed'] for v in panels.values()))

def collect():
    import torch
    from safetensors import safe_open
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);p=read(qp.parent/'protocol.json');s=p['analysis']['selection'];qs=rows(qp)
    assert s['versions']==versions() and digest(p)==read(qp.parent/'preflight.json')['plan_sha256'] and file_sha(qp)==p['dataset']['content_sha256']
    assert s['pair_sha']==digest(read(DEST/'pairs-before-outcomes.json'));P.checked_model_snapshot()
    w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),2*2**30,operation='真实历史绑定与预测');rid=read(qp.parent/'review.json')['server_run_id']
    rec=[];arts={'sources.zip':'reproducibility'};report=dict(run=rid,state='running',gates={})
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for n in s['versions']:z.write(ROOT/n,n)
        for n in ('pairs-before-outcomes.json','later-trials.jsonl','conclusion.json','server-receipt.json'):z.write(DEST/n,'matching/'+n)
        z.write(OUT/'history.json','history.json')
    def flush():
        write_lines(w/'case_results.jsonl',rec);save(w/'conclusion.json',report)
        save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in arts.items()]))
    flush();qmap={q['case_id']:q for q in qs}
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode(),patch.object(S,'WIDTH',s['width']),patch.object(S,'BATCH',s['batch']):
        m=Engine()
        try:
            for stage in ('discovery','confirm'):
                if stage=='confirm' and not report['gates']['discovery']['passed']:break
                group=[q for q in qs if q['stage']==stage]
                stage_results=[]
                for j in range(0,len(group),144):
                    batch=[q|dict(cohort=stage+'-'+str(j//144)) for q in group[j:j+144]]
                    native,rr,name=S.strict_generate(m,batch,s,w);del native
                    arts[name]='native_field'
                    for r in rr:
                        q=qmap[r['case_id']]
                        for k in ('id','stage','trial','arm','order','member','supplied','actual','own','other','crop_prior','first_row','last_row'):r[k]=q[k]
                        r['correct']=r['eos'] and r['output']==r['actual'];r['counterexample']='future trial differed from generated answer' if not r['correct'] else None
                    rec.extend(rr);stage_results.extend(rr);flush()
                report['gates'][stage]=gate(stage_results);flush()
        finally:m.close()
    seen={r['case_id'] for r in rec}
    for q in qs:
        if q['case_id'] in seen:continue
        rec.append({k:q[k] for k in ('case_id','family_id','cohort','frame','arm','stage','id','noun','expected')}|dict(input=q['prompt'],missing='留给候选冻结后的独立路径检验。' if q['stage']=='reserve' else '发现阶段的行为门未过，本题未打开。'))
    for r in rec:r['missing_intervention']='本记录为行为和原始激活。干预需要独立方案。'
    replay(w,rec,qs,s['candidates']['units']);html=w/'object-source-3d.html'
    html.write_text(html.read_text(encoding='utf8').replace('物体常识色与档案色','品种历史与后年果色').replace('真实物体与档案色','真实品种往年观测'),encoding='utf8')
    arts[html.name]='derived';report.update(state='completed',measured=len(seen),prepared=len(qs));flush()

if __name__=='__main__':{'freeze':freeze,'collect':collect}[sys.argv[1]]()
