"""Separate genus, epithet and interaction effects using four attested plant identities."""
from collections import Counter,defaultdict
from functools import partial
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from scipy.special import softmax
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
from flower_rectangle_material import MAT,OUT,OLD,STAGES,read,rows,save,file_sha,digest,COLORS,checked_dir,validate_plan,runtime_identity,write_lines,shape,GPU_METHOD
import flower_population_qwen as prev
B,P,S=prev.B,prev.P,prev.S
ENTRY=ROOT/'tests/gpt5/flower_rectangle_qwen.py'
FRAMES=[
 'A field survey lists {name} in a meadow during its normal flowering season. A botanist wants to describe the open flowers as seen in daylight. Which single basic color is most typical of those flowers?',
 'The plant recorded as {name} is in full bloom. A catalogue editor is completing the field for the visible hue of the open flowers. Supply the most usual basic color for this species.',
 'Imagine a fresh specimen of {name} growing outdoors in its flowering season. Looking at its open blossoms in ordinary daylight, which one basic hue would a plant observer usually record?',
 'A reference entry identifies {name} as the flowering plant under discussion. The entry needs a single basic color for its typical open flowers viewed in daylight. What should the editor enter?',
 'A botanist examines {name} while its flowers are fully open. The description concerns only the usual flower color in natural daylight. Give the most typical basic hue.',
 'An observer sees {name} at the flowering stage on a clear day. In the standard description of this plant, what one basic color most often describes the flowers?']
RULE=dict(target='Four naturally attested binomials per family; only one component changes on each edge. Equal genus token positions, epithet token positions and full prompt length in each quartet/frame. Two fresh wordings per partition. Never show a reference label. Score complete greedy answer up to EOS or 12 tokens with lowercase/casefold/strip and grey=gray. Separately measure colour scores conditional on eleven groups.',
 preference='Preregister five separate predictions. For either factor compare its two single-term swaps against the other factor: both frames need >=16 quartets, >=90% well-formed full answers, mean extra actual word switch >=.20, extra conditional-distribution total variation >=.10, lower family-bootstrap 99% bounds of both positive, and >=40% families whose four complete outputs split purely by that factor. Directional donor alignment separately needs >=12 informative quartets and own donor hit advantage over the swapped donor >.10, lower 99% >0. It is not a condition for the lexical effect itself. Default prediction requires >=65% of quartets all one identical basic word, >=75% of all outputs white/yellow, and upper 99% mean of max(single-term TV)<=.20. Interaction in conditional output requires >=35% fully formatted mixed/diagonal families, mean TV difference-of-differences/2 >=.15 with lower99>.10 and centered eleven-colour log-score difference-of-differences RMS lower99>.50. Non-additivity on these scales does not establish a neural interaction. All criteria both frames. Confirmatory opening if any preference or physical route passes discovery. Require the SAME route in independent confirm. Each route is a separately identified estimand; 99% percentile cluster intervals, no global guarantee across all gates.',
 truth='Separate physical gate in each frame: >=16 quartets, format>=.90, actual single-word+EOS accuracy >=.60, >=8 physically varied families, all four right >=.40 among varied. Accuracy exceeds each frozen global mode, fixed white, fixed yellow, independent congeneric and outside-genus exact epithet mode, and same-frame model answer after swapping only genus or only epithet, by >.05 with every 99% family-bootstrap lower >0. Save all outcomes and per-source grades. Flat and differential effect shapes remain visible.',
 field='Original BF16 residual before each block B0..39 at genus-last, epithet-last and last prompt positions, full native B39 G/U/A plus post-attention and final residual, first-step full-vocabulary argmax and log normalizer, actual generated tokens. No head-level interventions in behaviour acquisition. Keep disjoint reserve unopened for new native experiments. Discovery search on original head source QK/V/O, MLP gate/up/down and residual, candidate count/sign and positions frozen BEFORE any reserve. Actual edits and rotations matched .95 to 1.05 realized residual L2, native restoration exact; compare source-specific head versus alternate term and full-vocabulary effects. A naming preference requires its own behaviour endpoint. Factual claim requires physical gate.')

def versions():
    return prev.versions()|{f'tests/gpt5/{n}':file_sha(ROOT/'tests/gpt5'/n) for n in ('flower_rectangle_material.py','flower_rectangle_qwen.py')}
def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,3*2**30,operation='冻结植物四格名称、前向读出和独立证据门')
    m=read(MAT/'conclusion.json');panel=read(MAT/'panel.json');parent=read(OUT/'material-receipt.json');assert m['ready'] and m['panel_sha']==digest(panel) and parent['run']==m['run'] and not parent['missing']
    tok=AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True);qs=[]
    for r in panel:
        for frame in (0,1):
            fr=2*STAGES.index(r['stage'])+frame;signatures=set()
            for c in r['cells']:
                prompt=FRAMES[fr].format(**c)+'\nReply with one lowercase English basic color word only, without punctuation.'
                chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                seq=tok(chat,add_special_tokens=False,return_offsets_mapping=True);start=chat.index(c['name'],chat.index(prompt));ge=start+len(c['genus'])
                def indices(a,b):return [i for i,(x,y) in enumerate(seq.offset_mapping) if x<b and y>a]
                ig,ie=indices(start,ge),indices(ge+1,start+len(c['name']));assert len(ig)==c['g_tokens'] and len(ie)==c['e_tokens'] and not set(ig)&set(ie)
                signatures.add((tuple(ig),tuple(ie),len(seq.input_ids)))
                qs.append(dict(case_id='/'.join([r['stage'],r['id'],str(frame),c['name']]),stage=r['stage'],cohort=r['stage'],family_id=r['id'],noun=c['name'],genus=c['genus'],epithet=c['epithet'],i=c['i'],j=c['j'],frame=frame,part='open flower',position='last prompt token',source='species name only',card=None,color=c['color'],expected=c['color'],grade=c['grade'],refs=c['refs'],distribution=c['distribution'],informative=r['informative'],truth_shape=r['truth_shape'],g_positions=ig,e_positions=ie,reads=[ig[-1],ie[-1],len(seq.input_ids)-1],input_ids=list(seq.input_ids),actual_input=chat,prompt=prompt))
            assert len(signatures)==1
    write_lines(OUT/'questions.jsonl',qs);h=file_sha(OUT/'questions.jsonl');old=read(OLD/'plan.json');v=versions()
    sel=dict(versions=v,rules=RULE,parent=parent,panel_sha=m['panel_sha'],choices=old['analysis']['selection']['choices'],width=16*((max(len(q['input_ids']) for q in qs)+S.CAP+15)//16),batch=8,chunk=96)
    plan=old|dict(title='四个实存物种仅替换一个词：只换属名和只换种加词，哪种更改变模型选色',objective='在严格位置配平的真实学名四格中区分属、种加词、共同色偏好及相互作用，独立评估实际花色命中。',principle=RULE['target'],hypothesis='属名改变的选词效应在未见属与种加词上大于种加词效应。',alternatives='种加词主效应、共同白黄偏好、组合相互作用、资料不一致及模式重叠。',criteria=RULE['preference']+' '+RULE['truth'],family_ids=['plant-species-color','real-binomial-cross'],entrypoint_sha256=file_sha(ENTRY),execution_args=['collect'],
        dataset=old['dataset']|dict(id='native-four-binomial-flower',case_count=len(qs),content_sha256=h,questions_file_sha256=h,split_manifest_sha256=m['panel_sha'],exposure=RULE['target']),
        acquisition=old['acquisition']|dict(entrypoint_sha256=file_sha(ENTRY),inputs_sha256=digest([q['input_ids'] for q in qs]),questions_file_sha256=h,code_sha256=digest(v),environment_sha256=digest(runtime_identity()),generation=dict(script_args=['collect'],greedy=True,max_new_tokens=S.CAP,thinking=False,batch=8,width=sel['width']),capture=dict(layers=list(range(40)),readouts=['last genus token','last epithet token','last prompt token'],boundary=RULE['field'])),
        analysis=dict(method_version=GPU_METHOD,selection=sel,code_sha256=digest(v),scoring_sha256=digest(RULE),required_artifact_roles=['questions','results','case_results','native_field']))
    validate_plan(plan);save(OUT/'plan.json',plan);print('frozen',len(qs),'width',sel['width'],'plan',digest(plan),flush=True)

def measure(group):
    a,b,c,d=rs=sorted(group,key=lambda r:(r['i'],r['j']));assert [(r['i'],r['j']) for r in rs]==[(0,0),(0,1),(1,0),(1,1)]
    probs=softmax(np.array([r['color_scores'] for r in rs]),axis=1);scores=np.array([r['color_scores'] for r in rs]);scores-=scores.mean(1)[:,None]
    words=[r['word'] for r in rs];ok=all(w in COLORS for w in words)
    def tv(i,j):return float(np.abs(probs[i]-probs[j]).sum()/2)
    def switched(i,j):return float(words[i] in COLORS and words[j] in COLORS and words[i]!=words[j])
    tg=(tv(0,2)+tv(1,3))/2;te=(tv(0,1)+tv(2,3))/2;wg=(switched(0,2)+switched(1,3))/2;we=(switched(0,1)+switched(2,3))/2
    output_shape=shape(words) if ok else 'unformatted'
    dist={k:[COLORS[int(np.argmax(r['distribution'][k]))] for r in rs] for k in ('genus','epithet','global_prior')}
    ref=[r['expected'] for r in rs];hits=lambda pred,target:sum(x==y for x,y in zip(pred,target))/4
    own=hits(words,ref);forecasts=dist|dict(white=['white']*4,yellow=['yellow']*4,swap_g=[words[i] for i in (2,3,0,1)],swap_e=[words[i] for i in (1,0,3,2)])
    res=dict(family=a['family_id'],frame=a['frame'],names=[r['noun'] for r in rs],words=words,reference=ref,truth_shape=a['truth_shape'],shape=output_shape,informative=a['informative'],formatted=sum(w in COLORS for w in words)/4,
        switch_g=wg,switch_e=we,tv_g=tg,tv_e=te,delta_switch=wg-we,delta_tv=tg-te,interaction_tv=float(np.abs(probs[0]-probs[1]-probs[2]+probs[3]).sum()/4),
        centered_log_interaction=float(np.sqrt(np.mean((scores[0]-scores[1]-scores[2]+scores[3])**2))),max_tv=max(tg,te),white_yellow=sum(w in ('white','yellow') for w in words)/4,
        truth_hits=own,all_truth=own==1,donor_predictions=dist,donor_adv=hits(dist['genus'],words)-hits([dist['genus'][i] for i in (2,3,0,1)],words),truth_adv={k:own-hits(pred,ref) for k,pred in forecasts.items()})
    return res

def evaluate(records):
    frames=[];details=[];rng=np.random.default_rng(3150)
    for frame in (0,1):
        by=defaultdict(list)
        for r in records:
            if r['frame']==frame:by[r['family_id']].append(r)
        group=[measure(v) for v in by.values()];details.extend(group);n=len(group);draw=rng.integers(n,size=(16000,n))
        def stat(values):
            x=np.array(values,dtype=float);lo,hi=np.quantile(x[draw].mean(1),[.005,.995]);return dict(mean=float(x.mean()),lo=float(lo),hi=float(hi))
        metrics={k:stat([r[k] for r in group]) for k in ('formatted','truth_hits','delta_switch','delta_tv','switch_g','switch_e','tv_g','tv_e','interaction_tv','centered_log_interaction','max_tv','white_yellow')}
        hist=Counter(r['shape'] for r in group);valid=n>=16 and metrics['formatted']['mean']>=.9
        ds=metrics['delta_switch'];dt=metrics['delta_tv'];routes={}
        for tag,sign in [('genus',1),('epithet',-1)]:
            routes[tag]=bool(valid and ds['mean']*sign>=.20 and dt['mean']*sign>=.10 and (ds['lo']>0 and dt['lo']>0 if sign==1 else ds['hi']<0 and dt['hi']<0) and hist[tag]>=.4*n)
        routes['default']=bool(valid and hist['flat']>=.65*n and metrics['white_yellow']['mean']>=.75 and metrics['max_tv']['hi']<=.20)
        routes['interaction']=bool(valid and hist['mixed']+hist['diagonal']>=.35*n and metrics['interaction_tv']['mean']>=.15 and metrics['interaction_tv']['lo']>.1 and metrics['centered_log_interaction']['lo']>.5)
        adv={k:stat([r['truth_adv'][k] for r in group]) for k in group[0]['truth_adv']};varied=[r for r in group if r['truth_shape']!='flat']
        routes['truth']=bool(valid and len(varied)>=8 and sum(r['all_truth'] for r in varied)>=.4*len(varied) and metrics['truth_hits']['mean']>=.60 and all(t['mean']>.05 and t['lo']>0 for t in adv.values()))
        inf=[r['donor_adv'] for r in group if r['informative']];ia=np.array(inf);donor=dict(n=len(inf),mean=float(ia.mean()) if inf else None,lo=float(np.quantile(ia[rng.integers(len(ia),size=(16000,len(ia)))].mean(1),.005)) if inf else None)
        donor['passed']=bool(valid and len(inf)>=12 and donor['mean']>.10 and donor['lo']>0)
        frames.append(dict(frame=frame,n=n,metrics=metrics,shapes=hist,physical=Counter(r['truth_shape'] for r in group),varied=len(varied),all_varied=sum(r['all_truth'] for r in varied),truth_adv=adv,donor=donor,routes=routes))
    passed=[k for k in frames[0]['routes'] if all(f['routes'][k] for f in frames)]
    return dict(frames=frames,passed_routes=passed),details

def native_call(m,batch,s,w):
    original=S.forward;native_files=[];labels=['genus_last','epithet_last','last_prompt']
    def forward(engine,active,generated,capture):
        if not capture:return original(engine,active,generated,capture)
        nch=math.ceil(len(active)/s['batch']);qkv=engine.qkv;step=0;blockdata=[]
        def observe(layer,x,angles):
            nonlocal step,blockdata
            block,ch=divmod(step,nch);step+=1;rs=active[ch*s['batch']:(ch+1)*s['batch']]
            ix=engine.t.tensor([[s['width']-len(r['input_ids'])+pos for pos in r['reads']] for r in rs],device=x.device)
            raw=x[engine.t.arange(len(rs),device=x.device)[:,None],ix].contiguous().view(engine.t.uint16).cpu().numpy();blockdata.append(raw)
            if (block+1)%5==0 and ch+1==nch:
                values=np.stack([np.concatenate(blockdata[b*nch:(b+1)*nch]) for b in range(5)])
                name=f"{active[0]['cohort']}-B{block-4:02d}-{block:02d}.npz"
                np.savez_compressed(w/name,ids=[r['case_id'] for r in active],layers=np.arange(block-4,block+1),roles=labels,bits=values);native_files.append(name);blockdata=[]
            return qkv(layer,x,angles)
        with patch.object(engine,'qkv',observe):out=original(engine,active,generated,capture)
        assert step==40*nch and not blockdata;return out
    with patch.object(S,'forward',forward):native,rr,name=S.strict_generate(m,batch,s,w)
    normal=[];top=[]
    for c in native:
        l=m.logits(c['y'].cuda())[:len(c['rows'])].float();normal.extend(l.logsumexp(-1).tolist());top.extend(l.argmax(-1).tolist())
    assert top==[r['first_token_id'] for r in rr]
    for q,r,lz in zip(batch,rr,normal,strict=True):
        r.update({k:q[k] for k in ('stage','i','j','grade','distribution','truth_shape','informative','genus','epithet')})
        word=r['output'].strip().casefold() if r['eos'] else None;r['word']='gray' if word=='grey' else word;r['correct']=r['word']==r['expected'];r['log_z']=lz
    return rr,native_files+[name]

def collect():
    import torch
    from safetensors import safe_open
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),3*2**30,operation='真实双名四格等位置前向与全层残差')
    p=read(qp.parent/'protocol.json');s=p['analysis']['selection'];qs=rows(qp);rid=read(qp.parent/'review.json')['server_run_id']
    assert s['versions']==versions() and digest(p)==read(qp.parent/'preflight.json')['plan_sha256'] and file_sha(qp)==p['dataset']['content_sha256'] and digest(read(MAT/'panel.json'))==s['panel_sha']
    P.checked_model_snapshot();rec=[];art={'sources.zip':'reproducibility'};rep=dict(run=rid,state='running',gates={});details=[]
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for n in s['versions']:z.write(ROOT/n,n)
        for n in ('panel.json','conclusion.json','verification.json','history.json'):z.write(MAT/n,'material/'+n)
        z.write(OUT/'material-receipt.json','material-receipt.json')
    def flush():
        write_lines(w/'case_results.jsonl',rec);save(w/'conclusion.json',rep);save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=k,retention='important') for n,k in art.items()]))
    flush()
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode(),patch.object(S,'BATCH',s['batch']),patch.object(S,'WIDTH',s['width']):
        m=Engine()
        try:
            for st in STAGES[:2]:
                if st=='confirm' and not rep['gates']['discovery']['passed_routes']:break
                group=[q for q in qs if q['stage']==st];stage=[]
                for i in range(0,len(group),s['chunk']):
                    key=st+'-'+str(i);batch=[q|dict(cohort=key) for q in group[i:i+s['chunk']]];ck=w/(key+'.checkpoint.json')
                    if ck.exists():
                        cache=read(ck);assert cache['run']==rid and cache['plan']==digest(p) and all(file_sha(w/n)==h for n,h in cache['fields'].items()) and [r['case_id'] for r in cache['rows']]==[q['case_id'] for q in batch];rr=cache['rows'];files=list(cache['fields'])
                    else:
                        rr,files=native_call(m,batch,s,w);tmp=ck.with_suffix('.partial');save(tmp,dict(run=rid,plan=digest(p),fields={n:file_sha(w/n) for n in files},rows=rr));tmp.replace(ck)
                    stage.extend(rr);rec.extend(rr);art.update({n:'native_field' for n in files});flush();print(st,'checkpoint',len(stage),'/',len(group),flush=True)
                rep['gates'][st],ds=evaluate(stage);details.extend(ds);flush()
        finally:m.close()
    seen={r['case_id'] for r in rec}
    for q in qs:
        if q['case_id'] not in seen:rec.append({k:q[k] for k in ('case_id','noun','family_id','stage','frame','i','j','expected','grade')}|dict(missing='独立机制保留组，未运行。' if q['stage']=='reserve' else '发现行为门未通过，确认未开封。'))
    routes=rep['gates']['discovery']['passed_routes'];confirmed=[r for r in routes if r in rep['gates'].get('confirm',{}).get('passed_routes',[])]
    rep.update(state='completed',prepared=len(qs),measured=len(seen),unopened=len(qs)-len(seen),confirmed=confirmed);save(w/'quartet-data.json',details);art['quartet-data.json']='results';flush()
if __name__=='__main__':{'freeze':freeze,'collect':collect}[sys.argv[1]]()
