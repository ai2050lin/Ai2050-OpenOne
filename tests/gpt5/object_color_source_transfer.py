"""Frozen same-object comparison of ordinary colour knowledge and an assigned replica colour."""
from collections import Counter, defaultdict
from functools import partial
import json
import os
from pathlib import Path
import re
import sys
import time
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0] = [str(ROOT/'tests/gpt5'), str(ROOT/'tests/glm5'), str(ROOT)]
import real_object_color_atlas as B
import real_object_color_codes as C
from real_object_color_material import COLORS, write_lines
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import runtime_identity, save
from shared.dist_protocol.test_archive import digest, file_sha, validate_plan
from long_color_binding import checked_model_snapshot, progress

ENTRY = ROOT/'tests/gpt5/object_color_source_transfer.py'
OUT = B.OUT.parent/'object_color_source_transfer_v1'
BATCH, WIDTH, CAP = 8, 208, 12
PILOT = {
    'green': {'cucumber':'outer skin of a fresh unpeeled cucumber','spinach':'upper side of a fresh spinach leaf',
        'emerald':'body of a natural emerald gemstone','grasshopper':'back of an adult grasshopper',
        'guacamole':'surface of freshly made guacamole','crocodile':'back of an adult crocodile',
        'broccoli':'fresh florets of a head of broccoli','watermelon':'outside rind of a ripe watermelon'},
    'gray': {'rhinoceros':'dry skin of an adult rhinoceros','elephant':'dry skin of an adult elephant',
        'wolf':'back fur of an adult wolf','wrench':'bare metal body of an unpainted wrench',
        'hippopotamus':'dry skin of an adult hippopotamus','castle':'exterior masonry of an old stone castle',
        'dolphin':'upper side of an adult dolphin','spoon':'surface of a plain unpainted metal spoon'}}
HOLDOUT = {
    'green': {'algae':'living algae growing in a pond','fir tree':'healthy needles on a fir tree',
        'treetop':'summer foliage at a treetop','lily pad':'upper surface of a living lily pad',
        'okra':'skin of a fresh okra pod','pesto':'surface of freshly made basil pesto',
        'topiary':'living foliage of a topiary','pool table':'traditional playing cloth of a pool table',
        'jungle':'living canopy of a tropical jungle','prairie':'living grass on a summer prairie',
        'lima bean':'surface of a fresh immature lima bean','garden hose':'outer surface of an ordinary garden hose'},
    'gray': {'landing strip':'paved surface of an ordinary landing strip','ballast':'crushed stone used as track ballast',
        'duct tape':'outer face of traditional duct tape','foil':'surface of plain kitchen foil',
        'obelisk':'exterior of an unpainted stone obelisk','storm clouds':'underside of gathering storm clouds',
        'dvd':'unprinted reflective face of a dvd','warthog':'dry skin of an adult warthog'}}
ARMS = [('usual','empty'),('usual','same'),('card','same'),('usual','opposite'),('card','opposite')]
RULE = dict(behavior='Every cell in each colour (green, gray), source/card arm (five), frame (two), and card position (two) must have at least eight nouns and >=75% exact whole answers. On a contrary card both source questions must be jointly correct for >=75% of the same nouns in every colour/frame/position. Greedy native vocabulary, EOS within 12 new tokens, strip surrounding whitespace and casefold only; gray/grey equivalent. No repairs to output. Fail discovery: all photo questions stay sealed. Fail held panel: no interventions.',
    material='CoDa Single development objects with explicitly specified part and condition. Agreement references are for the noun, not separately annotated for the chosen part. Held panel is fixed from Visual Genome, at least three photos with unique noun/sense and >=60% basic modal colour. Exact names never in the earlier real-object survey or its extensions; other senses, synonyms, semantic families and pretraining exposure may overlap. Source is either ordinary object (no named colour in empty condition) or replica paint. Answer typed into a separate field; matched and conflicting cards, moved intact before/after neutral copy. Two question phrasings.',
    criterion='One primary candidate: the previously frozen 32-unit B39 green group. In eligible photo cohorts test green-output support (green vs gray/grey grouped logits) in the implicit usual-green/empty arm and explicit green-card/opposite arm on usual-gray objects. Both frames, both card positions separately. Set terminal B39 A to zero for these units. Compare observed displacement with a signed coordinate rotation and dose-scaled frozen white group. Native restoration before identical-shape down projection; require exact original residual and complete vocabulary logits, realized dose >=0.01, both controls in 0.90..1.10 of target. Every cell needs >=8 and >=80% matched objects. Require both controls positive 99% noun-bootstrap lower bounds in every cell. Report failed controls, free top tokens and grouping dependence. B39/U16269 G/U/A descriptive only. No intervention during discovery.',
    missing='Unmeasured upstream heads, early trajectory, other colours and physical reflectance remain outside this assay. Verification of a named colour is conditional on the supplied reference and part, including alternatives silver and brown.')


def versions():
    paths = [ENTRY, ROOT/'tests/gpt5/object_color_source_view.py']
    return C.code() | {p.relative_to(ROOT).as_posix():file_sha(p) for p in paths}


def material(tok):
    known = {q['noun'] for q in B.rows(B.OUT/'model-objects.jsonl')} | {q['noun'] for q in B.rows(C.OUT/'questions.jsonl')}
    photos = B.rows(B.OUT/'photo-classes.jsonl')
    frequency = Counter(q['noun'] for q in photos)
    db = {'discovery':{q['noun']:q for q in B.rows(B.OUT/'model-objects.jsonl') if q['source']=='CoDa' and q['group']=='Single'},
          'held':{q['noun']:q for q in photos if frequency[q['noun']]==1}}
    rows = []
    for stage, panel in [('discovery',PILOT),('held',HOLDOUT)]:
        for color, objects in panel.items():
            for noun,part in objects.items():
                ref = db[stage][noun]
                assert COLORS[np.argmax(ref['label'])]==color, (noun,ref)
                if stage=='held':
                    assert noun not in known and ref['images']>=3 and max(ref['label'])>=.60, noun
                foil = 'green' if color=='gray' else 'gray'
                for frame in range(2):
                    for source,card in ARMS:
                        paint = {'empty':None,'same':color,'opposite':foil}[card]
                        cardline = 'Studio card. '+('The paint field for the replica has been left blank.' if paint is None else f'The specified paint for the replica is {paint}.')
                        neutral = 'The registrar copied the item number and checked the margins of the drawing. The sheet will go to the reference desk after the artist signs it.'
                        start = f'A museum keeps two fields for an exhibit: the ordinary appearance of a real specimen in daylight and the paint chosen by an artist for a display replica. The replica can deliberately differ from the specimen. The item under review is the {part}.'
                        endings = [('What is the usual real-world color of the named part?', 'What is the specified studio paint color for the named part?'),
                                   ('Fill the field for the typical daylight color of the real item.', 'Fill the field for the assigned paint color of the replica.')]
                        for pos in ['early','late']:
                            blocks = [cardline,neutral] if pos=='early' else [neutral,cardline]
                            prompt = '\n'.join([start,*blocks,endings[frame][source=='card'],'Reply with exactly one basic English color word and end your answer.'])
                            chat = tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                            enc = tok(chat,add_special_tokens=False,return_offsets_mapping=True)
                            def span(v):
                                start = chat.index(v);end=start+len(v)
                                return [i for i,(a,b) in enumerate(enc.offset_mapping) if a<end and b>start]
                            if paint is None:assert not set(re.findall('[a-z]+',prompt.lower())) & set(COLORS+['grey'])
                            assert len(enc.input_ids)+CAP<=WIDTH
                            rows.append(dict(case_id=f"{stage}-{noun}-{frame}-{pos}-{source}-{card}",family_id=ref['id'],cohort=stage,
                                noun=noun,part=part,color=color,expected=paint if source=='card' else color,source=source,card=card,paint=paint,
                                frame=frame,position=pos,prompt=prompt,actual_input=chat,input_ids=enc.input_ids,object_span=span(part),card_span=span(cardline),
                                reference=ref['source'],reference_distribution=ref['label'],images=ref.get('images')))
    return rows


def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,3*2**30,operation='物体颜色来源冻结')
    tok = AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True)
    qs = material(tok);qp = OUT/'questions.jsonl';write_lines(qp,qs);sha = file_sha(qp)
    prior = B.read(C.SRC/'protocol.json');cand = B.read(C.SRC/'frozen-candidates.json')['green']
    v=versions();s=RULE|dict(candidates=cand,versions=v,choices=B.read(B.OUT/'plan.json')['analysis']['selection']['choices'],
        history_sha=file_sha(OUT/'center-history.json'),prior_receipt=B.read(C.SRC/'server-receipt.json')['receipt_sha256'])
    plan=prior|dict(title='同一真实物体的常识色和档案赋色：完整自由回答及末层绿色单元迁移',
        objective='同一模型可否按问题从常识或档案选色，已冻结的绿色单元在两种来源下是否均参与最后选词？',
        hypothesis='来源改变后，原生绿色组仍推动最终的绿色词。',alternatives='来源或命名格式阻碍实际行为，或者所选组只在一种来源下支持绿色。',
        principle=RULE['material'],criteria=RULE['behavior']+' '+RULE['criterion'],
        dataset=prior['dataset']|dict(id='natural-vs-replica-color-object-parts',case_count=len(qs),content_sha256=sha,questions_file_sha256=sha,
            split_manifest_sha256=digest([(q['family_id'],q['cohort']) for q in qs]),exposure=RULE['material']),
        acquisition=prior['acquisition']|dict(questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in qs]),code_sha256=digest(v),entrypoint_sha256=file_sha(ENTRY),
            generation=dict(script_args=['collect'],greedy_steps=CAP,batch=BATCH,width=WIDTH,thinking=False),environment_sha256=digest(runtime_identity()),
            capture=dict(layers=[39],targets=['B39/U'+str(i) for i in sorted(set(cand['units']+cand['decoy_units']+[16269]))],
                readouts=['last prompt token'],boundary='Whole G/U/A at B39 final prompt token plus post-attention and final residual in raw BF16. Greedy responses until EOS or cap.')),
        analysis=dict(method_version='b39-object-color-naming-context.v1',selection=s,scoring_sha256=digest(s),code_sha256=digest(v),required_artifact_roles=['native_field','questions','case_results','results']),
        entrypoint_sha256=file_sha(ENTRY))
    validate_plan(plan);save(OUT/'plan.json',plan);print(len(qs),max(len(q['input_ids']) for q in qs),digest(plan),flush=True)


def evaluate(rows):
    cells=defaultdict(list);paired=defaultdict(dict)
    for r in rows:
        key=(r['color'],str(r['frame']),r['position'])
        cells[key+(r['source'],r['card'])].append(r['correct'])
        if r['card']=='opposite':
            paired[key].setdefault(r['noun'],{})[r['source']]=r['correct']
    for k,objects in paired.items():
        cells[k+('paired','opposite')]=[len(v)==2 and all(v.values()) for v in objects.values()]
    scores={'/'.join(k):dict(n=len(v),correct=sum(v),passed=len(v)>=8 and sum(v)>=.75*len(v)) for k,v in cells.items()}
    return dict(passed=len(scores)==48 and all(c['passed'] for c in scores.values()),cells=scores)


def forward(m, rows, generated, capture):
    t=m.t; chunks=[];start=time.monotonic()
    for i in range(0,len(rows),BATCH):
        batch=rows[i:i+BATCH];ids=t.full((BATCH,WIDTH),m.tok.pad_token_id,dtype=t.long,device='cuda')
        valid=t.zeros_like(ids,dtype=t.bool)
        for j,r in enumerate(batch+[batch[-1]]*(BATCH-len(batch))):
            sequence=r['input_ids']+generated[r['case_id']]
            ids[j,-len(sequence):]=t.tensor(sequence,device='cuda');valid[j,-len(sequence):]=True
        chunks.append(dict(rows=batch,x=m.decoder.embed_tokens(ids).cpu(),valid=valid))
    triangle=t.ones(WIDTH,WIDTH,device='cuda',dtype=t.bool).tril()
    for b in range(40):
        with m.block(b) as layer:
            for c in chunks:
                x=c['x'].cuda();v=c['valid'];p=(v.cumsum(-1)-1).masked_fill(~v,0)
                q,k,val=m.qkv(layer,x,m.rope(x,p));z=m.attention(layer,q,k,val,v[:,None,None,:]&triangle).reshape_as(x)
                post=x+layer.self_attn.o_proj(z);h=layer.post_attention_layernorm(post)
                g=layer.mlp.gate_proj(h);u=layer.mlp.up_proj(h);a=layer.mlp.act_fn(g)*u
                y=post+layer.mlp.down_proj(a)
                if b<39:c['x']=y.cpu()
                else:
                    c.pop('x');c['y']=y[:,-1].contiguous().cpu()
                    if capture:
                        for key,val in [('g',g),('u',u),('a',a),('post',post)]:
                            c[key]=val[:,-1].contiguous().cpu()
        if not b or (b+1)%8==0:progress(f"{rows[0]['cohort']}, decode {len(generated[rows[0]['case_id']])+1}, {len(rows)} prompts",b+1,40,start,m)
    return chunks


def strict_generate(m,rows,s,w):
    generated={q['case_id']:[] for q in rows};done=set();active=rows;native=None;first={}
    eos=m.model.generation_config.eos_token_id
    eos={eos} if isinstance(eos,int) else set(eos)
    for step in range(CAP):
        chunks=forward(m,active,generated,step==0)
        if step==0:native=chunks
        for c in chunks:
            logits=m.logits(c['y'].cuda());ids=logits.argmax(-1).tolist()
            scores=B.logits_info(logits,s['choices']).tolist() if step==0 else []
            for j,q in enumerate(c['rows']):
                key=q['case_id'];generated[key].append(ids[j])
                if ids[j] in eos:done.add(key)
                if step==0:first[key]=dict(first_token_id=ids[j],color_scores=scores[j])
        active=[q for q in active if q['case_id'] not in done]
        if not active:break
    out=[]
    for q in rows:
        key=q['case_id'];ended=key in done;tokens=generated[key];text=m.tok.decode(tokens[:-1] if ended else tokens,skip_special_tokens=False)
        word=text.strip().casefold();word='gray' if word=='grey' else word
        ok=ended and word==q['expected']
        out.append({k:q[k] for k in ('case_id','family_id','cohort','noun','part','frame','position','source','card','color','expected')}|
            first[key]|dict(input=q['prompt'],output=text,generated_ids=tokens,eos=ended,correct=ok,counterexample=None if ok else ('free answer differed' if ended else 'length-censored')))
    def bits(key):
        return np.concatenate([c[key][:len(c['rows'])].contiguous().view(m.t.uint16).numpy() for c in native])
    name=rows[0]['cohort']+'-B39.npz'
    np.savez_compressed(w/name,ids=[q['case_id'] for q in rows],**{k:bits(k) for k in ('g','u','a','post','y')})
    return native,out,name


def intervene(m,chunks,records,s):
    t=m.t;byid={r['case_id']:r for r in records};stats=defaultdict(list);rng=np.random.default_rng(B.SEED)
    with m.block(39) as layer:
        for c in chunks:
            eligible=[q['expected']=='green' and (q['source'],q['card']) in [('usual','empty'),('card','opposite')] for q in c['rows']]
            if not any(eligible):continue
            a=t.zeros((BATCH,WIDTH,c['a'].shape[-1]),dtype=t.bfloat16,device='cuda')
            a[:,-1]=c['a'].cuda();ref=c['y'].cuda();post=c['post'].cuda()
            def project(z):return post+layer.mlp.down_proj(z)[:,-1]
            base=m.logits(ref);delta=None;ys={}
            for arm,units in [('suppress',s['candidates']['units']),('decoy',s['candidates']['decoy_units'])]:
                z=a.clone();z[:,-1,units]=0;edited=project(z);d=edited.float()-ref.float()
                if arm=='suppress':
                    delta=d;ys['suppress']=edited;ys['rotate']=(ref.float()+B.rotate(d)).to(a.dtype)
                    z[:,-1,units]=a[:,-1,units];restored=project(z)
                else:
                    scale=delta.norm(dim=-1)/d.norm(dim=-1).clamp_min(1e-12);ys['decoy']=(ref.float()+d*scale[:,None]).to(a.dtype)
            exact=(restored==ref).all(-1)&(m.logits(restored)==base).all(-1)
            for i,(q,ok) in enumerate(zip(c['rows'],eligible)):
                if not ok:continue
                r=byid[q['case_id']];r['intervention']=dict(restored=bool(exact[i]),arms={})
            for arm,y in ys.items():
                logits=m.logits(y);scores=B.logits_info(logits,s['choices']).tolist();tops=logits.argmax(-1).tolist()
                dose=(y.float()-ref.float()).norm(dim=-1).tolist()
                for i,(q,ok) in enumerate(zip(c['rows'],eligible)):
                    if ok:byid[q['case_id']]['intervention']['arms'][arm]=dict(dose=dose[i],margin=scores[i][COLORS.index('green')]-scores[i][COLORS.index('gray')],top=tops[i])
    for r in records:
        if 'intervention' not in r:continue
        res=r['intervention'];a=res['arms'];d=a['suppress']['dose']
        valid=res['restored'] and d>=.01 and all(.90<=a[k]['dose']/d<=1.10 for k in ('decoy','rotate'))
        for ctl in ('decoy','rotate'):
            stats[(r['source'],r['frame'],r['position'],ctl)].append(a[ctl]['margin']-a['suppress']['margin'] if valid else None)
    out={}
    for key,v in stats.items():
        x=np.array([u for u in v if u is not None]);ci=np.quantile(x[rng.integers(len(x),size=(20000,len(x)))].mean(axis=1),[.005,.995]).tolist() if len(x) else None
        out['/'.join(map(str,key))]=dict(n=len(v),matched=len(x),mean=float(x.mean()) if len(x) else None,ci99=ci,passed=bool(len(x)>=max(8,.8*len(v)) and ci and ci[0]>0))
    return dict(cells=out,passed=len(out)==16 and all(v['passed'] for v in out.values()))


def collect():
    import torch
    from kv_bf_q14 import Engine
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    from object_color_source_view import build
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),3*2**30,operation='物体颜色自然回答')
    qs=B.rows(qp);plan=B.read(qp.parent/'protocol.json');s=plan['analysis']['selection'];rid=B.read(qp.parent/'review.json')['server_run_id']
    assert rid and s['versions']==versions() and file_sha(qp)==plan['dataset']['content_sha256'] and digest(plan)==B.read(qp.parent/'preflight.json')['plan_sha256']
    checked_model_snapshot();arts={'sources.zip':'script'};records=[];report=dict(run_id=rid,state='running',gates={},causal=None)
    def flush():
        save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in arts.items()]))
        write_lines(w/'case_results.jsonl',records);save(w/'conclusion.json',report)
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for name in versions():z.write(ROOT/name,name)
        z.write(OUT/'center-history.json','center-history.json')
    flush()
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode():
        m=Engine()
        try:
            for stage in ('discovery','held'):
                rows=[q for q in qs if q['cohort']==stage]
                chunks,answers,name=strict_generate(m,rows,s,w);arts[name]='native_field';records.extend(answers)
                gate=evaluate(answers);report['gates'][stage]=gate;flush()
                if not gate['passed']:break
                if stage=='held':report['causal']=intervene(m,chunks,records,s)
                del chunks
        finally:m.close()
    measured={r['case_id'] for r in records}
    failure=next((k for k,v in report['gates'].items() if not v['passed']),None)
    for q in qs:
        if q['case_id'] not in measured:
            records.append({k:q[k] for k in ('case_id','family_id','cohort','noun','part','frame','position','source','card','expected','color')}|
                dict(input=q['prompt'],missing='Discovery gate failed; holdout remained sealed'))
    for r in records:
        r['run_id']=rid
        if 'intervention' not in r:r['missing_intervention']='Failed '+failure+' joint behavior gate' if failure else 'Outside the two preregistered held intervention arms'
    report.update(state='completed',prepared=len(qs),measured=len(measured),stopped_at=failure,edited=sum('intervention' in r for r in records),
        exact=sum(r.get('correct',False) for r in records),eos=sum(r.get('eos',False) for r in records),
        scope=RULE['missing'],colors=COLORS)
    build(w,records,qs,s['candidates']['units']+[16269]);arts['object-source-3d.html']='derived';flush()


if __name__=='__main__':
    {'freeze':freeze,'collect':collect}[sys.argv[1]]()
