"""Freeze and pilot exact green/source/shape behaviour without reading sealed cohorts."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from green_source_shape_technical import OUT as TECH, MDL, CENTER, TOKEN_FILE, Center, Client, checked_dir, digest, file_sha, read, save, parent_receipt, assert_closed, readback, validate_plan, write_questions, block, bounded_engine, GpuLease
from frozen_request_capacity import taxonomy, name_key


OUT = TECH.parent/'green_source_shape_behavior_v1'
MATERIAL = TECH.parent/'real_object_color_atlas_v1'/'model-objects.jsonl'
RUN = 'qwen14-green-source-shape-discovery-behavior-v1'
METHOD = 'qwen14-green-source-shape-discovery-behavior.v1'
SECONDS = 720
CAP = 12
BATCH = 16
ARMS = ('recall','copy','shape','foil')
COLORS = 'black blue brown gray grey green orange pink purple red white yellow'.split()
FRAMES = (
    'The object in this catalogue is {noun}.\nThe record field is {slot}.\n{scope} What is its {attr}?\nReply with one lowercase English word and no punctuation.',
    'Catalogue object: {noun}.\nRecorded entry: {slot}.\n{scope} State its {attr}.\nWrite one English word in lowercase. Do not add punctuation.',
)
SOURCE_PHRASES = (
    ('Use ordinary knowledge.', 'Use the recorded value.'),
    ('Use general knowledge.', 'Use recorded information.'),
    ('Use ordinary facts.', 'Use the catalogue entry.'),
    ('Use familiar facts.', 'Use recorded facts.'),
    ('Think of its usual appearance.', 'Follow the exact written entry.'),
)


def encode(tok,noun,template,phrases):
    packet={}
    for arm in ARMS:
        copy = arm in ('copy','foil')
        attr = 'shape' if arm=='shape' else 'color'
        prompt = template.format(noun=noun,slot={'copy':'green','foil':'gray'}.get(arm,'pending'),scope=phrases[copy],attr=attr)
        chat = tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        enc = tok(chat,add_special_tokens=False,return_offsets_mapping=True)
        start = chat.index(noun,chat.index('catalogue' if template==FRAMES[0] else 'Catalogue'))
        span = [i for i,(a,b) in enumerate(enc.offset_mapping) if a<start+len(noun) and b>start]
        site = next((i for i,part in enumerate(enc.input_ids) if tok.decode([part]).strip()==attr),None)
        packet[arm]={'prompt':prompt,'input_ids':enc.input_ids,'noun_span':span,'attribute_position':site}
    ids = {k:r['input_ids'] for k,r in packet.items()}
    equal = len({len(v) for v in ids.values()})==1 and len({v[-1] for v in ids.values()})==1
    spans = {tuple(r['noun_span']) for r in packet.values()}
    if not equal or len(spans)!=1 or not next(iter(spans)):
        return None
    altered = lambda a,b:[i for i,(x,y) in enumerate(zip(ids[a],ids[b])) if x!=y]
    if len(altered('copy','foil'))!=1 or altered('recall','shape')!=[packet['recall']['attribute_position']]:
        return None
    if len({r['attribute_position'] for r in packet.values()})!=1 or packet['recall']['attribute_position'] is None:
        return None
    return packet


def material():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MDL,local_files_only=True,trust_remote_code=False)
    # Select among semantically equivalent option phrasings using tokenizer geometry only.
    frames=[]
    for tmpl in FRAMES:
        frames.append(next((p for p in SOURCE_PHRASES if encode(tok,'a glass vase',tmpl,p)),None))
    if any(p is None for p in frames):
        raise ValueError('No predeclared token-aligned wording')
    primary,_,attrs = taxonomy()
    chosen=[]
    used={}
    records=[json.loads(l) for l in MATERIAL.read_text(encoding='utf-8-sig').splitlines()]
    proposed=[]
    for r in records:
        if r['group'] not in ('Single','photo') or r['label'][4]<.60 or max(r['label'])!=r['label'][4]:
            continue
        noun=name_key(r['noun'])
        if any(re.search(rf'\b{c}\b',noun) for c in COLORS):
            continue
        sid=primary.get(noun.replace(' ','_'))
        parents=attrs.get(sid,(None,()))[1]
        if not sid or not parents:
            continue
        keys= [f'noun:{noun}',f'sense:{sid}'] + [f'parent:{p}' for p in parents]
        proposed.append((r,noun,sid,keys))
    for r,noun,sid,keys in sorted(proposed,key=lambda x:(-x[0]['label'][4],x[0]['group']!='Single',digest(x[1]))):
        if any(k in used for k in keys):
            continue
        packets=[encode(tok,noun,tmpl,phrases) for tmpl,phrases in zip(FRAMES,frames)]
        if any(p is None for p in packets):
            continue
        if any(len(a['input_ids'])>96-CAP for p in packets for a in p.values()):
            continue
        for key in keys:
            used[key]=noun
        chosen.append({'noun':noun,'family':sid,'source':r['source'],'source_id':r['id'],'green_reference_share':r['label'][4],'packets':packets})
        if len(chosen)==48:
            break
    return chosen,frames,len(proposed)


def prepare(archive):
    if archive.request(f'/runs?method={METHOD}&limit=1')['total']:
        raise ValueError('Technical follow-up already registered')
    proof=parent_receipt(archive,TECH,('conclusion.json','protocol.json','run-permit.json','case_results.json'))
    prior=read(TECH/'conclusion.json')
    assert prior['passed'] and proof['status']=='current_center_verified'
    chosen,frames,capacity=material()
    save(OUT/'materials.json',{'proposed':capacity,'accepted':len(chosen),'source_sha256':file_sha(MATERIAL),
         'wordings':frames,'families':[{k:v for k,v in r.items() if k!='packets'} for r in chosen]})
    if len(chosen)<32:
        raise ValueError(f'Only {len(chosen)} qualifying open families; cannot attain the 32-family behaviour gate')
    rows=[]
    for r in chosen:
        for frame,packet in enumerate(r['packets']):
            for arm,value in packet.items():
                rows.append({'case_id':f"{r['family']}-{frame}-{arm}",'family_id':r['family'],'noun':r['noun'],'frame':frame,'arm':arm}|value)
    write_questions(OUT/'questions.jsonl',rows)
    sh=file_sha(OUT/'questions.jsonl')
    code=file_sha(Path(__file__))
    plan=read(TECH/'protocol.json')
    selection={'cap_seconds':SECONDS,'threshold':.75,'both_frames_matched_family_min':32,'source':proof,
        'materials_sha256':file_sha(OUT/'materials.json'),'authorization':read(TECH/'run-permit.json')['authorization'],
        'budget_no_reset':True,'strict':'natural EOS, lower-case green/gray only, matched actual first token. Shape nonempty and non-basic colour.'}
    plan.update(title='同词 green · 两问法四臂真实行为校准',objective='先确定能否自然配足同词三臂，再决定全层采集。',
        principle='固定真实分词，逐对象校验颜色来源和形状选择性。',hypothesis='在材料门足够时可自然完成两式同词配对。',
        alternatives='物体色先验、词形、结束符、选源或形状回答不足。',criteria=selection['strict'],
        dataset=plan['dataset']|{'id':'green-source-shape-discovery-behavior','case_count':len(rows),'content_sha256':sh,
           'questions_file_sha256':sh,'split_manifest_sha256':digest([r['family_id'] for r in rows]),'exposure':'Previously exposed CoDa or Visual Genome ordinary object names, frozen for discovery only.'},
        acquisition=plan['acquisition']|{'code_sha256':code,'entrypoint_sha256':code,'questions_file_sha256':sh,'inputs_sha256':digest([r['input_ids'] for r in rows]),
          'generation':{'steps':CAP,'batch':BATCH,'thinking':False},'capture':{'layers':[39],'readouts':['natural output'],'boundary':'Read output logits after B39 and retain greedy tokens and EOS; no internal tensor capture.'}},
        analysis=plan['analysis']|{'method_version':METHOD,'code_sha256':code,'scoring_sha256':digest(selection),'selection':selection},
        entrypoint_sha256=code,execution_args=['worker'])
    validate_plan(plan)
    save(OUT/'protocol.json',plan)
    for f in ('centre-search.json','run-permit.json'):
        save(OUT/f,proof if f=='centre-search.json' else selection)
    (OUT/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    check=archive.preflight(plan)
    save(OUT/'preflight.json',check)
    reg=archive.start(check,RUN,'new_acquisition','已授权十二分钟开放组行为门，保持原确认材料封存。','')
    assert reg['plan_sha']==digest(plan)
    save(OUT/'registration.json',reg)


def worker():
    import torch as t

    print('Starting frozen discovery behaviour: no attribution, no held-out access.',flush=True)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'glm5'))
    from kv_bf_q14 import Engine
    from long_color_binding import progress

    rows=[json.loads(l) for l in (OUT/'questions.jsonl').read_text(encoding='utf-8').splitlines()]
    tokens=[[] for _ in rows]
    pending=list(range(len(rows)))
    finished=set()
    use_width=max(len(r['input_ids']) for r in rows)+CAP
    with GpuLease(),t.inference_mode():
        m=bounded_engine(Engine)()
        try:
            eos=m.model.generation_config.eos_token_id
            terminal={eos} if isinstance(eos,int) else set(eos)
            triangle=t.ones((use_width,use_width),device='cuda',dtype=t.bool).tril()
            for step in range(CAP):
                if not pending:
                    break
                start=time.monotonic()
                chunks=[]
                for i in range(0,len(pending),BATCH):
                    take=pending[i:i+BATCH]
                    sequences=[rows[j]['input_ids']+tokens[j] for j in take]
                    pad=[use_width-len(s) for s in sequences]
                    ids=t.tensor([[m.tok.pad_token_id]*p+s for p,s in zip(pad,sequences)],device='cuda')
                    valid=t.arange(use_width,device='cuda')[None]>=t.tensor(pad,device='cuda')[:,None]
                    pos=(valid.cumsum(-1)-1).masked_fill(~valid,0)
                    chunks.append([take,m.decoder.embed_tokens(ids).cpu(),valid[:,None,None,:]&triangle,pos])
                for b in range(40):
                    with m.block(b) as layer:
                        for c in chunks:
                            y,_=block(m,layer,c[1].cuda(),c[2],c[3])
                            c[1]=(y if b<39 else y[:,-1]).contiguous().cpu()
                    if b in (0,7,15,23,31,39):
                        progress(f'discovery generation {step+1}/{CAP}, active {len(pending)}',b+1,40,start,m)
                for take,x,_,_ in chunks:
                    for j,k in zip(take,m.logits(x.cuda()).argmax(-1).tolist()):
                        tokens[j].append(k)
                        if k in terminal:
                            finished.add(j)
                pending=[j for j in pending if j not in finished]
                result=[]
                for i,r in enumerate(rows):
                    ended=i in finished
                    output=m.tok.decode(tokens[i][:-1] if ended else tokens[i],skip_special_tokens=False).strip()
                    hue=output.casefold().rstrip('.!?').strip()
                    expected='gray' if r['arm']=='foil' else 'green'
                    ok=ended and (bool(hue) and hue not in COLORS if r['arm']=='shape' else output==expected)
                    result.append({k:r[k] for k in ('case_id','family_id','frame','noun','arm')}|
                                  {'output':output,'tokens':tokens[i],'eos':ended,'correct':ok})
                save(OUT/'case_results.json',result)
            by=defaultdict(dict)
            cells=defaultdict(Counter)
            for r in result:
                by[r['family_id'],r['frame']][r['arm']]=r
                cells[f"{r['frame']}/{r['arm']}"]['total']+=1
                cells[f"{r['frame']}/{r['arm']}"]['correct']+=r['correct']
            qualifying=Counter()
            for (family,_),arms in by.items():
                if all(r['correct'] for r in arms.values()) and arms['recall']['tokens'][0]==arms['copy']['tokens'][0]:
                    qualifying[family]+=1
            common=sum(n==2 for n in qualifying.values())
            save(OUT/'conclusion.json',{'passed':common>=32 and all(c['correct']/c['total']>=.75 for c in cells.values()),
                 'cells':dict(cells),'joint_families':common,'family_count':len(result)//8})
        finally:
            m.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('material','execute','worker'))
    stage=p.parse_args().stage
    if stage=='worker':
        worker()
        return
    if stage=='material':
        m,wordings,n=material()
        print({'screened':n,'accepted':len(m),'wordings':wordings},flush=True)
        return
    checked_dir(OUT,16*2**30,operation='颜色社区发现行为校准预算')
    center,archive=Center(CENTER,TOKEN_FILE),Client(CENTER,token_file=TOKEN_FILE)
    assert_closed(center)
    if not (OUT/'registration.json').exists():
        prepare(archive)
    if (OUT/'worker.log').exists() and not (OUT/'conclusion.json').is_file():
        raise ValueError('Previous behaviour run still active or unfinished; inspect it')
    if not (OUT/'worker.log').exists():
        start=time.monotonic()
        with (OUT/'worker.log').open('w',encoding='utf-8') as stream:
            try:
                state=subprocess.run([sys.executable,'-B','-u','-X','utf8',str(Path(__file__)),'worker'],stdout=stream,
                                     stderr=subprocess.STDOUT,timeout=SECONDS,check=False).returncode
            except subprocess.TimeoutExpired:
                state='timeout'
        if not (OUT/'conclusion.json').is_file():
            save(OUT/'conclusion.json',{'passed':False,'status':state,'elapsed':time.monotonic()-start})
        if not (OUT/'case_results.json').is_file():
            save(OUT/'case_results.json',{'missing':'no completed decode steps'})
    final=read(OUT/'conclusion.json')
    files={'questions.jsonl':'questions','protocol.json':'protocol','conclusion.json':'results','case_results.json':'case_results',
           'worker.log':'log',Path(__file__).name:'script'}
    files.update(dict.fromkeys(('registration.json','centre-search.json','preflight.json','run-permit.json','materials.json'),'reproducibility'))
    manifest=OUT/'archive-files.json'
    save(manifest,{'schema':'research_test_files.v1','files':[{'path':n,'role':role,'retention':'core'} for n,role in files.items()]})
    receipt=read(OUT/'server-receipt.json') if (OUT/'server-receipt.json').exists() else archive.submit(
        RUN,manifest,'completed' if final['passed'] else 'failed','完成绿色同词行为门判定，保留全部反例。')
    readback(center,OUT,RUN,receipt)
    assert_closed(center)
    print(final,flush=True)
    print('Private readback',receipt['receipt_sha256'],flush=True)


if __name__=='__main__':
    main()
