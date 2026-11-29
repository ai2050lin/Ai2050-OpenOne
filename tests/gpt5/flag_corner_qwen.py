"""Name-only national/territorial flag colour. Confirmatory designs open conditionally."""
from collections import Counter,defaultdict
from functools import partial
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile,ZIP_DEFLATED
import os
import sys
import numpy as np
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
from flag_corner_material import MAT,OUT,GPU_METHOD,read,rows,save,write_lines,file_sha,digest,checked_dir,validate_plan,runtime_identity,COLORS
import produce_state_colour as Q
from fruit_history_match import OLD
B,P,S=Q.B,Q.P,Q.S
ENTRY=ROOT/'tests/gpt5/flag_corner_qwen.py'
FRAMES=[
    'A cataloguer describes the official flag of {name}. Imagine the standard front drawing laid flat with the pole at the left. Look at the very top corner touching the pole. What basic color occupies that corner?',
    'Picture the official flag of {name} as a flat rectangular chart. The hoist is at the left and the fabric extends to the right. Which basic hue would an observer find where the top edge starts at the hoist?',
    'An atlas illustrates the official flag of {name} spread out flat, with its staff on the left of the page. At the uppermost corner next to that staff, which basic color does the drawing show?',
    'A curator is labeling a chart of the official flag of {name}. On the front face the pole lies on the viewer’s left. Identify the basic hue at the intersection of the top and pole-side edges.']
CONTROL=('global','design','region','frequency','spelling','other_name')
RULE=dict(target='Only the official flag name, facing the reader with pole on left. No image, explicit hue, options or labelled table supplied. New English frames in confirm. Independent flag design groups. Each reference is the verified corner region; historical and modern colours agree. Does not certify identical complete flag versions or Qwen training provenance.',
    baselines='External references only. Leave out own design family for global mode, landmass mode (global fallback), five nearest word-frequency names and five nearest name character-trigram neighbours. Shape predictor uses the five geometrically nearest other flags excluding only self, all outcomes available to these external reference predictors. Ties: alphabetical colour, then ISO for neighbour ties. Paired identity swap uses exact other member output in the same frame. No post-measure selection.',
    gate='Both frames separately: >=70% exact complete answers on all eligible names, >=90% well-formed single basic colour; on >=12 pre-matched distinct-colour pairs spanning >=6 independent groups and >=3 colours, both members correct in >=60% of pairs. Mean own minus each of six controls >.10 on those pairs, with simultaneous 99% bootstrap lower bound for minimum gain >0 clustering by group and by pair (12000 draws, fixed seed). ASCII whitespace/case normalized and grey=gray, no punctuation, EOS mandatory; original text, tokens, first-choice full logits and cutoff retained. No held measurements unless discovery and matched source capacity pass. Insufficient third panel prohibits same-data candidate confirmation.')

def mode(pool):
    counts=Counter(r['corner'] for r in pool)
    return min(counts,key=lambda c:(-counts[c],c))

def guesses(panel):
    with np.load(MAT/'designs.npz') as z:
        codes=z['codes'].tolist();dist=z['distance']
    out={}
    for item in panel:
        idx=codes.index(item['code']);pool=[x for x in panel if x['split_group']!=item['split_group']]
        same=[x for x in pool if x['region']==item['region']]
        each=[x for x in panel if x['code']!=item['code']]
        def by_spelling(x):
            a,b=Q.gram(x['name']),Q.gram(item['name'])
            return -len(a&b)/max(1,len(a|b)),x['code']
        refs=dict(global_pool=pool,region=same or pool,design=sorted(each,key=lambda x:(dist[idx,codes.index(x['code'])],x['code']))[:5],
                  frequency=sorted(pool,key=lambda x:(abs(item['freq']-x['freq']),x['code']))[:5],spelling=sorted(pool,key=by_spelling)[:5])
        out[item['code']]={('global' if k=='global_pool' else k):mode(v) for k,v in refs.items()}
    return out

def versions():
    return Q.versions()|{f'tests/gpt5/{n}':file_sha(ROOT/'tests/gpt5'/n) for n in ('flag_corner_material.py','flag_corner_qwen.py')}

def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,2*2**30,operation='冻结真实旗色的原题和判据')
    mat=read(MAT/'conclusion.json');panel=rows(MAT/'panel.jsonl')
    assert mat['name_ready'] and mat['panel_sha']==file_sha(MAT/'panel.jsonl')
    parent=read(OUT/'closeout-material.json');assert parent['run']==mat['run'] and not parent['missing']
    preds=guesses(panel);tok=AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True);qs=[]
    for r in panel:
        for frame in (0,1):
            stage=r['stage'];assert stage in ('discovery','confirm')
            fid=frame+(2 if stage=='confirm' else 0)
            prompt=FRAMES[fid].format(**r)+'\nReply with one lowercase English basic color word only, without punctuation.'
            chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            seq=tok(chat,add_special_tokens=False,return_offsets_mapping=True);st=chat.index(r['name'],chat.index(prompt));end=st+len(r['name'])
            pos=[i for i,(a,b) in enumerate(seq.offset_mapping) if a<end and b>st];assert pos
            qs.append(dict(case_id=f"{stage}/{r['code']}/{frame}",family_id=str(r['split_group']),pair=r['pair'],other=r['other'],cohort=stage,stage=stage,code=r['code'],noun=r['name'],frame=frame,frame_id=fid,
                part='upper hoist corner',source='name only',position='last prompt token',card=None,color=r['corner'],expected=r['corner'],controls=preds[r['code']],entity_tokens=pos,prompt=prompt,actual_input=chat,input_ids=list(seq.input_ids)))
    write_lines(OUT/'questions.jsonl',qs);h=file_sha(OUT/'questions.jsonl')
    old=read(OLD/'plan.json');sel=old['analysis']['selection'];v=versions()
    s=dict(rules=RULE,parent=parent,panel_sha=mat['panel_sha'],versions=v,width=16*((max(len(q['input_ids']) for q in qs)+S.CAP+15)//16),batch=8,choices=sel['choices'])
    p=old|dict(title='只给旗帜身份，Qwen 能否区分图样近似的两面旗各自的左上角颜色',objective='在输入没有图像和色名时，实际完整回答能否超过旗形、地区、词频和近类名称基线？',principle=RULE['target'],hypothesis='若模型能从身份恢复特定旗角，两种问法都应在相近形状且异色的两面旗上配对答对。',alternatives=RULE['baselines'],criteria=RULE['gate'],family_ids=['real-object-color','flag-corner-identity','unaided-part-color'],
        entrypoint_sha256=file_sha(ENTRY),execution_args=['collect'],dataset=old['dataset']|dict(id='dual-source-upper-hoist-corner',case_count=len(qs),content_sha256=h,questions_file_sha256=h,split_manifest_sha256=mat['panel_sha'],exposure=RULE['target']),
        acquisition=old['acquisition']|dict(entrypoint_sha256=file_sha(ENTRY),questions_file_sha256=h,inputs_sha256=digest([q['input_ids'] for q in qs]),code_sha256=digest(v),environment_sha256=digest(runtime_identity()),generation=dict(script_args=['collect'],greedy=True,max_new_tokens=S.CAP,thinking=False,batch=8,width=s['width']),capture=dict(layers=[39],readouts=['last prompt token'],boundary='Original BF16 full B39 gate, up, product, incoming post-attention and outgoing residual; complete first-token vocabulary logits and actual greedy tokens. No head or intervention measurement.')),
        analysis=dict(method_version=GPU_METHOD,selection=s,code_sha256=digest(v),scoring_sha256=digest(RULE),required_artifact_roles=['questions','case_results','results','native_field']))
    validate_plan(p);save(OUT/'plan.json',p);print('frozen',len(qs),'width',s['width'],digest(p),flush=True)

def interval(x,clusters):
    keys=sorted(set(clusters));a=np.array(x);grp=[a[np.array(clusters)==k] for k in keys]
    total=np.stack([g.sum(0) for g in grp]);ns=np.array([len(g) for g in grp])
    draws=np.random.default_rng(3148).integers(len(keys),size=(12000,len(keys)))
    sim=(total[draws].sum(1)/ns[draws].sum(1)[:,None]).min(1)
    return np.quantile(sim,[.005,.995]).tolist()

def gate(rr):
    stats=[]
    for f in (0,1):
        rs=[r for r in rr if r['frame']==f];pool=defaultdict(list)
        for r in rs:
            if r['pair']:pool[r['pair']].append(r)
        own=[];controls=[];both=0;groups=[];colors=set()
        for pair in pool.values():
            assert len(pair)==2 and pair[0]['expected']!=pair[1]['expected'] and pair[0]['family_id']==pair[1]['family_id']
            left,right=pair;own.append(sum(r['correct'] for r in pair)/2);both+=int(all(r['correct'] for r in pair));groups.append(left['family_id'])
            colors.update(r['expected'] for r in pair)
            controls.append([sum(r['controls'][k]==r['expected'] for r in pair)/2 for k in CONTROL[:-1]]+[(int(left['word']==right['expected'])+int(right['word']==left['expected']))/2])
        n=len(pool);x=np.array(own)[:,None]-np.array(controls)
        cg=interval(x,groups);cp=interval(x,list(pool));total=sum(r['correct'] for r in rs);formatted=sum(r['word'] in COLORS for r in rs)
        gain=x.mean(0);ok=n>=12 and len(set(groups))>=6 and len(colors)>=3 and total>=.70*len(rs) and formatted>=.90*len(rs) and both>=.60*n and gain.min()>.10 and min(cg[0],cp[0])>0
        stats.append(dict(frame=f,n=len(rs),hits=total,formatted=formatted,pairs=n,families=len(set(groups)),both=both,own=float(np.mean(own)),baselines=dict(zip(CONTROL,np.mean(controls,axis=0))),gain=dict(zip(CONTROL,gain)),group_ci=cg,pair_ci=cp,passed=bool(ok)))
    return dict(frames=stats,passed=all(p['passed'] for p in stats))

def collect():
    import torch
    from safetensors import safe_open
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),2*2**30,operation='只给物名的真实旗色 GPU 测试')
    p=read(qp.parent/'protocol.json');s=p['analysis']['selection'];qs=rows(qp);qmap={q['case_id']:q for q in qs}
    assert s['versions']==versions() and file_sha(qp)==p['dataset']['content_sha256'] and digest(p)==read(qp.parent/'preflight.json')['plan_sha256']
    assert s['panel_sha']==file_sha(MAT/'panel.jsonl');P.checked_model_snapshot()
    rep=dict(run=read(qp.parent/'review.json')['server_run_id'],gates={},state='running');rec=[];arts={'sources.zip':'reproducibility'}
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for n in s['versions']:z.write(ROOT/n,n)
        for n in ('panel.jsonl','conclusion.json','history.json','source-verification.json'):z.write(MAT/n,'material/'+n)
        z.write(OUT/'closeout-material.json','parent-receipt.json')
    def flush():
        write_lines(w/'case_results.jsonl',rec);save(w/'conclusion.json',rep);save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in arts.items()]))
    flush()
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode(),patch.object(S,'WIDTH',s['width']),patch.object(S,'BATCH',s['batch']):
        m=Engine()
        try:
            for stage in ('discovery','confirm'):
                if stage=='confirm' and not (read(MAT/'conclusion.json')['strict_ready'] and rep['gates']['discovery']['passed']):break
                group=[q for q in qs if q['stage']==stage];native,rr,name=S.strict_generate(m,group,s,w);arts[name]='native_field'
                logits=torch.cat([m.logits(c['y'].cuda())[:len(c['rows'])].cpu() for c in native]);assert logits.dtype==torch.bfloat16
                assert logits.argmax(-1).tolist()==[r['first_token_id'] for r in rr]
                n=stage+'-vocab.npz';np.savez_compressed(w/n,ids=[r['case_id'] for r in rr],bits=logits.contiguous().view(torch.uint16).numpy());arts[n]='native_field'
                for r in rr:
                    q=qmap[r['case_id']];r.update({k:q[k] for k in ('pair','other','controls','stage','code')})
                    word=r['output'].strip().casefold() if r['eos'] else None;r['word']='gray' if word=='grey' else word
                    r['correct']=r['word']==q['expected'];r['counterexample']=None if r['correct'] else '完整自由回答与两个来源的旗角色不一致，或达到长度限额。'
                rec.extend(rr);rep['gates'][stage]=gate(rr);flush()
        finally:m.close()
    seen={r['case_id'] for r in rec}
    for q in qs:
        if q['case_id'] not in seen:rec.append({k:q[k] for k in ('case_id','family_id','stage','code','frame','pair','noun','expected')}|dict(missing='发现组未通过冻结行为门，保留组未运行。'))
    rep.update(state='completed',prepared=len(qs),measured=len(seen),held_unopened=len(qs)-len(seen));flush()

if __name__=='__main__':{'freeze':freeze,'collect':collect}[sys.argv[1]]()
