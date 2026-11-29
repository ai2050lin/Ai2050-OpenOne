"""A prospective decomposition of two archived B39 colour writing groups."""
from collections import Counter, defaultdict
import csv
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import real_object_color_atlas as B
import real_object_color_native as N
from real_object_color_material import COLORS,write_lines
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import runtime_identity,save
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan
from long_color_binding import progress,checked_model_snapshot

ENTRY=ROOT/'tests/gpt5/real_object_color_overlap.py'
MAT=ROOT/'tests/gpt5/mineral_hand_colour_reference.py'
VIEW=ROOT/'tests/gpt5/real_object_color_overlap_view.py'
OUT=ROOT/'tests/gpt5/result/real_object_color_shared_units_v1'
MIN=OUT/'minerals'
SRC=ROOT/'tests/gpt5/result/routine-work/run-atdtix1h'
FRAMES=['Mineral identification worksheet. Consider a typical unweathered hand specimen of {noun}, viewed with the naked eye under white light. The basic color of its surface is',
        'A geologist examines an ordinary hand sample of {noun} in daylight. When recording the visible body color of the specimen in a single basic word, the geologist writes']
SETNAMES=['shared','green_only','gray_only','green_full','gray_full']
RULES=dict(
 material='Historical 39 VG objects: reuse both original word reports, cached B39 A and actual residuals; count as retrospective calibration. New questions: named IMA approved/grandfathered minerals with exactly one macroscopic hand-sample basic colour green or gray from the MSA Handbook parser, verified by a second source-clause inspection for every proposed prototype. Exclude matches to prior CoDa/VG noun and synset lemmas, plant/source test identity and explicit colour names. Remove any registered mineral structural group already represented by those archived noun names. Related minerals share their recorded structural family; collapse unknown families as ONE cluster, never as independent species. Mineral observations are a new domain of named specimens, unknown pretraining exposure. Fixed 2 independent prompts. No lexical shade or material wording changes after freeze.',
 gate='For each panel and each colour, both wordings require >=12 objects and >=50% unrestricted first token matches and all rows kept. Confirmatory mineral interventions also require >=8 distinct documented structural families per colour; missing-family objects do not contribute to that minimum. Mechanism claims about a shared role require both colours pass. Separate colour-specific gaps are recorded. When a panel fails, keep its native observations; do not perform its edits.',
 groups='Shared S (12), green-only G (20), gray-only R (20), two original unions (32 each). Freeze from archived indices. Zero A at the last position for each group and both combinations. Restore union of all 52 original values before W_down and check entire B39 residual and vocabulary bitwise. Each ablation compared to signed rotated displacement and same-count control units outside all 52, chosen by nearest |A_i|*||Wdown_i|| for THIS row (one-to-one; future output never used). Rescale control displacement to match target actual write amplitude; log natural control norm, ratio and actual BF16 dose. Compare G to R in both directions at matched dose. Doses >=0.01, scaled controls 0.9..1.1 of target and unscaled control 0.5..2x. No estimation based on cohort scores.',
 endpoints='T=logsumexp on all 11 basic colour token IDs minus logsumexp on all remaining vocabulary. D=logsumexp correct green/gray token IDs minus logsumexp the opposite colour IDs. For shared S predict lower T after suppression than both controls in both colours. For exclusive groups predict lower D after same-colour suppression than rotation, size/energy matched control and equally strong opposite exclusive displacement. Compute out-of-task top token, all 11 scores, complete-vocabulary TV distance and physical recovery. Report union vs partition interaction using unscaled native block changes. Record signs on each trial, compare with zero/sign-chance 0.5.',
 decision='Per colour/wording/contrast retain >=80% and >=12 eligible objects. 99% two-sided whole-family bootstrap lower bound for margin >0, average signs >.5. For structural confirmation use only audited known families, require >=8 independent families per cell. Historical calibration uses noun as cluster; near-synonyms remain a limitation. Comparable logit magnitudes cannot establish functional exclusivity. No claim about all colours or semantic storage.')

def versions():
    return N.versions()|{p.relative_to(ROOT).as_posix():file_sha(p) for p in (ENTRY,MAT,VIEW)}

def families(row):
    raw=row['Structural Groupname'].strip()
    if not raw or 'not in' in raw.lower():return 'unknown'
    return raw.lower()

def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,2*2**30,operation='冻结绿灰组与矿物结构族留出')
    reg={r['Mineral Name'].lower():r for r in csv.DictReader((MIN/'rruff-2019.csv').open(encoding='utf-8-sig'))}
    facts=B.read(MIN/'inventory.json')['rows']
    old=B.rows(SRC/'questions.jsonl')
    past={q['noun'].lower() for q in B.rows(B.OUT/'model-objects.jsonl')+old}
    past.update(q['id'].split('.')[0].replace('_',' ') for q in B.rows(B.OUT/'model-objects.jsonl') if q['source']=='VG')
    for p in [ROOT/'tests/gpt5/result'/d/'questions.jsonl' for d in ('object_color_source_transfer_v1','object_color_form_transfer_v2','plant_part_color_material_v1','plant_alias_organ_v1')]:
        if p.exists():
            for q in B.rows(p):past.update(str(q.get(k,'')).lower() for k in ('noun','display','alias'))
    seen_families={families(r) for n,r in reg.items() if n in past}-{'unknown'}
    report={};hold=[];labels=B.read(MIN/'source-reviewed.json')
    for f in facts:
        n=f['name'];r=reg.get(n);why=None
        if f['status']!='single macro hue' or f['hues'][0] not in ('green','gray'):continue
        if not r or not re.search('Approved|Grandfathered',r['IMA Status'],re.I):why='missing exact accepted registry name'
        elif n in past or families(r) in seen_families:why='prior survey identity or family'
        elif n not in labels or labels[n]!=f['hues'][0]:why='reference inspection unresolved or more than one naked-eye colour'
        if why:report[n]=why;continue
        hold.append((n,f['hues'][0],families(r),f['url']))
    tok=AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True)
    qs=[q|dict(stage='historical',family=q['family_id'],source_id=q['family_id'],source_url='Visual Genome',source_case=q['case_id']) for q in old if q['cohort']=='paired' and q['assignment']=='name']
    for n,color,fam,url in sorted(hold):
        for i,frame in enumerate(FRAMES):
            txt=frame.format(noun=n);begin=txt.index(n);enc=tok(txt,add_special_tokens=False,return_offsets_mapping=True)
            span=[j for j,(a,b) in enumerate(enc.offset_mapping) if a<begin+len(n) and b>begin]
            assert span and len(enc.input_ids)<=N.WIDTH
            qs.append(dict(case_id=f'mineral-{n}-{i}',stage='mineral',family=fam,family_id=n,noun=n,frame=i,expected=color,prompt=txt,input_ids=enc.input_ids,span=span,source_url=url,source_id=n))
    paths=[MIN/'inventory.json',MIN/'source-reviewed.json',MIN/'source-pool.json',MIN/'rruff-2019.csv',OUT/'center-history.json',MIN/'center-query.json',OUT/'archived-group-members.json']
    opts=RULES|dict(versions=versions(),source_files={str(p.relative_to(OUT)):file_sha(p) for p in paths},
        ids=B.read(OUT/'archived-group-members.json')['group_ids'],choices=B.read(SRC/'protocol.json')['analysis']['selection']['choices'],
        prior={n:file_sha(SRC/n) for n in ('all-final-B39.npz','case_results.jsonl','questions.jsonl','server-receipt.json')},excluded=report)
    qp=OUT/'questions.jsonl';write_lines(qp,qs);sha=file_sha(qp);v=opts['versions'];parent=B.read(SRC/'protocol.json')
    p=parent|dict(title='真实物类绿灰共享 12 与各自 20 个 B39 单元：照片复算与矿物结构族留出',objective='检验共享组是否支持两色的色词作答，独有组是否分别提高对应颜色相对另一色的优势。',principle=RULES['groups'],hypothesis='共享组提高色词整体胜算；各色独有组提高本色相对另一色的分差。',alternatives='两部分均参与颜色选择、所有词概率共同变化、灰色与银色的命名分歧、上游未能形成对象颜色偏好。',criteria=RULES['gate']+' '+RULES['decision'],
      dataset=parent['dataset']|dict(id='archived-photo-and-unseen-hand-minerals',exposure=RULES['material'],case_count=len(qs),content_sha256=sha,questions_file_sha256=sha,split_manifest_sha256=digest([(q['stage'],q['family'],q['case_id']) for q in qs])),
      acquisition=parent['acquisition']|dict(questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in qs]),code_sha256=digest(v),entrypoint_sha256=file_sha(ENTRY),environment_sha256=digest(runtime_identity()),capture=dict(layers=[39],readouts=['last prompt token'],targets=['B39/U'+str(i) for g in opts['ids'].values() for i in g],boundary='Archived A/post/y for original pictures, new last G/U/A/post/y for minerals. Native single-token intervention and all-vocab metrics.')),
      analysis=dict(method_version='real-object-color-shared-exclusive-units.v1',selection=opts,scoring_sha256=digest(RULES),code_sha256=digest(v),required_artifact_roles=['native_field','questions','case_results','results']),entrypoint_sha256=file_sha(ENTRY))
    validate_plan(p);pp=OUT/'plan.json'
    if pp.exists() and digest(B.read(pp))!=digest(p):raise ValueError('Earlier freeze differs')
    save(pp,p);print('frozen',len(qs),Counter(c for _,c,_,_ in hold),digest(p))

def natural(m,qs):
    t=m.t;chunks=[N.setup(m,qs[j:j+N.BATCH]) for j in range(0,len(qs),N.BATCH)];start=time.monotonic()
    for b in range(40):
        with m.block(b) as l:
            for c in chunks:
                valid=c['valid'];x=c['x']['native'].cuda();pos=(valid.cumsum(-1)-1).masked_fill(~valid,0)
                mask=valid[:,None,None,:]&t.ones(N.WIDTH,N.WIDTH,dtype=t.bool,device='cuda').tril()
                q,k,v=m.qkv(l,x,m.rope(x,pos));z=m.attention(l,q,k,v,mask).reshape_as(x)
                p=x+l.self_attn.o_proj(z);h=l.post_attention_layernorm(p);g=l.mlp.gate_proj(h);u=l.mlp.up_proj(h);a=l.mlp.act_fn(g)*u
                y=p+l.mlp.down_proj(a);c['x']['native']=y.cpu()
                if b==39:
                    for name,f in [('a',a),('g',g),('u',u),('post',p),('y',y)]:c[name]=f[:len(c['qs']),-1].contiguous().cpu().view(t.uint16).numpy()
        if b==0 or (b+1)%5==0:progress('mineral transfer, natural',b+1,40,start,m)
    return {key:np.concatenate([c[key] for c in chunks]) for key in ('a','g','u','post','y')}

def metrics(m,logits,choices,vocabmask,expected,pbase):
    t=m.t;z=logits.float();sc=B.logits_info(z,choices);mass=z[:,vocabmask].logsumexp(-1)-z[:,~vocabmask].logsumexp(-1)
    diff=sc[:,COLORS.index('green')]-sc[:,COLORS.index('gray')]
    other=z.masked_fill(vocabmask,-t.inf).argmax(-1)
    top=z.argmax(-1);tv=(z.softmax(-1)-pbase).abs().sum(-1)*.5
    a=t.stack((mass,diff,tv),1).tolist();top=top.tolist();other=other.tolist();sc=sc.tolist()
    return [dict(T=s[0],D=s[1]*(1 if col=='green' else -1),TV=s[2],top=idx,top_text=m.tok.decode([idx]),noncolor_token=alt,scores=v) for s,col,idx,alt,v in zip(a,expected,top,other,sc)]

def group_controls(a,colnorm,sets):
    outside=np.ones(a.shape[1],bool);outside[np.unique(sum(sets.values(),[]))]=False
    legal=np.flatnonzero(outside);weights=np.abs(a)*colnorm
    # Identify a one-to-one set at matching native unit write energy, without logits.
    result={}
    for name,inds in sets.items():
        controls=[]
        for row in weights:
            unclaimed=legal.copy();picked=[]
            for u in sorted(inds,key=lambda u:-row[u]):
                j=int(np.argmin(np.abs(row[unclaimed]-row[u])));picked.append(int(unclaimed[j]));unclaimed=np.delete(unclaimed,j)
            controls.append(picked)
        result[name]=controls
    return result

def intervene(m,l,chunk,arrays,opts,rows):
    t=m.t;n=len(chunk);ix=[q['raw_index'] for q in chunk];ix+=(N.BATCH-n)*[ix[-1]]
    load=lambda k:t.from_numpy(arrays[k][ix].copy()).view(t.bfloat16).cuda()
    post,ref=load('post'),load('y')
    a=t.zeros((N.BATCH,N.WIDTH,17408),dtype=t.bfloat16,device='cuda');a[:,-1]=load('a')
    groups=dict(opts['ids']);groups.update(green_full=groups['shared']+groups['green_only'],gray_full=groups['shared']+groups['gray_only'])
    ctrl=group_controls(a[:,-1].float().cpu().numpy(),opts['column_norms'],groups)
    def edited(unitrows,restore=False):
        val=a.clone();idx=t.as_tensor(unitrows,device='cuda');batch=t.arange(N.BATCH,device='cuda')[:,None]
        val[batch,-1,idx]=0
        if restore:val[batch,-1,idx]=a[batch,-1,idx]
        return post+l.mlp.down_proj(val)[:,-1]
    reference=m.logits(ref);pbase=reference.float().softmax(-1);choices=opts['choices']
    mask=t.zeros(reference.shape[-1],dtype=t.bool,device='cuda');mask[sum(choices,[])]=True
    colors=[q['expected'] for q in chunk]+[chunk[-1]['expected']]*(N.BATCH-n)
    def record(key,state):
        stats=metrics(m,m.logits(state),choices,mask,colors,pbase)
        for i,q in enumerate(chunk):rows[q['case_id']]['arms'][key]=stats[i]
    native=post+l.mlp.down_proj(a)[:,-1];both=sorted(set(sum(groups.values(),[])))
    restored=edited([both]*N.BATCH,True);exact=(native==ref).all(-1)&(restored==ref).all(-1)&(m.logits(restored)==reference).all(-1)
    for i,q in enumerate(chunk):
        rec=rows[q['case_id']];rec['restored']=bool(exact[i]);rec['missing']=None;rec['doses']={};rec['control_units']={}
    record('native',ref);record('physical',restored);delta={}
    for name,ids in groups.items():
        yy=edited([ids]*N.BATCH);d=yy.float()-ref.float();delta[name]=d;record(name,yy)
    def scaled(v,mag):return (ref.float()+v*(mag/N.norm(v).clamp_min(1e-12))[:,None]).to(a.dtype)
    for name,d in delta.items():
        mag=N.norm(d);rot=(ref.float()+B.rotate(d)).to(a.dtype);cr=edited(ctrl[name]).float()-ref.float()
        amp=scaled(cr,mag);record(name+'/rotate',rot);record(name+'/control',amp)
        doses={'edit':mag,'rotate':N.norm(rot.float()-ref.float()),'control':N.norm(amp.float()-ref.float()),'control_raw':N.norm(cr)}
        if name in ('green_only','gray_only'):
            other='gray_only' if name=='green_only' else 'green_only'
            cross=scaled(delta[other],mag);record(name+'/opposite',cross);doses.update(opposite=N.norm(cross.float()-ref.float()),opposite_raw=N.norm(delta[other]))
        for i,q in enumerate(chunk):
            r=rows[q['case_id']];r['doses'][name]={k:float(v[i]) for k,v in doses.items()};r['control_units'][name]=ctrl[name][i]

def summarize(records,gates):
    rng=np.random.default_rng(314101);summary={}
    for (st,col),gate in gates.items():
        if not gate['passed']:continue
        for f in (0,1):
            rr=[r for r in records if (r['stage'],r['expected'],r['frame'])==(st,col,f)]
            for target,ep,controls in [('shared','T',['rotate','control']),(col+'_only','D',['rotate','control','opposite'])]:
                for k in controls:
                    by=defaultdict(list);sign=defaultdict(list);valid=0
                    for r in rr:
                        d=r['doses'][target];mag=d['edit'];raw=d.get(k+'_raw',mag)
                        ok=r['restored'] and mag>=.01 and .9<=d[k]/mag<=1.1 and .5<=raw/mag<=2
                        if not ok or (st=='mineral' and r['family']=='unknown'):continue
                        v=r['arms'][target+'/'+k][ep]-r['arms'][target][ep];by[r['family']].append(v);sign[r['family']].append(float(v>0));valid+=1
                    vals=np.array([np.mean(x) for x in by.values()]);pos=np.mean([np.mean(x) for x in sign.values()]) if by else 0
                    ci=np.quantile(vals[rng.integers(len(vals),size=(20000,len(vals)))].mean(-1),[.005,.995]).tolist() if len(vals) else None
                    summary['/'.join((st,col,str(f),target,k))]=dict(n=len(rr),valid=valid,families=len(by),positive_fraction=float(pos),mean=float(vals.mean()) if len(vals) else None,ci99=ci,passed=bool(ci and ci[0]>0 and pos>.5 and valid>=max(12,.8*len(rr)) and (st!='mineral' or len(vals)>=8)))
    return summary

def collect():
    import torch
    from safetensors import safe_open
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    from real_object_color_overlap_view import build
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);p=B.read(qp.parent/'protocol.json');qs=B.rows(qp);s=p['analysis']['selection']
    rid=B.read(qp.parent/'review.json')['server_run_id'];assert rid and digest(p)==B.read(qp.parent/'preflight.json')['plan_sha256'] and file_sha(qp)==p['dataset']['content_sha256'] and versions()==s['versions']
    w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),2*2**30,operation='绿灰共享与独有写入')
    arts={};rows={};gates={};sources=B.read(SRC/'server-receipt.json')
    for n,h in s['prior'].items():
        assert file_sha(SRC/n)==h
        if n!='server-receipt.json':assert h==next(x['sha256'] for x in sources['artifacts'] if x['name']==n)
    with ZipFile(w/'reference-and-code.zip','w',ZIP_DEFLATED) as z:
        for n in versions():z.write(ROOT/n,n)
        for n,h in s['source_files'].items():assert file_sha(OUT/n)==h;z.write(OUT/n,'source/'+n)
    arts['reference-and-code.zip']='evidence'
    def flush(rep):
        save(w/'conclusion.json',rep);write_lines(w/'case_results.jsonl',rows.values())
        save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in arts.items()]))
    flush(dict(run_id=rid,state='started'));checked_model_snapshot()
    before={r['case_id']:r for r in B.rows(SRC/'case_results.jsonl')}
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode():
        m=Engine();t=m.t;start=time.monotonic()
        try:
            for st in ('historical','mineral'):
                panel=[q for q in qs if q['stage']==st]
                if not panel:continue
                if st=='historical':
                    with np.load(SRC/'all-final-B39.npz') as src:
                        ind={str(key):i for i,key in enumerate(src['ids'])};idx=[ind[q['source_case']] for q in panel]
                        raw={k:src[k][idx] for k in ('a','post','y')}
                else:raw=natural(m,panel)
                path=w/(st+'-native.npz');np.savez_compressed(path,ids=[q['case_id'] for q in panel],**raw);arts[path.name]='native_field'
                for j in range(0,len(panel),N.BATCH):
                    chunk=panel[j:j+N.BATCH];ii=list(range(j,j+len(chunk)))+[j+len(chunk)-1]*(N.BATCH-len(chunk))
                    z=m.logits(t.from_numpy(raw['y'][ii]).view(t.bfloat16).cuda());tops=z.argmax(-1).tolist();choices=s['choices']
                    mask=t.zeros(z.shape[-1],dtype=t.bool,device='cuda');mask[sum(choices,[])]=True
                    mets=metrics(m,z,choices,mask,[q['expected'] for q in chunk],z.float().softmax(-1))
                    for k,q in enumerate(chunk):
                        q['raw_index']=j+k;idx=tops[k];ok=idx in choices[COLORS.index(q['expected'])]
                        if st=='historical':
                            prev=before[q['source_case']];assert prev['top'][0]==idx and np.allclose(mets[k]['scores'],prev['scores'][0][:11],atol=1e-5,rtol=0)
                        rows[q['case_id']]={key:q[key] for key in ('case_id','family','family_id','noun','expected','frame','stage','source_url','raw_index')}|dict(run_id=rid,input=q['prompt'],token=q['input_ids'][-1],position=len(q['input_ids'])-1,output=m.tok.decode([idx]),correct=ok,top=idx,arms={'native':mets[k]},restored=None,missing='Naming or structural-family gate failed',counterexample=None if ok else 'First token disagrees with source basic colour',prediction=dict(shared='positive T control minus suppression',exclusive='positive same-colour D control minus suppression'))
                active=[]
                for col in ('green','gray'):
                    qs0=[q for q in panel if q['expected']==col];cells=[];nf=len({q['family'] for q in qs0}-{'unknown'})
                    for f in (0,1):
                        rr=[rows[q['case_id']] for q in qs0 if q['frame']==f];cells.append(dict(n=len(rr),hits=sum(r['correct'] for r in rr)))
                    yes=all(v['n']>=12 and v['hits']>=.5*v['n'] for v in cells) and (st!='mineral' or nf>=8)
                    gates[st,col]=dict(cells=cells,known_families=nf,passed=yes)
                    if yes:active.extend(qs0)
                flush(dict(run_id=rid,state='gates',gates={'/'.join(k):v for k,v in gates.items()}))
                if active:
                    with m.block(39) as l:
                        opts=s|dict(column_norms=l.mlp.down_proj.weight.float().norm(dim=0).cpu().numpy())
                        for j in range(0,len(active),N.BATCH):
                            intervene(m,l,active[j:j+N.BATCH],raw,opts,rows)
                            progress(st+' native block edits',min(j+N.BATCH,len(active)),len(active),start,m)
                del raw
        finally:m.close()
    result=list(rows.values());summary=summarize(result,gates)
    for r in result:
        if r['restored'] is None:continue
        r['interaction']={c:{ep:r['arms'][c+'_full'][ep]-r['arms']['shared'][ep]-r['arms'][c+'_only'][ep]+r['arms']['native'][ep] for ep in ('D','T')} for c in ('gray','green')}
    conclusion=dict(run_id=rid,state='completed',cases=len(result),edited=sum(r['restored'] is not None for r in result),restored=sum(r['restored'] is True for r in result),gates={'/'.join(k):v for k,v in gates.items()},contrasts=summary)
    build(w,qs,result,s['ids']);arts['overlap-3d.html']='derived';flush(conclusion)
if __name__=='__main__':{'freeze':freeze,'collect':collect}[sys.argv[1]]()
