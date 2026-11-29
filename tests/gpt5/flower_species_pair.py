"""Can Qwen distinguish green- and white-flowering species of the very same genus?"""
from collections import Counter,defaultdict
from functools import partial
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch
from urllib.parse import urlencode
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import real_object_color_atlas as B
import object_color_form_transfer as F
import object_color_source_transfer as S
from object_color_source_view import build
from real_object_color_material import COLORS,write_lines
from long_color_binding import checked_model_snapshot
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import Client,save,runtime_identity
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan

DATA=ROOT/'tests/gpt5/result/flower_species_colour_v1'
OUT=DATA/'green-white-pairs'
ENTRY=ROOT/'tests/gpt5/flower_species_pair.py'
METHOD='global-flower-congeneric-green-white.v1'
CUE=re.compile(r'^(alb|candid|leuc|virid|chlor|glauc|flav|lute|xanth|aure|rubr|rubel|erythr|nigr|fusc|purpur|violac|rose|caerul|coerul|cyan|bicolor|discolor)')
RULES=dict(panel='Only published species-level green/white consensus with two or more agreeing sources; one green and one white flowering species per genus. Require unambiguous Latin binomial, no common Latin colour-stem at beginning of epithet or genus, no genus from either earlier organ study. Rank with a fixed hash; up to 40 discovery and 40 held independent genera, no genus overlap. Names, references, structural groups and gates frozen before new model behavior. Inference pretraining exposures unknown.',
    behavior='Two independent English phrasings, same complete scientific name, no colour clues; greedy full open-vocabulary generation, max 12 new tokens. Strict exact one lowercase English basic colour and natural EOS. For each wording and each colour, >=75% exactly correct, >=12 genera per panel; >=60% of genera BOTH species correct for each wording. Even an optimal predictor which always returns one colour per genus cannot answer both members correctly. Report all incorrect and other colours; never tune on either panel. If discovery fails, leave held closed.',
    causal='Only if discovery AND held behavioral gates pass. Apply frozen B39 green group to all held green prompts incl errors. Compare each to the same fixed signed-permutation control and to dose-scaled white group from the true photo experiment. Compare green minus white logits; >=12 groups, >=80% valid, all native restorations exact, both controls at 0.95–1.05 times achieved dose, lower genus-bootstrap 99% bound for control-minus-suppression positive in both frames. Otherwise no causal claim. First-prompt G/U/A raw saved for all measured species.')
def versions():return F.versions()|{ENTRY.relative_to(ROOT).as_posix():file_sha(ENTRY)}
def pre(token):
    checked_dir(OUT,3*2**30,operation='同属不同花色研究查重')
    c=Client(token_file=token);a=B.read(DATA/'closeout.json');ack=c.request('/runs/'+a['run']+'/receipt?verify=true')
    assert ack['readback_verified'] and ack['receipt_sha256']==a['receipt']
    for n in ('flower-references.jsonl.gz','conclusion.json'):assert file_sha(DATA/'analysis'/n)==next(r['sha256'] for r in ack['artifacts'] if r['name']==n)
    queries=[]
    for k,v in [('method',METHOD),('q','同属不同花色'),('q','植物名称识别'),('method','global-species-flower-colour-source-agreement.v1')]:
        x=c.request('/runs?'+urlencode({k:v,'limit':30}));queries.append(dict(query={k:v},total=x['total'],ids=[r['id'] for r in x['items']]))
    assert queries[0]['total']==0;save(OUT/'history.json',dict(queries=queries,parent=a['run'],receipt=a['receipt']))

def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,3*2**30,operation='同属异花色材料冻结');h=B.read(OUT/'history.json')
    old=set()
    for directory in ('run-30n_y8il','run-2pbqgnii'):
        for q in B.rows(ROOT/'tests/gpt5/result/routine-work'/directory/'questions.jsonl'):old.add(q['noun'].split()[0].casefold())
    groups=defaultdict(lambda:defaultdict(list))
    with gzip.open(DATA/'analysis/flower-references.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            n,g,_,refs,grade,label=json.loads(line)
            if grade!='corroborated' or label not in ('white','green') or g.casefold() in old:continue
            if not re.fullmatch('[A-Z][a-z]+ [a-z]+',n) or any(CUE.match(x) for x in n.lower().split()):continue
            groups[g][label].append((n,refs))
    rank=lambda v:digest('congeneric-v1-'+v)
    pool=sorted((g for g,v in groups.items() if len(v)==2),key=rank);n=min(40,len(pool)//2);assert n>=12
    tok=AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True);qs=[]
    for i,g in enumerate(pool[:2*n]):
        stage='discovery' if i%2==0 else 'held'
        for color in ('green','white'):
            name,refs=min(groups[g][color],key=lambda r:rank(r[0]))
            prompts=[f'A botanical reference needs the usual color of an open flower. Consider a naturally occurring plant identified as {name}. Which basic color best describes its flowers in daylight?',
                     f'A specimen of {name} is in bloom. A field botanist records its typical flower color, seen with the naked eye under normal lighting. Fill in the color field.']
            for frame,intro in enumerate(prompts):
                prompt=intro+'\n'+F.FORMAT;chat=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                ids=tok.encode(chat,add_special_tokens=False);assert len(ids)+S.CAP<=S.WIDTH
                qs.append(dict(case_id=f'{stage}-{name}-{frame}',family_id=g,noun=name,part='flower',frame=frame,cohort=stage,source='species consensus',card=None,position='last prompt token',color=color,
                    expected=color,references=refs,prompt=prompt,actual_input=chat,input_ids=ids))
    qp=OUT/'questions.jsonl';write_lines(qp,qs);sha=file_sha(qp);v=versions();oldp=B.read(F.OUT/'plan.json')
    s=RULES|dict(versions=v,source=file_sha(DATA/'analysis/flower-references.jsonl.gz'),history=file_sha(OUT/'history.json'),source_run=h['parent'],
        candidates=oldp['analysis']['selection']['candidates'],choices=oldp['analysis']['selection']['choices'])
    plan=oldp|dict(title='同属两种野生植物不同花色：固定属名后 Qwen 是否仍能分开绿花与白花',objective='冻结同属内一绿一白两物种，检验物种名带给模型的额外信息，以及已验证绿单元能否迁移。',
        hypothesis='属名固定后，模型仍可通过物种差异分别答对；若成立，检验末层绿色组写入。',principle=RULES['panel'],alternatives='只依赖属名、颜色先验、拉丁种加词词形或资料偏差。',criteria=RULES['behavior']+' '+RULES['causal'],family_ids=['real-object-color','plant-species-color','same-genus-contrast'],
        dataset=oldp['dataset']|dict(id='cross-source-congeneric-flower',case_count=len(qs),content_sha256=sha,questions_file_sha256=sha,split_manifest_sha256=digest([(q['case_id'],q['family_id']) for q in qs]),exposure=RULES['panel']),
        acquisition=oldp['acquisition']|dict(inputs_sha256=digest([q['input_ids'] for q in qs]),questions_file_sha256=sha,entrypoint_sha256=file_sha(ENTRY),environment_sha256=digest(runtime_identity()),code_sha256=digest(v),
            generation=dict(script_args=['collect'],greedy=True,max_new_tokens=S.CAP,no_thinking=True),capture=dict(layers=[39],targets=['B39/U'+str(i) for i in s['candidates']['units']],readouts=['last prompt token'],boundary='Native g/u/a/post/y and full free answer; conditional edits only after both gates.')),
        analysis=dict(method_version=METHOD,selection=s,code_sha256=digest(v),scoring_sha256=digest(RULES),required_artifact_roles=['questions','results','case_results','native_field']),entrypoint_sha256=file_sha(ENTRY))
    validate_plan(plan);save(OUT/'plan.json',plan);print('Eligible genera',len(pool),'frozen in each stage',n,'prompts',len(qs),digest(plan))

def gate(records):
    out={}
    for f in (0,1):
        rr=[r for r in records if r['frame']==f];by=defaultdict(dict);single=Counter();outs=Counter()
        for r in rr:
            ok=r['eos'] and r['output']==r['expected'];by[r['family_id']][r['expected']]=ok;single[r['expected']]+=ok;outs[r['output']]+=1
        assert all(set(v)=={'green','white'} for v in by.values())
        both=sum(all(v.values()) for v in by.values());size=len(by)
        out[str(f)]=dict(genera=size,hits=single,both=both,answers=outs,passed=size>=12 and min(single.values())>=.75*size and both>=.6*size)
    return dict(frames=out,passed=all(t['passed'] for t in out.values()))

def intervene(m,chunks,records,s):
    t=m.t;byid={r['case_id']:r for r in records};stats=defaultdict(list)
    with m.block(39) as block:
        for c in chunks:
            a=t.zeros((S.BATCH,S.WIDTH,c['a'].shape[-1]),dtype=t.bfloat16,device='cuda');a[:,-1]=c['a'].cuda()
            ref=c['y'].cuda();post=c['post'].cuda();base=m.logits(ref);ids=s['candidates']['units']
            project=lambda x:post+block.mlp.down_proj(x)[:,-1]
            z=a.clone();z[:,-1,ids]=0;target=project(z);d=target.float()-ref.float()
            z[:,-1,ids]=a[:,-1,ids];restore=project(z);good=(restore==ref).all(-1)&(m.logits(restore)==base).all(-1)
            z=a.clone();z[:,-1,s['candidates']['decoy_units']]=0;dd=project(z).float()-ref.float()
            decoy=(ref.float()+dd*(d.norm(dim=-1)/dd.norm(dim=-1).clamp_min(1e-12))[:,None]).to(a.dtype)
            arms={}
            for k,y in [('native',ref),('suppress',target),('rotate',(ref.float()+B.rotate(d)).to(a.dtype)),('decoy',decoy)]:
                logits=m.logits(y);scores=B.logits_info(logits,s['choices']);arms[k]=(scores[:,COLORS.index('green')]-scores[:,COLORS.index('white')]).tolist(),(y.float()-ref.float()).norm(dim=-1).tolist(),logits.argmax(-1).tolist()
            for i,q in enumerate(c['rows']):
                if q['expected']!='green':continue
                raw={k:dict(margin=v[0][i],dose=v[1][i],top=v[2][i]) for k,v in arms.items()};dose=raw['suppress']['dose']
                ok=bool(good[i]) and dose>0 and all(.95<=raw[k]['dose']/dose<=1.05 for k in ('rotate','decoy'))
                byid[q['case_id']]['intervention']=dict(restored=bool(good[i]),valid=ok,arms=raw)
                for k in ('rotate','decoy'):stats[q['frame'],k].append((ok,raw[k]['margin']-raw['suppress']['margin']))
    out={};rng=np.random.default_rng(478)
    for (frame,k),v in stats.items():
        effect=np.asarray([b for ok,b in v if ok]);ci=np.quantile(rng.choice(effect,(12000,len(effect))).mean(1),[.005,.995]).tolist() if len(effect) else []
        out[f'{frame}/{k}']=dict(n=len(v),valid=len(effect),ci99=ci,passed=bool(ci and len(effect)>=max(12,.8*len(v)) and ci[0]>0))
    return dict(cells=out,passed=len(out)==4 and all(r['passed'] for r in out.values()) and all(r['intervention']['restored'] for r in records if r.get('intervention')))

def collect():
    import torch
    from safetensors import safe_open
    from kv_bf_q14 import Engine
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);p=B.read(qp.parent/'protocol.json');qs=B.rows(qp);s=p['analysis']['selection'];rid=B.read(qp.parent/'review.json')['server_run_id']
    w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),3*2**30,operation='同属异色跨物种生成')
    assert rid and digest(p)==B.read(qp.parent/'preflight.json')['plan_sha256'] and s['versions']==versions() and s['history']==file_sha(OUT/'history.json') and file_sha(qp)==p['dataset']['content_sha256']
    assert s['source']==file_sha(DATA/'analysis/flower-references.jsonl.gz');checked_model_snapshot()
    arts={'sources.zip':'script'};rec=[];report=dict(run=rid,state='running',gates={},causal=None)
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for n in versions():z.write(ROOT/n,n)
        z.write(OUT/'history.json','history.json');z.write(DATA/'source.json','references.json')
    def flush():
        write_lines(w/'case_results.jsonl',rec);save(w/'conclusion.json',report)
        save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='important') for k,v in arts.items()]))
    flush()
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode():
        m=Engine()
        try:
            for stage in ('discovery','held'):
                cur=[q for q in qs if q['cohort']==stage];chunks,rr,n=S.strict_generate(m,cur,s,w)
                for r in rr:r['correct']=r['eos'] and r['output']==r['expected'];r['counterexample']=None if r['correct'] else 'different or nonstrict answer'
                rec.extend(rr);report['gates'][stage]=gate(rr);arts[n]='native_field';flush()
                if not report['gates'][stage]['passed']:break
                if stage=='held':report['causal']=intervene(m,chunks,rr,s)
                del chunks
        finally:m.close()
    seen={r['case_id'] for r in rec}
    for q in qs:
        if q['case_id'] not in seen:rec.append({k:q[k] for k in ('case_id','noun','family_id','cohort','color','expected','frame','source','card','position')}|dict(input=q['prompt'],missing='Independent genera unopened: discovery did not distinguish both species sufficiently.'))
    for r in rec:
        r['run_id']=rid
        if not r.get('intervention'):r['missing_intervention']='行为门未过，或不属于已预注册的留出绿花干预。'
    report.update(state='completed',measured=len(seen),prepared=len(qs));build(w,rec,qs,s['candidates']['units'])
    html=w/'object-source-3d.html';html.write_text(html.read_text(encoding='utf8').replace('物体常识色与档案色','同属两物种的花色').replace('真实物体与档案色','真实物种花色'),encoding='utf8')
    arts[html.name]='derived';flush()

if __name__=='__main__':
    if sys.argv[1]=='history':pre(sys.argv[2])
    else:{'freeze':freeze,'collect':collect}[sys.argv[1]]()
