"""Prospective paired exchange of B39 input and native attention write in Qwen3-14B."""
from functools import partial
from itertools import batched
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').exists())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import b39_green_anchor as green
from deploy.storage_policy import checked_dir,check_write
from deploy.test_archive_client import save,runtime_identity
from shared.dist_protocol.test_archive import digest,file_sha,validate_plan

ENTRY=ROOT/'tests/gpt5/b39_input_attention_sources.py'
OUT=ENTRY.parent/'result/b39_input_attention_sources_v1'
SRC=green.SRC
read,lines=green.roles.read,green.roles.lines
SEED=313501
METHOD='b39-input-attention-sources.v1'
FRAMES=('practice','caption','review')
PRED={'target':'x','rival':'a'}
RULES=dict(unit=16269,block=39,seed=SEED,predicted=PRED,
    sample='Chinese theater prop cards. Eight discovery families, one pilot wording. Thirty-two disjoint confirmation families EACH in two new wordings, each with blue/green and yellow/green assignments in both directions. Counterbalance queried object, early/late, length. Parent neutral background notes reused; identifiers and prompts new. Lock all criteria before any model run. Pilot must pass full behavior and numeric gate before looking at confirm responses.',
    behavior='Per wording and palette, four length/order strata: >=75% of family pairs both signed margins positive, sum positive and both natural top1 in accepted aliases; each target/stratum >=75% exact greedy EOS-terminated color or color+色 within six tokens. Pilot failure stops confirmation. Any confirmation failure stops confirmation swaps. Record actual text, all token IDs, missing reason and slot changes.',
    calibration='At each final token save original B39 input x, attention o_proj output a, BF16 post=x+a, final residual y, U16269 G/U/A and clean full logits. Recompute at padded [4,736] native shape. Require exact post, native projections, final residual and all vocabulary logits for every natural, double exchange and physical recovery. One changed palette slot and identical final read position/token for each cross-palette pair.',
    design='Both orientations, replace x while holding host a or replace a while holding host x, or replace both. Post-attention branch combinations are replayed with original RMSNorm and whole MLP and vocabulary. For each single swap rotate the actual post displacement with sign and shift 137, add to host post at same location, round BF16; realized edit dose >= .01 and control/editor norm in [.9,1.1]. Physically copy host branch back after each single change, require exact host logits and Y. No same-dose inference across branch types.',
    endpoint='v00=yellow x and yellow a, v11=blue x and blue a; v10=blue x/yellow a, v01=yellow x/blue a. delta=v11-v00. phiX=((v10-v00)+(v11-v01))/2; phiA=((v01-v00)+(v11-v10))/2. Interaction=v11-v10-v01+v00. Signed control-corrected gain per branch=(yellow-host edited minus rotated minus blue-host edited plus rotated)/2. Full local contrasts on all calibrated pairs, causal comparison only on dose-qualified pairs; other tokens and heads unspecified. Report next-token top and raw logsumexp for all four color aliases and log probabilities separately.',
    gate='Fixed prospective predictions: x dominates target-change G; a dominates rival-change U on both confirmation wordings. Native win if predicted branch absolute share >=.60 of |phiX|+|phiA|. Require |delta|>=.50 for G or >=.25 for U and all four host-by-branch dose matches, exact recoveries. One family qualifies once per role/wording. For confirm n=32 require >=24 qualifying, >=24 native wins and >=24 cases with sign(delta)*(predicted minus alternative control-corrected gain)>.10, counted out of original 32. Bootstrap means in eligible families 40000 draws seed 313501: lower bound >.60 for share and >.10 for corrected advantage, two-sided Bonferroni 8. A smaller pilot is descriptive. Compare dominant-branch classification with always-x and always-a over both roles on jointly eligible families; ties not successes. Preserve failures, denominators, dose and both directional marginal effects. Free generation observes baseline only; edited vocabulary top1 is one step.',
    budget='Single local BF16 Qwen3-14B; no training. 288 prompts, 72 four-row source files; maximum planned disk 4 GiB, plus storage reserve. GPU leased once per worker. Source files cover actual x/a rather than post alone.')


def versions():
    return green.versions() | {ENTRY.relative_to(ROOT).as_posix():file_sha(ENTRY),
                               green.ENTRY.relative_to(ROOT).as_posix():file_sha(green.ENTRY)}


def material(tok):
    choices={c:[tok.encode(w,add_special_tokens=False) for w in (c,c+'色')] for c in '红蓝绿黄'}
    if any(len(v)!=1 for vals in choices.values() for v in vals):raise ValueError('Alias token mismatch')
    words={c:[v[0] for v in vs] for c,vs in choices.items()}
    rows=[]
    for i in range(40):
        fam=f'puppet-brim-{975200+i}'; labels=[f'{k}/{975200+i}' for k in ('PX','LC','TM','VH')]
        target=i%2;early=i//2%2==0;length=('standard','extended')[i//4%2]
        notes=random.Random(SEED+i).sample(green.prior.old.NOTES,len(green.prior.old.NOTES))
        for frame in (FRAMES[:1] if i<8 else FRAMES[1:]):
            ask={'practice':f'请说出编号 {labels[target]} 的纸偶戴着什么颜色的帽檐。只答颜色。',
                 'caption':f'为纸偶 {labels[target]} 配一条道具字幕，字幕只写帽檐的颜色。',
                 'review':f'道具师要核对 {labels[target]} 的帽檐。按登记簿，应该报出哪种颜色？仅答色名。'}[frame]
            group=[]
            for palette in ('蓝绿','黄绿'):
                pair=[]
                for arm,assigned in enumerate((palette,palette[::-1])):
                    rec=[f'纸偶 {k} 的帽檐刷成「{c}」。' for k,c in zip(labels,assigned+'黑白',strict=True)]
                    anchor=4 if early else 9
                    for end in range(anchor+9,len(notes)+1):
                        text='\n'.join(['巡演道具间的纸偶登记簿。',*notes[:anchor],rec[3],rec[0],notes[anchor],rec[1],rec[2],*notes[anchor+1:end],ask])
                        prompt=tok.apply_chat_template([dict(role='user',content=text)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                        enc=tok(prompt,add_special_tokens=False,return_offsets_mapping=True)
                        if len(enc['input_ids'])>=(480 if length=='standard' else 665):break
                    ids,off=enc['input_ids'],enc['offset_mapping']
                    if not (480 if length=='standard' else 665)<=len(ids)<=SRC.PAD-6 or any(c in text for c in '红蓝黄绿' if c not in palette):
                        raise ValueError('Invalid length or absent-color condition')
                    slots=[next(j for j,(a,b) in enumerate(off) if a<=prompt.index(rec[n])+rec[n].index(c)<b) for n,c in enumerate(assigned)]
                    pair.append(dict(case_id=f'{fam}-{frame}-{palette}-{arm}',family_id=fam,split='pilot' if i<8 else 'confirm',
                        frame=frame,palette=palette,arm=arm,labels=labels,target=target,expected=assigned[target],assigned=list(assigned),
                        early=early,length=length,input=text,prompt=prompt,choices={c:words[c] for c in palette},all_choices=words,
                        token=dict(ids=ids,slots=slots,read=len(ids)-1,regions=green.prior.old.spans(off,prompt,dict(record0=rec[0],record1=rec[1])))))
                green.prior.old.validate_pair(pair);group.extend(pair)
            for b,y in zip(group[:2],group[2:],strict=True):
                changed=[j for j,(v,w) in enumerate(zip(b['token']['ids'],y['token']['ids'],strict=True)) if v!=w]
                if changed!=[b['token']['slots'][b['assigned'].index('蓝')]] or b['prompt'].replace('蓝','黄')!=y['prompt']:
                    raise ValueError('Blue/yellow pair differs outside one source slot')
            rows.extend(group)
    return rows


def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,4*2**30,operation='冻结新家族来源实验')
    inv=read(OUT/'field-inventory.json')
    if read(OUT/'latest-exact.json')['total'] or any(r['uninspected'] for r in inv['runs']):
        raise ValueError('Missing source coverage or existing method')
    rows=material(AutoTokenizer.from_pretrained(SRC.prior.MODEL,local_files_only=True))
    past=[row for source in (green.OUT,green.prior.OUT,green.prior.old.OUT,green.roles.SOURCE) for row in lines(source/'questions.jsonl')]
    if ({r['prompt'] for r in rows}&{r['prompt'] for r in past} or {r['family_id'] for r in rows}&{r['family_id'] for r in past}
            or len(rows)!=288 or len({r['prompt'] for r in rows})!=288):raise ValueError('Repeated original or family')
    qp=OUT/'questions.jsonl'
    if qp.exists() and lines(qp)!=rows:raise ValueError('Frozen materials differ')
    SRC.prior.jsonl(qp,rows);qh=file_sha(qp)
    old=read(green.OUT/'plan.json');code=versions();rules={**RULES,'source_files':code,'source_inventory':file_sha(OUT/'field-inventory.json')}
    plan=old|dict(title='纸偶帽檐颜色在 B39 入块残差与注意力写入中的配对来源',objective='查清目标色 G 差、竞争色 U 差是进入 B39 前携带还是由该层注意力写入。',
        principle=RULES['endpoint'],hypothesis='目标色对 G 的影响主要由入块残差携带；竞争色对 U 的影响主要由本层注意力写入。',
        alternatives='同一分支在两种角色均占优、两分支共同作用、问法改变优势、弱作用或等幅不足。',criteria=RULES['behavior']+' '+RULES['gate'],
        dataset=dict(id='puppet-brim-branch-sources',revision='1',case_count=len(rows),questions_file_sha256=qh,content_sha256=qh,
            split_manifest_sha256=digest([(r['split'],r['family_id'],r['case_id']) for r in rows]),exposure=RULES['sample']),
        acquisition=old['acquisition']|dict(seed=SEED,inputs_sha256=digest([r['token']['ids'] for r in rows]),questions_file_sha256=qh,
            code_sha256=digest(code),entrypoint_sha256=file_sha(ENTRY),environment_sha256=digest(runtime_identity()),
            capture=dict(layers=[39],targets=['B39/U16269'],readouts=['last prompt token'],boundary='native B39 input x, attention O output a, x+a and final residual, unit G/U/A, full original logits, both native branch swaps, rotated post controls and restoration')),
        analysis=dict(method_version=METHOD,selection=rules,code_sha256=digest(code),scoring_sha256=digest(rules),required_artifact_roles=['native_field','questions','case_results','results']),
        entrypoint_sha256=file_sha(ENTRY),execution_args=['collect'])
    validate_plan(plan)
    if (OUT/'plan.json').exists() and digest(read(OUT/'plan.json'))!=digest(plan):raise ValueError('Frozen plan differs')
    save(OUT/'plan.json',plan);print(digest(plan),len(rows),flush=True)


def context():
    qp=Path(os.environ['AI2050_TEST_QUESTIONS'])
    w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),4*2**30,operation='双来源原场')
    p,pf,r=(read(qp.parent/n) for n in ('protocol.json','preflight.json','review.json'))
    if (pf['plan_sha256']!=digest(p) or p['analysis']['selection']['source_files']!=versions()
            or file_sha(qp)!=p['dataset']['questions_file_sha256'] or not r.get('server_run_id')):raise ValueError('Freeze/registration differs')
    return w,lines(qp),r['server_run_id']


def cpu(x):return x.detach().float().cpu().numpy()


def capture(m,layer,p):
    t=m.t;x=p['layers'][39].cuda()
    site=(t.arange(len(x),device='cuda'),p['c'].cuda())
    q,k,v=m.qkv(layer,x,[angle.cuda() for angle in p['angles']])
    a=layer.self_attn.o_proj(m.attention(layer,q,k,v,p['mask'].cuda()).reshape(*x.shape[:-1],m.width).contiguous())
    post=x+a
    n=layer.post_attention_layernorm(post)
    g,u=layer.mlp.gate_proj(n),layer.mlp.up_proj(n)
    mid=layer.mlp.act_fn(g)*u;y=(post+layer.mlp.down_proj(mid))[site]
    natural=cpu(m.logits(y))
    if not np.array_equal(natural,p['logits']):raise ValueError('Original vocabulary differs')
    return dict(x=cpu(x[site]),a=cpu(a[site]),post=cpu(post[site]),final=cpu(y),logits=natural,
                gua=cpu(t.stack([v[site][:,16269] for v in (g,u,mid)],dim=1)))


def replay(m,layer,qs,w,bi,records):
    t=m.t;name=f'source-{bi:03d}.npz'
    with np.load(w/name,allow_pickle=False) as raw:
        if raw['case_ids'].tolist()!=[q['case_id'] for q in qs]:raise ValueError('Shard mismatch')
        x,a,post,y0=(t.as_tensor(raw[k],device='cuda').bfloat16() for k in ('x','a','post','final'))
        orig,base_gua=raw['logits'],raw['gua']
    site=(t.arange(4,device='cuda'),t.tensor([q['token']['read'] for q in qs],device='cuda'))
    other=site[0]^2
    dense=post.new_zeros((4,SRC.PAD,m.width))
    def read_post(v):
        dense[site]=v
        n=layer.post_attention_layernorm(dense)
        g,u=layer.mlp.gate_proj(n),layer.mlp.up_proj(n)
        mid=layer.mlp.act_fn(g)*u
        out=v+layer.mlp.down_proj(mid)[site]
        return out,cpu(m.logits(out)),cpu(t.stack([q[site][:,16269] for q in (g,u,mid)],dim=1))
    def restored(v,y,z,gu):
        return t.equal(v,post) and t.equal(y,y0) and np.array_equal(z,orig) and np.array_equal(gu,base_gua)
    if not restored(x+a,*read_post(x+a)):raise ValueError('Clean replay differs')
    both=x[other]+a[other];yb,zb,gb=read_post(both);oi=np.arange(4)^2
    if not t.equal(yb,y0[other]) or not np.array_equal(zb,orig[oi]) or not np.array_equal(gb,base_gua[oi]):raise ValueError('Native double exchange differs')
    fields={}
    for branch in ('x','a'):
        left,right=x.clone(),a.clone()
        chosen,original=(left,x) if branch=='x' else (right,a)
        chosen.copy_(original[other])
        mixed=left+right
        _,ze,ge=read_post(mixed)
        d=mixed.float()-post.float();ctrl=SRC.rotated(post,d)
        _,zc,gc=read_post(ctrl);dc=ctrl.float()-post.float()
        chosen.copy_(original)
        if not restored(left+right,*read_post(left+right)):raise ValueError('Restored native state differs')
        fields[branch]=cpu(d);fields['control_'+branch]=cpu(dc)
        for j,q in enumerate(qs):
            magnitude=float(d[j].norm());control=float(dc[j].norm())
            records[q['case_id']]['effects'][branch]=dict(native=ge[j].tolist(),control=gc[j].tolist(),dose=magnitude,control_dose=control,
              matched=magnitude>=.01 and .9*magnitude<=control<=1.1*magnitude,restored=True,
              output=green.vocabulary(ze[j],q['all_choices']),control_output=green.vocabulary(zc[j],q['all_choices']))
    fieldfile=f'branch-{bi:03d}.npz'
    np.savez_compressed(w/fieldfile,case_ids=[q['case_id'] for q in qs],**fields)
    for j,q in enumerate(qs):
        r=records[q['case_id']];r.update(missing=None,write_file=fieldfile,donor=qs[j^2]['case_id'])
    return fieldfile


def behavior(rows):
    res={}
    for frame,palette in sorted({(r['frame'],r['palette']) for r in rows}):
        sub=[r for r in rows if r['frame']==frame and r['palette']==palette]
        paired=SRC.prior.gate(sub);free={}
        for group in sorted({(r['length'],r['early'],r['target']) for r in sub}):
            val=[r for r in sub if (r['length'],r['early'],r['target'])==group]
            free[str(group)]=[sum(r['free_correct'] for r in val),len(val)]
        res[frame+' '+palette]=dict(paired=paired,free=free,passed=len(free)==8 and paired['passed'] and all(y/n>=.75 for y,n in free.values()))
    return res


def decompose(blue,yellow,base,edit,control):
    v0,v1=base(yellow),base(blue);v10,v01=edit(yellow,'x'),edit(yellow,'a')
    if v10!=edit(blue,'a') or v01!=edit(blue,'x'):
        raise ValueError('Two orientations disagree on the same mixed vertices')
    xedges=[v10-v0,v1-v01];aedges=[v01-v0,v1-v10]
    cx,ca=sum(xedges)/2,sum(aedges)/2
    if not np.isclose(cx+ca,v1-v0,atol=1e-9,rtol=1e-9):raise ValueError('Source decomposition does not close')
    net={b:((edit(yellow,b)-control(yellow,b))-(edit(blue,b)-control(blue,b)))/2 for b in PRED.values()}
    return dict(delta=v1-v0,phi={'x':cx,'a':ca},x_edges=xedges,a_edges=aedges,interaction=v1-v10-v01+v0,control_corrected=net)


def summarize(rows):
    byid={r['case_id']:r for r in rows};panels={}; scores={}
    for b in rows:
        if b['palette']!='蓝绿':continue
        y=byid[b['donor']];kind='target' if b['target']=='蓝' else 'rival';ch=0 if kind=='target' else 1
        if y['palette']!='黄绿' or b['family_id']!=y['family_id'] or b['frame']!=y['frame']:raise ValueError('Bad natural pair')
        targets={}
        for i,key in enumerate(('G','U','A')):
            targets[key]=decompose(b,y,lambda r:r['gua'][i],lambda r,k:r['effects'][k]['native'][i],lambda r,k:r['effects'][k]['control'][i])
        for c in '红蓝绿黄':
            for scale in ('raw','logp'):
                targets[c+'_'+scale]=decompose(b,y,lambda r:r['clean']['groups'][c][scale],
                    lambda r,k:r['effects'][k]['output']['groups'][c][scale],lambda r,k:r['effects'][k]['control_output']['groups'][c][scale])
        m=targets[['G','U'][ch]];pred=PRED[kind];alt='x' if pred=='a' else 'a'
        abs_sum=sum(abs(v) for v in m['phi'].values())
        share=abs(m['phi'][pred])/abs_sum if abs_sum else None
        gap=float(np.sign(m['delta'])*(m['control_corrected'][pred]-m['control_corrected'][alt]))
        matched=all(r['effects'][k]['matched'] for r in (b,y) for k in ('x','a'))
        eligible=matched and abs(m['delta'])>=(.5 if kind=='target' else .25) and share is not None
        pair=dict(blue=b['case_id'],yellow=y['case_id'],kind=kind,predicted=pred,eligible=eligible,matched=matched,share=share,gap=gap,terms=targets)
        b['pair']=y['pair']=pair
        panels.setdefault((b['frame'],kind),[]).append(pair)
        scores.setdefault((b['frame'],b['family_id']),{})[kind]=pair
    metrics={}
    for (frame,kind),cases in panels.items():
        valid=[p for p in cases if p['eligible']];n=len(valid)
        wins=sum(p['share']>=.60 for p in valid);net=sum(p['gap']>.10 for p in valid)
        cell=dict(n=len(cases),eligible=n,native_wins=wins,corrected_wins=net,unmatched=sum(not p['matched'] for p in cases),
                  small=sum(abs(p['terms']['G' if kind=='target' else 'U']['delta'])<(.5 if kind=='target' else .25) for p in cases),
                  counters=[p['blue'] for p in cases if not p['eligible'] or p['share']<.60 or p['gap']<=.10],passed=None,ci={})
        if n:
            for key in ('share','gap'):
                v=np.array([p[key] for p in valid]);cell[key]=float(v.mean())
                draws=np.random.default_rng(SEED).integers(n,size=(40000,n))
                cell['ci'][key]=np.quantile(v[draws].mean(1),[.025/8,1-.025/8]).tolist()
        if frame!='practice':
            cell['passed']=n>=24 and wins>=24 and net>=24 and cell['ci']['share'][0]>.60 and cell['ci']['gap'][0]>.10
        metrics[frame+' '+kind]=cell
    baselines={}
    for frame in sorted({k[0] for k in scores}):
        families=[v for (f,fam),v in scores.items() if f==frame and all(k in v and v[k]['eligible'] for k in PRED)]
        hit={'role_specific':0,'always_x':0,'always_a':0}
        for group in families:
            for k,p in group.items():
                t=p['terms']['G' if k=='target' else 'U']['phi']
                for name,guess in [('role_specific',PRED[k]),('always_x','x'),('always_a','a')]:
                    hit[name]+=int(abs(t[guess])>abs(t['a' if guess=='x' else 'x']))
        baselines[frame]=dict(families=len(families),decisions=2*len(families),correct=hit)
    return metrics,baselines


def worker():
    from kv_bf_q14 import Engine
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    w,qs,run=context();records={};art={'scripts.zip':'script'}
    report=dict(run_id=run,state='starting',behavior={},cells={},baselines={})
    def flush():
        save(w/'conclusion.json',report);SRC.prior.jsonl(w/'case_results.jsonl',records.values())
        save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=k,role=v,retention='important' if v=='native_field' else 'core') for k,v in art.items()]))
    flush();SRC.SOURCE=39;SRC.prior.checked_model_snapshot()
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')):
        m=Engine()
        try:
            with m.t.no_grad():
                groups=list(batched(qs,16))
                for split in ('pilot','confirm'):
                    now=time.monotonic();report['state']='behavior_'+split;flush()
                    for bi,chunk in enumerate(groups):
                        if chunk[0]['split']!=split:continue
                        rows=list(chunk);point=w/f'batch-{bi:02d}.json'
                        save(w/'active-batch.json',dict(key=point.name))
                        if not point.exists():
                            panels=SRC.panels_for(m,rows,time.monotonic(),True);obs=[];files={}
                            with m.block(39) as layer:
                                for j,p in enumerate(panels):
                                    raw=capture(m,layer,p);name=f'source-{4*bi+j:03d}.npz'
                                    tmp=w/(name+'.tmp.npz');np.savez_compressed(tmp,case_ids=[q['case_id'] for q in p['rows']],**raw);tmp.replace(w/name)
                                    files[name]=file_sha(w/name)
                                    for i,(q,z,v) in enumerate(zip(p['rows'],p['logits'],SRC.get_margins(raw['logits'],p['rows']),strict=True)):
                                        tok=int(z.argmax());c=q['expected']
                                        obs.append(dict(case_id=q['case_id'],family_id=q['family_id'],input=q['prompt'],run_id=run,split=split,
                                            frame=q['frame'],palette=q['palette'],length=q['length'],early=q['early'],target=c,rival=next(k for k in q['palette'] if k!=c),
                                            position=q['token']['read'],token_id=q['token']['ids'][-1],gua=raw['gua'][i].tolist(),actual_token_id=tok,signed_margin=float(v),
                                            correct_first_token=tok in q['choices'][c],clean=green.vocabulary(z,q['all_choices']),source_file=name,native_row=i,
                                            effects={},missing='等待本划分行为门'))
                            del panels
                            SRC.generation(m,rows,obs,time.monotonic());save(point,dict(run=run,rows=obs,files=files))
                        ck=read(point)
                        if ck['run']!=run or [r['case_id'] for r in ck['rows']]!=[q['case_id'] for q in rows]:raise ValueError('Checkpoint mismatch')
                        for name,sha in ck['files'].items():
                            if file_sha(w/name)!=sha:raise ValueError('Checkpoint content differs')
                            art[name]='native_field'
                        records.update({r['case_id']:r for r in ck['rows']});flush()
                        SRC.prior.progress('新家族自由作答 '+split,bi+1,len(groups),now,m)
                    current=[records[q['case_id']] for q in qs if q['split']==split]
                    gates=behavior(current);report['behavior'].update(gates)
                    if not all(c['passed'] for c in gates.values()):
                        for r in current:r['missing']='本划分未过行为门，未执行分支交换'
                        for q in qs:
                            if q['case_id'] not in records:records[q['case_id']]=dict(run_id=run,case_id=q['case_id'],family_id=q['family_id'],input=q['prompt'],target=q['expected'],missing='发现端未过门，留出未执行')
                        report['state']='behavior_gate_failed_'+split;flush();return
                    report['state']='branch_swaps_'+split;flush()
                    with m.block(39) as layer:
                        for i,chunk in enumerate(batched(qs,4)):
                            if chunk[0]['split']!=split:continue
                            save(w/'active-batch.json',dict(key=f'branch-{i}'))
                            art[replay(m,layer,list(chunk),w,i,records)]='native_field'
                            if (i+1)%8==0:SRC.prior.progress('双来源交换与恢复 '+split,i+1,72,now,m);flush()
                    cells,baselines=summarize(current);report['cells'].update(cells);report['baselines'].update(baselines);flush()
                report['state']='completed';flush()
        finally:m.close()


def collect():
    w,_,run=context()
    with ZipFile(w/'scripts.zip','x',compression=ZIP_DEFLATED) as z:
        for name in versions():z.write(ROOT/name,name)
    failures={}
    while True:
        child=subprocess.run([sys.executable,'-B','-u','-X','faulthandler',str(ENTRY),'worker'])
        if not child.returncode:return
        key=read(w/'active-batch.json')['key'] if (w/'active-batch.json').exists() else 'startup'
        failures[key]=failures.get(key,0)+1;save(w/'worker-exits.json',failures)
        if (child.returncode&0xffffffff)!=0xc0000005 or failures[key]>=3 or sum(failures.values())>=6:
            raise RuntimeError(f'Worker exit {child.returncode} at {key} for {run}')


if __name__=='__main__':
    {'freeze':freeze,'collect':collect,'worker':worker}[sys.argv[1]]()
