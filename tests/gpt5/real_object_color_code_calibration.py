"""Prospective few-shot format calibration, followed by code readout only if both pilot mappings work."""
from functools import partial
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').exists())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT/'tests/glm5'),str(ROOT)]
import real_object_color_atlas as B
import real_object_color_native as N
import real_object_color_codes as old
from real_object_color_material import COLORS,write_lines
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import save,runtime_identity
from shared.dist_protocol.test_archive import file_sha,digest,validate_plan
from long_color_binding import checked_model_snapshot,progress

ENTRY=ROOT/'tests/gpt5/real_object_color_code_calibration.py'
OUT=B.OUT/'calibrated-codes'
RULES=dict(question='All available green and gray Single CoDa training nouns in a pilot disjoint from paired and new photo classes. Two short demonstrated report formats and both code mappings. Examples show reference colour swatches and reversed example order between frames. No real test object is given an example colour. Score whole-vocabulary first token plus forced A/B separately.',
    pilot='Every pilot color own n>=10; >=70% free correct in each frame and mapping and >=60% simultaneously correct on BOTH mappings per object/frame. Inspect no evaluation outputs until all pilot cells complete. If pilot fails, stop all held-out forward and all editing. In evaluation each cohort/colour requires >=12 names and same accuracy. All other records retain missing reasons. No readjustment of frames.',
    comparison='Compare original 32-unit B39 group with actual residual signed rotation and same-amplitude other-colour group. Restore all BF16 A before down projection. Native vs reconstructed final residual and full-vocabulary probabilities via exact logits. Eligible norm >=.01, ratio .90..1.10, >=80% and >=12 matched names per cell. A/B scores are logsumexp of case-sensitive accepted unique one-token uppercase letter forms. Require positive 99% object-bootstrap interval for both directions and both wordings; practical small effect requires all intervals strictly inside +/-.25. Both assays concern a late answer position.',
    exposure='Original two undemonstrated code formats failed and are retained. This is a new format; shared photo nouns previously exposed, not independent object replication. No additional fit or changed colour-site candidates.')


def versions():
    return old.code()|{ENTRY.relative_to(ROOT).as_posix():file_sha(ENTRY)}


def freeze():
    from transformers import AutoTokenizer
    checked_dir(OUT,2*2**30,operation='示例化报告方式的独立校准')
    parent=B.read(old.OUT/'plan.json');rule=parent['analysis']['selection'];tok=AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True)
    pilot=[q|dict(cohort='pilot') for q in B.rows(B.OUT/'questions.jsonl') if B.groups(q) and q['split']=='train' and q['frame']==0 and q['expected'] in ('green','gray')]
    held=[q for q in B.rows(old.OUT/'questions.jsonl') if q['assignment']=='name' and q['frame']==0]
    assert not {q['noun'] for q in pilot}&{q['noun'] for q in held}
    qs=[]
    for q in pilot+held:
        for mapping in ('AB','BA'):
            green,gray=mapping
            for f,template in enumerate([
                f'Typical color code (green = {green}, gray = {gray}).\nObject | Code\ngreen swatch | {green}\ngray swatch | {gray}\n'+'{noun} |',
                f'Use {gray} for gray and {green} for green. Complete each line with exactly one letter.\ngray sample -> {gray}\ngreen sample -> {green}\n'+'{noun} ->']):
                text=template.format(noun=q['noun']);start=len(template.split('{noun}')[0]);enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
                span=[i for i,(a,b) in enumerate(enc.offset_mapping) if a<start+len(q['noun']) and b>start]
                assert span and len(enc.input_ids)<=N.WIDTH
                qs.append(dict(case_id=f"{q['cohort']}-{q['family_id']}-{f}-{mapping}",family_id=q['family_id'],cohort=q['cohort'],noun=q['noun'],expected=q['expected'],
                    answer=mapping[q['expected']=='gray'],assignment=mapping,frame=f,prompt=text,input_ids=enc.input_ids,span=span))
    qp=OUT/'questions.jsonl';write_lines(qp,qs);sha=file_sha(qp);code=versions()
    rules=RULES|dict(letters=rule['letters'],candidates=rule['candidates'],versions=code)
    p=parent|dict(title='真实物体颜色的字母报告：先在独立物体上校准示例和映射再检验原生写入',
        objective='可反转的颜色代号在自然首 token 上是否成立，已定位色词组是否也改变代号竞争？',principle=RULES['question'],criteria=RULES['pilot']+' '+RULES['comparison'],
        dataset=parent['dataset']|dict(id='calibrated-mapped-real-colour',case_count=len(qs),questions_file_sha256=sha,content_sha256=sha,
                                      split_manifest_sha256=digest([(q['family_id'],q['cohort'],q['frame'],q['assignment']) for q in qs]),exposure=RULES['exposure']),
        acquisition=parent['acquisition']|dict(questions_file_sha256=sha,inputs_sha256=digest([q['input_ids'] for q in qs]),code_sha256=digest(code),entrypoint_sha256=file_sha(ENTRY),environment_sha256=digest(runtime_identity()),
            capture=parent['acquisition']['capture']|dict(boundary='Native last-position B39 A, post-attention and final residual; gate first then code interventions.')),
        analysis=dict(method_version='real-object-color-code-format-pilot.v1',selection=rules,scoring_sha256=digest(rules),code_sha256=digest(code),required_artifact_roles=['native_field','case_results','questions','results']),
        entrypoint_sha256=file_sha(ENTRY))
    validate_plan(p);save(OUT/'plan.json',p);print(len(qs),digest(p),flush=True)


def passes(records):
    cells={};n=0
    for f in (0,1):
        r=[v for v in records if v['frame']==f];n=len(r)//2
        sets=[{v['family_id'] for v in r if v['assignment']==a and v['correct']} for a in ('AB','BA')]
        both=len(set.intersection(*sets))
        cells[str(f)]=dict(n=n,AB=len(sets[0]),BA=len(sets[1]),paired=both,passed=n>0 and both>=.60*n and min(map(len,sets))>=.70*n)
    return cells,n


def collect():
    import torch
    from kv_bf_q14 import Engine
    from safetensors import safe_open
    from shared.dist_protocol.mechanism_trace import GpuLease
    qp=Path(os.environ['AI2050_TEST_QUESTIONS']);qs=B.rows(qp);p=B.read(qp.parent/'protocol.json');s=p['analysis']['selection'];rid=B.read(qp.parent/'review.json')['server_run_id']
    assert rid and digest(p)==B.read(qp.parent/'preflight.json')['plan_sha256'] and s['versions']==versions() and file_sha(qp)==p['dataset']['content_sha256']
    w=checked_dir(Path(os.environ['AI2050_TEST_WORK_DIR']),2*2**30,operation='示例化颜色代号读出')
    checked_model_snapshot();arts={'sources.zip':'script'};results={};report=dict(run_id=rid,state='started',gates={},cells={})
    def flush():
        save(w/'artifacts.json',dict(schema='research_test_files.v1',files=[dict(path=n,role=v,retention='important') for n,v in arts.items()]))
        save(w/'conclusion.json',report);write_lines(w/'case_results.jsonl',results.values())
    with ZipFile(w/'sources.zip','w',ZIP_DEFLATED) as z:
        for f in versions():z.write(ROOT/f,f)
    flush();rng=np.random.default_rng(B.SEED)
    with GpuLease(),patch('safetensors.safe_open',partial(safe_open,backend='pread')),torch.inference_mode():
        m=Engine();t=m.t
        try:
            for stage in ('pilot','photo'):
                current=[q for q in qs if (q['cohort']=='pilot')==(stage=='pilot')]
                chunks=[N.setup(m,current[i:i+N.BATCH]) for i in range(0,len(current),N.BATCH)];start=time.monotonic()
                for b in range(40):
                    with m.block(b) as l:
                        for c in chunks:
                            x=c['x']['native'].cuda();v=c['valid'];pos=(v.cumsum(-1)-1).masked_fill(~v,0)
                            q,k,val=m.qkv(l,x,m.rope(x,pos));mask=v[:,None,None,:]&t.ones(N.WIDTH,N.WIDTH,dtype=t.bool,device='cuda').tril()
                            z=m.attention(l,q,k,val,mask).reshape_as(x);post=x+l.self_attn.o_proj(z);h=l.post_attention_layernorm(post)
                            a=l.mlp.act_fn(l.mlp.gate_proj(h))*l.mlp.up_proj(h);y=post+l.mlp.down_proj(a)
                            c['x']['native']=y.cpu()
                            if b==39:c.update(a=a[:,-1].cpu(),post=post[:,-1].cpu(),y=y[:,-1].cpu())
                    if not b or (b+1)%5==0:progress('demonstrated '+stage,b+1,40,start,m)
                for c in chunks:
                    yy=m.logits(c['y'].cuda());sc=B.logits_info(yy,s['letters']).cpu().tolist();tops=yy.argmax(-1).tolist()
                    for i,q in enumerate(c['qs']):
                        j='AB'.index(q['answer'])
                        observed=tops[i] in s['letters'][j]
                        results[q['case_id']]=dict(**{k:q[k] for k in ('case_id','family_id','frame','cohort','noun','expected','assignment','answer')},
                            input=q['prompt'],run_id=rid,output=m.tok.decode([tops[i]]),top=[tops[i]],scores=[sc[i]],correct=observed,forced=sc[i][j]>sc[i][1-j],
                            missing='Gate or pilot; no causal measurement',counterexample=None if observed else 'Wrong unrestricted first token')
                raw=lambda k:np.concatenate([c[k][:len(c['qs'])].contiguous().view(t.uint16).numpy() for c in chunks])
                name=stage+'-fields.npz';np.savez_compressed(w/name,ids=[q['case_id'] for q in current],a=raw('a'),post=raw('post'),y=raw('y'));arts[name]='native_field'
                active=set()
                for cohort in sorted({q['cohort'] for q in current}):
                    for color in ('green','gray'):
                        rr=[results[q['case_id']] for q in current if q['cohort']==cohort and q['expected']==color]
                        cc,n=passes(rr);passed=n>=(10 if stage=='pilot' else 12) and all(v['passed'] for v in cc.values())
                        report['gates'][cohort+'-'+color]=dict(passed=passed,cells=cc)
                        if passed:active.add((cohort,color))
                flush()
                if stage=='pilot':
                    if len(active)!=2:break
                    continue
                with m.block(39) as l:
                    for c in chunks:
                        eligible=[(q['cohort'],q['expected']) in active for q in c['qs']]
                        if not any(eligible):continue
                        a=t.zeros((N.BATCH,N.WIDTH,c['a'].shape[-1]),dtype=t.bfloat16,device='cuda');a[:,-1]=c['a'].cuda()
                        post=c['post'].cuda();ref=c['y'].cuda();original_logits=m.logits(ref)
                        native=post+l.mlp.down_proj(a)[:,-1];ys={}
                        for arm in ('suppress','decoy','restore'):
                            aa=a.clone()
                            for i,q in enumerate(c['qs']):
                                if not eligible[i]:continue
                                ids=s['candidates'][q['expected']]['decoy_units' if arm=='decoy' else 'units']
                                aa[i,-1,ids]=0
                                if arm=='restore':aa[i,-1,ids]=a[i,-1,ids]
                            y=post+l.mlp.down_proj(aa)[:,-1];d=y.float()-ref.float()
                            if arm=='suppress':
                                orig_d=d;ys['rotate']=(ref.float()+B.rotate(d)).to(a.dtype)
                            if arm=='decoy':y=(ref.float()+d*(N.norm(orig_d)/N.norm(d).clamp_min(1e-12))[:,None]).to(a.dtype)
                            ys[arm]=y
                        restored=(ys['restore']==ref).all(-1)&(native==ref).all(-1)&(m.logits(ys['restore'])==original_logits).all(-1)
                        for arm in ('suppress','rotate','decoy'):
                            v=m.logits(ys[arm]);sc=B.logits_info(v,s['letters']).cpu().tolist();top=v.argmax(-1).tolist();norm=N.norm(ys[arm].float()-ref.float()).tolist()
                            for i,q in enumerate(c['qs']):
                                if eligible[i]:
                                    r=results[q['case_id']];r['top'].append(top[i]);r['scores'].append(sc[i]);r.setdefault('doses',{})[arm]=norm[i];r.update(restored=bool(restored[i]),missing=None)
                for cohort,color in sorted(active):
                    for f in (0,1):
                        for assignment in ('AB','BA'):
                            subset=[r for r in results.values() if (r['cohort'],r['expected'],r['frame'],r['assignment'])==(cohort,color,f,assignment)]
                            for j,ctl in ((2,'rotate'),(3,'decoy')):
                                es=[]
                                for r in subset:
                                    d=r['doses']['suppress']
                                    if not r['restored'] or d<.01 or not .9<=r['doses'][ctl]/d<=1.1:continue
                                    i='AB'.index(r['answer'])
                                    mgn=lambda v:v[i]-v[1-i]
                                    es.append(mgn(r['scores'][j])-mgn(r['scores'][1]))
                                ci=None
                                if es:
                                    v=np.array(es);ci=np.quantile(v[rng.integers(len(v),size=(20000,len(v)))].mean(-1),[.005,.995]).tolist()
                                enough=len(es)>=max(12,.8*len(subset))
                                report['cells'][f'{cohort}-{color}-{f}-{assignment}-{ctl}']=dict(n=len(subset),matched=len(es),mean=float(np.mean(es)) if es else None,ci99=ci,
                                    positive=bool(enough and ci and ci[0]>0),small=bool(enough and ci and ci[0]>-.25 and ci[1]<.25))
            report['measured']=len(results);report['edited']=sum('doses' in r for r in results.values());report['restored']=sum(r.get('restored') is True for r in results.values())
            for q in qs:
                if q['case_id'] not in results:results[q['case_id']]=dict(case_id=q['case_id'],family_id=q['family_id'],input=q['prompt'],run_id=rid,expected=q['answer'],missing='Pilot failed; photo holdout remained closed')
            report['state']='completed';flush()
        finally:m.close()


if __name__=='__main__':
    {'freeze':freeze,'collect':collect}[sys.argv[1]]()
