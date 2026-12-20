"""Frozen causal questions for local B34/9998. No model imports."""
from pathlib import Path
import os
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
                  HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_CACHE_DISABLE='1')
import numpy as np
import p4453_readout as parent
import p4445_capture as cap
from p4443_restore import BASE,ROOT,need,read,save,freeze,file_sha,digest,check_write,Client
from deploy.test_archive_client import validate_plan,runtime_identity

OUT=BASE/'p4454'
PLAN=OUT/'plan.json'
PF=OUT/'preflight.json'
DEST=OUT/'local'
HERE=Path(__file__).resolve().parent
CODE=[Path(__file__).resolve(),HERE/'p4454_run.py',HERE/'p4454_metrics.py',Path(cap.__file__).resolve(),*parent.CODE]
TARGET=9998
MATCH=8
ARMS=['base','sham','off','half','boost','flat_part','flat_object','drop51','rescue','other_rescue',
      *[f'ko{j}' for j in range(MATCH)],*[f'norm{j}' for j in range(MATCH)]]
SCOPE='Local only. User skipped centre archiving. P4440 exposed, no unseen nouns. No persistence, no model file changes.'
RULE=('Effect at last prompt position only, block34 zero indexed, before down_proj. '
      'P4440 baseline 248 old scores, 51 products and final states and P4453 red/white raw scores must match. '
      'Sham zero then restore before forward: exact equality. Downstream B35..39 rerun unchanged. '
      'Pilot 48 first as in original gate, stop on identity mismatch. 168 new crossed combinations descriptive only. '
      'Focal readout I = red1151 minus white5782 logit, skin minus flesh, A minus B. '
      'Two exposed pairs (watermelon,longan) and (McIntosh apple,Albion strawberry), two orders form0 phrase0. '
      'Require all four: off reduces signed I along original by >=25%, half dose between off and base '
      'and 1.5x at least base (0.25 logit slack). Compare attenuation with maximum absolute movement '
      'among 8 nearest natural single-unit KOs outside old 51 and 8 norm-matched direction removals. '
      'Select before observing interventional outcomes, nearest log RMS(z)*norm(Wcol) on old 160 named part rows. '
      'Require at least 4/8 natural ratios within [0.8,1.25], compare all 8, '
      'each norm direction pooled dose ratio within [0.98,1.02], off must exceed both maxima by >0.25. '
      'Rescue in 51-off background: restore only 9998 versus only closest of 50, same direction as off loss, '
      'recover >=50% of isolated off loss, exceed absolute alternative by >0.25. Report relative to 51 loss as well. '
      'Distinct causal claims: real local intervention, specificity/dose/rescue, necessity for unique first-token answer, '
      'phrase generality, storage and editing. Necessity limited to initially correct rows losing strict colour. '
      'Report gains, losses, ties, non-hue, joint correctness, whole and anonymous top retention, same-colour spill, '
      'matched removals, both orders, separate changes at all scales. '
      'flat_part replaces z by same noun mean of two parts, flat_object by same role mean over 20 names. '
      'Auxiliary controls only. Prediction from frozen direct coordinate score, evaluate legacy and crossed separately. '
      'No label-dependent selection. Full pairing; same genera and repeated prompts are dependent. '
      'One BF16 CUDA Qwen3-14B, 2700s cap, 4GiB D disk; require 12 GiB GPU free and 9 GiB available RAM/commit.')
def questions():
    paths=[parent.SRC/'questions.json',BASE/'p4440/phrase.questions.json']
    need([file_sha(f) for f in paths]==['61e0f5e5181ea2f5fa8cc47d9af5bc2f902e874aa5f0414780700aab05ed87de',
          '82f3f2990dffb58d88bb87f5098b3de431952e02b73355f963030a9f555675f2'],'frozen prompt bytes')
    a,b=map(read,paths)
    need(a['snapshot']==b['snapshot'] and all(a['design'][k]==b['design'][k] for k in
         ('heads','colors','choices','foods','units')),'design mismatch')
    rows=a['cases']+b['cases']
    need(len({x['case_id'] for x in rows})==len({x['text'] for x in rows})==416,'unique prompts')
    need(all(x['pos'][-1]==len(x['ids'])-1 and max(x['spans']['N']+x['spans']['P'])<x['pos'][-1]
             for x in rows),'causal visibility')
    return dict(cases=rows,design={k:a['design'][k] for k in ('heads','colors','choices','foods','units')},
                snapshot=a['snapshot'])

def protocol(q):
    old=read(BASE/'p4440/food.plan.json')
    need(digest(old)=='42e8f96ba79ca2262dab812c3cb97f0f3b3e86bf48933a9771df092d6c1a942c','old plan')
    need(file_sha(BASE/'p4453_b34/local/index.json')=='2f16e89284aa9ee63207f523952c4ec37c40ad40c11359be6be10d0f999a5598',
         'old unit selection')
    scripts={f.name:file_sha(f) for f in CODE}
    rows=q['cases']
    acq=old['acquisition'].copy()
    acq.update(code_sha256=digest(scripts),inputs_sha256=digest([x['ids'] for x in rows]),
      environment_sha256=digest(runtime_identity()),questions_file_sha256=digest(q),
      entrypoint_sha256=scripts['p4454_run.py'],capture=dict(layers=list(range(41)),targets=['B34/U9998'],
      readouts=['answer','cue1','cue2','newline'],boundary='Old full reference + new cross baseline BF16. '
      'Last-position down input. B34/B39 natural gate fields. Per-arm output, final states and logit scores.',
      arms=ARMS,batch=8,pad=64),generation=dict(new_tokens=0,sampling=False,script_args=[]))
    p=dict(schema=old['schema'],kind='real',domains=['KN'],family_ids=old['family_ids']+['food-part-9998-cross-v1'],
        title='P4454 Qwen3 B34 单元 9998 的关闭、剂量、选择性与救援',
        objective='在不给色的物体部位题上验证候选单元是否实际改变颜色分数及首词。',
        hypothesis='第一套两种顺序两个对象对均呈同向衰减、剂量、有选择性且可从群体关闭中救援。',
        alternatives='只在投影出现、共有颜色偏置、等幅扰动、格式依赖或下游补偿。',
        principle='共享相同前缀，最后位置真实干预，逐题分离自然对照、等幅方向对照、选择性与回答。',
        criteria=RULE,dataset=dict(id='food-part-9998',revision='v1',case_count=len(rows),content_sha256=digest(q),
             exposure=SCOPE,questions_file_sha256=digest(q),split_manifest_sha256=digest(
             [[r['case_id'],r['stage'],r['genus'],'role_form' in r] for r in rows])),
        acquisition=acq,analysis=dict(method_version='p4454-off-dose-restore-v1',scoring_sha256=digest(RULE),
             code_sha256=digest(scripts),selection=dict(target=TARGET,scripts=scripts,arms=ARMS,
             parent=digest(old),contrasts=[[0,6],[9,17]],units=q['design']['units']),
             required_artifact_roles=['native_field','case_results']))
    validate_plan(p)
    return p

def reviewed(chosen):
    q=questions()
    p=protocol(q)
    pf=read(PF)
    need(p==read(PLAN) and digest(p)==pf['plan_sha256'] and pf['preflight_id']==chosen and
         validate_plan(p)==(pf['acquisition_key'],pf['analysis_key']),'preflight')
    need(not any('same_analysis_key' in m['reasons'] and m['state'] in ('completed','running') for m in pf['matches']),
         'review duplicate')
    need(parent.check_inputs(read(parent.PF)['preflight_id'])['snapshot']==q['snapshot'],'parent identity')
    return q


def choose(z,norms,legacy,rows):
    ix=[i for i,r in enumerate(rows[:248]) if r['item']>=0 and r['role']<2]
    need(len(ix)==160 and TARGET in legacy and len(set(legacy))==51,'control pools')
    rms=np.sqrt((z[ix].astype(float)**2).mean(axis=0))
    mag=rms*norms
    need(mag[TARGET]>0 and np.isfinite(mag).all(),'target energy')
    def nearest(candidates,n):
        ids=[i for i in candidates if mag[i]>0 and i!=TARGET]
        return sorted(ids,key=lambda i:(abs(np.log(mag[i]/mag[TARGET])),i))[:n]
    matched=nearest(sorted(set(range(len(mag)))-set(legacy)),MATCH)
    alt=nearest(legacy,1)[0]
    need(len(matched)==MATCH,'control availability')
    return dict(matched=matched,alternative=alt,
        stats={str(i):dict(z_rms=float(rms[i]),w_norm=float(norms[i]),relative=float(mag[i]/mag[TARGET]))
               for i in [TARGET,alt,*matched]})

def variants(z,norm,legacy,rows,controls):
    answer={}
    def put(tag,cols,val):
        y=np.asarray(val,dtype=np.float32).reshape(len(rows),len(cols))
        answer[tag]=(list(cols),cap.to_bits(y))
    target=z[:,TARGET]
    for k,factor in [('sham',1.),('off',0.),('half',0.5),('boost',1.5)]:
        put(k,[TARGET],target*factor)
    for tag in ('flat_part','flat_object'):
        groups={}
        for i,r in enumerate(rows):
            if r['role']>1 or r['item']<0:continue
            key=(r['form'],r.get('role_form',r['form']),r['order'],r['item'] if tag=='flat_part' else r['role'])
            groups.setdefault(key,[]).append(i)
        changed=target.copy()
        for ix in groups.values():
            need(len(ix)==(2 if tag=='flat_part' else 20),'mean scope')
            changed[ix]=target[ix].astype(float).mean()
        put(tag,[TARGET],changed)
    for tag,survivor in [('drop51',None),('rescue',TARGET),('other_rescue',controls['alternative'])]:
        cols=[j for j in legacy if j!=survivor]
        put(tag,cols,np.zeros((len(rows),len(cols))))
    for j,i in enumerate(controls['matched']):
        put(f'ko{j}',[i],np.zeros(len(rows)))
        put(f'norm{j}',[i],z[:,i]-target*(norm[TARGET]/norm[i]))
    need(set(answer)==set(ARMS[1:]),'arms')
    return {name:answer[name] for name in ARMS[1:]}
