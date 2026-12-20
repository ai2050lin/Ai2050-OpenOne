"""Separate P4453 preflight for the post-hoc raw-token check. No archive operations."""
import p4453_local as base
import p4453_token_bounds as solver
import p4453_verify as verified
import json, argparse, traceback
import numpy as np
from fractions import Fraction as F
from pathlib import Path
from p4443_restore import BASE,ROOT,need,read,save,digest,file_sha,check_write,freeze,Client

OUT=base.OUT/'tokens'
PLAN=OUT/'plan.json'
PF=OUT/'preflight.json'
DEST=OUT/'local'
CODE=[Path(p).resolve() for p in [__file__,solver.__file__,verified.__file__,*base.CODE]]
RULE=('Post-hoc after P4453. A pooled score interaction can arise by logsumexp. '
      'For each of four conditions independently test additive raw token logits plus arbitrary prompt offsets. '
      'Use only two saved top logits per prompt, including ties, with upper bounds for missing values. '
      'Primary = colour token IDs only, runner-up cap, distinct seven. Also pilot+distinct and all 20, '
      'same noun length strata and any token IDs including non-colour. '
      'Secondary: use the minimum of runner-up and pooled token group score +0.25 as an upper cap, '
      'conditional on that allowance, no imputation. '
      'Compute exact positive max-mean cycle and divide by four for a per-score uniform error floor. '
      'Strict positive excludes exact additivity in that restricted domain only. '
      'No cycle means no refutation by these bounds. Do not infer feasibility of full scores. '
      'No new data or model. CPU under 300s, disk 32MiB. Same disclosed material and local exception as P4453.')

def protocol():
    need(file_sha(base.OUT/'verification.json')=='39d2f99d756c9cf79695fb0557c8f0d20e7f25cfd0fd43077ba438dac2826cf0',
         'prior verification')
    primary=base.protocol()
    need(primary==read(base.PLAN) and digest(primary)=='38183b483eee1df38244bd089df040f02bf4b3a6a80e45d57f2981f5930a7b76',
         'parent plan')
    p={k:primary[k] for k in ('schema','kind','domains','family_ids','dataset','acquisition')}
    scripts={f.name:file_sha(f) for f in CODE}
    p.update(title='P4453 原始词元分数的部位加法界',objective='排查聚合颜色词形后才出现的交互。',
       hypothesis='各物体的原始词元部位差可以由共同偏好与逐提示常数解释。',
       principle='利用前两名的分数和其余词元的上界建立差分不等式，精确求冲突环。',
       alternatives='固定词元本身依赖物体和部位、上界过宽、非颜色格式或长度效应。',criteria=RULE,
       analysis=dict(method_version='p4453-censored-top-two-v1',scoring_sha256=digest(RULE),
         code_sha256=digest(scripts),required_artifact_roles=['case_results','native_field'],
         selection=dict(parent=digest(primary),source=primary['analysis']['selection']['source'],
           index=verified.INDEX,scripts=scripts,runtime=digest(base.runtime_identity()),scope=base.NOTE)))
    need(base.validate_plan(p)[0]==base.validate_plan(primary)[0],'wrong acquisition')
    return p


def compute():
    primary=read(base.DEST/'conclusion.json')
    q=read(base.SOURCE/'questions.json')
    mapping={int(t):j for j,ids in enumerate(q['design']['choices']) for t in ids}
    tags={r['case_id']:i for i,r in enumerate(q['cases'])}
    need(base.inventory()==read(base.DEST/'index.json')['files'] and file_sha(base.DEST/'index.json')==verified.INDEX,
         'verified fields')
    with np.load(base.SOURCE/'scores.npz',allow_pickle=False) as z:
        scores=z['scores']
    def row(key):
        a=scores[tags[key]].astype(float)
        top={int(a[11]):F(float(a[13])),int(a[12]):F(float(a[14]))}
        require_top=len(top)==2 and a[13]>=a[14]
        need(require_top,'top two')
        group=list(map(lambda x:F(float(x)),a[:11]))
        need(all(t not in mapping or v<=group[mapping[t]]+F(1,4) for t,v in top.items()),'invalid group cap')
        return dict(case_id=key,top=top,group=group)
    out={}
    for key,condition in primary['conditions'].items():
        panel={}
        for group in ('distinct','core','all'):
            ids=condition['panels'][group]['items']
            records=[dict(item=t['item'],length=t['length'],rows=[row(k) for k in t['rows']])
                     for t in condition['pairs'] if t['item'] in ids]
            values={}
            for name,colour_only,slack in [('colour',True,None),('vocab',False,None),('cap_colour',True,F(1,4))]:
                for lengths in (False,True):
                    values[name+('_length' if lengths else '')]=solver.report(records,mapping,colour_only,slack,lengths)
            panel[group]=values
        out[key]=panel
    return dict(scope=base.NOTE,criteria=RULE,conditions=out)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['check','local','verify'])
    parser.add_argument('--token-file',type=Path)
    parser.add_argument('--preflight-id')
    arg=parser.parse_args()
    check_write(OUT,32*2**20)
    plan=protocol()
    if arg.action=='check':
        OUT.mkdir(exist_ok=True)
        need(not PF.exists(),'already checked')
        freeze(PLAN,plan)
        pf=Client(token_file=arg.token_file).preflight(plan)
        save(PF,pf)
        print(pf['preflight_id'],pf['plan_sha256'],len(pf['matches']),len(pf['historical_matches']))
        for m in pf['matches']:
            if set(m['reasons']) & {'same_acquisition_key','same_analysis_key'}:
                print(m['run_id'],m['title'],m['reasons'])
        return
    pf=read(PF)
    need(plan==read(PLAN) and pf['plan_sha256']==digest(plan) and
         base.validate_plan(plan)==(pf['acquisition_key'],pf['analysis_key']),'frozen identity')
    need(not any('same_analysis_key' in m['reasons'] and m['state'] in ('completed','running')
                 for m in pf['matches']),'duplicate')
    base.inputs(read(base.PF)['preflight_id'])
    if arg.action=='verify':
        idx=read(DEST/'index.json')
        need(idx['state']=='completed' and idx['sha256']==file_sha(DEST/'bounds.json') and
             idx['preflight']==file_sha(PF) and idx['code']==plan['analysis']['selection']['scripts'] and
             read(DEST/'bounds.json')==compute(),'different result')
        print('verified',file_sha(DEST/'index.json'))
        return
    need(not DEST.exists() and arg.preflight_id==pf['preflight_id'],'review receipt or existing attempt')
    DEST.mkdir()
    idx=dict(state='failed',started=base.now(),run_id=None,scope=base.NOTE,preflight=file_sha(PF),
             protocol=digest(plan),code=plan['analysis']['selection']['scripts'])
    try:
        result=compute()
        save(DEST/'bounds.json',result)
        need(read(DEST/'bounds.json')==result and protocol()==plan,'readback')
        idx.update(state='completed',sha256=file_sha(DEST/'bounds.json'))
        print('completed',idx['sha256'])
    except BaseException:
        idx.update(error=traceback.format_exc())
        raise
    finally:
        idx.update(ended=base.now())
        save(DEST/'index.json',idx)

if __name__=='__main__':main()
