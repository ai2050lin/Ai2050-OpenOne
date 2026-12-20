"""Validate P4470 material with its own immutable history. Later inventories also include newer phases."""
from unittest.mock import patch
import p4473_panel as p
from p4473_panel import (BASE,n,nat,need,read,src,file_sha,digest,execute,make,validate_plan,c,r,
    HUES,LS,DIM,np,check_write,save,e,json,b,parent,HERE,bf,floats,threadpool_limits,lines)
ROOT=BASE/'material';D=ROOT/'local';PF=ROOT/'preflight.json'
def design():
    plan,q,s=p.design()
    s.update(stopped=file_sha(p.ROOT/'plan.json'),original=nat.REF)
    return make(__file__,'material','P4473 原清单复原后冻结单题与同色配对',
        '历史清单可按已冻结的输入文件还原。','检测后添文件，逐项校验旧计划与原始单题。',
        p.RULE+' Original panel stopped before analysis. Authenticate P4470 against archived selection and reject removed or changed source. Use no later files as inputs to that old plan.',q,s)
def check_history():
    a=nat.panel;old=read(a.ROOT/'plan.json')
    need(file_sha(a.D/'index.json')==nat.REF and read(a.D/'index.json')['files']==src.inventory(a.D),'history index')
    plan,q,_=a.design()
    s=read(a.D/'selection.json')
    need(all(q['prior'].get(k)==v for k,v in s['previous'].items()),'changed historical item')
    newer=sorted(set(q['prior'])-set(s['previous']))
    q['prior']=s['previous']
    sha=digest(q)
    plan['dataset'].update(content_sha256=sha,questions_file_sha256=sha,split_manifest_sha256=digest(s))
    plan['acquisition'].update(inputs_sha256=sha,questions_file_sha256=sha)
    need(plan==old,'old plan')
    execute.__globals__['host'].reviewed(plan,a.ROOT,read(a.PF)['preflight_id'])
    return dict(old=sha,added=newer,frozen=len(s['previous']))
def prior():
    check_history()
    need(not p.D.exists() and digest(read(p.ROOT/'plan.json'))==read(p.PF)['plan_sha256'],'no data')
    need(file_sha(n.BASE/'verification.json')==p.REF,'P4472')
    for mod in [r,n,c]:
        ix=read(mod.D/'index.json')
        need(read(n.BASE/'verification.json')['stages'][mod.ROOT.name]['index']==file_sha(mod.D/'index.json')
            and ix['state']=='completed' and src.inventory(mod.D)==ix['files'],'P4472 source')
    for d,sha in zip(p.PARENTS,p.HASH):
        ix=read(d/'index.json')
        need(file_sha(d/'index.json')==sha and ix['state']=='completed','past')
        for k in ['case_results.jsonl','questions.json','main_base.npz','main_hs40.npy','main_hs05.npy']:
            need(ix['files'][k]==file_sha(d/k),'raw')
def run(q,s):
    save(D/'history.json',check_history())
    save(D/'stop.json',dict(stage='panel',state='stopped_before_analysis',failure='protocol on dynamic P4470 inventory',run_id=None))
    with patch.object(p,'D',D):p.run(q,s)
def score(q,s,first):
    with patch.object(p,'D',D):return p.score(q,s,first)
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
