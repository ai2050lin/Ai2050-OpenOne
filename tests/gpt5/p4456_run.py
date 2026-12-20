"""Local-only P4456 runner. Preflight is the sole remote operation."""
import json,traceback
from p4456_basis import (ROOT,D,PLAN,PF,prev,ARMS,src,last,np,read,need,file_sha,freeze,save,
       check_write,digest,validate_plan,Client,design,freeze_set,parent,RULE)
import p4456_cuda as engine
import p4456_metrics as metrics
from shared.dist_protocol.mechanism_trace import GpuLease

def preflight(plan,root,token_file):
    root.mkdir(exist_ok=True)
    pf=root/'preflight.json'
    need(not pf.exists(),'existing receipt')
    freeze(root/'plan.json',plan)
    record=Client(token_file=token_file).preflight(plan)
    save(pf,record)
    print(record['preflight_id'],record['plan_sha256'],len(record['matches']),len(record['historical_matches']))
    for m in record['matches']:
        if set(m['reasons'])&{'same_acquisition_key','same_analysis_key'}:print(m['run_id'],m['title'],m['reasons'])

def reviewed(plan,root,receipt):
    pf=read(root/'preflight.json')
    need(plan==read(root/'plan.json') and digest(plan)==pf['plan_sha256'] and
        receipt==pf['preflight_id'] and validate_plan(plan)==(pf['acquisition_key'],pf['analysis_key']),'protocol')
    need(not any('same_analysis_key' in m['reasons'] and m['state'] in ('completed','running') for m in pf['matches']),'duplicate')
    need(read(prev.D/'index.json')['files']==last.inventory(),'P4455 files')

def write(d,report,table,pairs,first):
    if first:
        save(d/'conclusion.json',report)
        with (d/'case_results.jsonl').open('x',encoding='utf8') as f:
            for r in table:print(json.dumps(r,ensure_ascii=False),file=f)
    need(report==read(d/'conclusion.json') and table==[json.loads(x) for x in
        (d/'case_results.jsonl').read_text(encoding='utf8').splitlines()],'read-back')
    src.write_csv(d/'cases.csv',table)
    if pairs:src.write_csv(d/'pairs.csv',pairs)

def main(args):
    check_write(ROOT,4*2**30)
    plan,q=design()
    if args.action=='check':return preflight(plan,ROOT,args.token_file)
    reviewed(plan,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    sel,coef,mag,w=freeze_set()
    rows=[dict(unit=int(i),share=coef[i],rms_times_norm=mag[i],coefficient=w['a33'][i]) for i in np.argsort(-coef,kind='stable')]
    source=prev.D/'evaluation'
    if args.action=='local':
        with GpuLease():
            D.mkdir()
            idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
            try:
                freeze(D/'selection.json',sel)
                src.write_csv(D/'ranking.csv',rows)
                engine.run(q,D,sel,ARMS,source,PLAN,PF,RULE)
                write(D,*metrics.score(q,D,source,sel,ARMS),first=True)
                need(design()[0]==plan,'code drift')
                idx['state']='completed'
            except BaseException as exc:
                idx['error']=traceback.format_exc()
                if isinstance(exc,(KeyboardInterrupt,TimeoutError)):idx['state']='interrupted'
                raise
            finally:
                idx.update(end=parent.now(),files=src.inventory(D))
                save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==src.inventory(D) and sel==read(D/'selection.json'),'identity')
    src.write_csv(D/'ranking.csv',rows)
    write(D,*metrics.score(q,D,source,sel,ARMS),first=False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
