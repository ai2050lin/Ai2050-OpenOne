"""P4535. Local source triangulation and discriminability before any intervention."""
import p4524_base
from p4534_audit import *
from flower4534_supply import W34,H34
R35=R34.parent/'p4535'
U35=R35/'sources';A35=R35/'aliases';T35=R35/'transfer';C35=R35/'calibration'
SPEC35=dict(scope='Only English flower, two names. Qwen3-14B BF16 prior P4534; no center, no blind, no write, no new layer choices, no reserved records. Old data, discovery only. Preserve P4534 family assignments.',
 question='Can stronger references or alternate scoring make the apparent loss of within-genus color contrast after renaming testable? Compare whole answer, primary and rival hue, controls for label ambiguity, name and family.',
 eligibility='Expand USDA species with exact unambiguous accepted names and aliases before reading scores. Supplement prior sources by USDA trait file, NCSU alias records, independent audits of synonym and partial flower descriptions. Never use petal/bract etc as flower evidence. Distinguish 2 source tables vs 2 KO fields, reject conflicts and multiple nested colors from single-color cohort. Primary support for new material = no shared tokens, outside P4534 family, both species confirmed by two tables, not asked in indexed cohorts, at least 20 distinct genera and 10 families. Fewer -> no confirm, only archived diagnostic. No opening reserved species. Report ambiguity, source dependence and exposure.',
 prediction='New question for old P4534 groups: can we anticipate the leading distractor among the other 10 hues, and the joint outcome (which color interferes AND whether it wins) across both orders for both members? Exclude the known reference at scoring only. Reuse locked 11 profiles. Compare against visible scores, other congeners, lexical and development-only controls on identical subjects. Require both directions, >=5pp joint advantage and family 95% lower positive over best controls. Diagnostic only. Previously opened.',
 budget='CPU 3 threads, <=1200s per stage; D disk budget 2GiB above reserve. No GPU for unqualified rosters, no sealed family testing.')
@lru_cache(None)
def prior35():
    check_write(R35,2*2**30)
    q=prior34();a=read(R34/'audit.json');x=read(R34/'supply.json')
    need(file_sha(R34/'audit.json')==H34==x['parent'] and check34(W34)==x['index'] and a['snapshot']==q['snapshot']['model_snapshot'],'parent34')
    need(all(file_sha(HERE/k)==v for k,v in a['code'].items()) and all(check34(R34/k)==v for k,v in a['stages'].items()),'stages34')
    return q
def check35(root):
    p=read(root/'offline_plan.json');d=root/'local';ix=read(d/'index.json')
    need(p['parent']==H34 and ix['state']=='completed' and ix['plan']==file_sha(root/'offline_plan.json')==digest(p),'plan')
    need(all(file_sha(HERE/k)==h for k,h in p['code'].items())and ix['files']==src.inventory(d),'inventory '+root.name)
    return file_sha(d/'index.json')
def plan35(q,fn,spec,deps=(),files=()):
    return dict(phase=4535,scope=MODE15,receipt=None,parent=H34,design=q['design'],snapshot=q['snapshot'],
        runner=[platform.python_version(),np.__version__,scipy.__version__],spec=SPEC35,detail=spec,
        inputs={k.name:check35(k)for k in deps},code={s:file_sha(HERE/s)for s in ['p4535_base.py',Path(fn).name,'p4533_audit.py','p4533_base.py','p4533_profiles.py','p4531_base.py','p4531_recover.py',*files]})
def stage35(root,calc,spec,deps=(),files=()):
    need(sys.argv[1:] in [['local'],['verify']],'mode');first=sys.argv[1]=='local'
    print(parent.now(),root.name,'validate',flush=True)
    q=prior35();p=plan35(q,calc.__code__.co_filename,spec,deps,files)
    d,ix=begin16(root,p,first)
    try:
        log=cpu_log(d)if first else lambda *a:None
        log('start',0,1)
        with threadpool_limits(limits=3):
            result,cases,rows=calc(q,log)
            if first:save(d/'conclusion.json',result)
            need(read(d/'conclusion.json')==result,'conclusion')
            csv16(d,'cases.csv',cases,first);csv16(d,'pairs.csv',rows,first)
        log('done',1,1);ix['state']='completed'
    except BaseException:
        ix['error']=traceback.format_exc();raise
    finally:
        if first:end16(d,ix)
    print(parent.now(),root.name,first,len(cases),len(rows),check35(root),flush=True)
