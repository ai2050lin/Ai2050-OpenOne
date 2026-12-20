"""P4521. Disjoint-prompt, matched-name information in pre-exposed Qwen3 flower scores."""
import numpy
import p4517_base
from p4520_suffix import *
from p4516_roster import extra
from p4516_data import channels16
ROOT21=BASE20.parent/'p4521'
V21=ROOT21/'views';M21=ROOT21/'materials';A21=ROOT21/'alias';P21=ROOT21/'predict';U21=ROOT21/'panel'
P20HASH='28b8d75f9721f3d9791904198902ac3c56f40f6a3b36f3fb1a2ca49f278f90e0'
H20='ffea869bfe583c19c9ca8afabce40b257c6edbf6a5087c48e2733151dcdeed34'
COMMON21=dict(scope='English flower only. Retrospective P4515–20. No interventions, no inference calls or weight changes. CPU, 900s per task, 1 GiB disk and 20 GiB reserve. Reuse 18 discovery families (163 species) and 38 evaluation (453); all previously exposed.',
 question='Is the reproducible within-genus color score contrast a shared individual signal, a generic category or name-sensitive bias? Five distinct frames, 11 centered group scores before answer. Compare true versus shuffled species within genus. Pair contrasts, equal genera, 4000 whole-family draws. Under 20 genera or 10 families descriptive. No family holdout here qualifies as a new blind test.',
 decision='Require cross-name cross-prompt reproducible product >10% of total, lower >0, positive vs permutations, surviving 9-color, spelling and independent alternative-name controls and reference check before interpreting a reusable color candidate. Negative or weak: prioritize reference support and bias. No selection of new units or parameter experiments on weak behavior. Distinct from P4515 late lens and P4520 two-frame fits.')
def prior21():
    check_write(ROOT21,1024**3)
    q=prior20();x=read(BASE20/'audit.json')
    need(file_sha(BASE20/'audit.json')==P20HASH and all(file_sha(HERE/k)==v for k,v in x['code'].items()),'main')
    for k,v in x['stages'].items():need(check20(BASE20/k,k not in ('prefix','block'))==v,k)
    need(check20(BASE20/'forecast')==H20,'supplement')
    need(read(BASE20/'forecast/offline_plan.json')['spec']['basis']==P20HASH,'parent link')
    files15(D16,['scores.npy','questions.json','reuse.json'])
    return q
def check21(root):
    d=root/'local';p=read(root/'offline_plan.json');v=read(d/'index.json')
    need(v['state']=='completed' and v['plan']==file_sha(root/'offline_plan.json')==digest(p) and p['parent']==P20HASH,'index')
    need(all(file_sha(HERE/k)==x for k,x in p['code'].items()),'source')
    need(v['files']==src.inventory(d),'inventory')
    return file_sha(d/'index.json')
def stage21(root,calc,spec,deps=(),code=(),assets=()):
    need(sys.argv[1:]in [['local'],['verify']],'action');first=sys.argv[1]=='local'
    q=prior21()
    plan=dict(phase=4521,scope=MODE15,receipt=None,snapshot=q['snapshot'],design=q['design'],parent=P20HASH,
        supplement=H20,spec=dict(common=COMMON21,detail=spec),inputs={r.name:check21(r)for r in deps},
        code={f:file_sha(HERE/f)for f in ['p4521_base.py',Path(calc.__code__.co_filename).name,*code]},
        assets={p.relative_to(ROOT21.parent).as_posix():file_sha(p) for p in assets})
    d,ix=begin16(root,plan,first);log=cpu_log(d)if first else lambda *a:None
    try:
        log('start',0,1)
        with threadpool_limits(limits=3):
            result,rows,summary=calc(q,log)
            if first:save(d/'conclusion.json',result)
            need(read(d/'conclusion.json')==result,'result')
            csv16(d,'cases.csv',rows,first);csv16(d,'pairs.csv',summary,first)
        log('done',1,1);ix['state']='completed'
    except BaseException:
        ix['error']=traceback.format_exc();raise
    finally:
        if first:end16(d,ix)
    print(parent.now(),root.name,first,len(rows),len(summary),check21(root),flush=True)
def data21():
    m,z,f,b0,lens,p,h,k,tr,te=setup18()
    need((len(tr),len(te))==(163,453)and not set(group16(m,j)[0]for j in tr)&set(group16(m,j)[0]for j in te),'split')
    need(f.shape==(616,2,5) and len(np.unique(f))==6160,'primary')
    return m,z,f,p,h,tr,te
def pairing21(m,te):
    return np.array([(j,k)for _,ix in bygen17(m,te)for j,k in itertools.combinations(ix,2)],int).reshape(-1,2)
def ci21(row,k,v):
    row[k],row[k+'Lo'],row[k+'Hi']=ci17(v)
def dist21(m,pairs,values):
    groups=groups20(m,pairs);family=[k[0] for k,_ in groups]
    agg=np.stack([values[ix].mean(0)for _,ix in groups]);draw=draw14(family)
    return draw@agg/draw.sum(1,keepdims=True),dict(pairs=len(pairs),genera=len(groups),families=len(set(family)))
