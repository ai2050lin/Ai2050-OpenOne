"""P4464. How much does each noun representation contribute beyond plant category and spelling?"""
import os,traceback
import p4464_run as r
from p4464_run import (m,a,src,host,cap,Path,need,np,parent,HERE,save,file_sha,read,check_write,
    validate_plan,runtime_identity,digest,GpuLease,color,f64,rms,margin,HUES,prev)
ROOT=m.ROOT/'decode'
D=ROOT/'local'
PF=ROOT/'preflight.json'
PLAN=ROOT/'plan.json'
LAYERS=[1,4,27,33,34]
RULE=('CPU re-use only. Development, no confirmation. Predict reference and behaviour separately. '
 '5 botanical-family folds size balanced independent of outcomes. Both aliases of a species remain '
 'in the same fold. Average four name-specific phrasings within a part for descriptive behaviour '
 'and static vs contextual comparison. No pooling between name types at inference. Fit separate '
 'models per organ with the same training prompt count, fixed regularization. '
 'External endpoint mean negative log probability across names and parts, by species equally; '
 'macro accuracy overall and minority (nonmodal vs training part) separately, each alias, prior-genus-free, '
 'secondary lexical hint removal. Compare smoothed part prior, character ngrams, length/frequency, '
 'growth form/group, all combined; static mean and last, random shared token table, plus controls; '
 'hs1,4,27,33,34 final and noun contextual readouts. Use ridge scores centred on smoothed training '
 'prior, fixed multiplier 3, ridge .10 of training mean Gram trace per example. '
 'Require static+controls >=10% log-loss reduction vs best simple baseline, family bootstrap '
 'lower improvement positive (2000 draws seed 4464), also reduce loss on nonmodal facts. '
 'Behaviour targets: centred 11 hue maxima and white margin, strongest nonwhite rivals, name-specific '
 'predictions of flower vs fruitseed differences, z9998. No response as feature. '
 'Primarily hypothesis development, natural gate required before mechanistic claims. '
 'No new model computation, 2 GiB, CPU 900s.')
def prior():
    p,q=r.design()
    need(read(r.PLAN)==p and read(r.D/'index.json')['state']=='completed' and
        file_sha(r.D/'questions.json')==read(r.D/'index.json')['files']['questions.json'] and
        read(r.D/'questions.json')==q,'natural')
    return q
def verify_data():
    r.verify_inputs()
    host.reviewed(read(r.PLAN),r.ROOT,read(r.PF)['preflight_id'])
    need(src.inventory(r.D)==read(r.D/'index.json')['files'],'artifacts')
def folds(q):
    groups={}
    for i,x in enumerate(q['cases'][::16]):groups.setdefault(x['family'],[]).append(i)
    split=np.zeros(128,int)
    size=[0]*5
    for fam,items in sorted(groups.items(),key=lambda kv:(-len(kv[1]),digest([4464,kv[0]]))):
        j=int(np.argmin(size))
        split[items]=j
        size[j]+=len(items)
    need(min(size)>=16,'folds')
    return split.tolist()
def design():
    q=prior();split=folds(q)
    p=m.base_plan(__file__,[Path(r.__file__),HERE/'p4464_decode_score.py'],'P4464 物名静态嵌入与上下文分层读出，植物科留出',
        '测量物名中超出词形、部位及类别先验的颜色信息。','静态嵌入能降低跨科标签预测误差至少十分之一。',
        '同一批两种名称和两部位按植物科排除，外部参照和模型偏好分列。','部位众数、名称线索、共享子词与罕见物种。',
        RULE,'p4464-decode',2048,q,split,dict(layers=[0]+LAYERS,readouts=['noun','answer'],targets=['B34/U9998'],
        boundary='Natural fields only. No new forward.'),dict(natural=file_sha(r.D/'index.json'),folds=split))
    p['acquisition']['inputs_sha256']=digest([x['ids'] for x in q['cases']])
    validate_plan(p)
    return p,q,split
def main(args):
    import p4464_decode_score as sc
    check_write(ROOT,2**31)
    p,q,split=design()
    if args.action=='check':return host.preflight(p,ROOT,args.token_file)
    host.reviewed(p,ROOT,args.preflight_id if args.action=='local' else read(PF)['preflight_id'])
    verify_data()
    if args.action=='local':
        D.mkdir()
        idx=dict(state='failed',start=parent.now(),run_id=None,scope=RULE)
        try:
            save(D/'folds.json',split)
            sc.compute(q,split,True)
            need(design()[0]==p,'drift')
            idx['state']='completed'
        except BaseException:
            idx.update(error=traceback.format_exc())
            raise
        finally:
            idx.update(end=parent.now(),files=src.inventory(D))
            save(D/'index.json',idx)
    idx=read(D/'index.json')
    need(idx['state']=='completed' and idx['files']==src.inventory(D),'run')
    if args.action=='verify':sc.compute(q,split,False)
    print('verified',file_sha(D/'index.json'))

if __name__=='__main__':main(src.arguments())
