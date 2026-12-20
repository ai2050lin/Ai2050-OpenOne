"""Plan and reproducibility checks shared only within P4467."""
import time
import p4467_natural as nat
from p4467_natural import (np,BASE,old,m,r,u,need,parent,Path,HERE,src,host,save,read,check_write,file_sha,
    validate_plan,digest,f64,HUES,subjects,execute,b,f)
def data():
    q=read(nat.D/'questions.json')
    need(read(nat.D/'index.json')['state']=='completed' and q==nat.questions(),'question/final')
    gate=read(nat.D/'conclusion.json')
    need(all(gate[arm]['gate']['passed'] for arm in ['pilot','main']),'format')
    return q,b.data()[1]
def prior():
    nat.prior();b.prior(nat)
    need(src.inventory(r.D)==read(r.D/'index.json')['files'],'natural 128')
def design(entry,extra,title,hyp,method,rule,tag,settings,gpu=False):
    q,s=data()
    p=m.base_plan(entry,[Path(__file__),Path(nat.__file__),Path(f.__file__),Path(r.__file__),Path(b.__file__),
         Path(u.__file__),*extra],title,'用旧样本冻结的方案定位物体、部位和名称，提前识别新物种局部干扰。',
         hyp,method,'名称重叠、属别和标签不均、上下文格式、分词、局部改动和答案变化不等价。',rule,
         'p4467-'+tag,len(q['cases']),q,dict(selection=s,main=[i for i,x in enumerate(q['cases']) if x['stage']=='main']),
         dict(layers=list(range(41)),readouts=['noun','part','newline','answer'],targets=['B34/U9998'],
             boundary='Stored natural four endpoints and B34 product, no inference.'),
         dict(parent_new=file_sha(nat.D/'index.json'),parent_old=file_sha(r.D/'index.json'),
              frozen=nat.REF,audit=f.AUD,settings=settings))
    p['acquisition'].update(inputs_sha256=digest([x['ids'] for x in q['cases']]),
        precision=('CUDA BF16 local and FP64' if gpu else 'stored BF16 at rest, CPU FP64 scores'))
    if gpu:p['analysis']['required_artifact_roles'].append('native_field')
    validate_plan(p)
    return p,q,s
def logger(d,seconds):
    start=time.monotonic()
    def log(label,i,n):
        elapsed=time.monotonic()-start
        msg=f'{parent.now()} {label} {i}/{n} elapsed={elapsed:.2f} ETA={elapsed*(n-i)/i if i else None}'
        print(msg,flush=True)
        with (d/'output.log').open('a',encoding='utf8') as out:print(msg,file=out)
        need(elapsed<seconds and min(parent.ram())>2**30,'duration/ram')
        check_write(d,2**29)
    return log
def interval(values,families):
    # Equal test row weight, resample the family clusters; preserve pairings.
    group,idx=np.unique(families,return_inverse=True)
    n=len(group)
    mat=np.random.default_rng(4467).integers(0,n,(4000,n))
    rows=np.bincount(idx)[mat].sum(1)
    sums=np.bincount(idx,weights=np.asarray(values,float))[mat].sum(1)
    return dict(mean=float(np.mean(values)),families=n,lo=float(np.quantile(sums/rows,.025)),hi=float(np.quantile(sums/rows,.975)))
def field(layer,folder,tag):
    return np.load(folder/(tag+f'_hs{layer:02d}.npy'),mmap_mode='r')
