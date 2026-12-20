"""Frozen old-frame forecasts for novel name-first interventions."""
import p4482_lock as prev
from p4482_lock import (src0,flow,gpu,pred,paths,t0,ctl,sent,th,tr,fresh,lock,fit,p,n,r,BASE as LAST,need,read,save,check_write,
    file_sha,HUES,src,execute,logger,parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,
    Tokenizer,mat,nat,make,dataset,HEAD,base,center,plan_for)
BASE=LAST.parent/'p4485'
REF='ef0c26cf7ae7f5248dce0741314d250d87dc7df87713218ad6247cd705bfa357'
import p4484_map as m,p4484_prefix as pr,p4484_route as rt,p4480_bridge as br,p4481_pulse as pulse
EX=['p4484_map.py','p4484_align.py','p4484_prefix.py','p4484_route.py','p4480_bridge.py','p4481_pulse.py','p4481_predict.py']
ROOT=BASE/'forecast';D=ROOT/'local';PF=ROOT/'preflight.json'
def init(entry,tag,title,hyp,method,rule,q,s,extra=(),cuda=False,layers=range(41),boundary='Name end, part end, joint marker, answer'):
    plan,q,s=plan_for(entry,tag,'P4485 '+title,hyp,method,rule,q,
        dict(previous=REF,seed=4440,**s),['p4481_source.py','p4482_lock.py']+EX+list(extra),cuda,layers,boundary)
    key='p4485-'+tag
    plan['dataset'].update(id=key,exposure='Exposed species and baselines. New interventions on neutral name-first frame, not independent species.')
    plan['analysis']['method_version']=key+'-v1'
    plan.update(objective='检验物名整段、词尾和前段在浅层到末位读入的分工与跨名称区分能力。',alternatives='同词片、名称类型、长度、属先验、格式、后段重读、普遍扰动。')
    validate_plan(plan);return plan,q,s

ORIGIN={flow:'f70e63fad6efd4512a559a76a8ca7feccb52b2bc553985a44f80f1b82d854710',
    br:'8a8c5ba379b06b487ae9b105fc636ade03b35e98ac0ceb80c4200c41b50f83e9',
    pulse:'afad244c86004892d43b22c3304fa2c3b26ae08ffbaad10d649636eb1a8e30cf',
    rt:'acb693b7b7d206561993fb1477b8e8faf3de1eb71da0cd2d8c49c3fc357b830a',
    pr:'66dd756a484d7d1644593c96684168b857ed589cf8ad3f7839bad83a8d9c275d'}
def check(mod,*files):
    index=read(mod.D/'index.json')
    need(file_sha(mod.D/'index.json')==ORIGIN[mod] and index['state']=='completed','old parent')
    for k in files:need(file_sha(mod.D/k)==index['files'][k],k)
def prior():
    need(file_sha(m.BASE/'verification.json')==REF,'P4484')
    for mod in [rt,flow,br,pulse]:check(mod,'questions.json','scores.npy')
    check(pr,'main_raw.npz')
    prev.source(paths,['qkv28.npz','qkv30.npz','roles.npy'])
def cases():return read(rt.D/'questions.json')
def design():
    return init(__file__,'forecast','用旧顺序阻断预报物名在前的新问法',
        '同物同名的旧问法能预测遮挡物名不同词片造成的颜色分数变化，且保留同属差异。',
        '冻结每题旧顺序阻断效应、末片及其余词片的注意力与值幅度、输入扰动和首二名差。',
        'No fit or scale calibration. Align by code, part and name. New test uses R on A-B centered 11 scores, '
        'old same name vs swapped alias, paired genus by family. Primary all segment R>.10 and gain >=.05 lower>0 '
        'vs both alias and zero. Report absolute and species x part separately. Secondary prefix dominance vs '
        'old attention, value, token count and constant last. Margins only forecast flips. Exposed items. CPU 900s.',
        cases(),dict(index=[*ORIGIN.values()],parts=['end','early','all']))
def compute(q):
    rows=q['cases'];s0=np.load(rt.D/'scores.npy')[:,0]
    old={}
    for mod in (br,flow,pulse):
        other=read(mod.D/'questions.json')['cases']
        need(len(other)==len(rows)==680 and all(all(a[k]==v[k] for k in ('code','taxon','noun','field','name'))
            for a,v in zip(other,rows)),'ids')
        old[mod]=np.load(mod.D/'scores.npy')
        need(np.array_equal(old[mod][:,0,:15],old[br][:,0,:15]),'old base')
    y=center(old[br][:,0]);guess=np.stack([center(old[br][:,br.ARMS.index(k+'_block')])-y for k in ('end','early')]
        +[center(old[flow][:,gpu.ARMS.index('N')])-y],1)
    mass=[];amp=[]
    for l in HEAD:
        a,v,_=paths.source(l);w=a[:,0][None]*br.masks(other)
        mass.append(w.sum(2).T);amp.append(np.linalg.norm(w.transpose(1,0,2)@v,axis=2))
    n=np.array([len(u['spans']['N']) for u in rows])
    return dict(guess=guess,mass=sum(mass),amp=sum(amp),n=n,margin=s0[:,13]-s0[:,14],
        pulse=center(old[pulse][:,pulse.arm(.125)])-y)
def run(q,s):
    save(D/'questions.json',q);log=logger(D,900);log('align',0,1)
    np.savez(D/'locked.npz',**compute(q));log('locked',1,1)
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    a=dict(np.load(D/'locked.npz'));v=np.linalg.norm(a['guess'],axis=2)
    need(np.isfinite(v).all() and len(set(prev.fam(q)))==44,'coverage')
    return dict(pairs=85,families=44,multi=int((a['n']>1).sum()),lock=file_sha(D/'locked.npz')),[dict(
        id=u['case_id'],noun=u['noun'],n=int(a['n'][i]),old_early=bool(v[i,1]>v[i,0])) for i,u in enumerate(q['cases'])],[]
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
