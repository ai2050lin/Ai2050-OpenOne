"""Leave-family-out name nuisance model and locked natural grid."""
import p4482_lock as prev
from p4482_lock import (src0,flow,gpu,pred,paths,t0,ctl,sent,th,tr,fresh,lock,fit,p,n,r,BASE as LAST,need,read,save,check_write,
    file_sha,HUES,src,execute,logger,parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,
    Tokenizer,mat,nat,make,dataset,HEAD,base,center,plan_for)
BASE=LAST.parent/'p4486'
REF='131708aa80ab9c01ebfdacb2fc48640b1ec4283c9f01ab43054003c41f638938'
import p4485_cross as cr,p4485_forecast as fc
import p4484_map as m,p4484_prefix as pr,p4484_route as rt,p4480_bridge as br,p4481_pulse as pulse
EX=['p4485_forecast.py','p4485_read.py','p4485_cross.py','p4484_map.py','p4484_align.py','p4484_prefix.py','p4484_route.py','p4480_bridge.py','p4481_pulse.py','p4481_predict.py']
ROOT=BASE/'pair';D=ROOT/'local';PF=ROOT/'preflight.json'
def init(entry,tag,title,hyp,method,rule,q,s,extra=(),cuda=False,layers=range(41),boundary='Name end, part end, joint marker, answer'):
    plan,q,s=plan_for(entry,tag,'P4486 '+title,hyp,method,rule,q,
        dict(previous=REF,seed=4440,**s),['p4481_source.py','p4482_lock.py']+EX+list(extra),cuda,layers,boundary)
    key='p4486-'+tag
    plan['dataset'].update(id=key,exposure='P4478 exposed cards. 132 prior pairs and 38 additional different-color pairs with family overlap. New interventions, not new species.')
    plan['analysis']['method_version']=key+'-v1'
    plan.update(objective='同科控制花色和词形后，检验双头物名信号能否解释同属个体差异并预报干预后果。',alternatives='同词片、名称类型、长度、属先验、格式、后段重读、普遍扰动。')
    validate_plan(plan);return plan,q,s

SPLITS={'different':slice(0,47),'same':slice(47,132),'overlap':slice(132,170)}
N=1360;OLD=1056
ratio=flow.prev.ratio
def grid():
    a=dataset(fresh)['cases'];d,h=prev.indices(dataset(sent));f=set(prev.fam(dataset(sent)))
    held=[v for v in d if a[v[0,0,0]]['family'] in f]
    need(len(held)==38,'new set')
    ix=np.concatenate([rt.groups()[0],np.stack(held)])
    return ix.reshape(170,2,2,2,2).transpose(4,0,1,2,3).reshape(2,-1)
def build():
    q=dataset(fresh);ix=grid().flatten()
    return dict(q,cases=[q['cases'][i] for i in ix])
def old_index():
    table={i:k for k,i in enumerate(cr.origin())}
    ids=grid()[:,:OLD].flatten()
    return np.array([table[j] for j in ids])
def families(q):
    return np.array([v['family'] for v in q['cases'][:N:8]])
def design():
    return init(__file__,'pair','属内居中和隔科词形回归，冻结新增干预条件',
        '从每个问序及名称类型的同属两种物名读入差中去掉异科可预测的词形部分，可以提高异名对应和受益预报。',
        '以字符三元组、词元、末词元、长度为核，按科整体留出，预测各名称类型下两物种单位读入之差。',
        'Old outcomes exposed. Use 132 genera only for nuisance training, exclude target family and both names, '
        'lambda=.25. Equal kernel mean of normalized binary character trigrams, token sets, last token and '
        'exp(-abs(token length gap)). Within-genus signed contrast. Contrast kernel applied separately to each name type. '
        'Primary alias residual sign for measured true-minus-false benefit in same-reference 85 vs raw and '
        'spelling >.05 each lower>0 and accuracy>=.60. Compare zero forecast for retained form. Freeze '
        'predictions for all 170 including 38 new different-reference pairs in same families before causal test. '
        'Gate each panel order x name x part baseline hue>=.55 and panel average>=.65. 4000 family bootstrap '
        'seed4475. CPU 600s. No new species.',build(),dict(parent=file_sha(cr.D/'index.json'),ridge=.25))
def prior():
    need(file_sha(fc.BASE/'complete.json')==REF,'P4485')
    b.prior(cr);fc.prior()
    link=fc.BASE/'link'/'local'
    need(file_sha(link/'index.json')==read(fc.BASE/'complete.json')['stages']['link']['index'] and src.inventory(link)==read(link/'index.json')['files'],'link')
    prev.source(fresh,['questions.json','main_base.npz','main_28.npz','main_30.npz'])
def mag(x):return np.linalg.norm(x,axis=-1,keepdims=True)
def unit(x):return x/np.maximum(1e-14,mag(x))
def baseline(q):
    return np.load(fresh.D/'main_base.npz')['scores'][grid().flatten()]
def info(q):
    rows=q['cases'];f=families(q);a=baseline(q);v=b.color(a,q).reshape(2,170,2,2,2)
    need(len(rows)==len(set(z['case_id'] for z in rows))==2720 and len(set(z['taxon'] for z in rows))==340,'size')
    need(not set(f[:47])&set(f[47:132]) and set(f[132:])<=set(f[47:132]),'families')
    for i in range(N):
        u=rows[i];alt=rows[i^1];other=rows[i^2];pn=rows[i+N];part=rows[i^4]
        need(u['order']=='NP' and pn['order']=='PN' and all(u[k]==pn[k] for k in ('taxon','field','noun','name')),'pair')
        need(u['taxon']==alt['taxon']!=other['taxon'] and u['genus']==other['genus'] and
             u['name']==other['name']!=alt['name'] and u['field']==other['field']!=part['field'],'IDs')
        need(u['field']==('fruit' if i%8>=4 else 'flower') and u['name']==('common' if i%2 else 'taxon'),'order')
        if u['field']=='flower':need((u['gold']==other['gold'])==(47<=i//8<132),'color')
        for x in (u,pn):need(min(x['spans']['N']+x['spans']['P'])>=0 and
            max(x['spans']['N']+x['spans']['P'])<len(x['ids'])-1,'visible')
    z={}
    for key,sl in SPLITS.items():
        p0=(v[:,sl]>=0).mean((1,3));need(p0.min()>=.55 and p0.mean()>=.65,key)
        z[key]=dict(groups=len(f[sl]),families=len(set(f[sl])),minimum=float(p0.min()),mean=float(p0.mean()))
    return z
def original():
    return np.stack([np.load(cr.D/f'block{l}.npz')['natural'][old_index()] for l in HEAD],1).reshape(2,OLD,2,128)
def contrast(x):
    z=x.reshape(2,-1,2,2,2,2,128)
    return ((z[:,:,:,0]-z[:,:,:,1])*.5).transpose(1,3,0,2,4,5)
def kernels(q):
    rows=q['cases']
    def bag(items):
        vocab={k:i for i,k in enumerate(sorted(set.union(*items)))}
        x=np.zeros((len(items),len(vocab)))
        for i,g in enumerate(items):x[i,[vocab[k] for k in g]]=1
        v=unit(x);return v@v.T
    def lex(u):
        x='#'+u['noun'].lower()+'#'
        return {x[i:i+3] for i in range(len(x)-2)}
    short=[v for j,v in enumerate(rows[:N]) if j%8<4]
    ids=lambda v:[v['ids'][j] for j in v['spans']['N']]
    need(all(ids(u)==ids(rows[i+N])==ids(rows[i^4]) for i,u in enumerate(rows[:N])),'tokenization')
    tc=[ids(u) for u in short];n=np.array(list(map(len,tc)))
    spelling=bag([lex(u) for u in short])
    total=(spelling+bag([set(y) for y in tc])+bag([{y[-1]} for y in tc])+np.exp(-abs(n[:,None]-n[None,:])))/4
    def gram(k):
        a=np.arange(0,680,4)[:,None]+[0,1]
        def mat(i,j):return k[np.ix_(a[:,i],a[:,j])]-k[np.ix_(a[:,i]+2,a[:,j])]-k[np.ix_(a[:,i],a[:,j]+2)]+k[np.ix_(a[:,i]+2,a[:,j]+2)]
        return np.stack([mat(0,0),mat(1,1)]),mat(0,1).diagonal()
    g,_=gram(total)
    return g,gram(spelling)[1],n.reshape(170,2,2)
def solve(q):
    f=families(q);y=contrast(unit(original().astype(float)))
    G,spelling,n=kernels(q);P=np.zeros((170,132,2))
    for family in np.unique(f):
        te=np.where(f==family)[0];tr=np.where(f[:132]!=family)[0]
        for kind,K in enumerate(G):
            A=np.linalg.solve(K[np.ix_(tr,tr)]+np.eye(len(tr))*.25,K[np.ix_(tr,te)]).T
            P[np.ix_(te,tr,[kind])]=A[...,None]
    need(np.all(P[f[:,None]==f[None,:132]]==0),'leak')
    predict=np.stack([(P[:,:,j]@y[:,j].reshape(132,-1)).reshape(170,2,2,2,128) for j in [0,1]],1)
    return dict(lexical=predict.astype(np.float32),P=P,spelling=spelling,n=n)
def run(q,s):
    log=logger(D,600);log('grid',0,2)
    save(D/'data.json',dict(questions=digest(q),source=file_sha(fresh.D/'questions.json'),panels=info(q)))
    log('kernel',1,2)
    with threadpool_limits(limits=3):np.savez_compressed(D/'locked.npz',**solve(q))
    log('locked',2,2)
def wins(x):return (1+np.sign(x))*.5
def align(x):
    v=unit(x.reshape(len(x),2,2,2,-1))
    return (v[:,:,0]*v[:,::-1,1]).sum(-1).mean((1,2))
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    need(digest(q)==read(D/'data.json')['questions'],'digest')
    d=dict(np.load(D/'locked.npz'));z=contrast(unit(original().astype(float)))
    est=d['lexical'][:132];a=align(z);r0=align(z-est);sp=d['spelling'][:132]
    rr=lines(cr.D.parent.parent/'link'/'local')
    need(all(v['genus']==q['cases'][8*i]['genus'] for i,v in enumerate(rr)),'link')
    gain=np.array([v['gain'] for v in rr])
    report=dict(panels=info(q),lock=file_sha(D/'locked.npz'));tab=[];stats=[]
    for k,sl in list(SPLITS.items())[:2]:
        f=families(q)[sl];mean=lambda x:ratio(x,np.ones(len(f)),f)
        den=(z[sl]**2).reshape(len(f),-1).sum(1)
        fit=ratio(den-((z-est)[sl]**2).reshape(len(f),-1).sum(1),den,f)
        cases={k0:wins(v[sl]*gain[sl]) for k0,v in [('spelling',sp),('raw',a),('residual',r0)]}
        hits={key:mean(v) for key,v in cases.items()}
        net={key:mean(cases['residual']-cases[key]) for key in ['spelling','raw']}
        report[k]=dict(fit=fit,forecast=hits,net=net,passed=hits['residual'][0]>=.60 and all(v[0]>.05 and v[1]>0 for v in net.values()))
        for name,v in [('spelling',sp),('raw',a),('residual',r0)]:
            stats.append(dict(panel=k,method=name,groups=len(f),alignment=float(wins(v[sl]).sum()),wins=float(cases[name].sum())))
    for i,g in enumerate(families(q)):
        tab.append(dict(family=g,genus=q['cases'][i*8]['genus'],training=int((d['P'][i,:,0]!=0).sum()),
             length=d['n'][i].tolist(),residual=float(r0[i]) if i<132 else None))
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
