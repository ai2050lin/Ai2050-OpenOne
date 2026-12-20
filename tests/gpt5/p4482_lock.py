"""Freeze B34 cross-name interaction candidates without evaluating on the target genera."""
import p4481_source as src0
from p4481_source import (tan,flow,gpu,pred,paths,t0,ctl,sent,th,tr,fresh,lock,fit,p,n,r,BASE as LAST,need,read,save,check_write,
    file_sha,HUES,src,execute,logger,parent,HERE,lines,b,np,threadpool_limits,ci,f64,digest,validate_plan,
    Tokenizer,mat,nat,make,dataset,HEAD,base,center,plan_for)
BASE=LAST.parent/'p4482'
REF='db7896b21abe97e099441c7b82378cdc1757fb57a79ece98e811873746813385'
IDX=['d77d64985810830e9c797f0cd61dc56d46f1170d719dfcc4fea50221085a13ce',
'55b557e78457e1ddf05df290c1289ec5627981750a70a6f3cc2d529cebc7b054',
'347a23698c5e681f592ba6a4d37f8cb7e526e83ebdd61063a56ea63fed67144f']
def init(entry,tag,title,hyp,method,rule,settings,extras=(),cuda=False,layers=(34,),boundary='B34'):
    plan,q,s=plan_for(entry,tag,'P4482 '+title,hyp,method,rule,dataset(sent),
        dict(previous=REF,parents=IDX,seed=4440,**settings),['p4481_source.py']+list(extras),cuda,layers,boundary)
    key='p4482-'+tag
    plan['dataset'].update(id=key,exposure='Previously exposed P4478 data. Discovery 85 diff genera, evaluation 85 same-color genera. Only new intervention effects unobserved.')
    plan['analysis']['method_version']=key+'-v1'
    plan.update(objective='无题面颜色时，区分物名识别、部位主效应与两者交互，检验固定单元对颜色读出的作用。',
            alternatives='同属先验、词形、问句、加性主效应、上游输入已含交互、非特异扰动及低精度舍入。')
    validate_plan(plan);return plan,q,s
def source(mod,files):
    need(file_sha(LAST/'verification.json')==REF and file_sha(mod.D/'index.json')==IDX[[sent,fresh,paths].index(mod)],'parent')
    v=read(mod.D/'index.json')
    need(v['state']=='completed' and all(file_sha(mod.D/key)==v['files'][key] for key in files),'origin')
def indices(q):
    a=dataset(fresh)['cases'];c=q['cases']
    xy=[np.array([i for i in range(0,1360,8) if a[i]['panel']==k]) for k in ('diff','same')]
    need(len(a)==3552 and len(c)==680 and len({v['genus'] for v in a[:1360]})==170,'sizes')
    for block in xy:
        need(len(block)==85,'number')
        for i in block:
            for j in range(8):
                v=a[i+j];u=a[i+j+1360]
                need(all(u[k]==v[k] for k in ['taxon','family','name','genus','panel','order','noun']) and
                    v['field']=='flower' and u['field']=='fruit' and
                    v['genus']==a[i]['genus'] and v['family']==a[i]['family'] and v['panel']==a[i]['panel']
                    and v['taxon']==a[i+j//4*4]['taxon'] and v['name']==['taxon','common'][j//2%2] and
                    v['order']==['NP','PN'][j%2],'grid')
            need((a[i]['gold']==a[i+4]['gold'])==(a[i]['panel']=='same') and a[i]['taxon']!=a[i+4]['taxon'],'pair')
    need(all(a[i+j*2][k]==c[h*4+j][k]==c[h*4+j+340][k] for h,i in enumerate(xy[1]) for j in range(4)
        for k in ['taxon','family','name','noun','genus']),'join')
    return tuple(v[:,None,None,None]+np.array([0,1360])[None,:,None,None]+np.arange(8).reshape(1,1,2,4) for v in xy)
def grid(x):
    return x.reshape(2,85,2,2,-1).transpose(1,0,2,3,4)
def double(v):
    return (v[:,0,0]-v[:,0,1])-(v[:,1,0]-v[:,1,1])
def fam(q):return np.array([v['family'] for v in q['cases'][:340:4]])
def natural(m):return center(np.load(m.D/'main_base.npz')['scores'])

ROOT=BASE/'lock';D=ROOT/'local';PF=ROOT/'preflight.json'
RULE=('Qwen3-14B old main 2720 NP/PN and 680 PN rephrased. Compute 11 centered log masses. '
 'I=(A flower-B flower)-(A fruit-B fruit). Rank B34 units by mean cross-name product of I(z) averaged '
 'over orders on 85 diff discovery pairs only; compare mean square z on same data, random seed 4440, U9998. '
 'Freeze top 128 and nested 32. Primary target 85 same-flower genus pairs: transfer I(y) from NP to rephrased PN '
 'using opposite name, coefficient from diff NP to PN without intercept; compare same name and simple zero. '
 'R>.10, gain>=.05 with family bootstrap lower>0; assignment by positive dot product (ties half), lower>.5. '
 'Report both names pooled within pair, not independent. Also report B34 activations and within-frame. CPU 900s <10MiB.')
def design():
    return init(__file__,'lock','冻结共享单元并检验跨名称和句式的部位差异',
        '固定的一批单元的物种与部位交互能跨不同名称保留，备用名称可预测颜色分数的交互。',
        '异花色属选单元和标定斜率，同色属测双重差分，单独记分配正确与定量预报。',RULE,
        dict(bootstrap=4475,random=4440,units=128),layers=[34,40],boundary='B34 MLP product and terminal color masses')
def prior():
    for m in [sent,fresh]:source(m,['questions.json','main_B34.npz','main_base.npz'])
def prod(m):
    return np.load(m.D/'main_B34.npz')['product']
def fitting(q):
    i,j=indices(q);z=f64(prod(fresh)[i])
    g=double(z).reshape(85,2,2,-1).mean(2)
    cross=(g[:,0]*g[:,1]).mean(0)
    rms=(z*z).mean((0,1,2,3))
    rank=lambda x:np.argsort(-x,kind='stable')
    return dict(cross=cross,rms=rms,select=rank(cross)[:128],active=rank(rms)[:128],
       random=np.random.default_rng(4440).permutation(len(cross))[:128],
       mean=z.mean((0,1,2,3)),rank9998=1+np.array([(rank(x)==9998).argmax() for x in (cross,rms)]))
@threadpool_limits.wrap(limits=3)
def run(q,s):
    log=logger(D,900);log('lock',0,2);save(D/'questions.json',q)
    np.savez(D/'locked.npz',**fitting(q));log('locked',1,2)
def compare(train,test,other,f):
    res={};data={}
    for k,flip in [('alias',True),('same',False)]:
        x=train[:,:,0];y=train[:,:,1]
        g=test[:,:,0];tgt=other
        if flip:x=x[:,::-1];g=g[:,::-1]
        a=float((x*y).sum()/max(float((x*x).sum()),1e-15))
        proj=(g*tgt).sum((1,2))
        assign=ci((np.sign(proj)+1)/2,f)
        w=tgt.reshape(85,-1);guess=a*g.reshape(85,-1)
        est=flow.prev.test_forecast(w,guess,np.zeros_like(w),f)
        res[k]=dict(slope=a,assign=assign,pass_assignment=assign[1]>.5,forecast=est)
        data[k]=proj
    return res,data
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    f=fam(q);i,j=indices(q);h=np.load(D/'locked.npz')
    need(q==read(D/'questions.json') and all(np.array_equal(h[k],x) for k,x in fitting(q).items()),'lock')
    report=dict(families=len(set(f)),overlap=len(set(h['select'])&set(h['active'])),rank9998=h['rank9998'].tolist())
    tab=[];stats=[];F=prod(fresh);S=prod(sent)
    for tag,idx in [('color',None),('select',h['select']),('active',h['active']),('random',h['random']),('unit',[9998])]:
        if idx is None:a=natural(fresh);c=natural(sent)
        else:a=f64(F[:,idx]);c=f64(S[:,idx])
        train=double(a[i]).reshape(85,2,2,-1);test=double(a[j]).reshape(85,2,2,-1);other=double(grid(c))
        for frame,tgt in [('changed',other),('original',test[:,:,1])]:
            key=tag+'_'+frame;report[key],raw=compare(train,test,tgt,f)
            for kind,v in report[key].items():
                stats.append(dict(key=key,kind=kind,slope=v['slope'],accuracy=v['assign'][0],R=v['forecast']['R'][0]))
            for k,x in enumerate(f):
                tab.append(dict(key=key,pair=k,family=str(x),genus=q['cases'][4*k]['genus'],
                    alias=float(raw['alias'][k]),same=float(raw['same'][k]),energy=float((tgt[k]**2).sum())))
    return report,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
