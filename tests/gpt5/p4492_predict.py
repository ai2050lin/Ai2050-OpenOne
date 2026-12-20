"""Receiver-conditioned fixed input. Leave a family out of card fitting for BOTH forms."""
from p4492_base import *
ROOT=BASE/'predict';D=ROOT/'local';PF=ROOT/'preflight.json'
KEY='tensor';VS=['name','slopes','add','joint15','word','z','unit','query']
def prior():prior92()
def design():
    return plan92(__file__,'predict','固定物名读入量后，用接收位置的天然斜率预报颜色效应',
     '固定同名花果读入量，接收侧斜率与读入量的乘积核可逐题预报花果效应及同属差异。',
     'P4491 devNoPart，P4487 冻结斜率组，隔科旧卡拟合，两问法测试。对照词形、物名、前缀、查询、自然乘积、单元及加法。',
     'Input is fixed D from same name prefix using development weights by length only, identical for flower and fruit. '
     'Natural recipient features only, no intervened values or companion prompts. Kernel ridge .25 per part, '
     'center and row-normalize by training sample only. Primary equal kernel mean of name D, derivatives '
     'of B31-33 64 slope units per block and tensor product. Compare to D, slopes, additive, '
     'hs15 after part, spelling, natural z, B34 unit 9998 g/u/z and Q. Additional native states descriptive. '
     'Labels: self minus fixed removal y from P4491 in BF16 and FP32 tail separately. '
     'Require R>.10 gain>=.05 lower>0 over all controls on record, flower vs fruit, genus interaction '
     'both frames and precisions. Freeze first. Also transfer predicted response as alias similarity over '
     '170 competitors in both directions and both frames. Same exposed panel, 4000 family bootstrap '
     'seed4475 fixed fits. No new blind material. CPU 900s 72MiB.',
     dict(primary=KEY,controls=VS))
def tensors(q):
    a=fixed(q);feats={'name':a,'word':al.oldp.words(q['cases'])[DEV:],
       'joint15':forecast.states(15)[DEV:,1],'joint28':forecast.states(28)[DEV:,1],
       'query':np.hstack([packet(l,q)[6][DEV:,0] for l in HEAD])}
    for k in ['slopes','z','active','unit']:
        arrays=[]
        for l in ([34] if k=='unit' else [31,32,33]):
            d=np.load(field.D/f'unit{l}.npz')
            ix=np.searchsorted(d['ix'],[9998] if k=='unit' else d['ids'][int(k=='active')])
            g,u,z=[f64(d[v][DEV:][:,ix]) for v in 'guz']
            s=1/(1+np.exp(-g))
            arrays+=([g,u,z] if k=='unit' else [z] if k=='z' else [u*s*(1+g*(1-s)),g*s])
        feats[k]=np.hstack(arrays)
    for l in [31,33]:feats[f'x{l}']=f64(np.load(field.D/f'x{l}.npy')[DEV:])
    return feats
def fit(q,log):
    features=tensors(q)
    t=np.hstack([theta(k) for k in ['native','tail32']])
    families=np.tile(np.repeat(fam(q),8),2)
    preds={}
    for p in [0,1]:
        ids=np.where(np.arange(2*HOLD)//4%2==p)[0]
        # For each fold form test x train kernels, centered on card training rows.
        n=HOLD//2
        full={k:x[ids]@x[ids[:n]].T for k,x in features.items()}
        norm={k:(x[ids]**2).sum(1) for k,x in features.items()}
        for h0,label in enumerate(np.unique(families)):
            a=np.where(families[ids[:n]]!=label)[0];b0=np.where(families[ids]==label)[0]
            rows=np.r_[a,b0];m=len(a);K={}
            for k,v in full.items():
                M=v[np.ix_(rows,a)];mu=M.mean(1)
                d=np.sqrt(np.maximum(norm[k][rows]-2*mu+mu[:m].mean(),1e-12))
                K[k]=(M-mu[:,None]-mu[:m][None]+mu[:m].mean())/d[:,None]/d[:m]
            A=K['name'];B=K['slopes']
            K.update(add=(A+B)/2,tensor=(A+B+A*B)/3)
            y=t[ids[a]];mean=y.mean(0)
            need(max(ids[a])<680 and not set(families[ids[a]])&set(families[ids[b0]]),'exposure')
            for k,w in K.items():
                if k not in preds:preds[k]=np.zeros_like(t)
                coef=np.linalg.solve(w[:m]+np.eye(m)*.25,y-mean)
                preds[k][ids[b0]]=mean+w[m:]@coef
            if h0%12==0:log('fold',p*44+h0+1,88)
    return preds
def run(q,s):save(D/'source.json',dict(grid=digest(q),parent=REF92))
def reciprocal(y):
    a=datasets(y)
    hit=np.ones(170,bool)
    for x in np.split(a,2):
        z=pair.unit(x);S=z[::2]@z[1::2].T
        hit&=bothways(S)[0]>1e-12
    return int(hit.sum())
@threadpool_limits.wrap(limits=2)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    log('start',0,88)
    rows=cases92(q);f=fam(q)
    pred=fit(q,log)
    if first:np.savez(D/'pred.npz',**pred)
    x=np.load(D/'pred.npz')
    need(all(np.allclose(x[k],v,atol=1e-8,rtol=1e-8) for k,v in pred.items()),'pred')
    out={};tab=[];summary=[]
    for j,key in enumerate(['native','tail32']):
        y=theta(key)
        guesses={k:v[:,11*j:11*j+11] for k,v in pred.items()}
        report=out[key]=dict(actual_reciprocal=reciprocal(y))
        for i,frame in enumerate(FRAMES):
            sl=rowslice(i);r=report[frame]={};ref=y[sl];main=guesses[KEY][sl]
            for k,u in guesses.items():
                z=metrics(ref,u[sl],ref*0,f)
                val=r[k]={s0:v['R'] for s0,v in z.items()}
                summary.append(dict(frame=frame,mode=key,method=k,**{s0:v[0] for s0,v in val.items()},mutual=reciprocal(u)))
            r['controls']={k:metrics(ref,main,guesses[k][sl],f) for k in VS}
            r['passed']=all(v['passed'] for c in r['controls'].values() for v in c.values())
        for j0,row in enumerate(rows):
            tab.append(dict(case=row['case_id'],mode=key,noun=row['noun'],part=row['field'],
                  norm=float(np.linalg.norm(y[j0])),**{k:float(np.linalg.norm(y[j0]-v[j0])) for k,v in guesses.items()}))
    log('done',88,88)
    return out,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
