"""Match on the held object set, with and without class supervision."""
from p4690_stats import *
methods=['mean','given','direct','shared','joint']
labels=np.arange(96)//12

def simple(tag):
    def tokens(stage):
        data=read(B/f'{tag}_{stage}.json')
        return [r['ids'][r['lo']:r['hi']]for r in data[::6] if not r['plant']]
    ref=tokens('dev');test=tokens('test')
    out={}
    for name,fn in [('token',lambda u,v:len(set(u)&set(v))/len(set(u)|set(v))),
                    ('length',lambda u,v:-abs(len(u)-len(v)))]:
        affinity=np.array([[fn(x,y)for y in ref]for x in test]).reshape(96,8,4).mean(-1)
        best=affinity==affinity.max(1,keepdims=True)
        out[name]=best[np.arange(96),labels]/best.sum(1)
    return out
def predictions(tag):
    archive,z=stage(tag)
    y=center(z['base'][:576]).reshape(96,3,2,11)
    ref=center(np.load(B/(tag[0]+'t')/'arms.npz')['base'][:192]).reshape(8,4,3,2,11).mean(1)
    given=ref[labels].copy()
    given[:,1:]-=given[:,:1]
    pred={};cat=simple(tag)
    for k in levels:
        pred[k]={'given':given}
        for name in ['joint','direct','shared','mean','sim']:
            a=np.stack([archive[f'{k}_{f}_{j}_{name}'] for f in range(3)for j in range(2)],1).reshape(96,3,2,-1)
            if name=='sim':
                cat[str(k)]=(a[:,0].mean(1).argmax(-1)==labels).astype(float)
            else:pred[k][name]=a
    return pred,cat,y,ref,z
def evaluate(tag):
    pred,cat,y,ref,z=predictions(tag)
    data={'category':{},'effect':{},'metrics':{},'flip':{},'byClass':{},'comparisons':{}}
    for name,c in cat.items():
        data['category'][name]=dict(rate=ci(c),gain14=ci(cat['14']-c),classRate=c.reshape(8,12).mean(1).tolist())
    for f in range(3):
        truth=y[:,f]-(y[:,0]if f else 0)
        estimates={name:val[:,f]for name,val in pred[14].items()}
        estimates.update({str(k):pred[k]['joint'][:,f] for k in levels[:-1]})
        if f:estimates['zero']=np.zeros_like(truth)
        risk={key:mse(val-truth)for key,val in estimates.items()}
        data['metrics'][f]={key:dict(mse=ci(v),gainJoint=ci(v-risk['joint']),
                byClass=v.reshape(8,12).mean(1).tolist())for key,v in risk.items()}
        if not f:continue
        comparisons={}
        for key,a in pred[14].items():
            comparisons[key]=flips(y[:,0],y[:,f],a[:,0],a[:,0]+a[:,f])
            comparisons[key+'_trueStart']=flips(y[:,0],y[:,f],y[:,0],y[:,0]+a[:,f])
        data['flip'][f]=comparisons
        val=pred[14]['joint']
        for c,name in enumerate(groups):
            select=labels==c
            data['byClass'].setdefault(name,{})[f]=flips(y[select,0],y[select,f],val[select,0],val[select,0]+val[select,f])
        data['comparisons'][f]={}
        for key in ['mean','given','direct','joint']:
            a=pred[14][key]
            end=a[:,0]+a[:,f]
            order=y[:,f].argsort(-1)
            def gap(x):
                return np.diff(np.take_along_axis(x,order[...,-2:],axis=-1),axis=-1)
            data['comparisons'][f][key]=dict(mae=np.abs(gap(y[:,f])-gap(end)).mean(),
                  startMSE=mse(y[:,0]-a[:,0]).mean(),endMSE=mse(y[:,f]-end).mean())
    for k in [8,14]:
        axis=unit((ref-ref.mean(0))[labels])
        result={}
        for arm in ['remove','half','perm0','perm1','perm2','restore']:
            test=center(z[str(k)+arm]).reshape(y.shape)
            result[arm]=((y-test)*axis).sum(-1).mean((1,2))
        perm=np.mean([result['perm'+str(i)]for i in range(3)],axis=0)
        shift=result['remove']-perm
        data['effect'][k]={key:ci(v)for key,v in result.items()}
        data['effect'][k].update(perm=ci(perm),gain=ci(shift),byClass=shift.reshape(8,12).mean(1).tolist(),classCI=ci(shift,labels))
    write(B/f'{tag}_objects.json',data)
    print(tag,'category',[(k,round(float(v['rate'][0]),3))for k,v in data['category'].items()])
    for k,d in data['metrics'].items():
        print(k,{name:round(float(v['mse'][0]),3)for name,v in d.items()})
    for k,d in data['effect'].items():
        print(k,[(name,np.round(d[name],4).tolist())for name in ['remove','half','perm','gain']])
    for k,d in data['flip'].items():print(k,d['joint'])
if __name__=='__main__':
    for tag in sys.argv[1:]or models:evaluate(tag)
