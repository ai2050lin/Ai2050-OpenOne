"""Frozen family-out prediction of later changes using only one name at a time."""
from p4570_analyze import *
from p4569_reuse import decode
dst=ROOT70/'forecast'
def specs():
    return dict(code=sha(Path(__file__)),source=H69,method='Old families. Predict the actual change in centered 11-vector (KV minus E) at B8-19, also V-E and K-E. Same-register per form/focus ridge, alpha=1, unit vectors centered on training fold. No true donor or color input. Compare vs training mean, unit mean embedding, hs8 last, full name, prior without last, simple token count+token identity, orthography. Report paired family 95% pointwise and both forms. Increment requires positive lower bound vs embedding and last in each form. Auxiliary contrast flower focus minus leaf focus uses paired forecasts, no re-fit. No independent validation claim.')
def run(tag):
    check_write(ROOT70,64*2**20)
    if tag=='freeze':
        dst.mkdir()
        save(dst/'plan.json',dict(start=clock(),**specs()))
        return
    plan=jsonread(dst/'plan.json');plan.pop('start');need(plan==specs(),'changed')
    d,z,state=load(tag)
    y=z['score'][:,[20,19,18],:11].astype(float)-z['score'][:,1:2,:11].astype(float)
    y=(y-y.mean(-1,keepdims=True)).reshape(334,4,3,11)
    for fam in np.unique(family):need(len(set(fold[family==fam]))==1,'family leakage')
    def gram(x):
        z=unit(x.astype(float)).reshape(334,4,-1).transpose(1,0,2)
        return z@z.transpose(0,2,1)
    def get(path):
        check(path,jsonread(path.parent/'index.json')['files'][path.name])
        return np.load(path,mmap_mode='r')
    whole=state[:,0].astype(float)
    last=decode(get(B/'early/local/state8.npy')[np.arange(1336),0,z['lens']+17])
    token=[row['ids'][18:row['pos'][5]+1]for row in inputs]
    def bag(items):
        from collections import Counter
        vocab={v:j for j,v in enumerate(sorted(set().union(*items)))}
        x=np.zeros((1336,len(vocab)))
        for row,ls in zip(x,items):
            for v,n in Counter(ls).items():row[vocab[v]]=n
        return gram(x)
    text=[s['names'][j//2].lower()for s in a for j in range(4)]
    kernels={'mean':np.zeros((4,334,334)),'letters':bag([[s[j:j+2]for j in range(len(s)-1)]for s in text]),
        'tokens':(bag(token)+bag([[len(s)]for s in token]))/2,'embedding':gram(get(OLD/'capture/local/embedding.npy')[:1336]),
        'last':gram(last),'prior':gram(whole-last),'whole':gram(whole)}
    preds={}
    for key,K in kernels.items():
        pred=np.full_like(y,np.nan)
        for j in range(4):
            for f in np.unique(fold):
                tr=fold!=f;te=~tr
                raw=K[j][:,tr];raw=raw-raw[tr].mean(0)
                raw-=raw.mean(1,keepdims=True)
                train=y[tr,j].reshape(tr.sum(),-1)
                mu=train.mean(0)
                w=np.linalg.solve(raw[tr]+np.eye(tr.sum()),train-mu)
                pred[te,j]=(mu+raw[te]@w).reshape(te.sum(),3,11)
        need(np.isfinite(pred).all(),'prediction')
        preds[key]=pred
    np.savez(dst/'forecast.npz',truth=y,**preds)
    rows=[]
    for typ in ('direct','focusDifference'):
        errors={}
        for name,v in preds.items():
            e=v-y
            if typ!='direct':e=e[:,::2]-e[:,1::2]
            errors[name]=(e*e).sum(-1)
        for form,sl in [('both',slice(None)),('taxon',slice(None,e.shape[1]//2)),('alternate',slice(e.shape[1]//2,None))]:
            avg,boot=weights(tuple(range(334)));wt=np.vstack((avg,boot))
            m={key:wt@v[:,sl].mean(1)for key,v in errors.items()}
            for key in m:
                for base in (['mean'] if key!='whole' else list(m)[:-1]):
                    r=1-m[key]/m[base]
                    for j,arm in enumerate(['KV','V','K']):
                        lo,hi=np.quantile(r[1:,j],[.025,.975])
                        rows.append(dict(type=typ,form=form,target=arm,feature=key,baseline=base,R=r[0,j],lo=lo,hi=hi))
    with (dst/'stats.csv').open('w',newline='',encoding='utf8')as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print('forecast',len(rows),len(set(fold)),sha(dst/'stats.csv'))
if __name__=='__main__':run(sys.argv[-1])
