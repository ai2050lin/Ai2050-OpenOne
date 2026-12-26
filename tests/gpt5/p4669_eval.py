"""P4669 main comparisons. Focus is indexed last in each 2x2 template."""
from p4669_base import *
import sys,csv
tasks=read(B/'tasks.json')
n=len(tasks)
names=np.array([v['name'] for v in tasks])
family=np.array([v['family'] for v in tasks])
masks={}
for kind,role in [('food',0),('plant',2),('latin',2),('common',2),('plant',4),('season',4)]:
    masks[kind+str(role)]=np.array([v['kind']==kind and v['role']==role and v['family']!='null' for v in tasks])
plant=masks['plant2']
def verify(tag):
    path=B/tag[0]
    assert read(path/'plan.json')['seal']==sha(B/'seal.json')
    for k,h in read(path/'done.json').items():assert sha(path/k)==h
    return path
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-24)
def rms(x):
    return float(np.mean(x.astype(float)**2)**.5)
def cosine(x,y):
    return float((x*y).sum()/(np.linalg.norm(x)*np.linalg.norm(y)+1e-30))
def project(x,y):
    return float((x*y).sum()/((y*y).sum()+1e-28))
def ci(v,groups):
    ids=np.unique(groups)
    means=np.array([v[groups==i].mean() for i in ids])
    samples=np.random.default_rng(4669).choice(means,(10000,len(ids))).mean(1)
    return [float(means.mean()),*np.quantile(samples,[.025/6,1-.025/6]).tolist()]
def classify(x):
    # x = task, frame, word order, focus, dimension
    gap=(x[:,:,:,0]-x[:,:,:,1])*.5
    train=gap[plant,0].mean(1).astype(float)
    mean=train.mean(0)
    predictions=(gap[:,1]@mean)>0
    for group in np.unique(family[plant]):
        subset=family[plant]!=group
        idx=plant&(family==group)
        predictions[idx]=(gap[idx,1]@train[subset].mean(0))>0
    return {key:dict(n=int(mask.sum()),paired=ci(predictions[mask].all(1),family[mask]),
                     orders=predictions[mask].mean(0).tolist())for key,mask in masks.items()},predictions
def identity(x):
    # A and B independently, scientific vs common, centered per cohort
    a=x[masks['latin2']].astype(float)
    b=x[masks['common2']].astype(float)
    latin=[t for t,k in zip(tasks,masks['latin2'])if k]
    common=[t for t,k in zip(tasks,masks['common2'])if k]
    assert all(v['identity']==common[i]['identity'] and v['family']==common[i^1]['family'] for i,v in enumerate(latin))
    keep=np.array([latin[i]['truth'][0]==latin[i+1]['truth'][0]for i in range(0,80,2)])
    out={}
    for p,q in [(0,0),(1,1),(0,1),(1,0)]:
        left=unit(a[:,p]-a[:,p].mean(0))
        right=unit(b[:,q]-b[:,q].mean(0))
        same=(left*right).sum(1)
        wrong=(left*right[np.arange(80)^1]).sum(1)
        v=(same-wrong).reshape(40,2).mean(1)
        out[str(p)+str(q)]=dict(same=ci(v[keep],np.arange(keep.sum())),all=ci(v,np.arange(40)))
    return out
def focus(x):
    return ((x[:,:,:,0]-x[:,:,:,1])*.5).mean(2)
def geometry(g):
    data={}
    for key,mask in masks.items():
        v=g[mask]
        f=focus(v)
        order=((v[:,:,0]-v[:,:,1])*.5).mean(2)
        command=(v[:,:,0,0]+v[:,:,1,1]-v[:,:,0,1]-v[:,:,1,0])*.25
        norms=np.array([rms(x)for x in [f,order,command]])
        data[key]=dict(rms=norms.tolist(),energy=(norms**2/np.sum(norms**2)).tolist(),
                       ratio=rms(f)/rms(v),across=cosine(f[:,0],f[:,1]),
                       coherence=rms(f.mean(0))**2/rms(f)**2)
    return data
def split(color):
    return color[...,:11]-color[...,:11].mean(-1,keepdims=True)
def behavior(raw,idx):
    arms=['natural','swap','mid','joint','matchedActive','matchedBroad','shuffle0','shuffle1','shuffle2','full']
    out={}
    for key,mask in masks.items():
        row={}
        for j in range(2):
            indices=[i for i in np.where(mask)[0]if tasks[i]['truth'][j+(2 if key.endswith('4')else 0)] is not None]
            if not indices:continue
            gold=np.array([tasks[i]['truth'][j+(2 if key.endswith('4')else 0)]for i in indices])
            sl=(slice(11,13)if j==0 else slice(13,17))if key.endswith('4')else slice(11)
            null=next(i for i,v in enumerate(tasks)if v['family']=='null' and v['role']==tasks[indices[0]]['role'] and
                      (v['kind']=='season')==(key=='season4'))
            def correct(name):
                return raw[idx[name],indices,:,:,j,sl].argmax(-1)==gold[:,None,None]
            good=correct('natural')
            mid=correct('mid')
            prior=raw[idx['natural'],null,:,:,j,sl].argmax(-1)==gold[:,None,None]
            result=dict(n=len(gold)*4,correct=int(good.sum()),prior=int(prior.sum()),
                        lost=int((good&~mid).sum()),flip=int((good&~correct('swap')).sum()))
            for arm in arms[3:]:
                v=correct(arm)
                result[arm]=[int((good&~mid&v).sum()),int((good&mid&~v).sum())]
            row[str(j)]=result
        out[key]=row
    return out
def analyze(tag):
    path=verify(tag)
    saved=np.load(path/'scores.npz')
    result=dict(audit=read(path/'audit.json'),at={},formation={},facts={})
    idx={name:i for i,name in enumerate(saved['names'].tolist())}
    trail=[]
    with np.load(path/'formation.npz') as doc:
        axes=doc['axes']
        parts=doc['parts']
        assert np.max(abs(axes[1:]-axes[:-1]-parts.sum(1)))<1e-5
        target=axes[-1,plant]
        result['terminal']=project(axes[0,plant],target)
        for i,k in enumerate(range(39,19,-1)):
            direction=axes[i,plant]
            item=dict(layer=k,rms=rms(direction),share=project(direction,target),cos=cosine(direction,target))
            if k>20:
                item.update(attn=project(parts[i,0,plant],target),mlp=project(parts[i,1,plant],target))
            result['formation'][k]=item
        for k in [20,28,34,39]:
            g=np.load(path/f'gradient{k}.npy').reshape(n,2,2,2,-1)
            assert abs(focus(g)-axes[39-k]).max()<1e-6
            row=dict(geometry=geometry(g),identity=identity(focus(g)))
            row['raw'],pred=classify(g)
            row['unit'],_=classify(unit(g))
            trail.append(pred)
            result['at'][k]=row
            if k==39:continue
            scores=saved[f'b{k}'].astype(float).reshape(len(idx),n,2,2,2,17)
            result['facts'][k]=behavior(scores,idx)
            finite=(scores[idx['plus']]-scores[idx['minus']])*.5
            fd=(finite[...,8]-finite[...,4]).ravel()
            ref=doc[str(k)]
            row['probe']=[cosine(ref,fd),rms(fd-ref)/rms(ref),rms(ref)]
            y=split(scores)
            y0=y[idx['natural']]
            mismatch=y[idx['swap']]
            neutral=y[idx['mid']]
            controls=['joint','broad','active','matchedActive','matchedBroad','shuffle0','shuffle1','shuffle2']+[f'role{j}' for j in range(5)]
            row['rescue']={}
            for key,mask in masks.items():
                original=focus(y0[mask])
                state=(original-focus(mismatch[mask]))*.5
                rest=original-state
                loss=y0[mask]-neutral[mask]
                recover={}
                for name in controls:
                    inc=y[idx[name],mask]-neutral[mask]
                    recover[name]=[project(inc,loss),1-rms(loss-inc)**2/rms(loss)**2,rms(inc)]
                per=lambda a:((a*loss).sum((1,2,3,4))/((loss*loss).sum((1,2,3,4))+1e-22))
                advantage=per(y[idx['joint'],mask]-np.mean([y[idx[f'shuffle{j}'],mask]for j in range(3)],axis=0))
                row['rescue'][key]=dict(state=project(state,original),reading=project(rest,original),
                     total=rms(original),mid=project(focus(neutral[mask]),original),recover=recover,adv=ci(advantage,family[mask]))
            action=np.concatenate([y[idx[name]]-neutral for name in controls[-5:]+['broad','active']],-1)
            row['groups']=identity(focus(action))
            row['groupFocus'],_=classify(action)
    write(B/(tag+'_summary.json'),result)
    with (B/(tag+'_items.csv')).open('w',encoding='utf-8-sig',newline='')as f:
        writer=csv.writer(f)
        writer.writerow(['item','kind','pair','family']+[f'B{k}_order{r}'for k in [20,28,34,39]for r in [0,1]])
        for i,v in enumerate(tasks):
            writer.writerow([names[i],v['kind'],v['role'],family[i],*np.stack(trail)[:,i].astype(int).ravel()])
if __name__=='__main__':
    check_write(B,1<<27)
    for tag in sys.argv[1:]:analyze(tag)
