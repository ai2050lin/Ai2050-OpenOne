from p4663_panel import B,read,write,sha,check_write,src,old
import numpy as np
import sys,csv

design=read(B/'design.json')
items=design['items']
indices=design['targets']
target=np.array([items[i]['index'] for i in indices])
gold=np.array([items[i]['gold'] for i in indices])
groups=np.array([items[i]['group'] for i in indices])
cats=np.unique(groups)
weights=(groups[None,:]==cats[:,None]).astype(float)
rng=np.random.default_rng(4663)
boot=rng.multinomial(len(cats),np.full(len(cats),1/len(cats)),5000)@weights
boot/=boot.sum(1,keepdims=True)

def stat(x):
    estimates=boot@x
    return [float(x.mean()),*np.percentile(estimates,[2.5,97.5]).tolist()]

def frame(x):
    return np.asarray(x).reshape(2,2,38)

def norm(x):
    return np.linalg.norm(x,axis=-1)

def evaluate(tag,folder):
    d=B/folder
    check_write(B,1<<29)
    for k,h in read(d/'done.json').items():assert sha(d/k)==h,k
    seal=B/'qwen_version/seal.json.txt' if tag=='qwen' else B/'seal.json'
    assert sha(seal)==read(d/'plan.json')['seal']
    def load(k):return np.load(d/(k+'.npy'),mmap_mode='r')
    info=read(d/'chosen.json')
    scores=np.load(d/'scores.npz')
    wr=np.load(d/'writes.npz')
    base=scores['natural'].astype(float).reshape(2,3,331,11)[:,1:][:,:,target].reshape(-1,11)
    truth=np.tile(gold,4)
    ix=np.arange(len(base))
    ok=base.argmax(-1)==truth
    def gap(y):return y[ix,truth,None]-y
    def lead(y):
        a=gap(y)
        a[ix,truth]=np.inf
        return a.min(-1)
    natural=wr['natural'].astype(float)
    ref=wr['reference_all'].reshape(2,3,331,-1)[:,1:].astype(float)
    centered=natural-ref.mean(2)[:,:,None].repeat(38,axis=2).reshape(natural.shape)
    diff={}
    detail={}
    accuracy=frame(ok)
    for k in scores.files:
        if k=='natural':continue
        z=scores[k].astype(float)
        residual=wr[k].astype(float)-natural
        assert np.isfinite(z).all() and np.isfinite(residual).all()
        diff[k]=dict(write=frame(norm(residual)/norm(centered).clip(1e-12)),
                     margin=frame(norm(gap(z-base))/np.sqrt(10)),
                     loss=frame(lead(base)-lead(z)),flip=frame(z.argmax(-1)!=base.argmax(-1)))
    for start in ['B0','B8','B13']:
        for a in ['same','other']:
            keys=[start+'_'+a+'_'+s for s in ['K','V','KV']]
            k,v,both=keys
            for label,values in [('score',scores),('write',wr)]:
                def delta(name):
                    if label=='write':return values[name].astype(float)-natural
                    return gap(values[name].astype(float)-base)
                joint=norm(delta(both)-delta(k)-delta(v))
                total=norm(delta(both))
                detail[start+'_'+a+'_'+label]=float(np.linalg.norm(frame(joint)[:,1])/np.linalg.norm(frame(total)[:,1]))
    pairs=[('head','headControl'),('product','productControl'),('joint','jointControl'),
           ('other','same'),('gateOther','gateSame'),('upOther','upSame'),('joint','same'),('joint','other'),
           ('joint','headSame'),('joint','productSame')]
    for k in ['B0','B8','B13']:
        for m in ['K','V','KV']:pairs.append((k+'_other_'+m,k+'_same_'+m))
    out={}
    for j,f in enumerate(['typical','usual']):
        arms={}
        for k,v in diff.items():
            arms[k]={}
            for label,data in v.items():
                vals=data[:,j]
                arms[k][label]=dict(mean=float(vals.mean()),english=float(vals[0].mean()),
                    chinese=float(vals[1].mean()),correct=float(vals[accuracy[:,j]].mean()))
        comparisons={}
        for a,b in pairs:
            comparisons[a+'-'+b]={}
            for label in ['write','margin','loss']:
                x=diff[a][label][:,j]-diff[b][label][:,j]
                comparisons[a+'-'+b][label]=dict(all=stat(x.mean(0)),correct=float(x[accuracy[:,j]].mean()),
                    languages=x.mean(-1).tolist(),positive=int((x.mean(0).reshape(-1,2).mean(1)>0).sum()))
        out[f]=dict(arms=arms,contrasts=comparisons,correct=accuracy[:,j].sum(1).tolist())
    np.savez_compressed(B/(tag+'_metrics.npz'),**{k+'_'+m:v for k,a in diff.items()for m,v in a.items()})
    measures=['state','qk','head','att','gate','up','product','mlp','total']
    atlas={}
    for m in measures:
        for scaling in ['raw','center']:
            z=load(m+'_'+scaling)
            atlas[m+'_'+scaling]=z.mean(-1).tolist()
    prior=np.load(old/'maps.npz')[tag]
    errors=[]
    for coef,method in enumerate(['center','raw']):
        for language in [0,1]:
            for prompt in (0,1):
                matrix=prior[coef,language,prompt,5]
                measured=np.array([matrix[i,i^1]-matrix[i,design['controls'][str(i)]].mean() for i in indices])
                error=max(abs(load('total_'+method)[13,1,language*3+prompt]-measured))
                errors.append(float(error))
    assert max(errors)<.001,errors
    parts={}
    for mx in ['head','product']:
        z=load(mx+'_signed')
        assert np.isfinite(z).all()
        mean=z.mean(-2,dtype=float)
        np.save(B/(tag+'_'+mx+'_profile.npy'),mean)
        select=info[mx]['chosen']
        control=info[mx]['control']
        total=mean.sum(-1)
        a=mean[13,1,[2,5]].mean(0)
        parts[mx]=dict(total=total.tolist(),selected=mean[:,:,:,select].sum(-1)[13].tolist(),
                         matched=mean[:,:,:,control].sum(-1)[13].tolist(),
                         top=[[int(i),float(a[i])] for i in a.argsort()[::-1][:10]],
                         negative=[[int(i),float(a[i])] for i in a.argsort()[:5]],
                         selection=select[:10],overlap_top=int(len(set(a.argsort()[::-1][:len(select)]) & set(select))))
    peak=float(load('piece_peak').max())
    assert peak<65504
    out['audit']=dict(old_D=max(errors),head_error=float(load('attention_error').max()),
                      sum_error=float(load('sum_error').max()),peak=peak,replay=read(d/'replay.json'),
                      self_score=float(abs(base-scores['self']).max()),self_write=float(abs(natural-wr['self']).max()))
    out.update(interaction=detail,parts=parts,atlas=atlas)
    write(B/(tag+'_report.json'),out)
    print(tag,out['audit'],out['usual']['correct'])
    for k in ['head','product']:
        q=parts[k]
        print(k,q['selection'][:5],q['top'][:3],np.round(np.array(q['total'])[13,1],3))
    for k,v in out['usual']['contrasts'].items():
        print(k,*[np.round(v[x]['all'],4) for x in ['write','margin']])
if __name__=='__main__':evaluate(*sys.argv[1:3])
