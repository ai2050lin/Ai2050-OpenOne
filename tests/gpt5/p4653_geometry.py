"""Within-reference-colour retrieval. Permute both aliases together to test paired top1 under the null."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
from p4653_select import *
import csv
def csvfile(fname,rows):
    with (B/fname).open('w',encoding='utf-8-sig',newline='')as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def normalized(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def bootstrap(x,g):
    if not len(x):return None
    _,i=np.unique(g,return_inverse=True)
    v=np.bincount(i,x)/np.bincount(i)
    draws=np.random.default_rng(4653).choice(v,(5000,len(v))).mean(1)
    return np.round([v.mean(),*np.percentile(draws,[2.5,97.5])],6).tolist()
def geometry(tag):
    check_write(B,20<<20)
    q=read(B/'qualification.json');items=q['items'];rr=read(B/(tag+'.json'))
    group=np.array([o['gold']for o in items]);ok=np.array([o['full']and o['clean']for o in items])
    ix=np.where(ok&(np.bincount(group[ok],minlength=11)[group]>1))[0]
    same=group[ix,None]==group[None,ix];num=same.sum(-1)
    idx=np.arange(len(ix))
    rng=np.random.default_rng(4653)
    perm=np.empty((5000,len(ix)),int)
    for c in np.unique(group[ix]):
        k=idx[group[ix]==c]
        perm[:,k]=rng.permuted(np.tile(k,(5000,1)),axis=1)
    raw=[];summary={}
    def report(key,sim):
        # break exact ties by fractional credit, including identical final-token embeddings
        score=np.where(same[:,None,:],sim,-np.inf)
        win=score==score.max(-1,keepdims=True)
        credit=win/win.sum(-1,keepdims=True)
        value=credit[idx,:,idx]
        nul=credit[idx[None,:],:,perm].mean((1,2))
        assert abs(nul.mean()-(1/num).mean())<.012
        summary[key]=dict(accuracy=float(value.mean()),zh=float(value[:,0].mean()),es=float(value[:,1].mean()),p=float((1+np.sum(nul>=value.mean()-1e-9))/5001))
        for i,j in enumerate(ix):
            for l in range(2):
                raw.append(dict(item=items[j]['names'][0],layer=key,query=['zh','es'][l],choices=num[i],credit=value[i,l],nearest=items[ix[np.argmax(score[i,l])]]['names'][0] if win[i,l].sum()==1 else 'tie',cosTrue=sim[i,l,i]))
        return value,nul
    lengths=np.array([o['end']-o['start'] for o in rr[:-2]]).reshape(-1,3,2)[ix,:,0]
    report('length',-abs(lengths[:,1:,None]-lengths[None,None,:,0]))
    joint={}
    for layer in [0,1,4,8,14,20]:
        x=np.load(root(tag)/('h%d.npy'%layer))[:-2].reshape(len(items),3,2,2,-1).astype('d')
        for j,role in enumerate(['name','last']):
            for frame in [0,1]:
                v=x[:,:,frame,j]
                if layer==0 and j==1:v=np.zeros_like(v)
                v=normalized(v-v.mean(0,keepdims=True))[ix]
                key=role+str(layer)+'_'+str(frame)
                joint[key]=report(key,v[:,1:]@v[:,0].T)
    for frame in range(2):
        a,b=joint['name8_'+str(frame)];c,d=joint['name0_'+str(frame)]
        summary['gap'+str(frame)]=dict(delta=float((a-c).mean()),p=float((1+np.sum((b-d)>=(a-c).mean()-1e-9))/5001))
    csvfile(tag+'_retrieval.csv',raw)
    out=dict(n=len(ix),index=ix.tolist(),chance=float((1/num).mean()),results=summary)
    write(B/(tag+'_geometry.json'),out)
    print(tag,len(ix),out['chance'],[(k,round(v['accuracy'],3)) for k,v in summary.items() if '_0' in k],summary['gap0'])
if __name__=='__main__':
    for tag in tags:geometry(tag)
