"""Held object bootstrap. Drops are oriented toward the city label in both classes."""
from p4770_panel import *
from functools import lru_cache
import csv
M=R/'main'
doc=read(R/'llama.json');rows=read(R/'rows.json');rr=rows[640:]
obj,cls,form,rev,swap,flip=[np.array([r[k]for r in rr])for k in ['obj','category','form','rev','swap','flip']]
ids=np.arange(len(rr));options=np.array(doc['cols'])[:,0]
target=np.array([options[doc['words'].index(q['answer'])] for q in rr])
city,co=[np.array([doc['words'].index(q['options'][k]) for q in rr])for k in [0,1]]
@lru_cache(None)
def resample(n):
    return np.random.default_rng(4770).multinomial(n,[1/n]*n,4000)/n
def ci(x,i):
    if not len(i):return None
    _,b=np.unique(obj[i],return_inverse=True)
    mu=np.bincount(b,weights=x[i])/np.bincount(b)
    return [float(mu.mean()),*np.percentile(resample(len(mu))@mu,[2.5,97.5]).tolist()]
def setup():
    global lock,arms,ix,a,keep,prefix,reached,groups,hit,y,m,d,win,z,at,readout,pr
    lock=read(M/'lock.json');arms=lock['arms'];ix=arms.index
    pack=[]
    for j in range(640,3840,640):
        with np.load(M/f'part{j}.npz') as raw:
            pack.append({k:raw[k] for k in raw.files if not k.startswith('vectors')})
    a={k:np.concatenate([q[k]for q in pack],axis=1 if k=='branchZ'else 0)for k in pack[0]if k not in ['err','units','changed','direct','maxerr','legacy']}
    z=a['branchZ'].transpose(1,0,2);at=[pack[0]['units'].tolist().index(k)for k in G8]
    keep=np.concatenate([~np.isin(np.arange(640),q['changed'])for q in pack])
    prefix=a['prefix_ids'][:,0].reshape(-1,3)
    reached=form!='legacy';reached[form=='legacy']=(prefix==[220,16,13]).all(1)
    groups={'legacy':(form=='legacy'),'natural':(form=='legacy')&reached,'plain':form=='plain','alias':form=='alias',
            'AB':(form=='code')&(flip==0),'BA':(form=='code')&(flip==1),'coded':form=='code'}
    y=a['option'];win=a['ids'][:,:,0];hit=win==target[:,None]
    m=y[ids,:,city]-y[ids,:,co]
    d=m[:,0:1]-m
    readout=pack[0]['direct']
    pr=a['proj']/a['preRMS'][:,None]
    assert all(np.allclose(q['direct'],readout)for q in pack)
    assert np.max(abs(pr.sum(1)-np.c_[a['gate'],a['up']]))<.01
def evaluate(i):
    q=ix('off');p=ix('ctrl');u=ix('union');r=ix('back')
    res=dict(n=len(i),objects=len(set(obj[i].tolist())),baseline=ci(m[:,0],i),legacyCase=ci(np.logaddexp(y[:,0,0],y[:,0,6])-np.logaddexp(y[:,0,1],y[:,0,7])-np.logaddexp(y[:,q,0],y[:,q,6])+np.logaddexp(y[:,q,1],y[:,q,7]),i),
        effect={k:ci(d[:,j],i)for j,k in enumerate(arms)},controlDiff=ci(d[:,q]-d[:,p],i),restore=ci(m[:,r]-m[:,u],i),
        nCorrect={k:int(hit[i,j].sum())for j,k in enumerate(arms)},flips={k:int((win[i,j]!=win[i,0]).sum())for j,k in enumerate(arms)},
        damaged=int((hit[i,0]&~hit[i,q]).sum()),improved=int((~hit[i,0]&hit[i,q]).sum()),saved=int((hit[i,0]&~hit[i,u]&hit[i,r]).sum()),
        lost=int((hit[i,0]&hit[i,u]&~hit[i,r]).sum()),rawTokenChange=(y[i,0]-y[i,q]).mean(0).tolist(),upstream={})
    zz=z[:,:,at]
    err=abs(d)
    for k in ['name','choice','both']:
        j=ix(k);v=ix(k+'Rescue');c=ix(k+'Match')
        move=np.linalg.norm(zz[:,j]-zz[:,0],axis=1)
        res['upstream'][k]=dict(move=ci(move,i),vsPeer=ci(move-np.linalg.norm(zz[:,ix(k+'Peer')]-zz[:,0],axis=1),i)if k!='both'else None,
            reduction=ci(err[:,j]-err[:,v],i),vsCtrl=ci(err[:,c]-err[:,v],i),
            netSaved=int((win[i,j]!=win[i,0]).sum()-(win[i,v]!=win[i,0]).sum()))
    return res
def analysis():
    setup();out={}
    for group,g in groups.items():
        out[group]={}
        for cat in [0,1]:
            i=ids[keep&g&(cls==cat)];e=out[group][['city','country'][cat]]=evaluate(i)
            print(group,cat,e['n'],e['objects'],[e['nCorrect'][k] for k in ['clean','off','ctrl','union','back']],np.round(e['effect']['off'],4),np.round(e['controlDiff'],4),np.round(e['restore'],4))
    for cat in [0,1]:
        i=ids[keep&groups['AB']&(cls==cat)]
        j=np.where((i%2)==0,i+1,i-1)
        assert (flip[j]==1).all()and (obj[j]==obj[i]).all()and (rev[j]==rev[i]).all()and (swap[j]==swap[i]).all()
        q=ix('off')
        out['coded'][str(cat)]=dict(pairs=len(i),both=int((hit[i,0]&hit[j,0]).sum()),bothOff=int((hit[i,q]&hit[j,q]).sum()),
           fixedA=ci(d[:,q]*(1-2*flip),ids[keep&groups['coded']&(cls==cat)]))
    write(R/'summary.json',out)
if __name__=='__main__':analysis()
