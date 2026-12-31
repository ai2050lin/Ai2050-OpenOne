from p4767_predict import *
from functools import lru_cache
import csv
root=R/'main'
d=read(R/'llama.json')
rows,seq,order=design(d);rr=rows[D:]
n=len(rr);allidx=np.arange(n)
lang,task,nl,frame,obj=[np.array([r[k]for r in rr])for k in ['lang','task','nl','frame','concept']]
c=dict(np.load(root/'cause.npz'));v=dict(np.load(root/'held.npz'));pred=dict(np.load(root/'prediction.npz'))
def ci(x,i=allidx):
    if not len(i):return None
    _,inv=np.unique(obj[i],return_inverse=True)
    z=np.bincount(inv,weights=np.asarray(x,dtype=float)[i])/np.bincount(inv)
    return [float(z.mean()),*np.percentile(boot(len(z))@z,[2.5,97.5]).tolist()]
@lru_cache(12)
def boot(k):return np.random.default_rng(4767).multinomial(k,[1/k]*k,size=4000)/k
def split():
    yield 'all',allidx
    for k in range(2):
        yield 'frame'+str(k),allidx[frame==k]
        yield 'nl'+str(k),allidx[nl==k]
    for l in range(3):
        for a in range(2):
            for b in range(2):yield LANG[l]+str(a)+str(b),allidx[(lang==l)&(task==a)&(nl==b)]
def panel(i):
    rec={}
    for a,k in enumerate(arms):
        x=c['gap'][:,a]-c['gap'][:,0];pick=c['ids'][:,a,0];clean=c['ids'][:,0,0]
        rec[k]=dict(n=len(i),space=int((pick[i]==220).sum()),flip=int((pick[i]!=clean[i]).sum()),delta=ci(x,i),absolute=ci(abs(x),i),
         negative=(c['applied'][i,a]<0).sum(0).tolist(),mean=c['applied'][i,a].mean(0).tolist(),signChange=((c['z'][i,a]*c['z'][i,0])<0).sum(0).tolist(),
         trueSpaceGain=int(((clean[i]!=220)&(pick[i]==220)).sum()),spaceLoss=int(((clean[i]==220)&(pick[i]!=220)).sum()))
    return rec
def compare(i):
    a=c['gap'].astype(float);ix=arms.index
    g=lambda k:a[:,ix(k)]-a[:,0];e=lambda k:abs(g(k))
    vals={k+'-'+b:ci(g(k)-g(b),i)for k,b in [('off','control'),('head','peer'),('head','energy'),('mlp','mlpPeer')]}
    vals.update({'abs_'+k+'-'+b:ci(e(k)-e(b),i)for k,b in [('joint','both'),('up','both'),('gate','both'),('mean','hs14'),('emb','hs14'),('off','hs14'),('joint','predicted'),('head','headRestore'),('mlp','mlpRestore')]})
    for k,b in [('off','mean'),('off','hs14'),('joint','both'),('joint','predicted')]:
        y=c['ids'][:,:,0];base=y[i,0];a1=y[i,ix(k)]==base;a2=y[i,ix(b)]==base
        vals[k+'To'+b]=dict(damaged=int((~a1).sum()),recovered=int((~a1&a2).sum()),newLoss=int((a1&~a2).sum()))
    return vals
def centered(x):
    y=x.copy()
    for group in range(24):
        j=(frame*12+lang*4+task*2+nl)==group
        y[j]-=y[j].mean(0)
    return y
def forecast(i):
    r={};loss={};ref=v['z'];gap=v['gap'];out=pred['pred']
    for p,k in enumerate(['lex','emb','hs8','hs14','mean']):
        if k=='mean':a=np.tile(pred['mean'],(n,1));top=np.full(n,-1)
        else:a=out[p];top=pred['winner'][p]
        z=a[:,4:6];g=a[:,6];cz=centered(z);cg=centered(g)
        stats=r[k]=dict(sign=[],winner=int((top[i]==v['ids'][i,0]).sum())if k!='mean'else None,n=len(i),
          spaceTP=int(((g[i]>0)&(gap[i]>0)).sum()),spaceFP=int(((g[i]>0)&(gap[i]<=0)).sum()),spaceFN=int(((g[i]<=0)&(gap[i]>0)).sum()))
        for j in [0,1]:
            true=ref[i,j]<0;y=z[i,j]<0
            stats['sign'].append(dict(neg=int(true.sum()),tp=int((y&true).sum()),tn=int((~y&~true).sum()),bacc=float((y[true].mean()+(~y[~true]).mean())/2)if min(true.sum(),(~true).sum())>=20 else None))
        loss[k]=dict(z=abs(z-ref).mean(1),gap=abs(g-gap),withinZ=abs(cz-centered(ref)).mean(1),withinGap=abs(cg-centered(gap)),gate=abs(a[:,:2]-v['gate']).mean(1),up=abs(a[:,2:4]-v['up']).mean(1))
        for label,q in loss[k].items():stats[label]=ci(q,i)
    r['advantage']={k:{label:ci(loss[k][label]-loss['hs14'][label],i)for label in loss[k]}for k in ['lex','emb','hs8','mean']}
    return r
def decode():
    a=read(R/'decode/forecast.json');g=read(R/'decode/held.json');ii=np.array(a['heldRows'])
    records={i:{}for i in ii}
    for z in g:
        for key in z['arms']:records[z['pos']-D][key]=z
    r={}
    for k in ['clean','off','control','mean','hs14']:
        ids=[records[i][k]['ids']for i in ii]
        r[k]=dict(n=len(ii),space=sum(q[0]==220 for q in ids),one=sum(q[:2]==[220,16]for q in ids),
         same=sum(records[i]['clean']['ids']==records[i][k]['ids']for i in ii),EOS=sum(q[-1]==128001 for q in ids))
    for key,f in zip(['lex','emb','hs8','hs14'],a['predictions']):
        r['predict'+key]={str(sz):sum(t[:sz]==records[i]['clean']['ids'][:sz]for t,i in zip(f,ii))for sz in [1,3,8]}
    return r,records
def matched():
    w=c['ids'][:,0,0];conf=np.exp(c['logit'][:,0,0]-np.where(w==220,c['logit'][:,0,1],c['logit'][:,0,0])+c['sp'][:,0]-c['gap'][:,0])
    out=[]
    for a in allidx[task==0]:
        b=a+2
        assert obj[a]==obj[b]and lang[a]==lang[b]and task[b]==1
        if w[a]==w[b]and abs(conf[a]-conf[b])<=.05:out.append([int(a),int(b),float(conf[a]),float(conf[b])])
    write(R/'matched.json',out)
    return dict(n=len(out),signFlips=np.sum([v['z'][a]*v['z'][b]<0 for a,b,_,_ in out],axis=0).tolist())
def analyze():
    assert not read(root/'check.json')['changed']
    assert np.allclose(c['z'],c['g']*c['u']/(1+np.exp(-c['g'])),rtol=1e-4,atol=1e-4)
    assert np.allclose(c['z'][:,0],v['z'],rtol=.001,atol=.001)
    assert (v['gate']>0).all()
    assert not np.any(c['applied'][:,2])
    clean=np.where(nl==0)[0];z=v['z'];a=z[clean];b=z[clean+1]
    flips=dict(n=len(a),changed=(a*b<0).sum(0).tolist(),toPos=((a<0)&(b>0)).sum(0).tolist(),toNeg=((a>0)&(b<0)).sum(0).tolist())
    db=dict(by={k:panel(i)for k,i in split()},paired={k:compare(i)for k,i in split()if k in ['all','frame1','frame0']},
      forecast={k:forecast(i)for k,i in split()if k in ['all','frame1','frame0']},decode=decode()[0],matched=matched(),newline=flips)
    write(R/'report.json',db);print(db['decode'],db['matched'],flips)
    for k,b in db['forecast']['frame1'].items():
        if k!='advantage':print(k,b['winner'],[v['bacc']for v in b['sign']],*[round(b[j][0],4) for j in ['z','gap','withinZ','withinGap']])
    print(db['paired']['all'])
if __name__=='__main__':analyze()
