"""CPU re-evaluation of stored per-direction deltas, no device or model needed."""
from p4651_panel import *
import numpy as np,csv
def dot(x,y):return np.einsum('ij,ij->i',x.reshape(len(x),-1),y.reshape(len(x),-1))
def norm(x):return np.sqrt(np.maximum(dot(x,x),1e-30))
def cosine(x,y):return dot(x,y)/(norm(x)*norm(y))
def f(y,target):
    other=y.copy();i=np.arange(len(y))
    other[i,:,target]=-np.inf
    return y[i,:,target]-np.logaddexp.reduce(other,axis=-1)
def audit(tag,stem):
    p=L/tag
    folder='qwen' if tag.startswith('q') else 'glm'
    full=read(L/(folder+'.json'))
    plant=stem=='plant';a=full[:64] if plant else full[64:]
    n=len(a)
    groups=np.array([r['cluster'] for r in a])
    sets=np.unique(groups)
    rng=np.random.default_rng(4651)
    M=(sets[:,None]==groups).astype(float)
    M/=M.sum(1)[:,None]
    boots=rng.integers(len(sets),size=(5000,len(sets)))
    def ci(x):
        x=M@x
        return np.round([x.mean(),*np.quantile(x[boots].mean(1),[.025,.975])],6).tolist()
    d=np.load(p/(stem+'grad.npz'));w=np.load(p/(stem+'steps.npz'))
    y=np.load(p/(stem+'scores.npz'))
    g=d['gram'].reshape(n,4,4,4,4)
    G=g.sum((2,4));W=d['wgram'].astype(float)
    z=d['z']
    assert np.allclose(z.reshape(n,16,-1).astype('d')@z.reshape(n,16,-1).astype('d').transpose(0,2,1),d['gram'],rtol=1e-5,atol=1e-6)
    scores=y['scores'].astype(float)
    assert scores.shape==(23,n,6,11) and len(w['names'])==23
    S=dict(zip(w['names'],scores))
    target=w['targets'];gold=np.array([u['gold'] for u in a])
    assert np.array_equal(target,[r['target'] for r in a])
    F={k:f(v,target)for k,v in S.items()}
    shift={k:h-F['base'] for k,h in F.items()}
    pred={k:h.argmax(-1) for k,h in S.items()}
    def prj(x):return x[:,0,:]/np.sqrt(x[:,0,0,None]*np.maximum(np.diagonal(x,axis1=1,axis2=2),1e-20))
    alignment={k:[ci(r)for r in prj(x).T[1:]] for k,x in [('E',G),('W',W)]}
    alignment['zeroE']=((np.diagonal(G,axis1=1,axis2=2)<1e-22).sum(0)).tolist()
    alignment['nonzeroCosE']=[dict(n=int(mask.sum()),cos=float(x[mask].mean()) if mask.any() else None) for j,x in enumerate(prj(G).T) for mask in [G[:,j,j]>1e-22]]
    for j,k in enumerate(alignment['zeroE'][1:]):
        if k:alignment['E'][j]=None
    normratio=[ci(np.sqrt(g[:,0,j,0,j]/G[:,0,0])) for j in range(4)]
    proj=[ci(g[:,0,j,0].sum(1)/G[:,0,0])for j in range(4)]
    gramZ=g[:,0,:,0,:]
    assert np.allclose(gramZ.sum((1,2)),G[:,0,0])
    parts={}
    for key in ['emb','norm','q','k','v']:
        val=d[key].astype(float);u=val[:,0]
        if plant:
            b=u[np.arange(n)^1]
            aa=val[:,2]
            parts[key]=dict(alias=ci(cosine(u,aa)),wrong=ci(cosine(u,b)),diff=ci(cosine(u,aa)-cosine(u,b)))
        else:parts[key]=dict(otherMax=float(abs(u-val[:,3]).max()))
    att=d['attention'].mean(-1)
    meta=dict(cases=n,groups=len(sets),aliasCorrectEligibility=int((pred['base'][:,:3]==gold[:,None]).all(1).sum()),
              bothObjects=int((pred['base'][:,[0,1,2,4,5]]==gold[:,None]).all(1).sum()) if plant else None,
              gradErrors=[*d['err'].tolist(),*w['err'].tolist()],fdMedian=float(np.median(abs(w['fd']/w['expected']-1))),
              fdMax=float(abs(w['fd']/w['expected']-1).max()),fdBad=int((abs(w['fd']/w['expected']-1)>.2).sum()),
              restore=float(abs(y['restore'][0,:,0]-S['base'][:,0]).max()),
              controls=parts,alignment=alignment,normratio=normratio,proj=proj,att=att.mean(0).tolist())
    assert meta['restore']<.002 and meta['fdMedian']<.05
    same=np.array([[bool(set(r['ids']) & set(t[t>=0])) for r in o['rows']]for o,t in zip(a,d['ids'])])
    meta['overlap']=same.sum(0).tolist()
    meta['noOverlapMax']=float(abs(S['Es']-S['base'])[~same].max(initial=0))
    assert meta['noOverlapMax']<.002
    actions={}
    for j,key in enumerate(w['names']):
        win=pred[key]==target[:,None];change=pred[key]!=pred['base']
        keep=(~change[:,3:]).all(1) if plant else (~change[:,3:5]).all(1)
        good=win[:,:3].all(1)&keep&(pred['base'][:,:3]==gold[:,None]).all(1)
        if plant:good&=(pred['base'][:,4:]==gold[:,None]).all(1)
        actions[key]=dict(budget=np.round(w['norms'][j].mean(0),6).tolist(),win=win.sum(0).tolist(),change=change.sum(0).tolist(),strict=int(good.sum()),pairs=int(good.reshape(-1,2).all(1).sum()) if plant else None,delta=np.round(shift[key].mean(0),5).tolist())
    meta['actions']=actions
    comp={}
    for name,x in dict(dropQ=shift['E1']-shift['noQ'],dropK=shift['E1']-shift['noK'],dropQK=shift['E1']-shift['noQK'],dropV=shift['E1']-shift['noV'],dropAll=shift['E1']-shift['res'],
        I=shift['joint']-shift['Ej']-shift['Wj'],Ihalf=shift['halfJ']-shift['halfE']-shift['halfW'],I1=shift['J1']-shift['E1']-shift['W1'],
        Iind=shift['ind']-shift['Es']-shift['Ws'],match=shift['joint']-shift['ind'],eqMatch=shift['eqJ']-shift['eqInd'],eqE=shift['eqJ']-shift['eqE'],eqW=shift['eqJ']-shift['eqW']).items():
        comp[name]=[ci(r)for r in x.T]
        comp[name+'_abs']=[ci(abs(r))for r in x.T]
    meta['contrast']=comp
    # Predicted first-order, target margin on the same new label across contexts
    eg=G[:,0,:]*w['norms'][1,:,0,None]/np.sqrt(G[:,0,0:1])
    wg=W[:,0,:]*w['norms'][2,:,1,None]/np.sqrt(W[:,0,0:1])
    meta['first_order']={}
    for name,val in [('E1',eg),('W1',wg),('J1',eg+wg)]:
        act=shift[name][:,:4]
        meta['first_order'][name]=dict(expected=val.mean(0).tolist(),r=(1-((act-val)**2).sum(0)/np.maximum(1e-12,(act**2).sum(0))).tolist(),rmse=np.sqrt(((act-val)**2).mean(0)).tolist())
    write(L/(tag+'_'+stem+'.json'),meta)
    with (L/(tag+'_'+stem+'.csv')).open('w',encoding='utf-8',newline='') as handle:
        writer=csv.writer(handle);writer.writerow(['object','cluster','gold','target','role','arm','base','winner','f0','f','shift','stepNorm','tokenOverlap','source'])
        for i,row in enumerate(a):
            for r in range(6):
                for j,key in enumerate(w['names']):
                    writer.writerow([row['item'],row['cluster'],gold[i],target[i],r,key,pred['base'][i,r],pred[key][i,r],F['base'][i,r],F[key][i,r],shift[key][i,r],w['norms'][j,i,2],int(same[i,r]),row['rows'][r]['text'].replace('\n',' / ')])
    print(stem,tag,meta['gradErrors'],meta['fdMedian'],meta['overlap'],meta['aliasCorrectEligibility'],meta['bothObjects'])
    for key in ['base','E1','noQK','noV','res','W1','Es','Ws','ind','joint','eqE','eqW','eqJ']:
        x=actions[key]
        print(key,round(x['budget'][-1],4),np.round(x['delta'],2),x['win'][:3],x['change'][3:],x['strict'])
if __name__=='__main__':
    check_write(L,200<<20)
    for tag in sys.argv[1:]:
        for stem in ['plant','part']:
            if (L/tag/(stem+'scores.npz')).exists():audit(tag,stem)
